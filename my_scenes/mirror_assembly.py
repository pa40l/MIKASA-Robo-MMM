"""MirrorAssembly: inspect a block arrangement on the dining table, build its mirror image at the counter.

Design note (2026-12-08).

* **Construction.** A board with three slots (left, middle, right) and two 4.5 cm blocks,
  red and blue. The model occupies two of the three slots: 3 x 2 = 6 arrangements. Its
  left-right mirror maps left <-> right and keeps the middle; the colours differ, so no
  arrangement is its own mirror and a *copy* never equals the *mirror*. Left and right are
  always the robot's own, standing in front of the board (`kitchen_zones.station_point`).
* **Cue.** The model: kinematic blocks on a board on the dining table. The robot starts
  docked at the table, facing it.
* **Cue removal: base motion.** The build board and the two loose blocks are at the counter
  station, ~1.1 m away and facing the other way. Docked there, the table sits ~149 deg
  behind the robot's heading; only extreme head poses (~3% of the head's range, see
  `kitchen_zones`) bring it into a head camera. Looking back, by head or by turning the
  base, is a shortcut, so it is ruled out explicitly: once the base has left the table's
  zone (`zone_radius`), a model block entering either head camera's frustum latches
  `cue_revisited`, which fails the episode.
* **Decision.** Which of the six arrangements to build. Uniform guess: **1/6**.
* **Success.** Both blocks rest on the build board in their mirrored slots (centre within
  `slot_tol` of the slot, bottom on the board, not stacked), the third slot empty, nothing
  held, blocks still, `cue_revisited` false, for `hold_steps` consecutive steps.
  `copied_not_mirrored` is reported when the build is the copy instead (diagnostic).
* **Shortcuts closed.** The loose blocks start in the same two positions for every
  answer, in a seed-drawn colour order, so neither their places nor their order say
  anything about the model. The no-peeking latch removes re-inspection.

RGB/proprio/text observations carry no task state; the state-mode extras sit behind
`obs_mode_struct.use_state`, and the model one-hot there is zeroed once the zone is left
(the state analogue of the model leaving the view).
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import sapien
import torch

from mani_skill.utils.registration import register_env
from mani_skill.utils.structs import Pose

from my_scenes.kitchen_zones import KitchenZonesTask, ZoneConfig

COLORS = ("red", "blue")
BLOCK_RGBA = ((0.85, 0.10, 0.10, 1.0), (0.10, 0.25, 0.85, 1.0))
#: The six arrangements as (red slot, blue slot), slots 0/1/2 = left/middle/right.
ARRANGEMENTS = tuple((r, b) for r in range(3) for b in range(3) if r != b)

INSTRUCTIONS = (
    "Look at the red and blue blocks on the board on the dining table. Then build their "
    "left-right mirror image on the empty board on the kitchen counter, using the two blocks "
    "there. Do not turn back to look at the table again.",
)


def mirror_slot(slot):
    """Left <-> right, middle stays (works on ints and tensors)."""
    return 2 - slot


@dataclass
class MirrorAssemblyConfig(ZoneConfig):
    horizon: int = int(os.environ.get("MIKASA_MIRROR_ASSEMBLY_HORIZON", "2400"))
    "120 s at 20 Hz: inspection, the trip, two pick-and-places and slack."

    block_half: float = 0.0225
    slot_pitch: float = 0.13
    """Slot spacing. The fingers close along the counter and open 10 cm wide; at 13 cm a
    placed neighbour keeps ~3.5 cm off the open fingers."""

    board_half: tuple = (0.215, 0.055, 0.006)
    model_board_at: tuple = (0.0, 0.24)
    "Model board centre on the table, (lateral, depth)."
    build_board_at: tuple = (-0.17, 0.29)
    "Build board centre on the counter: slots at lateral -0.30, -0.17, -0.04."
    supply_at: tuple = ((0.06, 0.18), (0.18, 0.18))
    "The two loose blocks on the counter's front band."

    slot_tol: float = 0.035
    rest_tol: float = 0.012

    def validate(self):
        assert self.slot_pitch > 2 * self.block_half + 0.06
        assert self.board_half[0] >= self.slot_pitch + self.block_half
        assert self.horizon > 10 * self.hold_steps


@register_env(
    "MikasaMirrorAssembly-v0",
    max_episode_steps=MirrorAssemblyConfig.horizon,
    asset_download_ids=["RoboCasa"],
)
class MirrorAssemblyTask(KitchenZonesTask):
    """Look at the model on the dining table, build its mirror image on the counter."""

    cfg = MirrorAssemblyConfig()
    _task_state_keys = ("arrangement", "supply_order")

    def __init__(self, *args, **kwargs):
        self.cfg.validate()
        super().__init__(*args, **kwargs)

    # ---------------------------------------------------------------- load --

    def _load_task_objects(self):
        cfg = self.cfg
        h = cfg.board_half
        board_rgba = (0.93, 0.91, 0.86, 1.0)
        slot_rgba = (0.30, 0.30, 0.32, 1.0)
        self._slots_np = {}
        for station, at in (("table", cfg.model_board_at), ("counter", cfg.build_board_at)):
            centre = self.station_point(station, at[0], at[1], height=h[2])
            yaw = self.station_yaw(station)
            q = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
            # Board: thin static slab, long side along the station front.
            self.build_prop(f"{station}_board", shape="box", size=[h[1], h[0], h[2]], color=board_rgba,
                            pose=sapien.Pose(centre, q), body_type="static", grippy=False)
            slots = []
            for k, lateral in enumerate((-cfg.slot_pitch, 0.0, cfg.slot_pitch)):
                p = self.station_point(station, at[0] + lateral, at[1], height=2 * h[2] + 0.0006)
                self.build_decal(f"{station}_slot_{k}", shape="box",
                                 size=[cfg.block_half + 0.006, cfg.block_half + 0.006, 0.0005],
                                 color=slot_rgba, pose=sapien.Pose(p, q), body_type="static")
                slots.append(p)
            self._slots_np[station] = np.stack(slots)
        self._board_top = {s: float(self.stations[s]["top"] + 2 * h[2]) for s in ("table", "counter")}
        hb = [cfg.block_half] * 3
        # Model blocks: kinematic, re-posed per seed. Build blocks: dynamic.
        self.model_blocks = [
            self.build_prop(f"model_{c}", shape="box", size=hb, color=BLOCK_RGBA[i],
                            pose=sapien.Pose(self._slots_np["table"][i] + [0, 0, 1.0]), body_type="kinematic",
                            grippy=False)
            for i, c in enumerate(COLORS)]
        self._supply_np = np.stack([self.station_point("counter", *xy, height=cfg.block_half + 0.0005)
                                    for xy in cfg.supply_at])
        self.blocks = [
            self.build_prop(f"block_{c}", shape="box", size=hb, color=BLOCK_RGBA[i],
                            pose=sapien.Pose(self._supply_np[i]))
            for i, c in enumerate(COLORS)]

    def _assisted_grasp_objects(self):
        return list(self.blocks)

    # ---------------------------------------------------------------- buffers --

    def _allocate_task_buffers(self):
        n, dev = self.num_envs, self.device
        self.arrangement = torch.zeros(n, dtype=torch.int64, device=dev)
        self.supply_order = torch.zeros(n, dtype=torch.int64, device=dev)
        t = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float32), device=dev)  # noqa: E731
        self.model_slots_pos = t(self._slots_np["table"])
        self.build_slots_pos = t(self._slots_np["counter"])
        self.supply_pos = t(self._supply_np)
        self._arr_table = torch.as_tensor(ARRANGEMENTS, dtype=torch.int64, device=dev)  # (6, 2)

    def model_slot(self) -> torch.Tensor:
        """(n, 2): model slot of red, blue."""
        return self._arr_table[self.arrangement]

    def target_slot(self) -> torch.Tensor:
        return mirror_slot(self.model_slot())

    # ------------------------------------------------------------- initialize --

    def _start_station(self) -> str:
        return "table"

    def _cue_zone(self) -> str:
        return "table"

    def _cue_points(self):
        return torch.stack([b.pose.p for b in self.model_blocks], dim=1)

    def _initialize_task(self, env_idx, rng):
        cfg = self.cfg
        b = len(env_idx)
        dev = self.device
        arr = torch.as_tensor(np.asarray(rng.randint(0, len(ARRANGEMENTS))).reshape(b), dtype=torch.int64,
                              device=dev)
        self.arrangement[env_idx] = arr
        order = torch.as_tensor(np.asarray(rng.randint(0, 2)).reshape(b), dtype=torch.int64, device=dev)
        self.supply_order[env_idx] = order
        slots = self._arr_table[arr]  # (b, 2)
        q = torch.zeros((b, 4), device=dev)
        yaw_t = self.station_yaw("table")
        q[:, 0], q[:, 3] = float(np.cos(yaw_t / 2)), float(np.sin(yaw_t / 2))
        for i, blk in enumerate(self.model_blocks):
            p = self.model_slots_pos[slots[:, i]].clone()
            p[:, 2] = self._board_top["table"] + cfg.block_half + 0.0005
            blk.set_pose(Pose.create_from_pq(p=p, q=q))
        yaw_c = self.station_yaw("counter")
        qc = torch.zeros((b, 4), device=dev)
        qc[:, 0], qc[:, 3] = float(np.cos(yaw_c / 2)), float(np.sin(yaw_c / 2))
        jit = torch.as_tensor(np.stack([self.jitter(rng) for _ in range(2)], axis=0).reshape(2, b, 2),
                              dtype=torch.float32, device=dev)
        for i, blk in enumerate(self.blocks):
            where = torch.where(order == 0, torch.full_like(order, i), 1 - torch.full_like(order, i))
            p = self.supply_pos[where].clone()
            p[:, :2] += jit[i]
            blk.set_pose(Pose.create_from_pq(p=p, q=qc))
            blk.set_linear_velocity(torch.zeros((b, 3), device=dev))
            blk.set_angular_velocity(torch.zeros((b, 3), device=dev))

    # --------------------------------------------------------------- evaluate --

    def slot_occupancy(self) -> torch.Tensor:
        """(n, 2, 3): block i rests on build slot k."""
        cfg = self.cfg
        p = torch.stack([b.pose.p for b in self.blocks], dim=1)  # (n, 2, 3)
        d = torch.linalg.norm(p[:, :, None, :2] - self.build_slots_pos[None, None, :, :2], dim=-1)
        z = p[..., 2] - (self._board_top["counter"] + cfg.block_half)
        resting = (z.abs() <= cfg.rest_tol)[..., None]
        return (d <= cfg.slot_tol) & resting

    def _evaluate_task(self, advance):
        occ = self.slot_occupancy()
        tgt = self.target_slot()
        cpy = self.model_slot()
        on_target = torch.gather(occ, 2, tgt[..., None])[..., 0].all(-1)
        on_copy = torch.gather(occ, 2, cpy[..., None])[..., 0].all(-1)
        held = torch.stack([self.grasping(b) for b in self.blocks], dim=-1).any(-1)
        still = torch.stack([torch.linalg.norm(b.linear_velocity, dim=-1) < 0.02 for b in self.blocks],
                            dim=-1).all(-1)
        upright = torch.stack([self.upright(b, 25.0) for b in self.blocks], dim=-1).all(-1)
        terminal = on_target & ~held & still & upright
        return dict(
            terminal=terminal,
            failed=self.cue_revisited.clone(),
            blocks_on_mirror=on_target,
            copied_not_mirrored=on_copy & ~on_target,
            slots_filled=occ.any(1).sum(-1),
        )

    # -------------------------------------------------------------------- obs --

    def _get_obs_extra(self, info: dict):
        obs = {}
        if self.obs_mode_struct.use_state:
            cue = torch.nn.functional.one_hot(self.arrangement, len(ARRANGEMENTS)).float()
            cue = torch.where(self.left_zone[:, None], torch.zeros_like(cue), cue)
            obs.update(
                model_cue=cue,
                block_poses=torch.cat([b.pose.raw_pose for b in self.blocks], dim=-1),
                build_slots=self.build_slots_pos.reshape(1, -1).expand(self.num_envs, -1),
            )
        return obs

    def get_language_instruction(self, **kwargs):
        return [INSTRUCTIONS[0]] * self.num_envs
