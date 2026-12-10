"""InventoryRestock: read how full the shelf is, fetch the scarcest product from storage, restock it.

Design note (2026-12-08).

* **Room.** Kitchen 102 as a pantry mini-market: a shelf of three product sections on the
  counter station, and a storage tray on the dining table (`kitchen_zones`).
* **Store (2026-12-11).** In ``zone_scene="store"`` the shelf is a real RoboBenchMart
  shelving unit (the room's ``shelf`` station, board at 0.95 m) and the products are
  RoboBenchMart models (a Coca-Cola can, a juice pack, a Campbell's soup tin; the room's
  `products`). Every unit, the shown ones included, is a dynamic body: shifting a shown
  unit by more than `disturb_tol` latches `shelf_disturbed` (failure). Sections sit wider
  apart there (`STORE_SHELF`), for the 6-7 cm products.
* **Products.** Three types with distinct shape and colour, all ~5 cm so one grasp fits
  all: a red can, a yellow box, a blue tin.
* **Cue.** Each shelf section shows one type, 1-3 units in a row along the shelf (no unit
  hides another). Which type sits in which section and how many units each has are drawn
  per seed; the smallest count is always unique.
* **Cue removal: base motion.** Storage is on the dining table, ~1.1 m away and facing
  the other way; docked there, the shelf sits ~158 deg behind the heading, in view only
  at extreme head poses (~3% of the head's range, see `kitchen_zones`). Until the first product is lifted from storage, the shelf entering a head
  frustum after the base left the shelf's zone latches `cue_revisited` (failure). After the
  pick the robot returns to the shelf and may look at it freely: the decision is made.
* **Storage.** One unit of each type on the tray, in a seed-drawn order, so a section
  index says nothing about a storage position.
* **Decision.** Which type to take: the one with the fewest units on the shelf. Uniform
  guess: **1/3**.
* **Success.** The scarcest type, and only it, was lifted from storage (lifting or moving
  any other unit by more than `disturb_tol` latches `wrong_item`); it stands upright on the
  shelf inside its own section, released and still, `cue_revisited` false, for
  `hold_steps` consecutive steps.

RGB/proprio/text observations carry no task state; state-mode extras sit behind
`obs_mode_struct.use_state`, with the counts zeroed once the shelf zone is left before
the pick.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace

import numpy as np
import sapien
import torch

from mani_skill.utils.registration import register_env
from mani_skill.utils.structs import Pose

from my_scenes.kitchen_zones import KitchenZonesTask, ZoneConfig

PRODUCTS = ("can", "box", "tin")
PRODUCT_RGBA = ((0.80, 0.12, 0.10, 1.0), (0.95, 0.80, 0.15, 1.0), (0.15, 0.35, 0.80, 1.0))
#: Price-tag colours with the store's product models: Coca-Cola red, the juice pack's blue,
#: Campbell's white.
MODEL_TAG_RGBA = ((0.80, 0.10, 0.10, 1.0), (0.20, 0.42, 0.85, 1.0), (0.95, 0.95, 0.92, 1.0))
#: (shape, size, cap colour): box size is half extents, cylinder (radius, half height).
PRODUCT_SHAPES = (
    ("cylinder", (0.026, 0.036), (0.85, 0.85, 0.85, 1.0)),
    ("box", (0.024, 0.030, 0.033), None),
    ("cylinder", (0.030, 0.025), (0.80, 0.80, 0.80, 1.0)),
)

INSTRUCTIONS = (
    "Check the shelf and remember which product has the fewest units left. Go to the storage "
    "tray on the dining table, take one unit of that product only, and put it into its section "
    "of the shelf. Do not turn back to look at the shelf before you pick.",
)


def product_half_height(t: int) -> float:
    shape, size, _ = PRODUCT_SHAPES[t]
    return size[1] if shape == "cylinder" else size[2]


@dataclass
class InventoryRestockConfig(ZoneConfig):
    horizon: int = int(os.environ.get("MIKASA_INVENTORY_RESTOCK_HORIZON", "2400"))
    "120 s at 20 Hz: inspection, two trips, one pick, one place and slack."

    section_laterals: tuple = (-0.32, 0.0, 0.32)
    "Shelf section centres on the counter (lateral)."
    shelf_depth: float = 0.25
    unit_pitch: float = 0.10
    """Unit spacing in a section. The fingers close along the shelf and open 10 cm wide, so
    a restocked unit next to a shown one needs ~7 cm between their faces (measured on
    MirrorAssembly's 13 cm slots; 10 cm leaves ~1.4 cm past the open finger)."""
    max_units: int = 3
    storage_laterals: tuple = (-0.13, 0.0, 0.13)
    storage_depth: float = 0.20

    section_half_width: float = 0.15
    "A restocked unit counts in a section within this lateral distance of its centre."
    depth_band: tuple = (0.10, 0.40)
    tag_depth: float = 0.012
    "Price tag centre, in from the station's near edge (negative: in front of it)."
    lift_tol: float = 0.02
    disturb_tol: float = 0.03
    rest_tol: float = 0.015

    def validate(self):
        assert len(self.section_laterals) == len(PRODUCTS) == len(self.storage_laterals)
        assert self.max_units >= 3
        assert self.unit_pitch * (self.max_units - 1) / 2 + 0.03 < self.section_half_width
        assert self.horizon > 10 * self.hold_steps


#: Shelf layout on a real store shelf (room station ``shelf``): 6-7 cm products, 13 cm pitch,
#: units near the board's front, price tags on the front of its lip.
STORE_SHELF = dict(section_laterals=(-0.45, 0.0, 0.45), unit_pitch=0.13, section_half_width=0.20,
                   shelf_depth=0.16, depth_band=(0.04, 0.40), tag_depth=-0.004)


@register_env(
    "MikasaInventoryRestock-v0",
    max_episode_steps=InventoryRestockConfig.horizon,
    asset_download_ids=["RoboCasa"],
)
class InventoryRestockTask(KitchenZonesTask):
    """Remember the scarcest product on the shelf, bring one unit of it from storage."""

    cfg = InventoryRestockConfig()
    _task_state_keys = ("section_type", "counts", "storage_slot", "picked", "wrong_item", "shelf_disturbed")

    def __init__(self, *args, **kwargs):
        self.cfg.validate()
        super().__init__(*args, **kwargs)

    # ---------------------------------------------------------------- load --

    @property
    def shelf_station(self) -> str:
        """The room's ``shelf`` station if it has one, else the counter."""
        return "shelf" if "shelf" in self.stations else "counter"

    def _load_task_objects(self):
        if self.shelf_station == "shelf":
            self.cfg = replace(type(self).cfg, **STORE_SHELF)
            self.cfg.validate()
        cfg = self.cfg
        # Room product models (store) or the task's primitives; shown units are dynamic with models.
        self.real_products = getattr(self.zone_scene, "products", None)
        self._mesh_info = [self._mesh_bounds(f) for _, f in self.real_products] if self.real_products else None
        self.dynamic_display = self.real_products is not None
        c = self.shelf_station
        yaw = self.station_yaw(c)
        q = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
        # Shelf furniture, all visual (a collision divider would sit inside the open
        # fingers' sweep): a strip and a price tag per section, divider lines between.
        self._section_np = np.stack([self.station_point(c, lat, cfg.shelf_depth) for lat in cfg.section_laterals])
        for k, lat in enumerate(cfg.section_laterals):
            self.build_decal(f"shelf_strip_{k}", shape="box",
                             size=[0.10, cfg.section_half_width - 0.01, 0.0005], color=(0.82, 0.84, 0.86, 1.0),
                             pose=sapien.Pose(self.station_point(c, lat, cfg.shelf_depth, 0.0006), q),
                             body_type="static")
        for k, lat in enumerate(np.convolve(cfg.section_laterals, [0.5, 0.5], mode="valid")):
            self.build_decal(f"shelf_divider_{k}", shape="box", size=[0.10, 0.004, 0.001],
                             color=(0.25, 0.27, 0.30, 1.0),
                             pose=sapien.Pose(self.station_point(c, float(lat), cfg.shelf_depth, 0.0012), q),
                             body_type="static")
        # Price tags: one per section, coloured like the product shown there (re-posed per seed).
        tag_rgba = MODEL_TAG_RGBA if self.real_products else PRODUCT_RGBA
        self.tags = [
            self.build_decal(f"price_tag_{t}", shape="box", size=[0.006, 0.04, 0.012], color=tag_rgba[t],
                             pose=sapien.Pose([0, 0, 1000.0], q))
            for t in range(len(PRODUCTS))]
        # Display units: max_units per type, parked unless shown (kinematic primitives in
        # the air; dynamic product models on the floor outside the room's walls).
        self.display = [[
            self._product(f"shelf_{name}_{u}", t, pose=sapien.Pose(self._park(t, u), q),
                          body_type="dynamic" if self.dynamic_display else "kinematic")
            for u in range(cfg.max_units)] for t, name in enumerate(PRODUCTS)]
        # Storage: a tray and one dynamic unit of each type.
        tray_c = self.station_point("table", 0.0, cfg.storage_depth, 0.0006)
        yaw_t = self.station_yaw("table")
        qt = [np.cos(yaw_t / 2), 0.0, 0.0, np.sin(yaw_t / 2)]
        self.build_decal("storage_tray", shape="box", size=[0.07, 0.21, 0.0005], color=(0.35, 0.25, 0.18, 1.0),
                         pose=sapien.Pose(tray_c, qt), body_type="static")
        self._storage_np = np.stack([self.station_point("table", lat, cfg.storage_depth)
                                     for lat in cfg.storage_laterals])
        self.items = [self._product(f"storage_{name}", t, pose=sapien.Pose(self._storage_np[t] + [0, 0, 0.05], qt))
                      for t, name in enumerate(PRODUCTS)]

    @staticmethod
    def _mesh_bounds(path):
        import trimesh

        lo, hi = trimesh.load(path, force="mesh").bounds
        return lo, hi

    def _park(self, t, u):
        """Where display unit `u` of type `t` waits while not shown."""
        if not self.dynamic_display:
            return [0.0, 0.0, 1000.0 + u]
        return [-3.0 - 0.15 * u, -3.0 - 0.15 * t, self.half_height(t) + 0.001]

    def half_height(self, t: int) -> float:
        if self._mesh_info is None:
            return product_half_height(t)
        lo, hi = self._mesh_info[t]
        return float(hi[2] - lo[2]) / 2

    def _product(self, name, t, *, pose, body_type="dynamic"):
        if self.real_products is not None:
            return self._product_model(name, t, pose=pose, body_type=body_type)
        shape, size, cap = PRODUCT_SHAPES[t]
        if shape == "box":
            size = list(size)
        return self.build_prop(name, shape=shape, size=size, color=PRODUCT_RGBA[t], cap_color=cap, pose=pose,
                               body_type=body_type, grippy=(body_type == "dynamic"))

    def _product_model(self, name, t, *, pose, body_type="dynamic"):
        """A room product model, its frame z-up at the centre of its bounding box."""
        from my_scenes.kitchen_zones import GRIPPY

        path = self.real_products[t][1]
        lo, hi = self._mesh_info[t]
        centre = sapien.Pose(-(lo + hi) / 2)
        builder = self.scene.create_actor_builder()
        builder.add_visual_from_file(path, pose=centre)
        builder.add_convex_collision_from_file(path, pose=centre, material=sapien.physx.PhysxMaterial(**GRIPPY),
                                               density=600.0)
        builder.initial_pose = pose
        if body_type == "dynamic":
            return builder.build(name=name)
        return builder.build_kinematic(name=name)

    def _assisted_grasp_objects(self):
        return list(self.items)

    # ---------------------------------------------------------------- buffers --

    def _allocate_task_buffers(self):
        n, dev = self.num_envs, self.device
        T = len(PRODUCTS)
        self.section_type = torch.zeros((n, T), dtype=torch.int64, device=dev)  # section k shows type
        self.counts = torch.zeros((n, T), dtype=torch.int64, device=dev)  # units of type t on the shelf
        self.storage_slot = torch.zeros((n, T), dtype=torch.int64, device=dev)  # type t at storage slot
        self.picked = torch.zeros(n, dtype=torch.bool, device=dev)
        self.wrong_item = torch.zeros(n, dtype=torch.bool, device=dev)
        self.shelf_disturbed = torch.zeros(n, dtype=torch.bool, device=dev)
        self.display_home = torch.zeros((n, T, self.cfg.max_units, 3), dtype=torch.float32, device=dev)
        t = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float32), device=dev)  # noqa: E731
        self.section_pos = t(self._section_np)
        self.storage_pos = t(self._storage_np)
        self.item_home = torch.zeros((n, T, 3), dtype=torch.float32, device=dev)
        self._half_h = t([self.half_height(k) for k in range(T)])

    def target_type(self) -> torch.Tensor:
        return self.counts.argmin(dim=-1)

    def target_section(self) -> torch.Tensor:
        return (self.section_type == self.target_type()[:, None]).to(torch.int64).argmax(dim=-1)

    # ------------------------------------------------------------- initialize --

    def _start_station(self) -> str:
        return self.shelf_station

    def _cue_zone(self) -> str:
        return self.shelf_station

    def _cue_points(self):
        return self.section_pos[None].expand(self.num_envs, -1, -1)

    def _cue_guard_active(self):
        return ~self.picked

    def _initialize_task(self, env_idx, rng):
        cfg = self.cfg
        b = len(env_idx)
        T = len(PRODUCTS)
        dev = self.device
        sections = torch.as_tensor(np.asarray(rng.permutation(T)).reshape(b, T), dtype=torch.int64, device=dev)
        storage = torch.as_tensor(np.asarray(rng.permutation(T)).reshape(b, T), dtype=torch.int64, device=dev)
        scarce = torch.as_tensor(np.asarray(rng.randint(0, T)).reshape(b), dtype=torch.int64, device=dev)
        low = torch.as_tensor(np.asarray(rng.randint(1, cfg.max_units)).reshape(b), dtype=torch.int64, device=dev)
        others = torch.as_tensor(np.asarray(rng.randint(0, cfg.max_units, size=T)).reshape(b, T),
                                 dtype=torch.int64, device=dev)
        # Others strictly above the minimum: low + 1 .. max_units.
        counts = low[:, None] + 1 + others % (cfg.max_units - low[:, None]).clamp(min=1)
        counts = counts.clamp(max=cfg.max_units)
        counts[torch.arange(b, device=dev), scarce] = low
        self.section_type[env_idx] = sections
        self.counts[env_idx] = counts
        self.storage_slot[env_idx] = storage

        c = self.shelf_station
        yaw = self.station_yaw(c)
        qc = torch.zeros((b, 4), device=dev)
        qc[:, 0], qc[:, 3] = float(np.cos(yaw / 2)), float(np.sin(yaw / 2))
        right = torch.as_tensor(self.station_right(c), dtype=torch.float32, device=dev)
        top = self.stations[c]["top"]
        zeros = torch.zeros((b, 3), device=dev)
        for t in range(T):
            sec = (sections == t).to(torch.int64).argmax(dim=-1)  # section showing type t
            base = self.section_pos[sec].clone()  # (b, 3)
            for u, actor in enumerate(self.display[t]):
                offset = (u - (cfg.max_units - 1) / 2) * cfg.unit_pitch
                p = base + right * offset
                p[:, 2] = top + self._half_h[t] + 0.0005
                shown = counts[:, t] > u
                if self.dynamic_display:
                    park = torch.as_tensor(self._park(t, u), dtype=torch.float32, device=dev).expand(b, 3)
                    p = torch.where(shown[:, None], p, park)
                else:
                    p[:, 2] = torch.where(shown, p[:, 2], torch.full_like(p[:, 2], 1000.0 + u))
                actor.set_pose(Pose.create_from_pq(p=p, q=qc))
                if self.dynamic_display:
                    actor.set_linear_velocity(zeros)
                    actor.set_angular_velocity(zeros)
                self.display_home[env_idx, t, u] = p
            tag = base.clone()
            tag += torch.as_tensor(self.stations[c]["inward"], dtype=torch.float32, device=dev) * (
                -(cfg.shelf_depth - cfg.tag_depth))  # at the station's front edge
            tag[:, 2] = top - 0.02
            self.tags[t].set_pose(Pose.create_from_pq(p=tag, q=qc))

        yaw_t = self.station_yaw("table")
        qt = torch.zeros((b, 4), device=dev)
        qt[:, 0], qt[:, 3] = float(np.cos(yaw_t / 2)), float(np.sin(yaw_t / 2))
        jit = torch.as_tensor(np.stack([self.jitter(rng) for _ in range(T)], axis=0).reshape(T, b, 2),
                              dtype=torch.float32, device=dev)
        for t, item in enumerate(self.items):
            slot = (storage == t).to(torch.int64).argmax(dim=-1)
            p = self.storage_pos[slot].clone()
            p[:, :2] += jit[t]
            p[:, 2] = self.stations["table"]["top"] + self._half_h[t] + 0.0005
            self.item_home[env_idx, t] = p
            item.set_pose(Pose.create_from_pq(p=p, q=qt))
            item.set_linear_velocity(torch.zeros((b, 3), device=dev))
            item.set_angular_velocity(torch.zeros((b, 3), device=dev))
        self.picked[env_idx] = False
        self.wrong_item[env_idx] = False
        self.shelf_disturbed[env_idx] = False

    # --------------------------------------------------------------- evaluate --

    def _evaluate_task(self, advance):
        cfg = self.cfg
        n = self.num_envs
        T = len(PRODUCTS)
        target = self.target_type()
        p = torch.stack([it.pose.p for it in self.items], dim=1)  # (n, T, 3)
        held = torch.stack([self.grasping(it) for it in self.items], dim=-1)
        moved = (torch.linalg.norm(p - self.item_home, dim=-1) > cfg.disturb_tol) | held | (
            p[..., 2] - self.item_home[..., 2] > cfg.lift_tol)
        is_target = torch.nn.functional.one_hot(target, T).bool()
        if bool(advance.any()):
            self.wrong_item |= advance & (moved & ~is_target).any(-1)
            self.picked |= advance & (moved & is_target).any(-1)
            if self.dynamic_display:
                shown = torch.arange(cfg.max_units, device=self.device)[None, None] < self.counts[..., None]
                dp = torch.stack([torch.stack([a.pose.p for a in row], dim=1) for row in self.display], dim=1)
                shifted = torch.linalg.norm(dp - self.display_home, dim=-1) > cfg.disturb_tol
                self.shelf_disturbed |= advance & (shifted & shown).flatten(1).any(-1)
        # The target unit on the shelf, in its section.
        pt = p[torch.arange(n, device=self.device), target]
        sec = self.section_pos[self.target_section()]
        st = self.stations[self.shelf_station]
        inward = torch.as_tensor(st["inward"][:2], dtype=torch.float32, device=self.device)
        right = torch.stack([inward[1], -inward[0]])
        edge = torch.as_tensor(st["edge"][:2], dtype=torch.float32, device=self.device)
        lateral = ((pt[:, :2] - sec[:, :2]) * right).sum(-1)
        depth = ((pt[:, :2] - edge) * inward).sum(-1)
        rest = (pt[:, 2] - self._half_h[target] - st["top"]).abs() <= cfg.rest_tol
        in_section = (lateral.abs() <= cfg.section_half_width) & (depth >= cfg.depth_band[0]) & (
            depth <= cfg.depth_band[1]) & rest
        target_item = torch.stack([self.items[t].linear_velocity for t in range(T)], dim=1)[
            torch.arange(n, device=self.device), target]
        still = torch.linalg.norm(target_item, dim=-1) < 0.02
        upright = torch.stack([self.upright(it, 20.0) for it in self.items], dim=-1)[
            torch.arange(n, device=self.device), target]
        terminal = self.picked & in_section & ~held.any(-1) & still & upright
        return dict(
            terminal=terminal,
            failed=self.wrong_item | self.shelf_disturbed | self.cue_revisited,
            picked=self.picked,
            wrong_item=self.wrong_item,
            shelf_disturbed=self.shelf_disturbed,
            restocked_in_section=in_section,
        )

    # -------------------------------------------------------------------- obs --

    def _get_obs_extra(self, info: dict):
        obs = {}
        if self.obs_mode_struct.use_state:
            counts = self.counts.float()
            hide = (self.left_zone & ~self.picked)[:, None]
            obs.update(
                shelf_counts=torch.where(hide, torch.zeros_like(counts), counts),
                section_type=torch.nn.functional.one_hot(self.section_type, len(PRODUCTS)).reshape(self.num_envs, -1).float(),
                item_poses=torch.cat([it.pose.raw_pose for it in self.items], dim=-1),
            )
        return obs

    def get_language_instruction(self, **kwargs):
        return [INSTRUCTIONS[0]] * self.num_envs
