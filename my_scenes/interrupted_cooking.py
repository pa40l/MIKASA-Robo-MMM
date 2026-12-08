"""InterruptedCooking: follow a recipe, run an errand when the lamp lights, resume at the right step.

Design note (2026-12-08).

* **Scene.** Kitchen 102. At the counter station a pot, three spice jars (paprika red,
  turmeric yellow, basil green) on colour-coded holders, and four recipe cards on the
  backsplash above them. A red/grey lamp hangs next to the cards. A cup stands on the
  dining table (`kitchen_zones`), a coaster waits on the counter.
* **Recipe (visible all episode).** Four cards, left to right, numbered 1-4; each shows
  one spice. The sequence is drawn per seed with no spice twice in a row (3 x 2 x 2 x 2 =
  24 recipes). Which jar stands on which holder is permuted per seed, so a position
  never stands for a spice.
* **A step.** Take the card's jar off its holder, hold it over the pot for `add_steps`
  control steps (held, above the rim, within `add_radius` of the pot's axis) and put it
  back. That is one *add event*. Nothing is poured: SAPIEN has no granular matter, and as
  in SeasonDish "adding" is a pose predicate, which this docstring states rather than
  implies otherwise.
* **The memory content is progress, not the recipe.** A jar released upright within
  `snap_radius` of its own holder clicks into the holder's exact home pose (the holder's
  detent; SameDrawer resets drawers the same way). So once a jar is back, the scene is
  identical for every number of completed steps: nothing in the world records progress.
* **The interruption.** After the m-th add event (m drawn per seed from
  `interrupt_choices` = {1, 2, 3}) the lamp turns red. The robot must fetch the cup from
  the dining table and put it on the coaster; the lamp goes out when the cup is placed.
  The errand moves the base to the other zone and turns it around, so the station is out
  of view for the whole errand (cue removal by base motion; nothing is hidden by a timer).
* **Decision.** On return, which card to continue from (step m + 1). Every wrong resume
  point gives a different total number of adds, so it can never succeed: a uniform guess
  over m succeeds with probability **1/3** before manipulation errors.
* **Success.** The add events equal the recipe exactly and completely; the errand was
  done between add m and add m + 1 (an add while the lamp is on, or lifting the cup
  before it lights, latches failure); every jar sits in its holder, the cup is on the
  coaster, nothing is held, all for `hold_steps` consecutive steps. A wrong spice latches
  failure at once (`sequence_wrong`).
* **Shortcuts closed.** Jar positions are permuted; the detent removes pose residue; the
  cup's placement says the errand happened but not when; there is no visible counter.
  A memoryless policy that sees the recipe and the lamp still has to guess m.

RGB/proprio/text observations carry no task state; the state-mode extras sit behind
`obs_mode_struct.use_state`.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import sapien
import torch

from mani_skill.utils.registration import register_env
from mani_skill.utils.structs import Pose

from my_scenes.kitchen_zones import KitchenZonesTask, ZoneConfig

SPICES = ("paprika", "turmeric", "basil")
SPICE_COLORS = ((0.80, 0.15, 0.10, 1.0), (0.95, 0.75, 0.10, 1.0), (0.20, 0.55, 0.20, 1.0))
CARD_DIR = Path(__file__).parent / "assets/interrupted_cooking"
CARD_OBJ = Path(__file__).resolve().parents[1] / "utils/assets/fridge_picture.obj"

INSTRUCTIONS = (
    "Follow the recipe cards on the wall from left to right: for each card, hold that spice "
    "jar over the pot, then put it back on its holder. When the red lamp turns on, bring the "
    "cup from the dining table to the coaster on the counter, then finish the recipe where "
    "you stopped.",
)


@dataclass
class InterruptedCookingConfig(ZoneConfig):
    horizon: int = int(os.environ.get("MIKASA_INTERRUPTED_COOKING_HORIZON", "5000"))
    "250 s at 20 Hz: four jar round trips, the errand across the room and slack."

    n_steps: int = 4
    "Recipe length (cards)."

    interrupt_choices: tuple = (1, 2, 3)
    "After how many adds the lamp lights; uniform per seed -> chance 1/len."

    # --- counter layout, (lateral, depth) on the counter station ---
    pot_at: tuple = (-0.27, 0.28)
    pot_radius: float = 0.085
    pot_half_height: float = 0.05
    jar_homes: tuple = ((-0.06, 0.19), (0.07, 0.19), (0.20, 0.19))
    jar_radius: float = 0.022
    jar_half_height: float = 0.045
    coaster_at: tuple = (0.34, 0.20)
    coaster_radius: float = 0.045
    card_laterals: tuple = (-0.22, -0.04, 0.14, 0.32)
    card_height: float = 0.27
    "Card centres over the counter top (m), on the backsplash."
    card_width: float = 0.16
    lamp_lateral: float = 0.05
    """The lamp is a light bar centred over the card row (at 0.49, beside the cards, the
    stove's back panel hid it from every camera)."""
    lamp_height: float = 0.38
    "Bar centre over the counter top (m): just above the cards' top edge."
    lamp_half_size: tuple = (0.35, 0.006, 0.02)
    "Bar half extents (along the wall, off the wall, up): spans the card row."

    # --- table layout ---
    cup_at: tuple = (0.0, 0.20)
    cup_lateral_range: float = 0.08
    cup_radius: float = 0.03
    cup_half_height: float = 0.045

    # --- predicates ---
    add_radius: float = 0.08
    "Jar axis within this of the pot axis counts as over the pot (m)."
    add_steps: int = 10
    "Consecutive held-over-the-pot steps that make one add event."
    add_max_height: float = 0.30
    "Jar bottom must be between the pot rim and this far above it (m)."
    snap_radius: float = 0.03
    snap_speed: float = 0.08
    coaster_radius_ok: float = 0.05
    rest_tol: float = 0.015
    "Bottom-on-surface tolerance for placed props (m)."

    def validate(self):
        assert self.n_steps >= 2 and len(self.card_laterals) == self.n_steps
        assert all(1 <= m < self.n_steps for m in self.interrupt_choices)
        assert len(self.jar_homes) == len(SPICES)
        assert self.add_steps > 0 and self.hold_steps > 0
        assert self.horizon > 10 * self.hold_steps


@register_env(
    "MikasaInterruptedCooking-v0",
    max_episode_steps=InterruptedCookingConfig.horizon,
    asset_download_ids=["RoboCasa"],
)
class InterruptedCookingTask(KitchenZonesTask):
    """Follow the recipe cards, run the lamp's errand, resume from the right card."""

    cfg = InterruptedCookingConfig()
    _task_state_keys = ("recipe", "interrupt_at", "jar_slot", "events", "n_events", "over_count",
                        "armed", "docked", "errand_done", "violation", "sequence_wrong")

    def __init__(self, *args, **kwargs):
        self.cfg.validate()
        super().__init__(*args, **kwargs)

    # ---------------------------------------------------------------- load --

    def _load_task_objects(self):
        cfg = self.cfg
        c = "counter"
        self._pot_home_np = self.station_point(c, *cfg.pot_at, height=cfg.pot_half_height)
        self.pot = self.build_prop("pot", shape="cylinder", size=(cfg.pot_radius, cfg.pot_half_height),
                                   color=(0.62, 0.64, 0.68, 1.0), pose=sapien.Pose(self._pot_home_np),
                                   body_type="kinematic", grippy=False)
        # Soup surface: a visual disc just above the pot's top, so the pot reads as open.
        self.pot_soup = self.build_decal("pot_soup", shape="cylinder", size=(cfg.pot_radius * 0.86, 0.002),
                                         color=(0.45, 0.22, 0.10, 1.0),
                                         pose=sapien.Pose(self._pot_home_np + [0, 0, cfg.pot_half_height + 0.002]))
        self._jar_home_np = np.stack([
            self.station_point(c, *xy, height=cfg.jar_half_height + 0.0005) for xy in cfg.jar_homes])
        self.jars = [
            self.build_prop(f"jar_{name}", shape="cylinder", size=(cfg.jar_radius, cfg.jar_half_height),
                            color=SPICE_COLORS[j], cap_color=(0.95, 0.95, 0.95, 1.0),
                            pose=sapien.Pose(self._jar_home_np[j]))
            for j, name in enumerate(SPICES)]
        # Holders: colour rings under the jars; each follows its jar's slot per seed.
        self.holders = [
            self.build_decal(f"holder_{name}", shape="cylinder", size=(cfg.jar_radius + 0.012, 0.0008),
                             color=SPICE_COLORS[j],
                             pose=sapien.Pose(self._jar_home_np[j] - [0, 0, cfg.jar_half_height - 0.0002]))
            for j, name in enumerate(SPICES)]
        self._coaster_np = self.station_point(c, *cfg.coaster_at, height=0.001)
        self.coaster = self.build_decal("coaster", shape="cylinder", size=(cfg.coaster_radius, 0.001),
                                        color=(0.15, 0.15, 0.18, 1.0), pose=sapien.Pose(self._coaster_np),
                                        body_type="static")
        self._cup_home_np = self.station_point("table", *cfg.cup_at, height=cfg.cup_half_height + 0.0005)
        self.cup = self.build_prop("cup", shape="cylinder", size=(cfg.cup_radius, cfg.cup_half_height),
                                   color=(0.55, 0.75, 0.95, 1.0), pose=sapien.Pose(self._cup_home_np))

        # Recipe cards on the backsplash: one card actor per (slot, spice), parked unless chosen.
        wall_y = self._backsplash_y()
        self._card_home_np = []
        self.cards = []  # [slot][spice]
        for k, lateral in enumerate(cfg.card_laterals):
            p = self.station_point(c, lateral, 0.0, height=cfg.card_height)
            p[1] = wall_y
            self._card_home_np.append(p)
            row = []
            for j, name in enumerate(SPICES):
                row.append(self._card_actor(f"recipe_card_{k}_{name}", CARD_DIR / f"{name}_{k + 1}.png", p))
            self.cards.append(row)
        self._card_home_np = np.stack(self._card_home_np)
        # Lamp: grey (off) and red (on) light bars at the same spot over the cards; one parked.
        lamp_p = self.station_point(c, cfg.lamp_lateral, 0.0, height=cfg.lamp_height)
        lamp_p[1] = wall_y - 0.008
        self._lamp_home_np = lamp_p
        self.lamp_off = self._lamp_actor("lamp_off", (0.62, 0.62, 0.60, 1.0), lamp_p, emissive=False)
        self.lamp_on = self._lamp_actor("lamp_on", (1.0, 0.05, 0.02, 1.0), lamp_p, emissive=True)

    def _backsplash_y(self) -> float:
        fixtures = self.scene_builder.scene_data[0]["fixtures"]
        wall = fixtures.get("wall_room")
        if wall is None:  # any back wall: the one with the largest y
            wall = max((f for n, f in fixtures.items() if type(f).__name__ == "Wall" and "backing" not in n),
                       key=lambda f: float(f.pos[1]))
        return float(wall.pos[1]) - float(np.asarray(wall.size)[2]) - 0.002

    def _card_actor(self, name, png, p):
        mat = sapien.render.RenderMaterial()
        mat.base_color_texture = sapien.render.RenderTexture2D(filename=str(png), mipmap_levels=1)
        builder = self.scene.create_actor_builder()
        w = self.cfg.card_width
        builder.add_visual_from_file(filename=str(CARD_OBJ), scale=[w, w, w], material=mat)
        # Plane faces +x locally; turn it to face the robot (-y), as utils/fridge_picture.py does.
        q = _yaw_quat(-math.pi / 2)
        builder.initial_pose = sapien.Pose([p[0], p[1], 1000.0], q)
        return builder.build_kinematic(name=name)

    def _lamp_actor(self, name, color, p, emissive):
        mat = sapien.render.RenderMaterial(base_color=list(color))
        if emissive:
            mat.emission = [1.0, 0.1, 0.05, 1.0]
        builder = self.scene.create_actor_builder()
        builder.add_box_visual(half_size=list(self.cfg.lamp_half_size), material=mat)
        builder.initial_pose = sapien.Pose([p[0], p[1], 1000.0])
        return builder.build_kinematic(name=name)

    def _assisted_grasp_objects(self):
        return list(self.jars) + [self.cup]

    # ---------------------------------------------------------------- buffers --

    def _allocate_task_buffers(self):
        n, dev, cfg = self.num_envs, self.device, self.cfg
        J = len(SPICES)
        self.recipe = torch.zeros((n, cfg.n_steps), dtype=torch.int64, device=dev)
        self.interrupt_at = torch.ones(n, dtype=torch.int64, device=dev)
        self.jar_slot = torch.zeros((n, J), dtype=torch.int64, device=dev)
        self.events = torch.full((n, cfg.n_steps + 4), -1, dtype=torch.int64, device=dev)
        self.n_events = torch.zeros(n, dtype=torch.int64, device=dev)
        self.over_count = torch.zeros((n, J), dtype=torch.int32, device=dev)
        self.armed = torch.ones((n, J), dtype=torch.bool, device=dev)
        self.docked = torch.ones((n, J), dtype=torch.bool, device=dev)
        self.errand_done = torch.zeros(n, dtype=torch.bool, device=dev)
        self.violation = torch.zeros(n, dtype=torch.bool, device=dev)
        self.sequence_wrong = torch.zeros(n, dtype=torch.bool, device=dev)
        t = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float32), device=dev)  # noqa: E731
        self.pot_home = t(self._pot_home_np)
        self.slot_home = t(self._jar_home_np)  # (J, 3): holder slots, by slot index
        self.jar_home = torch.zeros((n, J, 3), dtype=torch.float32, device=dev)
        self.coaster_pos = t(self._coaster_np)
        self.cup_home = torch.zeros((n, 3), dtype=torch.float32, device=dev)
        self.card_home = t(self._card_home_np)

    # ------------------------------------------------------------- initialize --

    def _start_station(self) -> str:
        return "counter"

    def _cue_zone(self) -> str:
        return "counter"

    def _cue_points(self):
        return self.pot.pose.p[:, None, :]

    def _cue_guard_active(self):
        # No no-peeking rule here: the recipe is meant to stay readable. Progress is the
        # memory, and the world never shows it.
        return torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    def _initialize_task(self, env_idx, rng):
        cfg = self.cfg
        b = len(env_idx)
        J = len(SPICES)
        # Recipe: first card uniform, every next card uniform over the other two spices.
        first = rng.randint(0, J)
        recipe = [np.asarray(first)]
        for _ in range(cfg.n_steps - 1):
            shift = 1 + rng.randint(0, J - 1)
            recipe.append((recipe[-1] + shift) % J)
        recipe = torch.as_tensor(np.stack(recipe, axis=-1).reshape(b, cfg.n_steps), dtype=torch.int64)
        self.recipe[env_idx] = recipe.to(self.device)
        choices = torch.as_tensor(cfg.interrupt_choices, dtype=torch.int64)
        pick = torch.as_tensor(np.asarray(rng.randint(0, len(cfg.interrupt_choices))).reshape(b), dtype=torch.int64)
        self.interrupt_at[env_idx] = choices[pick].to(self.device)
        perm = torch.as_tensor(np.stack([np.asarray(p) for p in rng.permutation(J)]).reshape(b, J),
                               dtype=torch.int64)
        self.jar_slot[env_idx] = perm.to(self.device)

        # Jars at their slots (the holders follow), upright, still. No jitter: the holder
        # pose is the detent pose, identical at reset and after every return.
        for j, jar in enumerate(self.jars):
            home = self.slot_home[perm[:, j].to(self.device)].clone()
            self.jar_home[env_idx, j] = home
            jar.set_pose(Pose.create_from_pq(p=home, q=_identity(b, self.device)))
            jar.set_linear_velocity(torch.zeros((b, 3), device=self.device))
            jar.set_angular_velocity(torch.zeros((b, 3), device=self.device))
            ring = home.clone()
            ring[:, 2] -= cfg.jar_half_height - 0.0002
            self.holders[j].set_pose(Pose.create_from_pq(p=ring, q=_identity(b, self.device)))
        # The cup on the table, lateral jitter.
        cup = torch.as_tensor(np.stack([self._cup_home_np] * b), dtype=torch.float32, device=self.device)
        right = torch.as_tensor([-1.0, 0.0], device=self.device)  # table: robot's right is -x
        lat = torch.as_tensor(np.asarray(rng.uniform(-cfg.cup_lateral_range, cfg.cup_lateral_range)).reshape(b),
                              dtype=torch.float32, device=self.device)
        cup[:, :2] += lat[:, None] * right[None]
        cup[:, :2] += torch.as_tensor(self.jitter(rng).reshape(b, 2), dtype=torch.float32, device=self.device)
        self.cup_home[env_idx] = cup
        self.cup.set_pose(Pose.create_from_pq(p=cup, q=_identity(b, self.device)))
        self.cup.set_linear_velocity(torch.zeros((b, 3), device=self.device))
        self.cup.set_angular_velocity(torch.zeros((b, 3), device=self.device))

        self.events[env_idx] = -1
        self.n_events[env_idx] = 0
        self.over_count[env_idx] = 0
        self.armed[env_idx] = True
        self.docked[env_idx] = True
        self.errand_done[env_idx] = False
        self.violation[env_idx] = False
        self.sequence_wrong[env_idx] = False
        self._show_cards(env_idx)
        self._show_lamp(env_idx)

    def _show_cards(self, env_idx):
        b = len(env_idx)
        q = torch.as_tensor(_yaw_quat(-math.pi / 2), dtype=torch.float32, device=self.device).expand(b, 4)
        for k, row in enumerate(self.cards):
            for j, actor in enumerate(row):
                p = self.card_home[k].expand(b, 3).clone()
                shown = self.recipe[env_idx, k] == j
                p[:, 2] = torch.where(shown, p[:, 2], torch.full_like(p[:, 2], 1000.0))
                actor.set_pose(Pose.create_from_pq(p=p, q=q))

    def lamp_is_on(self) -> torch.Tensor:
        return (self.n_events >= self.interrupt_at) & ~self.errand_done

    def _show_lamp(self, env_idx=None):
        idx = torch.arange(self.num_envs, device=self.device) if env_idx is None else env_idx
        b = len(idx)
        on = self.lamp_is_on()[idx]
        home = torch.as_tensor(self._lamp_home_np, dtype=torch.float32, device=self.device).expand(b, 3)
        park = home.clone()
        park[:, 2] = 1000.0
        q = _identity(b, self.device)
        self.lamp_on.set_pose(Pose.create_from_pq(p=torch.where(on[:, None], home, park), q=q))
        self.lamp_off.set_pose(Pose.create_from_pq(p=torch.where(on[:, None], park, home), q=q))

    # --------------------------------------------------------------- evaluate --

    def _evaluate_task(self, advance):
        cfg = self.cfg
        n = self.num_envs
        J = len(SPICES)
        rim = self.pot_home[2] + cfg.pot_half_height
        held = torch.stack([self.grasping(jar) for jar in self.jars], dim=-1)  # (n, J)
        jar_p = torch.stack([jar.pose.p for jar in self.jars], dim=1)  # (n, J, 3)
        bottom = jar_p[..., 2] - cfg.jar_half_height
        over = (torch.linalg.norm(jar_p[..., :2] - self.pot_home[:2], dim=-1) <= cfg.add_radius) & (
            bottom >= rim + 0.005) & (bottom <= rim + cfg.add_max_height)
        cup_held = self.grasping(self.cup)
        if bool(advance.any()):
            lamp_before = self.lamp_is_on()
            adv = advance[:, None]
            self.over_count = torch.where(adv & held & over, self.over_count + 1,
                                          torch.where(adv, torch.zeros_like(self.over_count), self.over_count))
            fire = adv & self.armed & (self.over_count >= cfg.add_steps)
            for j in range(J):
                f = fire[:, j]
                if not bool(f.any()):
                    continue
                self.violation |= f & lamp_before  # an add while the errand is pending
                slot = self.n_events.clamp(max=self.events.shape[1] - 1)
                self.events[f, slot[f]] = j
                expected = torch.gather(self.recipe, 1, self.n_events.clamp(max=cfg.n_steps - 1)[:, None])[:, 0]
                self.sequence_wrong |= f & ((self.n_events >= cfg.n_steps) | (expected != j))
                self.n_events = torch.where(f, self.n_events + 1, self.n_events)
                self.armed[:, j] &= ~f

            # The holders' detent: a released, upright, slow jar near its own home snaps in.
            for j, jar in enumerate(self.jars):
                home = self.jar_home[:, j]
                near = torch.linalg.norm(jar_p[:, j, :2] - home[:, :2], dim=-1) <= cfg.snap_radius
                level = (jar_p[:, j, 2] - home[:, 2]).abs() <= cfg.rest_tol
                slow = torch.linalg.norm(jar.linear_velocity, dim=-1) <= cfg.snap_speed
                snap = advance & ~held[:, j] & near & level & slow & self.upright(jar, 15.0)
                if bool(snap.any()):
                    zero = torch.zeros((n, 3), device=self.device)
                    jar.set_pose(Pose.create_from_pq(
                        p=torch.where(snap[:, None], home, jar.pose.p),
                        q=torch.where(snap[:, None], _identity(n, self.device), jar.pose.q)))
                    jar.set_linear_velocity(torch.where(snap[:, None], zero, jar.linear_velocity))
                    jar.set_angular_velocity(torch.where(snap[:, None], zero, jar.angular_velocity))
                self.docked[:, j] = torch.where(advance, snap | (self.docked[:, j] & ~held[:, j] & near),
                                                self.docked[:, j])
                self.armed[:, j] |= advance & self.docked[:, j]

            # The errand: the cup may only move once the lamp is on; done when placed.
            self.violation |= advance & cup_held & (self.n_events < self.interrupt_at)
            self.errand_done |= advance & self.lamp_is_on() & self._cup_on_coaster(cup_held)
            self._show_lamp()

        cup_ok = self._cup_on_coaster(cup_held)
        complete = self.n_events == cfg.n_steps
        jars_still = torch.stack([torch.linalg.norm(j.linear_velocity, dim=-1) < 0.02 for j in self.jars],
                                 dim=-1).all(-1)
        terminal = (complete & ~self.sequence_wrong & self.errand_done & self.docked.all(-1)
                    & ~held.any(-1) & cup_ok & jars_still)
        failed = self.violation | self.sequence_wrong
        return dict(
            terminal=terminal,
            failed=failed,
            n_events=self.n_events,
            lamp_on=self.lamp_is_on(),
            errand_done=self.errand_done,
            violation=self.violation,
            sequence_wrong=self.sequence_wrong,
            jars_docked=self.docked.all(-1),
            cup_on_coaster=cup_ok,
        )

    def _cup_on_coaster(self, cup_held):
        cfg = self.cfg
        p = self.cup.pose.p
        flat = torch.linalg.norm(p[:, :2] - self.coaster_pos[:2], dim=-1) <= cfg.coaster_radius_ok
        rest = (p[:, 2] - cfg.cup_half_height - self.stations["counter"]["top"]).abs() <= cfg.rest_tol
        still = torch.linalg.norm(self.cup.linear_velocity, dim=-1) < 0.02
        return flat & rest & still & ~cup_held & self.upright(self.cup)

    # -------------------------------------------------------------------- obs --

    def _get_obs_extra(self, info: dict):
        obs = {}
        if self.obs_mode_struct.use_state:
            obs.update(
                recipe=torch.nn.functional.one_hot(self.recipe, len(SPICES)).reshape(self.num_envs, -1).float(),
                lamp_on=self.lamp_is_on().float()[:, None],
                jar_poses=torch.cat([j.pose.raw_pose for j in self.jars], dim=-1),
                cup_pose=self.cup.pose.raw_pose,
                pot_pos=self.pot.pose.p,
            )
        return obs

    def get_language_instruction(self, **kwargs):
        return [INSTRUCTIONS[0]] * self.num_envs


def _yaw_quat(yaw: float):
    return [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]


def _identity(b, device):
    q = torch.zeros((b, 4), dtype=torch.float32, device=device)
    q[:, 0] = 1.0
    return q
