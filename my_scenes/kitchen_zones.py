"""Two-zone scaffolding for the 2026-12 memory tasks: the kitchen counter and a dining table.

Kitchen 102 (`scene_idx=0`, the layout every task of the benchmark plays in) is a
single-wall kitchen: counters along the wall at y = 0, open floor down to y = -3.04.
These tasks add a second zone, a **dining table** standing at the open south side of
the room, so a cue can leave the robot's view because the robot *drives and turns*,
not because a timer hides it or the robot acts on it (the paper review of 2026-12:
none of the six published tasks loses its cue through base motion).

Geometry, all derived here once per kitchen:

* the **counter station** is SameDrawer's apple station on `counter_main` (dock
  0.85 m along the counter, 0.15 m toward it; x ~ 2.35 m in kitchen 102), the reach
  neighbourhood the published planners have proven;
* the **table station** is a static box of counter height (0.92 m) whose near edge
  faces the counter, docked at the same standoff, so reaches on it mirror the
  counter's reaches;
* positions on a station are given as ``(lateral, depth)``: ``lateral`` to the right
  of a robot facing the station, ``depth`` in from the station's near edge. Left and
  right therefore always mean the robot's left and right in front of that station.

From the counter dock the table sits ~150 deg behind the robot's heading (and the
counter as far behind from the table dock). Base motion alone does not make the other
station *unreachable* to the cameras: the two head cameras hang 0.5 m behind and 0.5 m
to each side of the head (over-the-shoulder views), so at the extremes of the head's
range a camera does catch the other station. A sweep of 4347 head poses (pan x tilt
grid) measured this at pan >= 1.47 rad or tilt >= 1.35 rad only, 128 poses (~3%), from
either dock. Every ordinary head pose therefore loses the cue when the robot drives
over, and the tasks *enforce* that the rare glance back does not count: `cue_in_view`
tests world points against the true frusta of both head cameras (poses read from the
robot's own sensor configs, occlusion ignored, so the test is conservative), and the
tasks latch ``cue_revisited`` when a cue point enters a frustum after the base has left
the zone.
That latch is part of every task's success predicate.

RGB policy observations carry nothing from this module; state-mode extras are fenced
behind ``obs_mode_struct.use_state`` in each task, as in SameDrawer.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import sapien
import torch

from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import sapien_utils
from mani_skill.utils.geometry.rotation_conversions import quaternion_to_matrix
from mani_skill.utils.scene_builder.robocasa.scene_builder import RoboCasaSceneBuilder
from mani_skill.utils.structs import Actor, Pose

from utils.initial_pose import randomize_initial_joints
from utils.mikasa.assisted_grasp import AssistedGraspTask
from utils.robocasa_utils import (
    counter_frame,
    dock_pose_for,
    parking_pose,
    require_get_fixture,
    restore_task_tensor,
)

COUNTER = "counter_main_main_group"
#: SameDrawer's apple dock on counter_main: (along, toward) in the counter frame.
COUNTER_DOCK_OFFSET = (0.85, 0.15)
#: The two head cameras, as `robots/fetch/ds_fetch.py` mounts them.
HEAD_CAMERAS = ("left_base_camera_link", "right_base_camera_link")

#: Grippy contact material for manipulated props: SameDrawer's apple measurement
#: (fingers closing on a default-material body push it away before the close).
GRIPPY = dict(static_friction=2.0, dynamic_friction=1.5, restitution=0.0)


@dataclass
class ZoneConfig:
    """Geometry and reset jitter shared by the zone tasks (task configs extend it)."""

    table_center_x: float = 1.45
    """World x of the dining table (kitchen 102). 0.9 m left of the counter dock: the
    docks are 1.1 m apart (a turn plus a diagonal drive), and from the counter dock the
    table sits ~149 deg behind the heading (visible only at extreme head poses, see the
    module docstring)."""

    table_length: float = 0.90
    table_depth: float = 0.50
    table_height: float = 0.92
    "Counter height, so table reaches mirror counter reaches."

    table_south_gap: float = 0.06
    "Gap between the table's far edge and the floor's south edge (m)."

    dock_standoff: float = 0.605
    """Base centre to a station's near edge. The counter dock measures 0.605 m
    (y -1.25 vs edge -0.645 in kitchen 102); the table dock copies it."""

    zone_radius: float = 0.6
    """The base is "in" a cue zone within this distance of the zone's dock. Beyond it the
    cue must stay out of both head frusta (`cue_revisited`). Smaller than the 1.1 m
    between the docks, so the other station is always outside the zone; turning in place
    at the cue station (where glances are natural) stays inside it."""

    view_max_distance: float = 6.0
    "Points farther than this from a camera are never 'in view' (beyond the room)."

    robot_jitter_xy: float = 0.02
    robot_jitter_yaw: float = 0.03
    initial_arm_jitter_rad: float = 0.04
    initial_torso_jitter_m: float = 0.01
    initial_head_jitter_rad: float = 0.05

    spawn_jitter_xy: float = 0.012
    "Uniform +/- jitter of every placed prop, per seed (m)."

    hold_steps: int = 10
    "Consecutive steps the terminal state must hold before success latches."


def _np32(a):
    return np.asarray(a, dtype=np.float32)


class KitchenZonesTask(AssistedGraspTask, BaseEnv):
    """Kitchen 102 + dining table, two stations, the camera-frustum test, common latches.

    Subclasses implement `_load_task_objects`, `_allocate_task_buffers`,
    `_initialize_task(env_idx, rng)`, `_start_station()`, `_cue_points()`,
    `_cue_guard_active()`, `_evaluate_task(advance)` and list their latched tensors in
    `_task_state_keys`.
    """

    SUPPORTED_ROBOTS = ["ds_fetch"]
    SUPPORTED_REWARD_MODES = ["sparse", "none"]

    cfg = ZoneConfig()
    _task_state_keys: tuple = ()
    _COMMON_STATE_KEYS = ("_robot_start", "left_zone", "cue_revisited", "held_count", "_last_eval_step")

    def __init__(self, *args, robot_uids="ds_fetch", scene_idx: int | None = 0, **kwargs):
        self.scene_idx = scene_idx
        super().__init__(*args, robot_uids=robot_uids, **kwargs)

    # ------------------------------------------------------------- sensors --

    @property
    def _default_sensor_configs(self):
        return []

    @property
    def _default_human_render_camera_configs(self):
        # High over the south-east corner: both zones and the aisle between them.
        pose = sapien_utils.look_at(eye=[3.6, -3.3, 2.6], target=[1.9, -1.4, 0.7])
        return CameraConfig("render_camera", pose, 512, 512, 1.1, 0.01, 100)

    # ---------------------------------------------------------------- load --

    def _load_agent(self, options: dict):
        super()._load_agent(options, parking_pose(self))

    def _load_scene(self, options: dict):
        super()._load_scene(options)
        self.scene_builder = RoboCasaSceneBuilder(self)
        if self.scene_idx is None:
            self.scene_builder.build()
        else:
            self.scene_builder.build([self.scene_idx] * self.num_envs)
        self._fix_ds_fetch_collision_bits()
        if self.num_envs != 1:
            # Every station is computed from env 0's kitchen; a batch of different
            # kitchens would need per-env stations (not needed: one kitchen, CPU).
            assert self.scene_idx is not None, "zone tasks need a fixed scene_idx for num_envs > 1"

        fixtures = self.scene_builder.scene_data[0]["fixtures"]
        counter = require_get_fixture(self.scene_builder, fixtures, COUNTER, scene_idx=self.scene_idx)
        top_c, along, across = counter_frame(counter)
        dock_p, dock_yaw = dock_pose_for(self.scene_builder, fixtures, COUNTER,
                                         offset=COUNTER_DOCK_OFFSET)
        inward = np.array([math.cos(dock_yaw), math.sin(dock_yaw), 0.0])
        top_z = float(top_c[2])
        # The near edge on the dock's line: walk inward from the dock by the standoff
        # the counter really has (measured from the counter's own extent).
        half_depth = float(np.asarray(counter.size)[1]) / 2.0
        edge_dist = float(np.dot(np.asarray(top_c[:2]) - dock_p[:2], inward[:2])) - half_depth
        counter_edge = np.array([dock_p[0], dock_p[1], top_z]) + inward * edge_dist
        counter_edge[2] = top_z
        self.stations = {
            "counter": dict(dock=np.array([dock_p[0], dock_p[1], dock_yaw]),
                            edge=counter_edge, inward=inward, top=top_z),
        }

        # The dining table: a static box at the open south side, its near edge facing
        # the counter. Placed from the floor fixture, so it stays inside the room.
        floor = next(f for name, f in fixtures.items()
                     if type(f).__name__ == "Floor" and "backing" not in name)
        fpos, fsize = np.asarray(floor.pos, dtype=float), np.asarray(floor.size, dtype=float)
        south = fpos[1] - fsize[1]  # Floor.size is a half extent (kitchen 102: y -3.04)
        cfg = self.cfg
        ty = south + cfg.table_south_gap + cfg.table_depth / 2
        tx = cfg.table_center_x
        half = np.array([cfg.table_length / 2, cfg.table_depth / 2, cfg.table_height / 2])
        builder = self.scene.create_actor_builder()
        wood = sapien.render.RenderMaterial(base_color=[0.55, 0.38, 0.24, 1.0])
        top_mat = sapien.render.RenderMaterial(base_color=[0.86, 0.82, 0.74, 1.0])
        builder.add_box_collision(half_size=half)
        builder.add_box_visual(half_size=half - [0.0, 0.0, 0.02], material=wood,
                               pose=sapien.Pose([0, 0, -0.02]))
        builder.add_box_visual(half_size=[half[0], half[1], 0.02], material=top_mat,
                               pose=sapien.Pose([0, 0, half[2] - 0.02]))
        builder.initial_pose = sapien.Pose([tx, ty, cfg.table_height / 2])
        self.dining_table = builder.build_static(name="dining_table")
        t_inward = np.array([0.0, -1.0, 0.0])
        t_edge = np.array([tx, ty + cfg.table_depth / 2, cfg.table_height])
        t_dock = t_edge[:2] - t_inward[:2] * cfg.dock_standoff
        self.stations["table"] = dict(dock=np.array([t_dock[0], t_dock[1], -math.pi / 2]),
                                      edge=t_edge, inward=t_inward, top=cfg.table_height)
        # Kitchen 102 has no south wall: looking at the table, the head cameras saw the
        # void beyond the floor. Close the room with a plain wall along the floor's edge.
        fx0, fx1 = fpos[0] - fsize[0], fpos[0] + fsize[0]
        wall = self.scene.create_actor_builder()
        whalf = [(fx1 - fx0) / 2 + 0.1, 0.05, 1.5]
        wall.add_box_collision(half_size=whalf)
        wall.add_box_visual(half_size=whalf, material=sapien.render.RenderMaterial(
            base_color=[0.80, 0.78, 0.74, 1.0]))
        wall.initial_pose = sapien.Pose([(fx0 + fx1) / 2, south - 0.05, 1.5])
        self.south_wall = wall.build_static(name="south_wall")
        self._load_task_objects()

    def _fix_ds_fetch_collision_bits(self):
        if self.robot_uids != "ds_fetch" or self.agent is None:
            return
        for link in (self.agent.l_wheel_link, self.agent.r_wheel_link):
            for bit in range(25, 31):
                link.set_collision_group_bit(group=2, bit_idx=bit, bit=1)
        self.agent.base_link.set_collision_group_bit(group=2, bit_idx=31, bit=1)

    # ------------------------------------------------------- station math --

    def station_point(self, station: str, lateral: float, depth: float, height: float = 0.0) -> np.ndarray:
        """World point ``lateral`` m to the right of a robot facing ``station`` and ``depth`` m
        in from its near edge, ``height`` m over its top.

        Example:
            >>> p = task.station_point("counter", 0.0, 0.20)   # doctest: +SKIP  # the apple spot
        """
        s = self.stations[station]
        inward = s["inward"]
        right = np.array([inward[1], -inward[0], 0.0])
        p = s["edge"] + right * lateral + inward * depth
        p[2] = s["top"] + height
        return p.astype(np.float32)

    def station_yaw(self, station: str) -> float:
        return float(self.stations[station]["dock"][2])

    def dock_pose(self, station: str) -> np.ndarray:
        """`[x, y, 0, qw, 0, 0, qz]` of a station's dock (robot facing it)."""
        x, y, yaw = self.stations[station]["dock"]
        return np.array([x, y, 0.0, math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)], dtype=np.float32)

    # -------------------------------------------------------------- builders --

    def build_prop(self, name, *, shape, size, color, pose, body_type="dynamic", grippy=True,
                   cap_color=None, density=600.0):
        """A primitive prop whose frame stands z-up, origin at its geometric centre.

        ``shape`` is ``"box"`` (``size`` = half extents) or ``"cylinder"`` (``size`` =
        ``(radius, half_height)``; SAPIEN cylinders run along x, so they are turned
        upright inside the actor and the actor's own frame stays z-up).
        """
        builder = self.scene.create_actor_builder()
        mat = sapien.physx.PhysxMaterial(**GRIPPY) if grippy else None
        rmat = sapien.render.RenderMaterial(base_color=list(color))
        if shape == "box":
            builder.add_box_collision(half_size=size, material=mat, density=density)
            builder.add_box_visual(half_size=size, material=rmat)
            top = size[2]
        elif shape == "cylinder":
            r, hh = size
            up = sapien.Pose(q=[math.cos(math.pi / 4), 0.0, math.sin(math.pi / 4), 0.0])
            builder.add_cylinder_collision(pose=up, radius=r, half_length=hh, material=mat, density=density)
            builder.add_cylinder_visual(pose=up, radius=r, half_length=hh, material=rmat)
            top = hh
        else:
            raise ValueError(shape)
        if cap_color is not None:
            cap = sapien.render.RenderMaterial(base_color=list(cap_color))
            if shape == "cylinder":
                builder.add_cylinder_visual(
                    pose=sapien.Pose([0, 0, top + 0.006], [math.cos(math.pi / 4), 0.0, math.sin(math.pi / 4), 0.0]),
                    radius=size[0] * 1.02, half_length=0.006, material=cap)
            else:
                builder.add_box_visual(pose=sapien.Pose([0, 0, top + 0.004]),
                                       half_size=[size[0] * 1.01, size[1] * 1.01, 0.004], material=cap)
        builder.initial_pose = pose
        if body_type == "dynamic":
            return builder.build(name=name)
        if body_type == "kinematic":
            return builder.build_kinematic(name=name)
        return builder.build_static(name=name)

    def build_decal(self, name, *, shape, size, color, pose, body_type="kinematic"):
        """Visual-only flat marker (no collision): slot outlines, coasters, holders."""
        builder = self.scene.create_actor_builder()
        rmat = sapien.render.RenderMaterial(base_color=list(color))
        if shape == "box":
            builder.add_box_visual(half_size=size, material=rmat)
        else:
            r, hh = size
            builder.add_cylinder_visual(pose=sapien.Pose(q=[math.cos(math.pi / 4), 0.0, math.sin(math.pi / 4), 0.0]),
                                        radius=r, half_length=hh, material=rmat)
        builder.initial_pose = pose
        return builder.build_kinematic(name=name) if body_type == "kinematic" else builder.build_static(name=name)

    # ---------------------------------------------------------------- buffers --

    def _after_reconfigure(self, options: dict):
        super()._after_reconfigure(options)
        n, dev = self.num_envs, self.device
        self._robot_start = torch.zeros((n, 7), dtype=torch.float32, device=dev)
        self.left_zone = torch.zeros(n, dtype=torch.bool, device=dev)
        self.cue_revisited = torch.zeros(n, dtype=torch.bool, device=dev)
        self.held_count = torch.zeros(n, dtype=torch.int32, device=dev)
        self._last_eval_step = torch.full((n,), -1, dtype=torch.int32, device=dev)
        # The head cameras' mounts and fov, read from the robot's own configs.
        self._head_cams = []
        for config in self.agent._sensor_configs:
            if config.uid in HEAD_CAMERAS:
                local = config.pose
                lp = local.p.reshape(-1, 3)[0].to(dev, torch.float32)
                lq = local.q.reshape(-1, 4)[0].to(dev, torch.float32)
                self._head_cams.append((config.entity_uid, lp, lq, float(config.fov)))
        assert len(self._head_cams) == 2, "expected the two head cameras of ds_fetch"
        self._allocate_task_buffers()

    # --------------------------------------------------------------- the view --

    def head_camera_poses(self):
        """[(p (n,3), R (n,3,3), fov)] of both head cameras, world frame."""
        out = []
        for link_name, lp, lq, fov in self._head_cams:
            link = self.agent.robot.links_map[link_name]
            R_link = quaternion_to_matrix(link.pose.q.to(torch.float32))
            R_local = quaternion_to_matrix(lq[None])[0]
            p = link.pose.p.to(torch.float32) + torch.einsum("nij,j->ni", R_link, lp)
            out.append((p, R_link @ R_local, fov))
        return out

    def cue_in_view(self, points: torch.Tensor) -> torch.Tensor:
        """`(n,)` True where any of `points` `(n, k, 3)` lies inside either head frustum.

        ManiSkill cameras look along their pose's +x (y left, z up); the images are
        square, so the fov bounds both image axes. Occlusion is ignored on purpose:
        "could be seen" is the conservative reading for a no-peeking rule.
        """
        seen = torch.zeros(points.shape[0], dtype=torch.bool, device=points.device)
        for p, R, fov in self.head_camera_poses():
            rel = points - p[:, None, :]
            local = torch.einsum("nji,nkj->nki", R, rel)  # R^T (point - camera)
            x, y, z = local.unbind(-1)
            t = math.tan(fov / 2)
            dist = torch.linalg.norm(rel, dim=-1)
            inside = (x > 0.05) & (y.abs() < t * x) & (z.abs() < t * x) & (dist < self.cfg.view_max_distance)
            seen |= inside.any(dim=-1)
        return seen

    def base_xy(self) -> torch.Tensor:
        return self.agent.base_link.pose.p[:, :2]

    # ------------------------------------------------------------- initialize --

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            self.scene_builder.initialize(env_idx)
            rng = self._batched_episode_rng[env_idx]
            self._initialize_task(env_idx, rng)

            start = torch.as_tensor(np.stack([self.dock_pose(self._start_station())] * len(env_idx)),
                                    dtype=torch.float32)
            j = self.cfg.robot_jitter_xy
            start[:, :2] += torch.as_tensor(np.stack([rng.uniform(-j, j), rng.uniform(-j, j)], axis=-1),
                                            dtype=torch.float32)
            yaw = 2 * torch.atan2(start[:, 6], start[:, 3])
            yaw += torch.as_tensor(rng.uniform(-self.cfg.robot_jitter_yaw, self.cfg.robot_jitter_yaw),
                                   dtype=torch.float32)
            start[:, 3] = torch.cos(yaw / 2)
            start[:, 6] = torch.sin(yaw / 2)
            self._robot_start[env_idx] = start.to(self.device)
            if self.agent is not None:
                self.agent.robot.set_qpos(self.agent.keyframes["rest"].qpos)
                self.agent.robot.set_pose(Pose.create(self._robot_start[env_idx]))

            self.left_zone[env_idx] = False
            self.cue_revisited[env_idx] = False
            self.held_count[env_idx] = 0
            self._last_eval_step[env_idx] = -1
            randomize_initial_joints(self, env_idx)

    def jitter(self, rng, scale=None):
        """`(b, 2)` uniform +-`scale` offsets from the batched episode RNG."""
        s = self.cfg.spawn_jitter_xy if scale is None else scale
        return np.stack([rng.uniform(-s, s), rng.uniform(-s, s)], axis=-1)

    # -------------------------------------------------------------- evaluate --

    def evaluate(self) -> dict:
        """Common latches behind the advance guard, then the task's own verdict."""
        step = self.elapsed_steps.to(torch.int32)
        advance = step != self._last_eval_step
        if bool(advance.any()):
            zone = torch.as_tensor(self.stations[self._cue_zone()]["dock"][:2], dtype=torch.float32,
                                   device=self.device)
            far = torch.linalg.norm(self.base_xy() - zone, dim=-1) > self.cfg.zone_radius
            self.left_zone |= advance & far
            guard = advance & self.left_zone & self._cue_guard_active()
            if bool(guard.any()):
                self.cue_revisited |= guard & self.cue_in_view(self._cue_points())
        out = self._evaluate_task(advance)
        terminal = out.pop("terminal")
        if bool(advance.any()):
            self.held_count = torch.where(
                advance & terminal, self.held_count + 1,
                torch.where(advance, torch.zeros_like(self.held_count), self.held_count))
            self._last_eval_step = torch.where(advance, step, self._last_eval_step)
        out["success"] = terminal & (self.held_count >= self.cfg.hold_steps) & ~out["failed"]
        out["left_zone"] = self.left_zone
        out["cue_revisited"] = self.cue_revisited
        out["held"] = self.held_count
        return out

    # ------------------------------------------------------------- utilities --

    @staticmethod
    def upright(actor: Actor, max_tilt_deg: float = 20.0) -> torch.Tensor:
        R = quaternion_to_matrix(actor.pose.q.to(torch.float32))
        return R[:, 2, 2] >= math.cos(math.radians(max_tilt_deg))

    def grasping(self, actor: Actor) -> torch.Tensor:
        if self.agent is None:
            return torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        return self.agent.is_grasping(actor)

    # ------------------------------------------------------------- checkpoint --

    def get_state_dict(self) -> dict:
        state = super().get_state_dict()
        for key in self._COMMON_STATE_KEYS + tuple(self._task_state_keys):
            state[key] = getattr(self, key).clone()
        return state

    def set_state_dict(self, state: dict, env_idx: torch.Tensor = None):
        super().set_state_dict(state, env_idx)
        for key in self._COMMON_STATE_KEYS + tuple(self._task_state_keys):
            if key in state:
                setattr(self, key, restore_task_tensor(getattr(self, key), state[key], self.device))

    # ------------------------------------------------------------ subclass API --

    def _load_task_objects(self):
        raise NotImplementedError

    def _allocate_task_buffers(self):
        raise NotImplementedError

    def _initialize_task(self, env_idx, rng):
        raise NotImplementedError

    def _start_station(self) -> str:
        raise NotImplementedError

    def _cue_zone(self) -> str:
        """Station whose dock is the centre of the cue zone."""
        raise NotImplementedError

    def _cue_points(self) -> torch.Tensor:
        raise NotImplementedError

    def _cue_guard_active(self) -> torch.Tensor:
        return torch.ones(self.num_envs, dtype=torch.bool, device=self.device)

    def _evaluate_task(self, advance: torch.Tensor) -> dict:
        """Return a dict with at least ``terminal`` (n,) and ``failed`` (n,) bool tensors."""
        raise NotImplementedError
