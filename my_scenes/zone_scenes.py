"""Rooms for the zone tasks: each builds its scene and reports the stations the tasks use.

The zone tasks (`kitchen_zones.KitchenZonesTask` and its three subclasses) see the room
only through `stations`, a dict ``{name: dict(dock, edge, inward, top, back)}``:

* ``dock``   ``[x, y, yaw]`` where the robot's base stands to work at the station, facing it;
* ``edge``   a world point on the station's near edge, on the dock's line, at top height;
* ``inward`` unit vector from the robot into the station (horizontal);
* ``top``    working surface height (m);
* ``back``   depth from the near edge to a wall behind the station (m), or ``None``.

Every room provides at least ``"counter"`` and ``"table"``: the tasks put their cue at one
and their work at the other. A room is picked with ``gym.make(..., zone_scene=NAME)``.
"""

from __future__ import annotations

import math

import numpy as np
import sapien

from mani_skill.utils.scene_builder.robocasa.scene_builder import RoboCasaSceneBuilder

from utils.robocasa_utils import counter_frame, dock_pose_for, require_get_fixture

COUNTER = "counter_main_main_group"
#: SameDrawer's apple dock on counter_main: (along, toward) in the counter frame.
COUNTER_DOCK_OFFSET = (0.85, 0.15)


class ZoneScene:
    """A room for the zone tasks. Subclasses implement `build` (and may override the rest)."""

    name: str = ""
    #: Default human-render camera: (eye, target), world frame.
    overview: tuple = ((0.0, 0.0, 2.5), (1.0, 0.0, 0.7))

    def __init__(self, env):
        self.env = env
        self.builder = None

    def build(self) -> dict:
        """Build the room into ``env.scene`` and return the stations."""
        raise NotImplementedError

    def initialize(self, env_idx):
        """Reset the room's own objects (the task places the robot and its props)."""
        if self.builder is not None:
            self.builder.initialize(env_idx)


class Kitchen102Scene(ZoneScene):
    """RoboCasa kitchen 102 (`scene_idx=0`) plus a dining-table box and the missing south wall.

    The counter station is SameDrawer's apple station on `counter_main`; the table is a
    static box of counter height at the open south side, docked at the same standoff, so
    reaches on it mirror the counter's. The docks are ~1.1 m apart and face away from each
    other. Kitchen 102 has no south wall (the head cameras saw the void beyond the floor),
    so a plain wall closes the room along the floor's edge.
    """

    name = "kitchen102"
    overview = ((4.75, -2.85, 2.65), (1.85, -1.35, 0.72))

    def build(self) -> dict:
        env, cfg = self.env, self.env.cfg
        self.builder = RoboCasaSceneBuilder(env)
        if env.scene_idx is None:
            self.builder.build()
        else:
            self.builder.build([env.scene_idx] * env.num_envs)
        env.scene_builder = self.builder

        fixtures = self.builder.scene_data[0]["fixtures"]
        counter = require_get_fixture(self.builder, fixtures, COUNTER, scene_idx=env.scene_idx)
        top_c, _, _ = counter_frame(counter)
        dock_p, dock_yaw = dock_pose_for(self.builder, fixtures, COUNTER, offset=COUNTER_DOCK_OFFSET)
        inward = np.array([math.cos(dock_yaw), math.sin(dock_yaw), 0.0])
        top_z = float(top_c[2])
        # The near edge on the dock's line: walk inward from the dock by the standoff the
        # counter really has (measured from the counter's own extent).
        half_depth = float(np.asarray(counter.size)[1]) / 2.0
        edge_dist = float(np.dot(np.asarray(top_c[:2]) - dock_p[:2], inward[:2])) - half_depth
        counter_edge = np.array([dock_p[0], dock_p[1], top_z]) + inward * edge_dist
        counter_edge[2] = top_z
        wall = fixtures.get("wall_room")
        if wall is None:  # any back wall: the one with the largest y
            wall = max((f for n, f in fixtures.items() if type(f).__name__ == "Wall" and "backing" not in n),
                       key=lambda f: float(f.pos[1]))
        wall_y = float(wall.pos[1]) - float(np.asarray(wall.size)[2]) - 0.002
        stations = {
            "counter": dict(dock=np.array([dock_p[0], dock_p[1], dock_yaw]), edge=counter_edge, inward=inward,
                            top=top_z, back=float((wall_y - counter_edge[1]) / inward[1])),
        }

        # The dining table: a static box at the open south side, its near edge facing the
        # counter. Placed from the floor fixture, so it stays inside the room.
        floor = next(f for name, f in fixtures.items() if type(f).__name__ == "Floor" and "backing" not in name)
        fpos, fsize = np.asarray(floor.pos, dtype=float), np.asarray(floor.size, dtype=float)
        south = fpos[1] - fsize[1]  # Floor.size is a half extent (kitchen 102: y -3.04)
        ty = south + cfg.table_south_gap + cfg.table_depth / 2
        tx = cfg.table_center_x
        half = np.array([cfg.table_length / 2, cfg.table_depth / 2, cfg.table_height / 2])
        builder = env.scene.create_actor_builder()
        wood = sapien.render.RenderMaterial(base_color=[0.55, 0.38, 0.24, 1.0])
        top_mat = sapien.render.RenderMaterial(base_color=[0.86, 0.82, 0.74, 1.0])
        builder.add_box_collision(half_size=half)
        builder.add_box_visual(half_size=half - [0.0, 0.0, 0.02], material=wood, pose=sapien.Pose([0, 0, -0.02]))
        builder.add_box_visual(half_size=[half[0], half[1], 0.02], material=top_mat,
                               pose=sapien.Pose([0, 0, half[2] - 0.02]))
        builder.initial_pose = sapien.Pose([tx, ty, cfg.table_height / 2])
        self.dining_table = builder.build_static(name="dining_table")
        t_inward = np.array([0.0, -1.0, 0.0])
        t_edge = np.array([tx, ty + cfg.table_depth / 2, cfg.table_height])
        t_dock = t_edge[:2] - t_inward[:2] * cfg.dock_standoff
        stations["table"] = dict(dock=np.array([t_dock[0], t_dock[1], -math.pi / 2]), edge=t_edge,
                                 inward=t_inward, top=cfg.table_height, back=None)
        fx0, fx1 = fpos[0] - fsize[0], fpos[0] + fsize[0]
        wall = env.scene.create_actor_builder()
        whalf = [(fx1 - fx0) / 2 + 0.1, 0.05, 1.5]
        wall.add_box_collision(half_size=whalf)
        wall.add_box_visual(half_size=whalf, material=sapien.render.RenderMaterial(base_color=[0.80, 0.78, 0.74, 1.0]))
        wall.initial_pose = sapien.Pose([(fx0 + fx1) / 2, south - 0.05, 1.5])
        self.south_wall = wall.build_static(name="south_wall")
        return stations


ZONE_SCENES: dict[str, type[ZoneScene]] = {Kitchen102Scene.name: Kitchen102Scene}


def register_zone_scene(cls: type[ZoneScene]) -> type[ZoneScene]:
    ZONE_SCENES[cls.name] = cls
    return cls
