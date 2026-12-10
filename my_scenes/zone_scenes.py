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
import torch

from mani_skill.utils import sapien_utils
from mani_skill.utils.scene_builder.robocasa.scene_builder import RoboCasaSceneBuilder

from utils.robocasa_utils import counter_frame, dock_pose_for, require_get_fixture

COUNTER = "counter_main_main_group"
#: SameDrawer's apple dock on counter_main: (along, toward) in the counter frame.
COUNTER_DOCK_OFFSET = (0.85, 0.15)


class ZoneScene:
    """A room for the zone tasks. Subclasses implement `build` (and may override the rest)."""

    name: str = ""
    #: Default human-render camera: (eye, target), world frame; its fov (rad), near plane
    #: (m) and up vector. A near plane past the ceiling gives a cut-away plan view.
    overview: tuple = ((0.0, 0.0, 2.5), (1.0, 0.0, 0.7))
    overview_fov: float = 0.80
    overview_near: float = 0.01
    overview_up: tuple = (0.0, 0.0, 1.0)
    #: (width, height) of the key-moment renderer's overview; None = the renderer's default.
    overview_size: tuple | None = None

    def overview_pose(self):
        eye, target = self.overview
        return sapien_utils.look_at(eye=list(eye), target=list(target), up=list(self.overview_up))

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

    def occluders(self) -> set:
        """SAPIEN entities that hide the cue from the head cameras (walls); empty = none."""
        return set()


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


class ReplicaCADApartmentScene(ZoneScene):
    """ReplicaCAD ``apt_0``: the apartment ManiSkill-HAB trains Fetch in, with the room's walls.

    The apartment is open-plan; the kitchen's south wall (north face y = -4.12, from the
    west wall to x = 0.34) is what separates the stations. The counter station is the
    flat run of the kitchen counter between the sink and the fridge (top 0.869 m, front
    edge x = -1.855, wall behind at x = -2.52); the robot faces west. The table station
    is a counter-height console table (our box, as in kitchen 102) against the living
    room's west wall (x = 0.339); the robot faces west there too. Each station is hidden
    from the other's dock by that wall corner (sight lines pass >= 0.3 m behind it), and
    the drive between the docks (~5.4 m) goes round it. All numbers were measured in the
    built scene (drop tests on the counter, raycasts on the stage).

    ReplicaCAD's own clutter is kept, except the objects that stand where a station's
    props, table or dock go; the coffee table is moved 0.45 m east so the base fits at
    the table dock.

    Built with ManiSkill's `ReplicaCADSceneBuilder` (assets: ``python -m
    mani_skill.utils.download_asset ReplicaCAD``). Its `initialize` only knows the stock
    ``fetch`` robot, so this class resets the room itself and the task places the robot.
    """

    name = "apt0"
    config = "apt_0.scene_instance.json"
    #: Counter station: dock y along the kitchen counter (sink rim ends at -1.75, the
    #: fridge starts at -2.87; props span +/-0.45 m); the robot faces -x (west).
    counter_y: float = -2.27
    #: Kitchen counter front edge (x) and top height (z), from drop tests.
    counter_edge_x: float = -1.855
    counter_top: float = 0.869
    #: Plane of the recipe cards, 2 mm in front of the wall behind the counter (x = -2.52).
    counter_wall_x: float = -2.518
    #: Table station: the box's centre (x, y), 5 mm off the living room's west wall,
    #: and the direction from the robot into it.
    table_xy: tuple = (0.594, -6.70)
    table_inward: tuple = (-1.0, 0.0)
    #: ReplicaCAD objects within this margin of a station's work area are not built (m).
    clear_margin: float = 0.10
    #: ReplicaCAD objects moved in the world xy plane: template basename -> (dx, dy) (m).
    nudges = {"frl_apartment_table_03": (0.45, 0.0)}

    overview = ((0.95, -4.35, 13.5), (0.95, -4.34, 0.0))
    overview_fov = 0.58
    overview_near = 11.1  # clips everything above 2.4 m: a plan view without the ceiling
    overview_up = (0.0, 1.0, 0.0)  # north up
    overview_size = (960, 1000)

    def _stations(self) -> dict:
        cfg = self.env.cfg
        inward = np.array([-1.0, 0.0, 0.0])
        edge = np.array([self.counter_edge_x, self.counter_y, self.counter_top])
        dock = edge[:2] - inward[:2] * cfg.dock_standoff
        stations = {"counter": dict(dock=np.array([dock[0], dock[1], math.pi]), edge=edge, inward=inward,
                                    top=self.counter_top, back=float(self.counter_edge_x - self.counter_wall_x))}
        t_in = np.array([*self.table_inward, 0.0])
        t_c = np.array([*self.table_xy, cfg.table_height])
        t_edge = t_c - t_in * cfg.table_depth / 2
        t_dock = t_edge[:2] - t_in[:2] * cfg.dock_standoff
        stations["table"] = dict(dock=np.array([t_dock[0], t_dock[1], math.atan2(t_in[1], t_in[0])]), edge=t_edge,
                                 inward=t_in, top=cfg.table_height, back=None)
        return stations

    def _keep_out(self, stations) -> list:
        """World-frame (centre xy, half extents along (right, inward), z range) to clear."""
        cfg, m = self.env.cfg, self.clear_margin
        c = stations["counter"]
        boxes = [(c["edge"][:2] + c["inward"][:2] * 0.35, (0.50 + m, 0.35 + m), (c["top"] - 0.05, c["top"] + 0.8))]
        t = stations["table"]
        t_c = t["edge"][:2] + t["inward"][:2] * cfg.table_depth / 2
        boxes.append((t_c, (cfg.table_length / 2 + m, cfg.table_depth / 2 + m), (-0.1, cfg.table_height + 0.8)))
        # The docks themselves: nothing where the base stands.
        for st in stations.values():
            boxes.append((st["dock"][:2], (0.35, 0.35), (-0.1, 2.0)))
        return [(b, st) for b, st in zip(boxes, [c, t] + list(stations.values()))]

    def _filtered_config(self, stations) -> str:
        import json
        import tempfile
        from pathlib import Path

        from mani_skill import ASSET_DIR

        src = Path(ASSET_DIR) / "scene_datasets/replica_cad_dataset/configs/scenes" / self.config
        if not src.exists():
            raise FileNotFoundError(f"{src} missing: python -m mani_skill.utils.download_asset ReplicaCAD")
        data = json.loads(src.read_text())
        kept, self.removed = [], []
        for obj in data["object_instances"]:
            base = obj["template_name"].rsplit("/", 1)[-1]
            if base in self.nudges:  # world (dx, dy) -> ReplicaCAD (dx, dz = -dy)
                dx, dy = self.nudges[base]
                obj["translation"] = [obj["translation"][0] + dx, obj["translation"][1], obj["translation"][2] - dy]
            hx, hy, hz = obj["translation"]
            p = np.array([hx, -hz, hy])  # ReplicaCAD is y-up: (x, y, z) -> (x, -z, y)
            if any(self._inside(p, box, st) for box, st in self._keep_out(stations)):
                self.removed.append(base)
            else:
                kept.append(obj)
        data["object_instances"] = kept
        out = Path(tempfile.gettempdir()) / "mikasa_zone_scenes" / f"{self.name}.{self.config}"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(data))
        return str(out)  # absolute: the builder's os.path.join keeps it as is

    @staticmethod
    def _inside(p, box, st) -> bool:
        (cxy, (hr, hi), (z0, z1)) = box
        inward = np.asarray(st["inward"][:2], dtype=float)
        right = np.array([inward[1], -inward[0]])
        d = p[:2] - np.asarray(cxy, dtype=float)
        return abs(d @ right) <= hr and abs(d @ inward) <= hi and z0 <= p[2] <= z1

    def build(self) -> dict:
        from mani_skill.utils.scene_builder.replicacad.scene_builder import ReplicaCADSceneBuilder

        env, cfg = self.env, self.env.cfg
        stations = self._stations()
        b = ReplicaCADSceneBuilder(env)
        b.build_configs = [self._filtered_config(stations)]
        b._navigable_positions = [None]
        b.build(0)
        self.builder = env.scene_builder = b

        t = stations["table"]
        t_c = t["edge"] + t["inward"] * cfg.table_depth / 2
        yaw = math.atan2(t["inward"][1], t["inward"][0])
        half = np.array([cfg.table_depth / 2, cfg.table_length / 2, cfg.table_height / 2])  # depth along inward
        builder = env.scene.create_actor_builder()
        wood = sapien.render.RenderMaterial(base_color=[0.40, 0.27, 0.18, 1.0])
        top_mat = sapien.render.RenderMaterial(base_color=[0.86, 0.82, 0.74, 1.0])
        builder.add_box_collision(half_size=half)
        builder.add_box_visual(half_size=half - [0.0, 0.0, 0.02], material=wood, pose=sapien.Pose([0, 0, -0.02]))
        builder.add_box_visual(half_size=[half[0], half[1], 0.02], material=top_mat,
                               pose=sapien.Pose([0, 0, half[2] - 0.02]))
        builder.initial_pose = sapien.Pose([t_c[0], t_c[1], cfg.table_height / 2],
                                           [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])
        self.dining_table = builder.build_static(name="console_table")
        return stations

    def initialize(self, env_idx):
        from mani_skill.utils.structs import Articulation

        for obj, pose in self.builder._default_object_poses:
            obj.set_pose(pose)
            if isinstance(obj, Articulation):
                obj.set_qpos(obj.qpos[0] * 0)
                obj.set_qvel(obj.qvel[0] * 0)
            else:
                obj.set_linear_velocity(torch.zeros(3))
                obj.set_angular_velocity(torch.zeros(3))

    def occluders(self) -> set:
        return set(self.builder.bg._objs)


register_zone_scene(ReplicaCADApartmentScene)
