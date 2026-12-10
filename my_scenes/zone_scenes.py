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


def _frame_quat(x_axis, y_axis) -> list:
    """wxyz quaternion of the frame with these x and y axes (z = x cross y)."""
    from transforms3d.quaternions import mat2quat

    x, y = np.asarray(x_axis, dtype=float), np.asarray(y_axis, dtype=float)
    return list(mat2quat(np.stack([x, y, np.cross(x, y)], axis=1)))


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

    #: Product models a room offers to InventoryRestock: ``((key, absolute glb path), ...)``
    #: for its three product types (set by `build`), or None for the task's own primitives.
    products = None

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


class RoboBenchMartStoreScene(ZoneScene):
    """A RoboBenchMart store (darkstore) layout: rows of filled shelving in a walled hall.

    Rebuilt from RoboBenchMart's own scene data without their ``dsynth`` package: the
    layout JSON (`demo_envs`) places each shelving unit; the units are their pre-filled
    shelf models (``fake_shelves/*.glb``, products baked in), loaded as static actors
    with the pose the layout gives (scale 1, no origin shift: scene_synthesizer's
    defaults for fixtures). Walls, floor and ceiling are planes with their textures.
    Articulated fixtures (freezers, URDF) and the layout's "active" shelf are left out.

    A third station, ``shelf``, is a real RoboBenchMart shelving unit left empty
    (``shelf_woodenglb.glb``, open both sides, boards at 0.16/0.55/0.95/1.35/1.75 m, the
    next board 0.345 m over the 0.95 one): it replaces one unit of the wooden row at the
    south wall, east of the counter. InventoryRestock stocks its 0.95 m board with
    RoboBenchMart product models (`products`) as separate dynamic bodies; the other boards
    carry static RoboBenchMart products, for the look. MirrorAssembly and
    InterruptedCooking keep the counter.

    The counter and the table are counter-height boxes (as in kitchen 102), near the west end of the
    metal shelving row at y = 3.85 (x 11.15-20.5): a packing counter in the south aisle,
    against the south row (the robot faces south), with a back panel for the recipe cards;
    and a display table north of the row (the robot stands with its back to the row and
    faces north). Each station is behind the robot and behind the row seen from the other
    dock; the drive round the row's west end is ~5.5 m (~6.4 m from the shelf). Only the
    unit under the shelf station is replaced; no other shelving unit is removed.
    The hall's walls and its shelving units hide cue points (`occluders`); the units get
    triangle-mesh collision, so a camera still sees through the gaps between their boards
    and products: from the other dock with the base turned round, 168-210 of 861 head
    poses catch a cue block (frustum alone 322-372); facing the station, none.

    Assets: ``hf download emb-ai/RoboBenchMart_assets`` and ``emb-ai/RoboBenchMart_demo_envs``
    (datasets) into ``<MS_ASSET_DIR>/scene_datasets/robobenchmart/{assets,demo_envs}``.
    Code MIT; the datasets' cards carry no licence (the products are SketchFab models).
    """

    name = "store"
    layout = "pick_to_basket/layout_data_pick_to_basket_1_c018431d_0.json"
    height = 2.7  # RoboBenchMart's DEFAULT_ROOM_HEIGHT
    fake_shelves = {
        "fixtures.shelf": ("shelf_fake_1", "shelf_fake_2", "shelf_fake_3"),
        "fixtures.shelf_metal": ("shelf_metal_fake_1", "shelf_metal_fake_2"),
        "fixtures.small_shelf_two_sided": ("small_shelf_two_sided_fake_1", "small_shelf_two_sided_fake_2"),
    }
    static_fixtures = {"fixtures.pile_of_pallets": "pile_of_pallets.glb",
                       "fixtures.pallets_and_boxes": "pallets_and_boxes.glb"}
    wall_texture = "textures/walls"   # first file, sorted
    floor_texture = "textures/floors"
    ceiling_texture = "textures/ceilings"
    #: Station boxes: centre (x, y) and the direction from the robot into the box. The
    #: counter stands 3 cm off the south row (front face y = 1.575); the table's dock
    #: leaves 0.375 m between the base and the y = 3.85 row (north face y = 4.125).
    counter_xy: tuple = (12.3, 1.855)
    counter_inward: tuple = (0.0, -1.0)
    table_xy: tuple = (12.3, 5.655)
    table_inward: tuple = (0.0, 1.0)
    #: Back panel on the counter's far edge (height over the top, thickness), for the cards.
    counter_panel: tuple = (0.55, 0.02)
    #: Shelf station: the wooden-row unit it replaces (layout x, y), its empty model, the
    #: stocked board's top (measured on the mesh) and its half depth.
    shelf_unit: tuple = (14.056, 1.3)
    shelf_asset = "shelf_woodenglb.glb"
    shelf_board_top: float = 0.9516
    shelf_half_depth: float = 0.259
    #: InventoryRestock's three products: (key, file under assets/), 6-7 cm wide.
    product_files = (("can", "preprocessed/old_coca_cola_can_rotated.glb"),          # Coca-Cola 0.33 L
                     ("box", "preprocessed/juice_pack_3d_scan.glb"),                  # Santal pear juice
                     ("tin", "preprocessed/campbells_chicken_noodle_soup_rotated.glb"))  # Campbell's soup
    #: Static products on the shelf station's other boards: (board top z, file, pitch along, rows deep).
    shelf_decor = ((0.1576, "preprocessed/cans_pringles_rotated.glb", 0.075, 3),
                   (0.5546, "preprocessed/fanta_can_1_rotated.glb", 0.072, 3),
                   (1.3486, "preprocessed/pepsi_max_can_rotated.glb", 0.072, 3),
                   (1.7455, "preprocessed/orange_juice_200_ml_rotated.glb", 0.066, 3))
    #: Shelving units within this margin of a station box or dock are not built (m).
    clear_margin: float = 0.02

    overview = ((12.0, 3.6, 14.0), (12.0, 3.61, 0.0))
    overview_fov = 0.52
    overview_near = 11.4  # clips everything above 2.6 m: the ceiling
    overview_up = (0.0, 1.0, 0.0)
    overview_size = (1280, 800)

    def _root(self):
        from pathlib import Path

        from mani_skill import ASSET_DIR

        root = Path(ASSET_DIR) / "scene_datasets/robobenchmart"
        if not (root / "assets").exists() or not (root / "demo_envs").exists():
            raise FileNotFoundError(f"{root}/assets and demo_envs missing (see the class docstring)")
        return root

    def _stations(self) -> dict:
        cfg = self.env.cfg
        stations = {}
        for name, xy, inward in (("counter", self.counter_xy, self.counter_inward),
                                 ("table", self.table_xy, self.table_inward)):
            t_in = np.array([*inward, 0.0])
            c = np.array([*xy, cfg.table_height])
            edge = c - t_in * cfg.table_depth / 2
            dock = edge[:2] - t_in[:2] * cfg.dock_standoff
            stations[name] = dict(dock=np.array([dock[0], dock[1], math.atan2(t_in[1], t_in[0])]), edge=edge,
                                  inward=t_in, top=cfg.table_height, back=None)
        # Cards hang 2 mm in front of the counter's back panel.
        stations["counter"]["back"] = cfg.table_depth - self.counter_panel[1] - 0.002
        sx, sy = self.shelf_unit
        t_in = np.array([0.0, -1.0, 0.0])  # the robot faces south, into the row
        edge = np.array([sx, sy + self.shelf_half_depth, self.shelf_board_top])
        dock = edge[:2] - t_in[:2] * cfg.dock_standoff
        stations["shelf"] = dict(dock=np.array([dock[0], dock[1], math.atan2(t_in[1], t_in[0])]), edge=edge,
                                 inward=t_in, top=self.shelf_board_top, back=None)
        return stations

    def _box(self, name, half, pose, color=None, texture=None, collision=True, repeat=None):
        builder = self.env.scene.create_actor_builder()
        mat = sapien.render.RenderMaterial(base_color=list(color or (1, 1, 1, 1)))
        if texture is not None:
            mat.base_color_texture = sapien.render.RenderTexture2D(filename=str(texture), srgb=True)
        if repeat is None:
            builder.add_box_visual(half_size=half, material=mat)
        else:  # a tiled plane on the box's +z face, facing outward
            builder.add_plane_repeated_visual(pose=sapien.Pose([0, 0, half[2] + 1e-3], [0, 0, 1, 0]),
                                              half_size=half[:2], mat=mat, texture_repeat=repeat)
        if collision:
            builder.add_box_collision(half_size=half)
        builder.initial_pose = pose
        return builder.build_static(name=name)

    def _blocked(self, x, y, l, w, vertical, stations) -> bool:
        """True if a unit's footprint comes within `clear_margin` of a station box or dock."""
        hx, hy = (w / 2, l / 2) if vertical else (l / 2, w / 2)
        cfg, m = self.env.cfg, self.clear_margin
        for name, st in stations.items():
            if name == "shelf":  # the unit it stands in is replaced, not blocked
                cx, cy = st["dock"][:2]
                if abs(x - cx) < hx + 0.40 + m and abs(y - cy) < hy + 0.40 + m:
                    return True
                continue
            c = st["edge"][:2] + st["inward"][:2] * cfg.table_depth / 2
            bx, by = ((cfg.table_depth / 2, cfg.table_length / 2) if abs(st["inward"][0]) > 0.5
                      else (cfg.table_length / 2, cfg.table_depth / 2))
            for (cx, cy), (ex, ey) in ((c, (bx, by)), (st["dock"][:2], (0.40, 0.40))):
                if abs(x - cx) < hx + ex + m and abs(y - cy) < hy + ey + m:
                    return True
        return False

    def build(self) -> dict:
        import json

        env, cfg = self.env, self.env.cfg
        root = self._root()
        assets = root / "assets"
        data = json.loads((root / "demo_envs" / self.layout).read_text())
        sx, sy, h = float(data["size_x"]), float(data["size_y"]), self.height
        self.size = (sx, sy)
        stations = self._stations()

        def first(sub):
            return sorted((assets / sub).iterdir())[0]

        self.walls = []
        floor = env.scene.create_actor_builder()
        fmat = sapien.render.RenderMaterial()
        fmat.base_color_texture = sapien.render.RenderTexture2D(filename=str(first(self.floor_texture)), srgb=True)
        floor.add_plane_repeated_visual(pose=sapien.Pose(q=[0, 0, 1, 0]), half_size=[sx / 2, sy / 2], mat=fmat,
                                        texture_repeat=[sx / 2, sy / 2])
        floor.add_plane_collision(pose=sapien.Pose(q=[0.7071068, 0, -0.7071068, 0]))
        floor.initial_pose = sapien.Pose([sx / 2, sy / 2, 0.0])
        self.floor = floor.build_static(name="store_floor")
        self.floor.set_collision_group_bit(group=2, bit_idx=30, bit=1)  # ds_fetch wheels ignore it
        t = 0.05
        up = (0, 0, 1)
        # (name, half extents, centre, box x axis, box y axis): the box's +z faces the hall.
        for name, half, p, ax, ay in (
                ("wall_south", [sx / 2, h / 2, t], [sx / 2, -t, h / 2], (-1, 0, 0), up),
                ("wall_north", [sx / 2, h / 2, t], [sx / 2, sy + t, h / 2], (1, 0, 0), up),
                ("wall_west", [sy / 2, h / 2, t], [-t, sy / 2, h / 2], (0, 1, 0), up),
                ("wall_east", [sy / 2, h / 2, t], [sx + t, sy / 2, h / 2], (0, -1, 0), up)):
            self.walls.append(self._box(name, half, sapien.Pose(p, _frame_quat(ax, ay)),
                                        texture=first(self.wall_texture), repeat=[half[0] / 1.5, half[1] / 1.5]))
        self.ceiling = self._box("store_ceiling", [sx / 2, sy / 2, t],
                                 sapien.Pose([sx / 2, sy / 2, h + t], _frame_quat((1, 0, 0), (0, -1, 0))),
                                 texture=first(self.ceiling_texture), repeat=[sx / 4, sy / 4], collision=False)

        self.shelves, self.removed = [], []
        self.products = tuple((k, str(assets / f)) for k, f in self.product_files)
        layout = data["layout_data"]
        for i, f in enumerate(layout.get("inactive_shelvings", []) + layout.get("scene_fixtures", [])):
            vertical = f["orientation"] == "vertical"
            if abs(f["x"] - self.shelf_unit[0]) < 1e-3 and abs(f["y"] - self.shelf_unit[1]) < 1e-3:
                continue  # replaced by the shelf station
            if self._blocked(f["x"], f["y"], f["l"], f["w"], vertical, stations):
                self.removed.append(f["name"])
                continue
            if f["asset_name"] in self.fake_shelves:
                fakes = self.fake_shelves[f["asset_name"]]
                path = assets / "fake_shelves" / f"{fakes[i % len(fakes)]}.glb"
            elif f["asset_name"] in self.static_fixtures:
                path = assets / self.static_fixtures[f["asset_name"]]
            else:  # articulated (URDF) fixtures are not built
                self.removed.append(f["name"])
                continue
            yaw = 3.14 / 2 if vertical else 0.0  # RoboBenchMart's own angle
            b = env.scene.create_actor_builder()
            b.add_visual_from_file(str(path))
            b.add_nonconvex_collision_from_file(str(path))
            b.initial_pose = sapien.Pose([f["x"], f["y"], 0.0], [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
            self.shelves.append(b.build_static(name=f"store_{i}_{path.stem}"))

        self._build_shelf_station(assets)
        for name, st in stations.items():
            if name == "shelf":
                continue
            c = st["edge"] + st["inward"] * cfg.table_depth / 2
            yaw = math.atan2(st["inward"][1], st["inward"][0])
            half = np.array([cfg.table_depth / 2, cfg.table_length / 2, cfg.table_height / 2])
            builder = env.scene.create_actor_builder()
            body = sapien.render.RenderMaterial(base_color=[0.30, 0.33, 0.38, 1.0])
            top_mat = sapien.render.RenderMaterial(base_color=[0.86, 0.84, 0.78, 1.0])
            builder.add_box_collision(half_size=half)
            builder.add_box_visual(half_size=half - [0.0, 0.0, 0.02], material=body, pose=sapien.Pose([0, 0, -0.02]))
            builder.add_box_visual(half_size=[half[0], half[1], 0.02], material=top_mat,
                                   pose=sapien.Pose([0, 0, half[2] - 0.02]))
            if name == "counter":  # back panel along the far edge (local +x is inward)
                ph, pt = self.counter_panel
                panel = [pt / 2, half[1], ph / 2]
                pose = sapien.Pose([half[0] - pt / 2, 0, half[2] + ph / 2])
                builder.add_box_collision(half_size=panel, pose=pose)
                builder.add_box_visual(half_size=panel, material=sapien.render.RenderMaterial(
                    base_color=[0.93, 0.93, 0.90, 1.0]), pose=pose)
            builder.initial_pose = sapien.Pose([c[0], c[1], cfg.table_height / 2],
                                               [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])
            setattr(self, f"{name}_box", builder.build_static(name=f"store_{name}"))
        return stations

    def _build_shelf_station(self, assets):
        """The empty wooden unit at `shelf_unit`, its spare boards stocked with static products."""
        import trimesh

        x, y = self.shelf_unit
        b = self.env.scene.create_actor_builder()
        path = str(assets / self.shelf_asset)
        b.add_visual_from_file(path)
        b.add_nonconvex_collision_from_file(path)
        # Static products: one visual per unit, one box collision per row (a robot arm
        # reaching the stocked board does not pass through them).
        width = 2 * 0.745
        for z, f, pitch, rows in self.shelf_decor:
            fp = str(assets / f)
            lo, hi = trimesh.load(fp, force="mesh").bounds
            ext = hi - lo
            n = int(width // pitch)
            depth_pitch = (2 * self.shelf_half_depth - 0.04) / rows
            for r in range(rows):
                dy = -self.shelf_half_depth + 0.02 + depth_pitch * (r + 0.5)
                for k in range(n):
                    dx = -width / 2 + pitch * (k + 0.5)
                    b.add_visual_from_file(fp, pose=sapien.Pose([dx - (lo[0] + hi[0]) / 2, dy - (lo[1] + hi[1]) / 2,
                                                                 z - lo[2]]))
                b.add_box_collision(half_size=[width / 2, ext[1] / 2, ext[2] / 2],
                                    pose=sapien.Pose([0.0, dy, z + ext[2] / 2]))
        b.initial_pose = sapien.Pose([x, y, 0.0])
        self.station_shelf = b.build_static(name="store_station_shelf")
        self.shelves.append(self.station_shelf)

    def initialize(self, env_idx):
        pass  # everything in the hall is static

    def occluders(self) -> set:
        return {e for a in self.walls + self.shelves for e in a._objs}


register_zone_scene(RoboBenchMartStoreScene)


class HSSDHouseScene(ZoneScene):
    """An HSSD house: scene ``108736635_177263256`` of the Habitat Synthetic Scenes Dataset.

    HSSD (Khanna et al., 2023) is the house set of the Habitat 3.0 / PARTNR line. This
    house comes from ``ai-habitat/hab3_bench_assets`` (folder ``hab3-hssd``: the three
    static HSSD houses Habitat 3.0 benchmarks in): one storey, four rooms and two
    bathrooms round an open kitchen-and-living hall, 11.9 x 13.6 m, 2.8 m high, 126
    static objects. The Habitat files are read directly, with the convention ManiSkill's
    ReplicaCAD builder uses: the y-up glTF turned +90 deg about x, each object at
    ``Pose(q) * Pose(translation, rotation)``, ``non_uniform_scale`` as the mesh scale,
    the render glb for the look and the object's ``.collider.glb`` as triangle-mesh
    collision. All objects are static.

    The counter station is the kitchen's east run (worktop 0.951 m, front edge x = -0.74,
    wall behind at x = -0.062); the robot faces east. The table station is the chest of
    drawers against the west wall of the south-west bedroom (top 0.959 m, front edge
    x = -11.185, y 2.18-3.89); the robot faces west. The docks are 9.3 m apart; the drive
    goes through the bedroom door (x = -7.62, y 1.7-2.6). The stage's walls hide cue
    points (`occluders`). Edges and tops were measured by raycasts on the built scene.

    HSSD objects in a station's work volume are not built (here: the hanging planter
    over the kitchen run). Rugs (under 12 cm high, over 0.4 m across) do not collide with
    the robot's base and wheels, as the stage floor does not. One texture of the kitchen model renders
    magenta in SAPIEN (KTX2/Basis; found by a render scan of the whole house): those two
    parts of the mesh are drawn plain brushed steel.

    Assets: ``hf download ai-habitat/hab3_bench_assets --repo-type dataset --include
    "hab3-hssd/*"`` into ``<MS_ASSET_DIR>/scene_datasets/hab3_bench_assets``. Licence
    CC BY-NC 4.0 (the dataset's README): not for commercial use.
    """

    name = "hssd"
    dataset = "scene_datasets/hab3_bench_assets/hab3-hssd"
    scene_id = "108736635_177263256"
    #: Counter station: the kitchen's east run, the robot facing +x.
    counter_y: float = 1.65
    counter_edge_x: float = -0.74
    counter_top: float = 0.951
    counter_wall_x: float = -0.062
    #: Table station: the bedroom's chest of drawers, the robot facing -x.
    table_y: float = 3.03
    table_edge_x: float = -11.185
    table_top: float = 0.959
    table_depth: float = 0.51
    #: Half width (m) of a station's work volume, along the station (props span +/-0.45).
    work_half_width: float = 0.55
    #: Mesh parts SAPIEN draws magenta: template -> part indices, and their colour.
    untextured_parts = {"3bcac30fb6c85be424262960b8909586dc73731b": (4, 10)}
    untextured_color = (0.62, 0.63, 0.65, 1.0)

    overview = ((-5.87, 2.5, 14.0), (-5.87, 2.51, 0.0))
    overview_fov = 0.46
    overview_near = 11.6  # clips everything above 2.4 m: a plan view without the ceiling
    overview_up = (0.0, 1.0, 0.0)
    overview_size = (1280, 600)

    def _root(self):
        from pathlib import Path

        from mani_skill import ASSET_DIR

        root = Path(ASSET_DIR) / self.dataset
        if not (root / "scenes" / f"{self.scene_id}.scene_instance.json").exists():
            raise FileNotFoundError(f"{root}/scenes/{self.scene_id}.scene_instance.json missing (see the docstring)")
        return root

    def _stations(self) -> dict:
        cfg = self.env.cfg
        stations = {}
        for name, x, y, top, sign, back in (
                ("counter", self.counter_edge_x, self.counter_y, self.counter_top, 1.0,
                 self.counter_wall_x - self.counter_edge_x - 0.002),
                ("table", self.table_edge_x, self.table_y, self.table_top, -1.0, None)):
            inward = np.array([sign, 0.0, 0.0])
            edge = np.array([x, y, top])
            dock = edge[:2] - inward[:2] * cfg.dock_standoff
            stations[name] = dict(dock=np.array([dock[0], dock[1], math.atan2(0.0, sign)]), edge=edge,
                                  inward=inward, top=top, back=back)
        return stations

    def _work_volumes(self, stations) -> list:
        """(station, depth range, z range) boxes, in the station's frame, to keep clear."""
        depth = {"counter": stations["counter"]["back"], "table": self.table_depth}
        return [(st, (-0.05, depth[n] + 0.05), (st["top"] + 0.01, st["top"] + 1.0)) for n, st in stations.items()]

    def _in_work_volume(self, verts, stations) -> bool:
        for st, (d0, d1), (z0, z1) in self._work_volumes(stations):
            if verts[:, 2].min() < st["top"] - 0.02:  # the furniture under the top stays
                continue
            inward = np.asarray(st["inward"][:2], dtype=float)
            rel = verts[:, :2] - np.asarray(st["edge"][:2], dtype=float)
            depth, lateral = rel @ inward, rel @ np.array([inward[1], -inward[0]])
            inside = ((depth >= d0) & (depth <= d1) & (np.abs(lateral) <= self.work_half_width)
                      & (verts[:, 2] >= z0) & (verts[:, 2] <= z1))
            if inside.any():
                return True
        return False

    def build(self) -> dict:
        import json

        import trimesh
        from transforms3d.quaternions import axangle2quat

        env, root = self.env, self._root()
        stations = self._stations()
        configs = {p.name[: -len(".object_config.json")]: p for p in (root / "objects").rglob("*.object_config.json")}
        data = json.loads((root / "scenes" / f"{self.scene_id}.scene_instance.json").read_text())
        q = axangle2quat([1, 0, 0], np.deg2rad(90))  # Habitat is y-up

        template = root / f"{data['stage_instance']['template_name']}.stage_config.json"
        stage = template.parent / json.loads(template.read_text())["render_asset"]
        b = env.scene.create_actor_builder()
        b.add_visual_from_file(str(stage))
        b.add_nonconvex_collision_from_file(str(stage))
        b.initial_pose = sapien.Pose(q=q)
        self.stage = b.build_static(name="hssd_stage")
        self.stage.set_collision_group_bit(group=2, bit_idx=30, bit=1)  # wheels ignore the floor

        self.objects, self.removed = [], []
        for i, inst in enumerate(data["object_instances"]):
            key = inst["template_name"].rsplit("/", 1)[-1]
            path = configs[key]
            ocfg = json.loads(path.read_text())
            visual = path.parent / ocfg["render_asset"]
            collision = path.parent / ocfg.get("collision_asset", ocfg["render_asset"])
            scale = list(inst.get("non_uniform_scale", [1.0, 1.0, 1.0]))
            pose = sapien.Pose(q=q) * sapien.Pose(inst["translation"], inst.get("rotation", [1.0, 0.0, 0.0, 0.0]))
            mesh = trimesh.load(str(collision), force="mesh")
            verts = trimesh.transform_points(mesh.vertices * np.asarray(scale), pose.to_transformation_matrix())
            if self._in_work_volume(verts, stations):
                self.removed.append(key)
                continue
            b = env.scene.create_actor_builder()
            b.add_visual_from_file(str(visual), scale=scale)
            b.add_nonconvex_collision_from_file(str(collision), scale=scale)
            b.initial_pose = pose
            actor = b.build_static(name=f"hssd_{i}_{key[:8]}")
            extent = verts.max(axis=0) - verts.min(axis=0)
            if verts[:, 2].max() < 0.12 and extent[:2].min() > 0.4:  # a rug: the base drives over it
                actor.set_collision_group_bit(group=2, bit_idx=30, bit=1)
                actor.set_collision_group_bit(group=2, bit_idx=31, bit=1)
            for k in self.untextured_parts.get(key, ()):
                for entity in actor._objs:
                    body = entity.find_component_by_type(sapien.render.RenderBodyComponent)
                    part = [p for s in body.render_shapes for p in s.parts][k]
                    part.material.base_color_texture = None
                    part.material.base_color = list(self.untextured_color)
            self.objects.append(actor)
        return stations

    def initialize(self, env_idx):
        pass  # the house is static

    def occluders(self) -> set:
        return set(self.stage._objs)


register_zone_scene(HSSDHouseScene)


class RoboCasaGalleyScene(ZoneScene):
    """RoboCasa kitchen 49 (layout 4 "galley", style 1): two parallel runs, a 1.9 m aisle.

    The counter station is on the east run, on ``counter_right`` just south of the stove
    (worktop 0.92 m, front edge x = 2.545, wall behind); the robot faces east. The table
    station is the west run opposite (``counter_left``, between the sink and the knife
    block), the robot facing west and 0.45 m further south, so the docks are 0.81 m
    apart, back to back: each station is behind the robot at the other, as in kitchen
    102, but both are real RoboCasa counters. Stations come from the fixtures (top =
    ``pos z + size z / 2``, edge = half the depth in front of the centre); the wall
    behind the counter is ``wall_right_room``. The galley has no south wall (the floor
    ends at y = -5.64): a plain one closes it, as in kitchen 102.

    The room ignores the env's ``scene_idx`` (kitchen 102's 0 by default) and always
    builds kitchen 49. No partitions: the cue test is the frustum alone.
    """

    name = "galley"
    scene_idx = 49
    #: Stations: (RoboCasa counter fixture, dock y).
    counter_at = ("counter_right_main_group", -3.30)
    table_at = ("counter_left_group", -3.75)
    wall_behind_counter = "wall_right_room"

    overview = ((1.6, -5.5, 3.6), (1.6, -2.3, 0.6))  # over the south wall's top (3 m)
    overview_fov = 1.05

    def build(self) -> dict:
        env, cfg = self.env, self.env.cfg
        self.builder = RoboCasaSceneBuilder(env)
        self.builder.build([self.scene_idx] * env.num_envs)
        env.scene_builder = self.builder
        fixtures = self.builder.scene_data[0]["fixtures"]
        floor = next(f for n, f in fixtures.items() if type(f).__name__ == "Floor" and "backing" not in n)
        fpos, fsize = np.asarray(floor.pos, dtype=float), np.asarray(floor.size, dtype=float)

        stations = {}
        for name, (fixture, y) in (("counter", self.counter_at), ("table", self.table_at)):
            f = require_get_fixture(self.builder, fixtures, fixture, scene_idx=self.scene_idx)
            top_c, _, across = (np.asarray(v, dtype=float) for v in counter_frame(f))
            inward = across if float((top_c[:2] - fpos[:2]) @ across[:2]) > 0 else -across
            half_depth = float(np.asarray(f.size)[1]) / 2.0
            # The near edge, on the line through the dock: the counter's front plane at y.
            front = top_c - inward * half_depth
            edge = np.array([front[0], y, top_c[2]]) if abs(inward[0]) > 0.5 else np.array([y, front[1], top_c[2]])
            dock = edge[:2] - inward[:2] * cfg.dock_standoff
            stations[name] = dict(dock=np.array([dock[0], dock[1], math.atan2(inward[1], inward[0])]), edge=edge,
                                  inward=inward, top=float(top_c[2]), back=None)
        wall = fixtures[self.wall_behind_counter]
        c = stations["counter"]
        wall_face = float(np.asarray(wall.pos)[0]) - float(np.asarray(wall.size)[2]) * float(np.sign(c["inward"][0]))
        c["back"] = float((wall_face - c["edge"][0]) * c["inward"][0]) - 0.002

        south = fpos[1] - fsize[1]  # Floor.size is a half extent
        fx0, fx1 = fpos[0] - fsize[0], fpos[0] + fsize[0]
        b = env.scene.create_actor_builder()
        whalf = [(fx1 - fx0) / 2 + 0.1, 0.05, 1.5]
        b.add_box_collision(half_size=whalf)
        b.add_box_visual(half_size=whalf, material=sapien.render.RenderMaterial(base_color=[0.80, 0.78, 0.74, 1.0]))
        b.initial_pose = sapien.Pose([(fx0 + fx1) / 2, south - 0.05, 1.5])
        self.south_wall = b.build_static(name="south_wall")
        return stations


register_zone_scene(RoboCasaGalleyScene)
