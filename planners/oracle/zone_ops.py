"""Station motion primitives for the zone tasks (MirrorAssembly, InventoryRestock, InterruptedCooking).

Every primitive is SameDrawer's measured apple routine made generic: the same solver
(`CollectionMotionPlanner` with the roll window), the same contact strokes, the same
execution noise (C3) and waypoint noise, the same settle-before-release and vertical
withdrawal. Only base velocity commands and IK/RRT/screw arm paths are executed; the
simulator state is never written.

A primitive returns the Gym 5-tuple it ended on, or -1 for a refusal before a physical
decision (the `oracle_common` contract). `ZoneOps.stopped(result)` covers both and the
horizon.
"""

from __future__ import annotations

import contextlib
import math

import numpy as np
import sapien

from planners.oracle import oracle_common as common
from planners.oracle import oracle_same_drawer as sd_oracle
from planners.oracle.paths import (
    ReleaseSettling,
    RollPathPlanner,
    curved_rest,
    execute_straight,
    straight_plan,
)
from utils.mikasa.execution_noise import configure_execution_noise, transfer_phase
from utils.mikasa.seeding import seed_everything
from utils.mikasa.waypoint_noise import WaypointNoise

REACH_N_INIT = 40
#: Base stands this far in front of a station's dock while manipulating (SameDrawer drives
#: to the apple dock + 0.10 m before unfolding over the counter).
WORK_FORWARD = 0.10
#: Re-dock sideways when a target is farther than this off the base's line (m).
ALIGN_LATERAL = 0.16


def array(x):
    return x.cpu().numpy() if hasattr(x, "cpu") else np.asarray(x)


class ZoneOps:
    """Planner + task + noise for one episode, with the station primitives."""

    def __init__(self, env, seed, who, *, planner_factory=common.collection_planner_factory,
                 waypoint_noise_m=0.005, action_noise=0.003, noise_hold=10, debug=False, vis=False):
        env.reset(seed=seed)
        seed_everything(seed)
        self.env = env
        self.task = task = env.unwrapped
        self.who = who
        assert task.control_mode == "pd_joint_pos", task.control_mode
        planner = planner_factory(env, debug, vis)
        planner.prefer_low_roll_ik()
        reserved = np.asarray(task.agent.keyframes["rest"].qpos)[planner._roll_indices]
        planner._roll_low = np.minimum(planner._roll_low, reserved)
        planner._roll_high = np.maximum(planner._roll_high, reserved)
        planner.planner = RollPathPlanner(planner.planner._planner, planner)
        planner.forward_navigation = True
        planner.navigation_arrival_tolerance = 0.10
        configure_execution_noise(planner, env, int(seed or 0) + 300007,
                                  action_noise=action_noise, noise_hold=noise_hold)
        self.planner = planner
        self.noise = WaypointNoise(int(seed or 0) + 200003, waypoint_noise_m, self.log)
        self.result = planner._guard.last_step if hasattr(planner, "_guard") else None

    # ------------------------------------------------------------ basics --

    def log(self, stage, **kw):
        common.say(self.env, self.who, stage, **kw)

    def fail(self, stage, **kw):
        return common.fail(self.env, self.who, stage, **kw)

    def stopped(self, result) -> bool:
        return (isinstance(result, (int, np.integer)) and result == -1) or common.stopped_by_horizon(self.planner)

    def last(self):
        return self.planner._guard.last_step

    def idle(self, n=1):
        return self.planner.idle_steps(t=n)

    def look(self, target):
        """Aim both head cameras at `target` (a point or a callable returning one)."""
        self.planner.track_target(target)
        return self.last()

    def wait_for(self, label, condition, max_steps):
        result, waited = self.last(), 0
        while not condition() and waited < max_steps:
            result = self.idle(1)
            waited += 1
            if self.stopped(result):
                break
        self.log(label, waited_steps=waited, reached=bool(condition()))
        return result

    # ------------------------------------------------------------- geometry --

    def frame(self, station):
        s = self.task.stations[station]
        inward = np.asarray(s["inward"], dtype=float)
        right = np.array([inward[1], -inward[0], 0.0])
        return inward, right

    def base_pose(self):
        return self.task.agent.base_link.pose[0].sp

    def lateral_of(self, station, point):
        """Signed distance of `point` to the right of the base's line toward `station`."""
        _, right = self.frame(station)
        return float(np.dot(np.asarray(point)[:2] - np.asarray(self.base_pose().p)[:2], right[:2]))

    # ---------------------------------------------------------------- base --

    def drive_to(self, station, *, lateral=0.0, forward=WORK_FORWARD, label=None, noisy=True):
        """Drive to the station's working spot (dock + `forward` inward + `lateral` right),
        facing it."""
        task = self.task
        dock = task.stations[station]["dock"]
        inward, right = self.frame(station)
        p = np.array([dock[0], dock[1], 0.0]) + inward * forward + right * lateral
        label = label or f"drive to {station}"
        if noisy:
            p = self.noise.point(label, [float(p[0]), float(p[1]), 0.0], (True, True, False))
        yaw = float(dock[2])
        self.log(label, position=np.round(p, 3).tolist())
        return self.planner.drive_base(target_pos=p, target_view_vec=[math.cos(yaw), math.sin(yaw), 0.0],
                                       freeze_arm=True, arrive_tol=0.06)

    def align_to(self, station, point, *, label):
        """Re-dock sideways so `point` is within `ALIGN_LATERAL` of the base's line."""
        off = self.lateral_of(station, point)
        if abs(off) <= ALIGN_LATERAL:
            return self.last()
        # Keep the current forward distance; move along the station front only.
        dock = self.task.stations[station]["dock"]
        inward, right = self.frame(station)
        base = np.asarray(self.base_pose().p)
        forward = float(np.dot(base[:2] - dock[:2], inward[:2]))
        cur_lat = float(np.dot(base[:2] - dock[:2], right[:2]))
        self.log(label, lateral_offset_m=round(off, 3))
        return self.drive_to(station, lateral=cur_lat + off, forward=forward, label=label)

    # ----------------------------------------------------------------- arm --

    def open_gripper(self):
        aperture = float(array(self.task.agent.robot.get_qpos())[0, -2:].sum())
        if self.planner.gripper_state > 0 and aperture >= 0.095:
            return self.last()
        return self.planner.open_gripper(t=6)

    def close_gripper(self, *args, **kwargs):
        result = self.planner.close_gripper(*args, **kwargs)
        self.planner._grasp_branch = {}
        return result

    def move(self, label, pose, *, noisy=True, axes=(True, True, True), sync=True, contact=True,
             stretch=1):
        """SameDrawer's `move`: a straight screw stroke when `contact`, else IK/RRT by line."""
        if noisy:
            pose = self.noise.pose(label, pose, axes)
        self.log(label, goal=np.round(pose.p, 3).tolist())
        if sync:
            self.planner.planner.update_from_simulation()
        fixed_lift = False
        if contact:
            fixed_lift = sd_oracle.screw_plans(self.planner, pose, disable_lift_joint=True)
            if not fixed_lift and not sd_oracle.screw_plans(self.planner, pose):
                return self.fail("no straight path", waypoint=label)
        return self.planner.static_manipulation(
            pose, disable_lift_joint=fixed_lift, n_init_qpos=REACH_N_INIT, max_knots=160, knot_draws=1,
            knot_refuse=True, by_line=not contact, stretch=stretch)

    def stow(self, *, from_object=False):
        """Fold arm and torso to the canonical rest (checklist D9), as SameDrawer's `stow`."""
        task, planner = self.task, self.planner
        planner._grasp_branch = {}
        rest = np.asarray(task.agent.keyframes["rest"].qpos)
        joints = task.agent.robot.active_joints_map
        names = [*task.agent.controller.controllers["arm"].config.joint_names, "torso_lift_joint"]
        targets = {name: float(rest[int(joints[name].active_index[0])]) for name in names}
        planner.planner.update_from_simulation()
        result = -1
        for attempt in range(3):
            result = common.plan_joints(self.env, planner, task, targets, label="fold to canonical rest",
                                        who=self.who)
            if not self.stopped(result):
                return result
            result = curved_rest(self.env, planner, task, targets, who=self.who)
            if not self.stopped(result) or attempt == 2:
                return result
            tcp = task.agent.tcp.pose[0].sp
            back = 0.08 if from_object else 0.05
            clearance = sapien.Pose(tcp.p - back * tcp.to_transformation_matrix()[:3, 2] + [0, 0, 0.03], tcp.q)
            result = execute_straight(planner, straight_plan(planner, clearance))
            if self.stopped(result):
                return result
            planner.planner.update_from_simulation()
        return result

    def grasp_poses(self, obj, station):
        """SameDrawer's apple grasp, generalised: approach 45 deg down toward the station,
        fingers closing along the station front, pinched just under the object's top."""
        task = self.task
        mesh = obj.get_first_collision_mesh(to_world_frame=True)
        assert mesh is not None, f"{obj.name} has no collision mesh"
        centre = np.asarray(mesh.bounds).mean(axis=0)
        top = float(mesh.bounds[1, 2])
        height = top - float(mesh.bounds[0, 2])
        centre[2] = top - min(0.022, 0.4 * height)
        inward, right = self.frame(station)
        approach = (inward - np.array([0.0, 0.0, 1.0])) / math.sqrt(2.0)
        grasp = task.agent.build_grasp_pose(approach, right, centre)
        reach = sapien.Pose(grasp.p - approach * 0.085, grasp.q)
        return grasp, reach

    def pick(self, obj, station, *, label):
        """Open, reach, grasp with the contact-stop close, register the hold, lift 7 cm."""
        task, planner = self.task, self.planner
        result = self.align_to(station, obj.pose[0].sp.p, label=f"align with {label}")
        if self.stopped(result):
            return result, False
        self.look(lambda: obj.pose[0].sp.p)
        result = self.open_gripper()
        if self.stopped(result):
            return result, False
        grasp, reach = self.grasp_poses(obj, station)
        reach = self.noise.pose(f"{label} approach", reach)
        planner.set_grasp_branch(elbow=1, wrist=1)
        planner.planner.update_from_simulation()
        self.log(f"grasp {label}", goal=np.round(grasp.p, 3).tolist())
        result, held = sd_oracle.try_grasp(
            self.env, planner, task, obj, grasp, reach, resync_before_grasp=True, close_on_contact=True,
            n_init_qpos=REACH_N_INIT, approach_by_line=True, approach_max_knots=160, grasp_max_knots=80,
            grasp_knot_draws=1)
        planner._grasp_branch = {}
        if self.stopped(result) or not held:
            self.log(f"{label} not held", held=bool(held))
            return result, False
        common.hold_object_in_planner(self.env, planner, task, obj, True, who=self.who)
        tcp = task.agent.tcp.pose[0].sp
        result = self.move(f"lift {label}", sapien.Pose(tcp.p + [0, 0, 0.07], tcp.q), axes=(False, False, True))
        if self.stopped(result):
            return result, False
        held = bool(array(task.agent.is_grasping(obj)).item())
        if not held:
            self.log(f"{label} lost during lift")
        return result, held

    def station_hand(self, station):
        """The hand orientation of a station's standard grasp (approach 45 deg down toward the
        station, fingers closing along its front). Carrying an object grasped this way at one
        station into this orientation at another keeps it upright: the two frames differ by a
        rotation about z only."""
        inward, right = self.frame(station)
        approach = (inward - np.array([0.0, 0.0, 1.0])) / math.sqrt(2.0)
        return self.task.agent.build_grasp_pose(approach, right, np.zeros(3)).q

    def tcp_for_object_at(self, obj, centre, station=None):
        """TCP pose that puts the held `obj`'s origin at `centre`.

        With `station`, the hand takes that station's grasp orientation (the object turns
        with it about z); without, the object's current orientation is kept."""
        tcp = self.task.agent.tcp.pose[0].sp
        o = obj.pose[0].sp
        rel = tcp.inv() * o  # object in the hand frame
        if station is None:
            return sapien.Pose(np.asarray(centre, dtype=float), o.q) * rel.inv()
        hand = sapien.Pose(np.zeros(3), self.station_hand(station))
        obj_rot = hand * rel
        return sapien.Pose(np.asarray(centre, dtype=float) - (obj_rot.p - hand.p), hand.q)

    def carry_over(self, obj, centre, *, label, station, preview_drop=0.06, contact_context=None):
        """Carry the held object so its origin hovers at `centre`; the straight stroke down by
        `preview_drop` must also plan (SameDrawer's transfer)."""
        planner = self.planner
        hover = self.tcp_for_object_at(obj, centre, station)
        preview = self.tcp_for_object_at(obj, np.asarray(centre) - [0, 0, preview_drop], station)
        hover = self.noise.pose(label, hover)
        planner.planner.update_from_simulation()
        result = -1
        with transfer_phase(planner, label):
            self.log(label, goal=np.round(hover.p, 3).tolist())
            for attempt, (raise_m, restarts) in enumerate(((0.0, 160), (0.05, 160), (0.10, 160), (0.0, 500))):
                if attempt:
                    self.log(f"{label}: retry", raise_m=raise_m, ik_restarts=restarts)
                    planner.planner.update_from_simulation()
                result = planner.approach_for_contact(
                    sapien.Pose(hover.p + [0, 0, raise_m], hover.q), preview, restarts,
                    contact_context=contact_context)
                if result != -1:
                    break
        if result == -1:
            return self.fail(f"no path: {label}")
        planner.planner.update_from_simulation()
        return result

    def place(self, obj, centre, *, label, station, hover_height=0.10, contact_context=None):
        """Carry the held object over `centre` (its resting origin), lower it, settle, release,
        withdraw upward, and fold the arm."""
        task, planner = self.task, self.planner
        result = self.align_to(station, centre, label=f"align for {label}")
        if self.stopped(result):
            return result, False
        if not bool(array(task.agent.is_grasping(obj)).item()):
            self.log(f"{label}: object lost before the transfer")
            return result, False
        self.look(lambda: np.asarray(centre))
        result = self.carry_over(obj, np.asarray(centre) + [0, 0, hover_height], label=f"carry {label}",
                                 station=station, preview_drop=hover_height - 0.01,
                                 contact_context=contact_context)
        if self.stopped(result):
            return result, False
        if not bool(array(task.agent.is_grasping(obj)).item()):
            self.log(f"{label}: object lost during the transfer")
            return result, False
        # Lowering keeps the orientation the transfer ended in (a pure vertical stroke).
        placement = self.tcp_for_object_at(obj, np.asarray(centre) + [0, 0, 0.006])
        planner.planner.update_from_simulation()
        ctx = contact_context() if contact_context is not None else contextlib.nullcontext()
        with ctx:
            result = self.move(f"lower {label}", placement, noisy=False, sync=False, contact=True)
        if self.stopped(result):
            return result, False
        settle = ReleaseSettling(array(obj.pose.raw_pose)[0], task.control_timestep)

        def settled():
            arm_velocity = array(task.agent.robot.get_qvel())[0, [5, 7, 8, 9, 10, 11, 12]]
            ready = settle.update(array(obj.pose.raw_pose)[0], arm_velocity)
            return ready and int(task.elapsed_steps.item()) % 2 == 0

        result = self.close_gripper(t=20, stop_when=settled)
        if self.stopped(result):
            return result, False
        if not settle.ready:
            return self.fail(f"{label}: object or arm did not settle before release"), False
        result = self.open_gripper()
        common.hold_object_in_planner(self.env, planner, task, obj, False, who=self.who)
        if self.stopped(result):
            return result, False
        tcp = task.agent.tcp.pose[0].sp
        planner.planner.update_from_simulation()
        away = -tcp.to_transformation_matrix()[:3, 2]
        result = -1
        for clear_label, offset in (("lift open hand", np.array([0.0, 0.0, 0.10])),
                                    ("withdraw open hand", 0.14 * away),
                                    ("withdraw open hand", 0.18 * away)):
            path = straight_plan(planner, sapien.Pose(tcp.p + offset, tcp.q))
            if path is not None:
                self.log(clear_label, knots=len(path["position"]))
                result = execute_straight(planner, path)
                break
        if self.stopped(result):
            return result, False
        return result, True

    def hold_over(self, obj, centre, steps, *, label, station):
        """Bring the held object over `centre` and keep it there `steps` control steps."""
        result = self.align_to(station, centre, label=f"align for {label}")
        if self.stopped(result):
            return result
        self.look(lambda: np.asarray(centre))
        result = self.carry_over(obj, centre, label=label, station=station, preview_drop=0.03)
        if self.stopped(result):
            return result
        return self.close_gripper(t=int(steps))
