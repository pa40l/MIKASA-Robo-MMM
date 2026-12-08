"""Oracle for MikasaMirrorAssembly-v0: look at the model, drive to the counter, build the mirror.

The model arrangement is read once at reset (oracle privilege) while the head looks at
the model board. `--blind` replaces it with an independent uniform guess of the six
arrangements, the memoryless baseline (expected 1/6 of the oracle's success rate).
"""
from __future__ import annotations

import argparse

import gymnasium as gym
import numpy as np

import my_scenes  # noqa: F401
from my_scenes.mirror_assembly import ARRANGEMENTS, COLORS, mirror_slot
from planners.oracle import oracle_common as common
from planners.oracle.zone_ops import ZoneOps, array

WHO = "mirror_assembly_planner"
INSPECT_STEPS = 24


def solve(env, seed=None, debug=False, vis=False, blind=False, *,
          planner_factory=common.collection_planner_factory, waypoint_noise_m=0.005,
          action_noise=0.003, noise_hold=10):
    ops = ZoneOps(env, seed, WHO, planner_factory=planner_factory, waypoint_noise_m=waypoint_noise_m,
                  action_noise=action_noise, noise_hold=noise_hold, debug=debug, vis=vis)
    task = ops.task
    arrangement = int(array(task.arrangement).item())
    if blind:
        arrangement = int(np.random.default_rng((seed or 0) + 900019).integers(len(ARRANGEMENTS)))
    model = ARRANGEMENTS[arrangement]
    targets = [mirror_slot(s) for s in model]
    ops.log("remember model", model_slots=list(model), build_slots=targets, blind=bool(blind))

    # Inspect: look at the model board for a moment (the cue is in both head cameras).
    board = array(task.model_slots_pos)[1]
    ops.look(lambda: board)
    result = ops.idle(INSPECT_STEPS)
    if ops.stopped(result):
        return result

    # Turn round and drive to the counter; the head follows the build board.
    build = array(task.build_slots_pos)
    ops.look(lambda: build[1])
    result = ops.drive_to("counter", label="drive to the counter")
    if ops.stopped(result):
        return result

    top = task._board_top["counter"] + task.cfg.block_half
    # Place the block whose target is farther from the supply first (the left one), so
    # the hand never passes over a placed block.
    order = sorted(range(len(COLORS)), key=lambda i: targets[i])
    for i in order:
        block = task.blocks[i]
        result, held = ops.pick(block, "counter", label=f"{COLORS[i]} block")
        if ops.stopped(result) or not held:
            return result
        centre = build[targets[i]].copy()
        centre[2] = top
        result, placed = ops.place(block, centre, label=f"{COLORS[i]} block on slot {targets[i]}",
                                   station="counter")
        if ops.stopped(result) or not placed:
            return result
        result = ops.stow(from_object=True)
        if ops.stopped(result):
            return result
    ops.look(lambda: build[1])
    return ops.wait_for("wait for the final hold", lambda: bool(array(task.evaluate()["success"]).item()),
                        task.cfg.hold_steps + 20)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--blind", action="store_true")
    parser.add_argument("--assisted-grasp", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    env = gym.make("MikasaMirrorAssembly-v0", scene_idx=0, sim_backend="cpu", obs_mode="state",
                   control_mode="pd_joint_pos", sim_config={"control_freq": 20, "sim_freq": 100},
                   assisted_grasp=args.assisted_grasp)
    try:
        result = solve(env, args.seed, blind=args.blind)
        print("RESULT", result if isinstance(result, int) else result[-1])
    finally:
        env.close()


if __name__ == "__main__":
    main()
