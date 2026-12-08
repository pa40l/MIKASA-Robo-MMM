"""Oracle for MikasaInventoryRestock-v0: read the shelf, fetch the scarcest product, restock it.

The counts are read once at reset (oracle privilege) while the head scans the shelf.
`--blind` replaces the choice with an independent uniform guess of the product type,
the memoryless baseline (expected 1/3 of the oracle's success rate).
"""
from __future__ import annotations

import argparse

import gymnasium as gym
import numpy as np

import my_scenes  # noqa: F401
from my_scenes.inventory_restock import PRODUCTS, product_half_height
from planners.oracle import oracle_common as common
from planners.oracle.zone_ops import ZoneOps, array

WHO = "inventory_restock_planner"
SCAN_STEPS = 12


def solve(env, seed=None, debug=False, vis=False, blind=False, *,
          planner_factory=common.collection_planner_factory, waypoint_noise_m=0.005,
          action_noise=0.003, noise_hold=10):
    ops = ZoneOps(env, seed, WHO, planner_factory=planner_factory, waypoint_noise_m=waypoint_noise_m,
                  action_noise=action_noise, noise_hold=noise_hold, debug=debug, vis=vis)
    task = ops.task
    counts = array(task.counts)[0]
    choice = int(np.argmin(counts))
    if blind:
        choice = int(np.random.default_rng((seed or 0) + 900019).integers(len(PRODUCTS)))
    section = int(np.flatnonzero(array(task.section_type)[0] == choice)[0])
    ops.log("remember scarcest product", counts=counts.tolist(), product=PRODUCTS[choice], section=section,
            blind=bool(blind))

    # Scan the shelf left to right (the cue is in both head cameras).
    sections = array(task.section_pos)
    for k in range(len(sections)):
        ops.look(lambda k=k: sections[k])
        result = ops.idle(SCAN_STEPS)
        if ops.stopped(result):
            return result

    # To the storage tray; the head follows the tray, so the shelf leaves the view.
    item = task.items[choice]
    ops.look(lambda: array(task.storage_pos)[1])
    result = ops.drive_to("table", label="drive to storage")
    if ops.stopped(result):
        return result
    result, held = ops.pick(item, "table", label=f"{PRODUCTS[choice]}")
    if ops.stopped(result) or not held:
        return result
    result = ops.stow(from_object=True)
    if ops.stopped(result):
        return result

    # Back to the shelf, into the section's first free unit slot.
    target = sections[section].copy()
    cfg = task.cfg
    _, right = ops.frame("counter")
    free = int(counts[choice]) if not blind else int(array(task.counts)[0][choice])
    offset = (min(free, cfg.max_units - 1) - (cfg.max_units - 1) / 2) * cfg.unit_pitch
    target = target + right * offset
    target[2] = task.stations["counter"]["top"] + product_half_height(choice)
    ops.look(lambda: target)
    result = ops.drive_to("counter", label="return to the shelf")
    if ops.stopped(result):
        return result
    result, placed = ops.place(item, target, label=f"{PRODUCTS[choice]} on the shelf", station="counter")
    if ops.stopped(result) or not placed:
        return result
    result = ops.stow(from_object=True)
    if ops.stopped(result):
        return result
    return ops.wait_for("wait for the final hold", lambda: bool(array(task.evaluate()["success"]).item()),
                        cfg.hold_steps + 20)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--blind", action="store_true")
    parser.add_argument("--assisted-grasp", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    env = gym.make("MikasaInventoryRestock-v0", scene_idx=0, sim_backend="cpu", obs_mode="state",
                   control_mode="pd_joint_pos", sim_config={"control_freq": 20, "sim_freq": 100},
                   assisted_grasp=args.assisted_grasp)
    try:
        result = solve(env, args.seed, blind=args.blind)
        print("RESULT", result if isinstance(result, int) else result[-1])
    finally:
        env.close()


if __name__ == "__main__":
    main()
