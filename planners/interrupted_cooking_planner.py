"""Oracle for MikasaInterruptedCooking-v0: recipe steps, the lamp's errand, resume.

The recipe is read from the task (it is on the wall, visible all episode). The oracle
counts its own completed steps; when the lamp lights it runs the errand and resumes at
the next card. `--blind` forgets the count during the errand and resumes at a uniformly
guessed point from `interrupt_choices`, the memoryless baseline (expected 1/3 of the
oracle's success rate).
"""
from __future__ import annotations

import argparse

import gymnasium as gym
import numpy as np

import my_scenes  # noqa: F401
from my_scenes.interrupted_cooking import SPICES
from planners.oracle import oracle_common as common
from planners.oracle.zone_ops import ZoneOps, array

WHO = "interrupted_cooking_planner"
CARD_LOOK_STEPS = 8
#: Jar centre over the pot rim while adding (m): bottom clears the rim by ~4 cm.
ADD_CLEARANCE = 0.04


def solve(env, seed=None, debug=False, vis=False, blind=False, *,
          planner_factory=common.collection_planner_factory, waypoint_noise_m=0.005,
          action_noise=0.003, noise_hold=10):
    ops = ZoneOps(env, seed, WHO, planner_factory=planner_factory, waypoint_noise_m=waypoint_noise_m,
                  action_noise=action_noise, noise_hold=noise_hold, debug=debug, vis=vis)
    task = ops.task
    cfg = task.cfg
    recipe = [int(v) for v in array(task.recipe)[0]]
    ops.log("read recipe", recipe=[SPICES[j] for j in recipe], interrupt_after=int(array(task.interrupt_at).item()),
            blind=bool(blind))

    # Read the cards left to right.
    cards = array(task.card_home)
    for k in range(len(cards)):
        ops.look(lambda k=k: cards[k])
        result = ops.idle(CARD_LOOK_STEPS)
        if ops.stopped(result):
            return result

    pot = array(task.pot_home)
    rim = float(pot[2] + cfg.pot_half_height)
    over_pot = np.array([pot[0], pot[1], rim + cfg.jar_half_height + ADD_CLEARANCE])
    errand_done = False
    step = 0
    while step < cfg.n_steps:
        j = recipe[step]
        jar = task.jars[j]
        home = array(task.jar_home)[0, j].copy()
        result, held = ops.pick(jar, "counter", label=f"{SPICES[j]} jar (card {step + 1})")
        if ops.stopped(result) or not held:
            return result
        before = int(array(task.n_events).item())
        result = ops.hold_over(jar, over_pot, cfg.add_steps + 6, label=f"add {SPICES[j]}", station="counter")
        if ops.stopped(result):
            return result
        if int(array(task.n_events).item()) != before + 1:
            return ops.fail(f"add {SPICES[j]} not counted", n_events=int(array(task.n_events).item()))
        result, placed = ops.place(jar, home, label=f"{SPICES[j]} jar back", station="counter")
        if ops.stopped(result) or not placed:
            return result
        result = ops.wait_for("jar into its holder", lambda: bool(array(task.docked)[0, j]), 20)
        if ops.stopped(result):
            return result
        step += 1
        if not errand_done and bool(array(task.lamp_is_on()).item()):
            ops.log("lamp on: errand", completed_steps=step)
            result = run_errand(ops)
            if ops.stopped(result):
                return result
            errand_done = True
            if blind:
                guess = int(np.random.default_rng((seed or 0) + 900019).choice(cfg.interrupt_choices))
                ops.log("blind resume", true_completed=step, guessed_completed=guess)
                step = guess
    result = ops.stow(from_object=True)
    if ops.stopped(result):
        return result
    return ops.wait_for("wait for the final hold", lambda: bool(array(task.evaluate()["success"]).item()),
                        cfg.hold_steps + 20)


def run_errand(ops):
    """Fold, fetch the cup from the dining table, bring it to the coaster, return."""
    task = ops.task
    cfg = task.cfg
    result = ops.stow(from_object=True)
    if ops.stopped(result):
        return result
    ops.look(lambda: task.cup.pose[0].sp.p)
    result = ops.drive_to("table", label="errand: drive to the dining table")
    if ops.stopped(result):
        return result
    result, held = ops.pick(task.cup, "table", label="cup")
    if ops.stopped(result) or not held:
        return result if ops.stopped(result) else ops.fail("cup not held")
    result = ops.stow(from_object=True)
    if ops.stopped(result):
        return result
    coaster = array(task.coaster_pos).copy()
    coaster[2] = task.stations["counter"]["top"] + cfg.cup_half_height
    ops.look(lambda: coaster)
    result = ops.drive_to("counter", label="errand: back to the counter")
    if ops.stopped(result):
        return result
    result, placed = ops.place(task.cup, coaster, label="cup on the coaster", station="counter")
    if ops.stopped(result) or not placed:
        return result if ops.stopped(result) else ops.fail("cup not placed")
    result = ops.wait_for("lamp off", lambda: bool(array(task.errand_done).item()), 30)
    if ops.stopped(result):
        return result
    if not bool(array(task.errand_done).item()):
        return ops.fail("errand not registered")
    return ops.stow(from_object=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--blind", action="store_true")
    parser.add_argument("--assisted-grasp", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    env = gym.make("MikasaInterruptedCooking-v0", scene_idx=0, sim_backend="cpu", obs_mode="state",
                   control_mode="pd_joint_pos", sim_config={"control_freq": 20, "sim_freq": 100},
                   assisted_grasp=args.assisted_grasp)
    try:
        result = solve(env, args.seed, blind=args.blind)
        print("RESULT", result if isinstance(result, int) else result[-1])
    finally:
        env.close()


if __name__ == "__main__":
    main()
