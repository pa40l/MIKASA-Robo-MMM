"""Run a zone-task oracle on a batch of seeds and report its success rate.

Needs mplib (Linux, or tools via the amd64 Docker image on a Mac). One env, CPU sim:

    python -m tools.zone_tasks.run_batch --task mirror --seeds 0-19 [--blind] [--out runs.jsonl]

Each line of `--out` is one episode: seed, success, failed, steps, wall seconds and the
task's info flags at the end. The summary line gives SR = successes / episodes.
"""
from __future__ import annotations

import argparse
import contextlib
import importlib
import io
import json
import time

import gymnasium as gym
import numpy as np

import my_scenes  # noqa: F401

TASKS = {
    "mirror": ("MikasaMirrorAssembly-v0", "planners.mirror_assembly_planner"),
    "restock": ("MikasaInventoryRestock-v0", "planners.inventory_restock_planner"),
    "cooking": ("MikasaInterruptedCooking-v0", "planners.interrupted_cooking_planner"),
}


def seeds_from(spec: str):
    out = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def flag(v):
    v = v.cpu().numpy() if hasattr(v, "cpu") else np.asarray(v)
    v = v.reshape(-1)
    return v[0].item() if len(v) else None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", choices=sorted(TASKS), required=True)
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--blind", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--quiet", action="store_true", help="swallow the planner's stdout per episode")
    args = ap.parse_args()
    env_id, module = TASKS[args.task]
    solve = importlib.import_module(module).solve
    env = gym.make(env_id, scene_idx=0, sim_backend="cpu", obs_mode="state", control_mode="pd_joint_pos",
                   sim_config={"control_freq": 20, "sim_freq": 100})
    rows = []
    out = open(args.out, "a") if args.out else None
    try:
        for seed in seeds_from(args.seeds):
            t = time.time()
            buf = io.StringIO()
            err = None
            with contextlib.redirect_stdout(buf) if args.quiet else contextlib.nullcontext():
                try:
                    result = solve(env, seed, blind=args.blind)
                except Exception as e:  # a crash is a failed episode, reported, not hidden
                    err = f"{type(e).__name__}: {e}"
                    result = -1
            info = env.unwrapped.evaluate()
            row = dict(task=args.task, seed=seed, blind=args.blind, refused=isinstance(result, int),
                       steps=int(flag(env.unwrapped.elapsed_steps)), wall_s=round(time.time() - t, 1),
                       error=err, **{k: flag(v) for k, v in info.items()})
            failed_stage = [l for l in buf.getvalue().splitlines() if "FAILED" in l][-1:] if args.quiet else []
            row["failed_stage"] = failed_stage[0] if failed_stage else None
            rows.append(row)
            print("EPISODE", json.dumps(row), flush=True)
            if out:
                out.write(json.dumps(row) + "\n")
                out.flush()
    finally:
        env.close()
        if out:
            out.close()
    n = len(rows)
    k = sum(bool(r.get("success")) for r in rows)
    print("SUMMARY", json.dumps(dict(task=args.task, blind=args.blind, episodes=n, successes=k,
                                     sr=round(k / max(n, 1), 3),
                                     mean_steps_success=round(float(np.mean([r["steps"] for r in rows if r.get("success")] or [0])), 1))))


if __name__ == "__main__":
    main()
