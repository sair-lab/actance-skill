#!/usr/bin/env python
"""Sweep evaluation: errors in the supplied drawer orientation, for the sliding skill on the LIBERO-goal top drawer (CPU).

The policy, controller, scene and initial states are those of the libero evaluation (tools/libero_drawer_gui.py), each episode in
a freshly created LIBERO env (see the job loop). Only the actance attributes given to the policy are corrupted, and
only at test time:
  --mode axis   rotate the sliding axis +s (obs 25-27 and its gripper-frame copy 37-39) by delta; the approach
                normal, bar direction, handle-TCP, s, s*, L and ds/dt stay true.
  --mode frame  rotate approach, axis and bar together (a misperceived cabinet orientation).
The rotation axes are 16 directions evenly spaced on the circle perpendicular to the true axis (fixed list).
The force metric is the libero evaluation's: mean net handle contact force perpendicular to the TRUE sliding axis over
all contact steps of the complete recording (release tail included).

  MUJOCO_GL=egl <LIBERO python> tools/axis_error_sweep.py --mode frame --deltas 0,5,10,15,20,30,45 \
      --inits 0-9 --zero-inits 0-9 --checkpoint <slide57 actor> --target-cm 15 --success-rule libero \
      --release-tail-s 5 --release-quiet-s 0.05 --out out/frame_sweep
Each episode is recorded (episode.yaml, no video) under <out>/raw/ and summarised as one JSON line in
<out>/rows/<mode>_<shard>.jsonl.
--target-cm 15 --success-rule libero gives the libero evaluation's standard (15 cm command, success = LIBERO Open, > 14 cm);
the defaults are a 14 cm command and the policy's +-5 mm settle rule.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import sys
import types

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import libero_drawer_gui as G  # noqa: E402
from summarize_eval import force_summary  # noqa: E402  (the libero evaluation's force metric)

N_DIRECTIONS = 16
PERT = {"mode": "axis", "delta": 0.0, "k": np.array([1.0, 0.0, 0.0])}


def rotate(v, k, ang):
    """Rodrigues rotation of v about unit axis k by ang (rad)."""
    return v * math.cos(ang) + np.cross(k, v) * math.sin(ang) + k * (k @ v) * (1.0 - math.cos(ang))


def rotation_axes(axis):
    """N_DIRECTIONS unit vectors perpendicular to `axis`, evenly spaced; the first lies in the world x-z plane."""
    a = axis / np.linalg.norm(axis)
    ref = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
    u = ref - (ref @ a) * a
    u /= np.linalg.norm(u)
    w = np.cross(a, u)
    phis = 2.0 * math.pi * np.arange(N_DIRECTIONS) / N_DIRECTIONS
    return [math.cos(p) * u + math.sin(p) * w for p in phis]


def features_perturbed(self):
    """SlideDriver._features with the supplied actance directions rotated (see module docstring)."""
    d, s = self.d, self.sensor
    eef_rot = d.xmat[self.eef_id].reshape(3, 3)
    bar = d.geom_xmat[s.handle_ids[s.drawer]].reshape(3, 3)[:, 2]
    if bar @ (eef_rot @ self.bar_axis_in_eef) < 0.0:
        bar = -bar
    open_world = s.open_direction()
    ang = math.radians(PERT["delta"])
    open_e = rotate(open_world, PERT["k"], ang)
    if PERT["mode"] == "axis":
        approach, axis, bar_used = open_world, open_e, bar
    else:
        approach, axis, bar_used = open_e, open_e, rotate(bar, PERT["k"], ang)
    directions = (d.geom_xpos[s.handle_ids[s.drawer]] - self.tcp(), approach, axis, bar_used)
    to_base, to_eef = d.xmat[self.base_id].reshape(3, 3).T, eef_rot.T
    q, v = d.qpos[:9], d.qvel[:9]
    return np.concatenate([
        q[:7], v[:7], [q[7] - q[8]], [v[7] - v[8]], to_base @ self.tcp_velocity,
        *(to_base @ x for x in directions), *(to_eef @ x for x in directions),
        [s.opening(), self.target, s.opening_max[s.drawer], s.opening_velocity()],
        self.last_action, [self.robot.gripper.current_action[1]]])


G.SlideDriver._features = features_perturbed


def parse_range(text: str) -> list[int]:
    out = []
    for part in text.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def plan(args) -> list[dict]:
    jobs = [{"delta": 0.0, "k_index": -1, "init": i} for i in parse_range(args.zero_inits)] if args.zero_inits else []
    for delta in (float(x) for x in args.deltas.split(",")):
        if delta == 0.0:
            continue
        for j in range(N_DIRECTIONS):
            for i in parse_range(args.inits):
                jobs.append({"delta": delta, "k_index": j, "init": i})
    return jobs[args.shard::args.num_shards]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=("axis", "frame"), default="axis")
    p.add_argument("--deltas", default="0,5,10,15,20,30,45", help="Axis errors in degrees (0 is handled by --zero-inits).")
    p.add_argument("--inits", default="0,7", help="LIBERO init states for delta > 0.")
    p.add_argument("--zero-inits", default="", help="Init states for the unperturbed delta = 0 runs, e.g. 0-9.")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--checkpoint", type=pathlib.Path, required=True, help="slide57 actor")
    p.add_argument("--out", type=pathlib.Path, required=True)
    p.add_argument("--release-tail-s", type=float, default=5.0,
                   help="Seconds recorded after success until 0.5 s without handle contact; 0 = stop at success "
                        "(force statistics then cover the approach and the opening only).")
    p.add_argument("--target-cm", type=float, default=14.0, help="Commanded opening given to the policy.")
    p.add_argument("--success-rule", choices=("policy", "libero"), default="policy",
                   help="policy: within min(5 mm, 20%%) of the command and slower than 1 cm/s for 5 steps; "
                        "libero: LIBERO Open (top drawer > 14 cm), as in the libero evaluation.")
    p.add_argument("--release-quiet-s", type=float, default=0.5,
                   help="Contact-free time that ends the tail; 0.05 stops at the first contact-free step (for a policy "
                        "that releases the handle itself, as trained with train_slide.sh RELEASE=1).")
    p.add_argument("--terminate", action="store_true",
                   help="The skill stops at its goal, then a scripted release backs the hand off (as "
                        "libero_drawer_gui.py --terminate); replaces the release tail.")
    p.add_argument("--backoff-cm", type=float, default=5.0)
    p.add_argument("--skip-done", action="store_true",
                   help="Skip jobs already in any <out>/rows/<mode>_*.jsonl (resume; shards may be renumbered).")
    p.add_argument("--max-episodes", type=int, default=0,
                   help="Exit with code 75 after this many episodes if jobs remain (0 = no limit). Each new LIBERO "
                        "env leaks about 30 MB, so long shards are run as a loop of short processes.")
    args = p.parse_args()

    jobs = plan(args)
    if args.skip_done:
        done_keys = {(float(r["delta"]), r["k_index"], r["init"])
                     for f in (args.out / "rows").glob(f"{args.mode}_*.jsonl")
                     for r in map(json.loads, filter(str.strip, f.read_text().splitlines()))}
        jobs = [j for j in jobs if (float(j["delta"]), j["k_index"], j["init"]) not in done_keys]
    if not jobs:
        return
    remaining = len(jobs) > args.max_episodes > 0
    if remaining:
        jobs = jobs[:args.max_episodes]

    os.environ.setdefault("MUJOCO_GL", "egl")
    run = types.SimpleNamespace(
        checkpoint=args.checkpoint, worker_python=G.DEFAULT_WORKER_PYTHON, device="cpu", suite="libero_goal",
        task_id=3, init_state=0, seed=7, drawer="top", target_cm=args.target_cm, success_rule=args.success_rule,
        max_steps=400,
        headless=True, episodes=1, release_tail_s=args.release_tail_s, release_quiet_s=args.release_quiet_s, record_dir=None, no_video=True,
        terminate=args.terminate, backoff_cm=args.backoff_cm,
        print_wrench_every=0, layout="slide57")
    env, task, init_states = G.make_env(run)
    policy = G.PolicyWorker(run.worker_python, run.checkpoint, run.device)
    if policy.meta["observation_layout"] != "slide57":
        raise ValueError(f"axis sweep needs a slide57 checkpoint, got {policy.meta}")
    rows_path = args.out / "rows" / f"{args.mode}_{args.shard:02d}.jsonl"
    rows_path.parent.mkdir(parents=True, exist_ok=True)
    quiet_needed = round(run.release_quiet_s / G.POLICY_DT)
    tail_steps = round(run.release_tail_s / G.POLICY_DT)
    try:
        for job in jobs:
            # A new LIBERO env for every episode: env.reset() does not restore everything (robosuite keeps e.g. the
            # gripper's internal command and other reset-path state), and near the failure boundary such tiny
            # differences flip outcomes. A fresh env makes each episode identical to a single run in a new process
            # (checked 2026-10-07: 45 deg k7 init4 -> step 57 and 60 deg k10 init0 -> step 199 either way).
            env.close()
            env, task, init_states = G.make_env(run)
            G.reset(env, init_states[job["init"]])
            driver = G.make_driver(run, env)
            axes = rotation_axes(driver.sensor.open_direction())
            PERT.update(mode=args.mode, delta=job["delta"],
                        k=axes[job["k_index"]] if job["k_index"] >= 0 else axes[0])
            tag = f"{args.mode}_d{job['delta']:04.1f}_k{job['k_index']:02d}_i{job['init']}"
            run.record_dir = args.out / "raw" / tag
            episode = G.Episode(run, env, task, job["init"], driver, False)
            done, released, extra = False, False, {}
            if args.terminate:
                extra = G.run_terminated(run, episode, driver, policy, run.max_steps)
                done, released = extra.pop("success"), extra["handle_released_step"] is not None
            while not args.terminate and episode.steps < run.max_steps and not done:
                done = episode.step(policy(driver.observation()))
            if done and not args.terminate:  # same release tail as the libero evaluation's recording
                quiet = 0
                for _ in range(tail_steps):
                    episode.step(policy(driver.observation()))
                    quiet = quiet + 1 if driver.sensor.contacts == 0 else 0
                    if quiet >= quiet_needed:
                        released = True
                        break
            path = pathlib.Path(episode.finish("success" if done else "step_limit", extra))
            yaml_path = path / "episode.yaml" if path.is_dir() else path
            row = {"mode": args.mode, **job, "k": [round(float(x), 6) for x in PERT["k"]] if job["k_index"] >= 0 else None,
                   "success": bool(done), "released": released, "steps": episode.steps, "record": str(yaml_path.relative_to(args.out)),
                   **force_summary(yaml_path)}
            with rows_path.open("a") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
    finally:
        policy.close()
        env.close()
    if remaining:
        sys.exit(75)


if __name__ == "__main__":
    main()
