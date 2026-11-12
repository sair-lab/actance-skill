"""Procedural 1-D slide configurations (sim/slide_prop_batch.py, slide_rl/slide_env.py) and their teacher plans.

A configuration = panel + bar handle + slide direction + travel + pose + start / target (+ push-to-the-end flag) +
physics, all random (uniform unless noted):
  panel      width W and height H fit the bar plus 2-60 cm of margin each (at most 1 m), thickness 1-4 cm
  handle     bar only: square / round (octagonal) / flat section (in-plane half width x 0.45-0.8 or 1.25-2),
             half thickness 4-15 mm, length 4-30 cm, 1.2-5 cm clear between the bar and the face, turned 0-180 deg
             about the face normal, anywhere on the face (1 cm inside the edges)
  direction  slide direction in the panel frame: 40 % along the normal (drawer-like, either sign), 40 % in the face
             plane at any angle (sliding doors / windows), 20 % oblique (30-70 deg from the normal, either side)
  travel     L 8-50 cm; start / target uniform in [0, L], at least MIN_MOVE_M apart; PRESS_PROB of the
             configurations are push-to-the-end commands: target = 0 or L (flag 1, success = reaching the stop)
  pose       panel rotation R = Rz(yaw) Ry(pitch) Rx(roll) R0 in the robot-base frame, yaw and pitch +-90 deg, roll
             (about the face normal) +-180 deg, R0 turns the outer face towards the robot (normal -> base -x) with
             the panel z up; the bar centre at the start placed in GRASP_BOX (base frame). No reachability or
             collision correction: the plan below labels what the arm can do.
  physics    moving mass 0.1-6 kg (log-uniform), handle 20-300 g, damping 0.05-20 N s/m and armature 0.001-0.3 kg
             (log-uniform), Coulomb friction 0.5-8 N; zero gravity
Labels: overlap (the robot at home touches the prop) and the IK teacher's plan (slide_rl/slide_teacher
plan_teacher_goals: standoff joint goal for the reference grasp, both sides, else a grasp variant, checked in to the
grasp and along the slide path, and collision-checked: the straight joint path home -> standoff must not touch the
prop and the arm links must not touch it while holding the handle at the target; the IK alone ignores the prop, and
arbitrarily turned panels otherwise lie across the arm's way). feasible = planned and no overlap.

  CUDA_VISIBLE_DEVICES=0 python -m slide_rl.slide_pool --count 65536 --seed 11 --out artifacts/slide/pool_s11.pt
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
MIN_MOVE_M = 0.03
PRESS_PROB = 0.2
DIRECTION_PROBS = (0.4, 0.4, 0.2)                                # normal, in-plane, oblique
GRASP_BOX = ((0.25, 0.85), (-0.60, 0.60), (-0.05, 0.85))         # bar centre at the start, base frame (m)
R0 = ((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0))         # panel normal (+y) -> base -x, panel z up
CATEGORY_NAMES = ("normal", "in_plane", "oblique")


def _u(n, lo, hi, g, dev):
    return lo + (hi - lo) * torch.rand(n, generator=g, device=dev)


def _rot(axis: str, angle: torch.Tensor) -> torch.Tensor:
    c, s = angle.cos(), angle.sin()
    o, i = torch.zeros_like(c), torch.ones_like(c)
    rows = {"x": (i, o, o, o, c, -s, o, s, c), "y": (c, o, s, o, i, o, -s, o, c), "z": (c, -s, o, s, c, o, o, o, i)}[axis]
    return torch.stack(rows, -1).reshape(-1, 3, 3)


@torch.no_grad()
def sample_slide_configs(count: int, seed: int, device="cuda:0") -> dict:
    g = torch.Generator(device=device).manual_seed(seed)
    n, dev = count, device
    u = lambda lo, hi: _u(n, lo, hi, g, dev)  # noqa: E731
    log_u = lambda lo, hi: torch.exp(u(math.log(lo), math.log(hi)))  # noqa: E731
    # handle
    hshape = u(0, 3).long().clamp(max=2)
    flat_thin = u(0, 1) < 0.5
    aspect = torch.where(flat_thin, u(0.45, 0.8), u(1.25, 2.0))
    rb = u(0.004, 0.015)
    rbx = torch.where(hshape == 2, rb * aspect, rb)
    Lb = u(0.04, 0.30)
    d = rb + u(0.012, 0.05)
    alpha = u(0.0, math.pi)
    ex = Lb / 2 * alpha.sin().abs() + rbx * alpha.cos().abs()      # bar half extents on the face (x, z)
    ez = Lb / 2 * alpha.cos().abs() + rbx * alpha.sin().abs()
    W = (2 * ex + u(0.02, 0.60)).clamp(max=1.0)
    H = (2 * ez + u(0.02, 0.60)).clamp(max=1.0)
    t = u(0.01, 0.04)
    hx = u(-1, 1) * (W / 2 - ex - 0.01).clamp_min(0)
    hz = u(-1, 1) * (H / 2 - ez - 0.01).clamp_min(0)
    # slide direction (panel frame)
    pick = u(0, 1)
    category = torch.where(pick < DIRECTION_PROBS[0], 0, torch.where(pick < DIRECTION_PROBS[0] + DIRECTION_PROBS[1], 1, 2))
    side = torch.where(u(0, 1) < 0.5, -1.0, 1.0)
    phi = u(0, 2 * math.pi)
    tilt = torch.deg2rad(u(30.0, 70.0))
    zero = torch.zeros(n, device=dev)
    normal_dir = torch.stack((zero, side, zero), -1)
    plane_dir = torch.stack((phi.cos(), zero, phi.sin()), -1)
    oblique_dir = torch.stack((tilt.sin() * phi.cos(), side * tilt.cos(), tilt.sin() * phi.sin()), -1)
    axis_p = torch.where((category == 0)[:, None], normal_dir, torch.where((category == 1)[:, None], plane_dir, oblique_dir))
    # travel and command
    travel = u(0.08, 0.50)
    press = u(0, 1) < PRESS_PROB
    start, target = u(0, 1) * travel, u(0, 1) * travel
    end = torch.where(u(0, 1) < 0.5, zero, travel)
    target = torch.where(press, end, target)
    for _ in range(100):
        bad = (target - start).abs() < MIN_MOVE_M
        if not bool(bad.any()):
            break
        k = int(bad.sum())
        start[bad] = _u(k, 0, 1, g, dev) * travel[bad]
        free = bad & ~press
        target[free] = _u(int(free.sum()), 0, 1, g, dev) * travel[free]
    # pose
    yaw, pitch, roll = torch.deg2rad(u(-90, 90)), torch.deg2rad(u(-90, 90)), torch.deg2rad(u(-180, 180))
    rot = _rot("z", yaw) @ _rot("y", pitch) @ _rot("x", roll) @ torch.tensor(R0, device=dev).expand(n, 3, 3)
    handle0 = torch.stack([u(lo, hi) for lo, hi in GRASP_BOX], -1)
    return {"W": W, "H": H, "t": t, "hshape": hshape, "aspect": aspect, "rb": rb, "Lb": Lb, "d": d, "hx": hx, "hz": hz,
            "alpha": alpha, "axis_p": axis_p, "travel": travel, "category": category, "start": start, "target": target,
            "press": press, "rot": rot, "handle0": handle0,
            "bar_p": torch.stack((alpha.sin(), zero, alpha.cos()), -1),
            "mass": log_u(0.1, 6.0), "handle_mass": u(0.02, 0.30), "damping": log_u(0.05, 20.0),
            "armature": log_u(0.001, 0.3), "friction": u(0.5, 8.0)}


@torch.no_grad()
def slide_frames(env, part: dict) -> dict:
    """Handle frame (x = outward normal, z = bar), slide axis and the bar centre at s, base frame (the frames of
    slide_rl/slide_teacher.plan_teacher_goals for configurations of this pool)."""
    rot = part["rot"]
    mv = lambda x: torch.bmm(rot, x.unsqueeze(-1)).squeeze(-1)  # noqa: E731
    normal, bar, axis = rot[:, :, 1], mv(part["bar_p"]), mv(part["axis_p"])
    frame = torch.stack((normal, torch.linalg.cross(bar, normal), bar), -1)
    handle0, start = part["handle0"], part["start"]

    def handle_at(s):
        return handle0 + (s - start)[:, None] * axis
    return {"frame": frame, "normal": normal, "bar": bar, "axis": axis, "handle_at": handle_at}


@torch.no_grad()
def overlap_at_reset(env, configs: dict) -> torch.Tensor:
    """True where the robot at home touches the prop."""
    n, out, count = env.num_envs, [], len(configs["start"])
    world = torch.arange(n, device=env.device)
    for first in range(0, count, n):
        idx = torch.arange(first, min(first + n, count), device=env.device)
        fill = idx[torch.arange(n, device=env.device) % len(idx)]
        env.load_configs({k: v[fill] for k, v in configs.items()}, world)
        active, w, g0, g1 = env._contacts()
        hit = active & ((env._robot_geoms[g0] & env._prop_geoms[g1]) | (env._robot_geoms[g1] & env._prop_geoms[g0]))
        c = torch.zeros(n, dtype=torch.int32, device=env.device).index_add_(0, w, hit.int())
        out.append((c > 0)[:len(idx)])
    return torch.cat(out)


APPROACH_SAMPLES = (0.25, 0.5, 0.75, 1.0)          # fractions of the joint path home -> standoff checked for contacts


@torch.no_grad()
def collision_acceptor(env, configs: dict):
    """accept(config_index, q_standoff, q_end) for plan_teacher_goals: no robot-prop contact at APPROACH_SAMPLES of
    the straight joint path from home to the standoff configuration (prop at the start, fingers open), and no
    arm-link (not gripper) contact with the prop at the end of the slide path (prop at the target)."""
    n = env.num_envs
    world = torch.arange(n, device=env.device)
    arm = torch.zeros_like(env._robot_geoms)
    names = [env.batch.model.geom(g).name for g in range(env.batch.model.ngeom)]
    for g, nm in enumerate(names):
        arm[g] = nm.startswith("unit/robot0_link")
    home = env.batch.home

    def touching(robot_mask):
        active, w, g0, g1 = env._contacts()
        hit = active & ((robot_mask[g0] & env._prop_geoms[g1]) | (robot_mask[g1] & env._prop_geoms[g0]))
        return torch.zeros(n, dtype=torch.int32, device=env.device).index_add_(0, w, hit.int()) > 0

    def place(q, s, k):
        data = env.batch.sim.data
        qpos = home.expand(n, -1).clone()
        qpos[:k, :7] = q
        qpos[:k, env.batch.door_qpos] = s
        qpos[k:, env.batch.door_qpos] = data.qpos[k:, env.batch.door_qpos]
        data.qpos[:] = qpos
        data.qvel[:] = 0
        env.batch.sim.forward()

    def accept(index, q_pre, q_end):
        out = []
        for first in range(0, len(index), n):
            idx = index[first:first + n]
            k = len(idx)
            fill = idx[torch.arange(n, device=env.device) % k]
            env.load_configs({key: v[fill] for key, v in configs.items()}, world)
            c = {key: v[idx] for key, v in configs.items()}
            ok = torch.ones(k, dtype=torch.bool, device=env.device)
            qp = q_pre[first:first + k]
            for f in APPROACH_SAMPLES:
                place(home[:7] + f * (qp - home[:7]), c["start"], k)
                ok &= ~touching(env._robot_geoms)[:k]
            place(q_end[first:first + k], c["target"], k)
            ok &= ~touching(arm)[:k]
            out.append(ok)
        return torch.cat(out)
    return accept


def load_slide_pool(paths, holdout: int, seed: int, verified: bool | None = None, verify_suffix: str = "_verify") -> dict:
    """One or more pool files concatenated; held-out / training ids (feasible) and *_all (no overlap).

    feasible = planned and no overlap, and with teacher verification (slide_rl/slide_verify.py, <pool>_verify.pt) also
    solved by the teacher in an actual episode. verified: True requires the verification files, False ignores them,
    None uses them when every pool file has one. verify_suffix picks the verification ("_verify_release": the teacher
    with the release after the goal)."""
    from slide_rl.slide_verify import verify_path
    files = [Path(p) for p in ([paths] if isinstance(paths, (str, Path)) else paths)]
    parts = [torch.load(p, weights_only=False, map_location="cpu") for p in files]
    cat = lambda key: {k: torch.cat([p[key][k] for p in parts]) for k in parts[0][key]}  # noqa: E731
    configs, goals = cat("configs"), cat("teacher_goals")
    overlap = torch.cat([p["overlap"] for p in parts]).bool()
    planned = goals["ok"].bool() & ~overlap
    have = all(verify_path(p, verify_suffix).exists() for p in files)
    if verified and not have:
        raise FileNotFoundError(f"teacher verification missing for "
                                f"{[str(p) for p in files if not verify_path(p, verify_suffix).exists()]}")
    teacher_success = None
    if have and verified is not False:
        teacher_success = torch.cat([torch.load(verify_path(p, verify_suffix), weights_only=False)["success"]
                                     for p in files]) == 1
    feasible = planned & teacher_success if teacher_success is not None else planned
    count = len(feasible)
    perm = torch.randperm(count, generator=torch.Generator().manual_seed(seed))
    held, train = perm[:holdout], perm[holdout:]
    return {"configs": configs, "teacher_goals": goals, "overlap": overlap, "feasible": feasible, "planned": planned,
            "verified": teacher_success is not None,
            "holdout": held, "holdout_feasible": held[feasible[held]], "holdout_all": held[~overlap[held]],
            "train": train[feasible[train]], "train_all": train[~overlap[train]],
            "paths": [str(p) for p in ([paths] if isinstance(paths, (str, Path)) else paths)]}


def main():
    from slide_rl.slide_env import SlideEnvCfg, SlidePropEnv
    from slide_rl.slide_teacher import plan_teacher_goals
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--count", type=int, default=65536)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--worlds", type=int, default=8192, help="Simulated worlds for the overlap check")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--no-collision-check", action="store_true", help="Plans without the approach / arm collision check")
    args = p.parse_args()
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        p.error("Set CUDA_VISIBLE_DEVICES externally")
    started = time.time()
    configs = sample_slide_configs(args.count, args.seed)
    env = SlidePropEnv(SlideEnvCfg(num_envs=args.worlds, seed=args.seed, physics_only=True), pool=None)
    overlap = overlap_at_reset(env, configs)
    print(f"[slide pool] {args.count} configurations, overlap {float(overlap.float().mean()):.3f} "
          f"({time.time() - started:.0f}s)", flush=True)
    goals = plan_teacher_goals(env, configs, seed=args.seed, frames=slide_frames,
                               accept=None if args.no_collision_check else collision_acceptor(env, configs))
    feasible = goals["ok"] & ~overlap
    cat = configs["category"]
    summary = {"count": args.count, "seed": args.seed, "overlap": float(overlap.float().mean()),
               "planned": float(goals["ok"].float().mean()), "feasible": float(feasible.float().mean()),
               "feasible_by_category": {name: float(feasible[cat == k].float().mean()) for k, name in enumerate(CATEGORY_NAMES)},
               "feasible_press": float(feasible[configs["press"]].float().mean()),
               "drawer_grasp_share": float(((goals["variant"] == 0) & feasible).float().sum() / feasible.float().sum().clamp_min(1)),
               "seconds": time.time() - started}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"format": "slide_pool_v1", "configs": {k: v.cpu() for k, v in configs.items()},
                "overlap": overlap.cpu(), "teacher_goals": {k: v.cpu() for k, v in goals.items()},
                "summary": summary}, args.out)
    args.out.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    env.close()


if __name__ == "__main__":
    main()
