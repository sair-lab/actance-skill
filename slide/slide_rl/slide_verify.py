"""Execute the slide IK teacher once on every planned configuration of a pool and record the outcome.

The pool's plan (slide_rl/slide_pool.py) only says the IK can reach and the approach is collision-free; the teacher
can still fail in physics (stalls under high friction, misses tight bars). Training sets must hold only configurations
the teacher actually solves: slide_rl/slide_pool.load_slide_pool reads <pool>_verify.pt next to each pool file and
narrows "feasible" to teacher_success == 1.

Writes <pool stem>_verify.pt: success (int8, -1 not tested (not planned or overlapping), 0 failed, 1 succeeded),
grasped (int8, the same coding), steps (int16, episode length of tested configurations).

  CUDA_VISIBLE_DEVICES=0 python -m slide_rl.slide_verify --pool artifacts/slide/pool_s11.pt [--worlds 8192]
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import torch


def verify_path(pool_path, suffix: str = "_verify") -> Path:
    """<pool stem><suffix>.pt: "_verify" (teacher without release), "_verify_release" (teacher with release)."""
    p = Path(pool_path)
    return p.with_name(p.stem + suffix + ".pt")


@torch.no_grad()
def run_episodes(env, act, config_ids: torch.Tensor) -> dict:
    """act(obs) -> actions; one episode per world (len(config_ids) == env.num_envs). Per world: success, steps,
    grasped (both pads on the bar with the gripper closed at some step), no-hold mechanism travel (cm), poke,
    collision, force along / off the slide axis summed over the holding steps, holding steps, peak hand speed,
    steps over the speed limits, live steps."""
    obs = env.reset_to(torch.arange(env.num_envs, device=env.device), config_ids)
    n = env.num_envs
    active = torch.ones(n, dtype=torch.bool, device=env.device)
    out = {k: torch.zeros(n, device=env.device) for k in ("success", "steps", "grasped", "no_hold_cm", "poke", "collision",
                                                         "f_axial", "f_off", "hold_steps", "hand_peak", "over_steps",
                                                         "live_steps")}
    for k in range(env.max_episode_length):
        obs, _, dones, x = env.step(act(obs))
        live = active & ~dones.bool()
        out["grasped"] = torch.maximum(out["grasped"], (live & x["holding"]).float())
        out["no_hold_cm"] += torch.where(active, x["no_hold_cost"], 0.0)
        out["poke"] = torch.maximum(out["poke"], (live & x["poke"]).float())
        out["collision"] = torch.maximum(out["collision"], (live & x["collision"]).float())
        h = (live & x["holding"]).float()
        out["hold_steps"] += h
        out["hand_peak"] = torch.where(live, torch.maximum(out["hand_peak"], x["hand_speed"]), out["hand_peak"])
        out["over_steps"] += (live & (x["speed_cost"] > 0)).float()
        out["live_steps"] += live.float()
        out["f_axial"] += h * x["force_axial"]
        out["f_off"] += h * x["force_off_axis"]
        ended = active & dones.bool()
        out["success"] = torch.where(ended, x["success"].float(), out["success"])
        out["steps"] = torch.where(ended, torch.full_like(out["steps"], k + 1), out["steps"])
        active &= ~ended
        if not bool(active.any()):
            break
    return out


def main():
    from slide_rl.slide_env import SlideEnvCfg, SlidePropEnv
    from slide_rl.slide_pool import load_slide_pool
    from slide_rl.slide_teacher import SlideTeacher
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pool", type=Path, required=True)
    p.add_argument("--worlds", type=int, default=8192)
    p.add_argument("--release", action="store_true", help="Teacher and success with the release after the goal")
    p.add_argument("--limit", type=int, default=0, help="Test only the first N planned configurations (0 = all)")
    p.add_argument("--out", type=Path, help="Output file (default <pool stem>_verify.pt, or _verify_release.pt with --release)")
    args = p.parse_args()
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        p.error("Set CUDA_VISIBLE_DEVICES externally")
    pool = load_slide_pool(args.pool, 0, 0, verified=False)
    count = len(pool["feasible"])
    todo = pool["feasible"].nonzero().flatten()
    if args.limit:
        todo = todo[:args.limit]
    out = {"success": torch.full((count,), -1, dtype=torch.int8), "grasped": torch.full((count,), -1, dtype=torch.int8),
           "steps": torch.zeros(count, dtype=torch.int16)}
    n = args.worlds
    env = SlidePropEnv(SlideEnvCfg(num_envs=n, seed=0, physics_only=True, release_required=args.release), pool, train_ids=todo[:n])
    teacher = SlideTeacher(env)
    started = time.time()
    for first in range(0, len(todo), n):
        ids = todo[first:first + n]
        k = len(ids)
        fill = ids[torch.arange(n) % k]
        res = run_episodes(env, lambda obs: teacher(), fill)
        out["success"][ids] = (res["success"][:k] > 0.5).to(torch.int8).cpu()
        out["grasped"][ids] = (res["grasped"][:k] > 0.5).to(torch.int8).cpu()
        out["steps"][ids] = res["steps"][:k].to(torch.int16).cpu()
        done = out["success"][todo[:first + k]]
        print(f"[verify] {first + k}/{len(todo)} planned configurations: teacher success {float((done == 1).float().mean()):.3f} "
              f"({time.time() - started:.0f}s)", flush=True)
    tested = out["success"] >= 0
    out["summary"] = {"configurations": count, "planned": int(tested.sum()),
                      "teacher_success": float((out["success"][tested] == 1).float().mean()),
                      "verified_fraction_of_pool": float((out["success"] == 1).float().mean())}
    path = args.out or verify_path(args.pool, "_verify_release" if args.release else "_verify")
    torch.save(out, path)
    print(f"[verify] wrote {path}: {out['summary']}", flush=True)
    env.close()


if __name__ == "__main__":
    main()
