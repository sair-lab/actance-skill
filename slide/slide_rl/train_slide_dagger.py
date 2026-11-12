"""Round DAgger for the generic 1-D slide policy (slide_rl/slide_env.py: procedural props, slide57 observation,
end-effector velocity actions).

Per round: every world runs whole episodes executed by the teacher with probability beta (drawn per episode) and by
the frozen student otherwise; every frame is labelled by the slide IK teacher (slide_rl/slide_teacher.py: pool
plans, a function of student-observable state; labels = its joint step as an end-effector twist) -> the round's frames join the aggregate -> offline regression (twist / null-space MSE + gripper sign,
stage-balanced over teacher phase x push-to-the-end flag, physically scaled input noise) -> closed-loop evaluation of
the deterministic student on held-out configurations; the next round collects with the round's best checkpoint.
Runs until converged: at least --min-rounds, then stops after --patience rounds without a new best held-out score
(success on the held-out teacher-feasible configurations), at most --rounds. Reward is never used.

Actor: fresh MLP (not residual: the actions are velocities) with a frozen observation normalizer set from the
round-1 teacher frames; the previous action (inputs 47-54) is masked here and unmasked (zero first-layer weights)
for PPO.

  CUDA_VISIBLE_DEVICES=0 python -m slide_rl.train_slide_dagger --pool artifacts/slide/pool_s1?.pt --release \
      --verify-suffix _verify_release --run-name x
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from slide_rl.actor import LAYOUT, StageSampler, atomic_save, create_actor, metrics, policy
from slide_rl.slide_env import OBS_DIM, PREV_ACTION, SlideEnvCfg, SlidePropEnv
from slide_rl.slide_pool import CATEGORY_NAMES, load_slide_pool
from slide_rl.slide_teacher import SlideTeacher
from slide_rl.slide_verify import run_episodes

ROOT = Path(__file__).resolve().parents[1]
# Physically sized input noise (x --observation-noise) for closed-loop robustness.
NOISE = ([.005] * 7 + [.03] * 7 + [.002, .01] + [.01] * 3            # q (normalized), qdot, width, width rate, TCP velocity
         + [.005] * 3 + [.01] * 9                                      # base: handle - TCP, approach, axis, bar
         + [.005] * 3 + [.01] * 9                                      # gripper frame
         + [.002, 0., 0., .005] + [0.] * 8 + [0., 0.])                 # s, s*, L, ds/dt, previous action, gripper state, press


@torch.no_grad()
def collect(env: SlidePropEnv, teacher: SlideTeacher, actor, beta: float, steps: int, seed: int) -> dict:
    """steps x num_envs frames; per-episode teacher execution with probability beta."""
    gen = torch.Generator(device=env.device).manual_seed(seed)
    obs = env.reset()
    n = env.num_envs
    by_teacher = torch.rand(n, generator=gen, device=env.device) < beta
    xs, ys, groups, episode = [], [], [], []
    episode_id = torch.arange(n, device=env.device)
    next_id = n
    done_count = ok_count = 0
    for _ in range(steps):
        label = teacher()
        student = policy(actor, obs["actor"]).nan_to_num(0.0).clamp(-1, 1)
        action = torch.where(by_teacher[:, None], label, student)
        xs.append(obs["actor"].cpu())
        ys.append(label.cpu())
        groups.append((teacher.phase + 5 * env.press.long()).to(torch.int8).cpu())
        episode.append(episode_id.cpu())
        obs, _, dones, extras = env.step(action)
        done = dones.bool()
        if bool(done.any()):
            done_count += int(done.sum())
            ok_count += int((done & extras["success"]).sum())
            k = int(done.sum())
            episode_id[done] = torch.arange(next_id, next_id + k, device=env.device)
            next_id += k
            by_teacher[done] = torch.rand(k, generator=gen, device=env.device) < beta
    x, y = torch.cat(xs), torch.cat(ys)
    finite = torch.isfinite(x).all(-1) & torch.isfinite(y).all(-1)
    return {"observations": x[finite], "actions": y[finite], "group": torch.cat(groups).long()[finite],
            "episode": torch.cat(episode)[finite], "dropped_nonfinite": int((~finite).sum()), "broken_worlds": env.broken_total,
            "success": ok_count / max(done_count, 1), "episodes": done_count}


@torch.no_grad()
def evaluate(env: SlidePropEnv, actor, ids: torch.Tensor, pool: dict) -> dict:
    """One deterministic episode per held-out configuration (home start; len(ids) == env.num_envs)."""
    out = run_episodes(env, lambda obs: policy(actor, obs["actor"]).nan_to_num(0.0).clamp(-1, 1), ids)
    o = {k: v.cpu() for k, v in out.items()}
    ok = o["success"] > 0.5
    feasible = pool["feasible"][ids]
    configs = pool["configs"]
    press, cat = configs["press"][ids].bool(), configs["category"][ids]
    rate = lambda x, m: float(x[m].float().mean()) if bool(m.any()) else None  # noqa: E731
    held = o["hold_steps"][feasible].sum().clamp_min(1)
    report = {"feasible": rate(ok, feasible), "all": float(ok.float().mean()),
              "grasped_feasible": rate(o["grasped"] > 0, feasible),
              "success_with_grasp_feasible": rate(ok & (o["grasped"] > 0), feasible),
              "time_s": float((o["steps"][ok & feasible] * env.step_dt).mean()) if bool((ok & feasible).any()) else None,
              "poke_feasible": rate(o["poke"] > 0, feasible), "collision_feasible": rate(o["collision"] > 0, feasible),
              "no_hold_cm_feasible": float(o["no_hold_cm"][feasible].mean()),
              "force_off_axis_n": float(o["f_off"][feasible].sum() / held), "force_axial_n": float(o["f_axial"][feasible].sum() / held),
              "hand_peak_mps_median": float(o["hand_peak"][feasible].median()),
              "overspeed_step_fraction": float(o["over_steps"][feasible].sum() / o["live_steps"][feasible].sum().clamp_min(1)),
              "press_feasible": rate(ok, feasible & press),
              **{f"{name}_feasible": rate(ok, feasible & (cat == k)) for k, name in enumerate(CATEGORY_NAMES)},
              "episodes": [int(feasible.sum()), len(ids)]}
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pool", type=Path, nargs="+", required=True)
    p.add_argument("--num-envs", type=int, default=8192, help="Collection worlds")
    p.add_argument("--collect-steps", type=int, default=400, help="Policy steps per round (20 s episodes, auto-reset)")
    p.add_argument("--rounds", type=int, default=20, help="Maximum rounds")
    p.add_argument("--min-rounds", type=int, default=6)
    p.add_argument("--patience", type=int, default=3,
                   help="Stop after this many rounds without a new best held-out score (converged)")
    p.add_argument("--teacher-probability-schedule", default="1.0,0.5,0.3,0.2")
    p.add_argument("--updates-per-round", type=int, default=10000)
    p.add_argument("--eval-every", type=int, default=2500)
    p.add_argument("--holdout", type=int, default=2048, help="Held-out configurations (all evaluated)")
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--observation-noise", type=float, default=0.3)
    p.add_argument("--normalizer-std-floor", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--hidden-dims", default="256,256,128", help="Actor MLP hidden layer sizes")
    p.add_argument("--release", action="store_true",
                   help="Success needs the gripper released after the goal (slide_env release_required); the teacher "
                        "then opens the gripper and backs off once the goal is latched")
    p.add_argument("--verify-suffix", default="_verify",
                   help="Teacher verification used to pick the configurations (_verify_release with --release)")
    p.add_argument("--run-name", default="slide_dagger")
    args = p.parse_args()
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        p.error("Set CUDA_VISIBLE_DEVICES externally")
    torch.manual_seed(args.seed)
    torch.set_num_threads(8)
    schedule = [float(v) for v in args.teacher_probability_schedule.split(",")]

    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    folder = ROOT / "logs/slide_dagger" / f"{stamp}_{args.run_name}"
    (folder / "params").mkdir(parents=True)
    for name in ("slide_rl", "sim", "scene"):
        shutil.copytree(ROOT / name, folder / "params" / name, ignore=shutil.ignore_patterns("__pycache__"))
    pool = load_slide_pool(args.pool, args.holdout, args.seed + 11, verified=True, verify_suffix=args.verify_suffix)
    manifest = {"algorithm": "slide_round_DAgger_offline_BC", "reward_used": False, "args": vars(args),
                "observation_dim": OBS_DIM, "observation_layout": LAYOUT, "action_mode": "ee", "mask_range": PREV_ACTION,
                "train_configs": len(pool["train"]), "holdout": len(pool["holdout"]),
                "holdout_feasible": len(pool["holdout_feasible"]), "rounds": []}

    def write_manifest():
        (folder / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n")
    write_manifest()

    hidden = tuple(int(v) for v in args.hidden_dims.split(","))
    actor = create_actor(True, OBS_DIM, mask_range=PREV_ACTION, hidden_dims=hidden).cuda().eval()
    manifest["hidden_dims"] = hidden

    def save_actor(path, round_id, update, report=None):
        atomic_save({"format": "slide_bc_actor_v1", "mask_previous_action": True, "mask_range": list(PREV_ACTION),
                     "observation_dim": OBS_DIM, "observation_layout": LAYOUT, "action_mode": "ee", "bar_axis_sign": "gripper",
                     "residual_action": False, "hidden_dims": list(hidden), "actor_state_dict": actor.state_dict(),
                     "round": round_id, "update": update, "evaluation": report, "algorithm": manifest["algorithm"]}, path)

    writer = SummaryWriter(str(folder))
    env = SlidePropEnv(SlideEnvCfg(num_envs=args.num_envs, seed=args.seed, release_required=args.release), pool)
    teacher = SlideTeacher(env)
    eval_ids = pool["holdout"]
    eval_env = SlidePropEnv(SlideEnvCfg(num_envs=len(eval_ids), seed=args.seed + 99, release_required=args.release), pool,
                            train_ids=eval_ids)
    noise = torch.tensor(NOISE, device="cuda:0") * args.observation_noise
    if len(noise) != OBS_DIM:
        raise RuntimeError("noise vector length")
    print(f"[Slide DAgger] log_dir={folder}\n[Slide DAgger] {env.num_envs} worlds; train configs {len(pool['train'])}; "
          f"held out {len(eval_ids)} ({len(pool['holdout_feasible'])} feasible)", flush=True)

    # One preallocated aggregate on the host (pages are committed only as rounds fill it: no per-round concatenation
    # with its doubled peak): ~0.85 GB per round at 8192 worlds x 400 steps.
    capacity = args.rounds * args.collect_steps * args.num_envs
    x = torch.empty((capacity, OBS_DIM))
    y = torch.empty((capacity, 8))
    group = torch.empty(capacity, dtype=torch.long)
    val = torch.empty(capacity, dtype=torch.bool)
    filled = 0
    best = [-1.0, None]
    since_best = 0
    try:
        for round_id in range(1, args.rounds + 1):
            round_dir = folder / f"round_{round_id:02d}"
            round_dir.mkdir()
            beta = schedule[min(round_id, len(schedule)) - 1]
            started = time.time()
            data = collect(env, teacher, actor, beta, args.collect_steps, args.seed + 1009 * round_id)
            print(f"[Round {round_id}] beta={beta} frames={len(data['observations'])} "
                  f"(dropped non-finite {data['dropped_nonfinite']}, broken worlds so far {data['broken_worlds']}) "
                  f"collection success={data['success']:.3f} ({data['episodes']}) {time.time() - started:.0f}s", flush=True)
            if round_id == 1:
                obs = data["observations"].cuda()
                with torch.no_grad():
                    norm = actor.obs_normalizer
                    norm._mean.copy_(obs.mean(0, keepdim=True))
                    norm._std.copy_(obs.std(0, keepdim=True).clamp_min(args.normalizer_std_floor))
                    norm._var.copy_(norm._std.square())
                manifest["normalizer"] = {"frames": len(obs), "mean": norm._mean.flatten().tolist(),
                                          "std": norm._std.flatten().tolist()}
                del obs
            data["validation"] = data["episode"] % 20 == 0          # whole episodes held out (1 in 20)
            k = len(data["observations"])
            x[filled:filled + k], y[filled:filled + k] = data["observations"], data["actions"]
            group[filled:filled + k], val[filled:filled + k] = data["group"], data["validation"]
            filled += k
            train_ids, val_ids = (~val[:filled]).nonzero().flatten(), val[:filled].nonzero().flatten()
            sampler = StageSampler(group, train_ids)
            probe = StageSampler(group, val_ids).sample(min(16384, len(val_ids)))
            probe_x, probe_y = x[probe].cuda(), y[probe].cuda()
            info = {"round": round_id, "beta": beta, "frames": len(data["observations"]),
                    "aggregate_frames": filled, "collection_success": data["success"], "fit": []}
            manifest["rounds"].append(info)
            write_manifest()
            del data
            frozen = {k: v.clone() for k, v in actor.obs_normalizer.state_dict().items()}
            optimizer = torch.optim.AdamW(actor.mlp.parameters(), lr=args.learning_rate, weight_decay=1e-5)
            round_best = [-1.0, None]
            for update in range(1, args.updates_per_round + 1):
                ids = sampler.sample(args.batch_size)
                bx, by = x[ids].cuda(non_blocking=True), y[ids].cuda(non_blocking=True)
                loss = metrics(policy(actor, bx + torch.randn_like(bx) * noise), by, 100.)["loss"]
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(actor.mlp.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                if update % args.eval_every == 0 or update == args.updates_per_round:
                    for k, v in frozen.items():
                        if not torch.equal(v, actor.obs_normalizer.state_dict()[k]):
                            raise RuntimeError("Observation normalizer changed")
                    with torch.no_grad():
                        val_metrics = {k: float(v) for k, v in metrics(policy(actor, probe_x), probe_y, 100.).items()}
                    report = evaluate(eval_env, actor, eval_ids, pool)
                    score = report["feasible"]
                    row = {"update": update, "score": score, **report, "val_loss": val_metrics["loss"],
                           "val_arm_mse": val_metrics["arm_mse"], "val_gripper_accuracy": val_metrics["gripper_accuracy"],
                           "train_loss": float(loss.detach())}
                    info["fit"].append(row)
                    path = round_dir / f"actor_{update:05d}.pt"
                    save_actor(path, round_id, update, row)
                    if score > round_best[0]:
                        round_best[:] = [score, path]
                    if score > best[0]:
                        best[:] = [score, path]
                        shutil.copyfile(path, folder / "actor_best.pt")
                        manifest["best"] = {"checkpoint": str(path), **row}
                    step = (round_id - 1) * args.updates_per_round + update
                    for key in ("score", "feasible", "all", "grasped_feasible", "poke_feasible", "collision_feasible",
                                "no_hold_cm_feasible", "force_off_axis_n", "val_loss", "time_s"):
                        if row[key] is not None:
                            writer.add_scalar(f"DAgger/{key}", row[key], step)
                    writer.flush()
                    write_manifest()
                    print(f"[Round {round_id} fit] update={update} feasible={report['feasible']:.3f} all={report['all']:.3f} "
                          f"grasped={report['grasped_feasible']:.3f} time={report['time_s']} poke={report['poke_feasible']:.3f} "
                          f"no_hold={report['no_hold_cm_feasible']:.2f}cm val_loss={val_metrics['loss']:.5f} "
                          f"grip_acc={val_metrics['gripper_accuracy']:.4f}", flush=True)
            actor.load_state_dict(torch.load(round_best[1], weights_only=True, map_location="cuda:0")["actor_state_dict"])
            info["collection_actor_next"] = str(round_best[1])
            info["round_best_score"] = round_best[0]
            since_best = 0 if round_best[1] == best[1] else since_best + 1
            info["rounds_since_best"] = since_best
            write_manifest()
            if round_id >= args.min_rounds and since_best >= args.patience:
                manifest["stop_reason"] = f"no new best score for {since_best} rounds"
                print(f"[Slide DAgger] converged: no new best for {since_best} rounds; best {best[0]:.3f}", flush=True)
                break
        manifest["status"] = "completed"
        write_manifest()
        print(f"[Slide DAgger] complete; best {best[1]} score {best[0]:.3f}", flush=True)
    finally:
        writer.close()
        env.close()
        eval_env.close()


if __name__ == "__main__":
    main()
