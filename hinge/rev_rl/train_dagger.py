"""Round DAgger for the hinge policy on procedural props (rev_rl/prop_env.py; pool: rev_rl/prop_pool.py).

Per round: every world runs whole episodes executed by the IK teacher with probability beta (drawn per episode) and
by the frozen student otherwise; every frame is labelled by the teacher (rev_rl/hinge_teacher.py, a function of
student-observable state) -> the round's frames join the aggregate -> offline regression (arm MSE + gripper sign,
balanced over prop group x teacher phase, physically scaled input noise) -> closed-loop evaluation of the
deterministic student on the held-out configurations (fixed evaluation physics); the next round collects with the
round's best checkpoint. Runs until converged: at least --min-rounds, then stops after --patience rounds without a new
best held-out score (success rate), at most --rounds. Reward is never used.

Worlds = --worlds-per-instance (one instance, "prop"); held-out = the first --holdout configurations of the pool's
permutation (feasible ones evaluated); start arm pose = the pool's unless --init-q; groups (sampling balance) = handle
pull / edge / handle push props x teacher phase.

Actor: fresh MLP with a frozen observation normalizer set from the round-1 teacher frames; the previous action
(inputs 47-54) is masked here and unmasked (zero first-layer weights) for PPO. --action-mode ee (the hinge skill):
end-effector velocity actions (rev_rl/ee_control.py), joint positions in limit units (--norm-q) and optionally the
finger-pad forces (--pad-obs); --action-mode joint: residual joint-target actor (layout hinge59).

  CUDA_VISIBLE_DEVICES=0 python -m rev_rl.train_dagger --prop-pool pool_prop_t0full_push.pt --action-mode ee \
      --pad-obs 0 --push-prob 0.5 --actance-dr --worlds-per-instance 16384 --run-name x   (tools/train_hinge_ee.sh)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import time
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from rev_rl.actor import atomic_save, create_actor, metrics, policy
from rev_rl.hinge_teacher import PoolTeacher
from rev_rl.prop_env import ACTANCE_DR, OBS_DIM, PREV_ACTION, PropHingeEnv, parse_init_q, prop_pool_view

ROOT = Path(__file__).resolve().parents[1]
LAYOUT = "hinge59"
# Physically sized input noise (x --observation-noise) for closed-loop robustness.
NOISE = ([.015] * 7 + [.03] * 7 + [.002, .01] + [.01] * 3            # q, qdot, width, width rate, TCP velocity
         + [.005] * 3 + [.01] * 9                                      # base: handle - TCP, approach, omega, bar
         + [.005] * 3 + [.01] * 9                                      # gripper frame
         + [.005, 0., 0., .02]                                         # theta, theta*, theta_max, dtheta/dt
         + [0.] * 8 + [0.]                                             # previous action, gripper state
         + [.005] * 3)                                                 # radius vector


class StageSampler:
    """Equal share per group (prop group x phase), shuffled queues cycled so rare groups repeat."""

    def __init__(self, groups: torch.Tensor, ids: torch.Tensor):
        self.groups = [ids[groups[ids] == g] for g in torch.unique(groups[ids]).tolist()]
        self.queues = [g[torch.randperm(len(g))] for g in self.groups]
        self.pos = [0] * len(self.groups)

    def sample(self, count: int) -> torch.Tensor:
        out = []
        for k, group in enumerate(self.groups):
            need = count // len(self.groups) + int(k < count % len(self.groups))
            while need:
                take = min(need, len(group) - self.pos[k])
                out.append(self.queues[k][self.pos[k]:self.pos[k] + take])
                self.pos[k] += take
                need -= take
                if self.pos[k] == len(group):
                    self.queues[k], self.pos[k] = group[torch.randperm(len(group))], 0
        ids = torch.cat(out)
        return ids[torch.randperm(len(ids))]


def sample_group(env) -> torch.Tensor:
    """Per-world group for balanced sampling: the prop mode (handle / edge), with push doors handle pull / edge / push."""
    mode = env.batch.w_mode
    if env.push_prob > 0:
        return mode + 2 * env.batch.w_push.long()
    return mode


@torch.no_grad()
def collect(env: PropHingeEnv, teacher: PoolTeacher, actor, beta: float, steps: int, seed: int, half: bool = False) -> dict:
    """steps x num_envs frames; per-episode teacher execution with probability beta.
    `half`: observations and labels kept as float16, groups as int16 (overflow -> inf -> dropped as non-finite)."""
    gen = torch.Generator(device=env.device).manual_seed(seed)
    obs = env.reset()
    n = env.num_envs
    by_teacher = torch.rand(n, generator=gen, device=env.device) < beta
    xs, ys, groups, episode = [], [], [], []
    episode_id = torch.arange(n, device=env.device)
    next_id = n
    done_count = torch.zeros(len(env.instances), device=env.device)
    success_count = torch.zeros_like(done_count)
    broken = 0
    for _ in range(steps):
        label = teacher()
        student = policy(actor, obs["actor"]).nan_to_num(0.0).clamp(-1, 1)
        action = torch.where(by_teacher[:, None], label, student)
        xs.append((obs["actor"].half() if half else obs["actor"]).cpu())
        ys.append((label.half() if half else label).cpu())
        groups.append((teacher.phase + 4 * sample_group(env)).to(torch.int16).cpu())
        episode.append(episode_id.cpu())
        obs, _, dones, extras = env.step(action)
        done = dones.bool()
        broken += int(extras["broken"].sum())
        if bool(done.any()):
            done_count.index_add_(0, env.instance_index[done], torch.ones(int(done.sum()), device=env.device))
            success_count.index_add_(0, env.instance_index[done & extras["success"]],
                                     torch.ones(int((done & extras["success"]).sum()), device=env.device))
            k = int(done.sum())
            episode_id[done] = torch.arange(next_id, next_id + k, device=env.device)
            next_id += k
            by_teacher[done] = torch.rand(k, generator=gen, device=env.device) < beta
    x, y = torch.cat(xs), torch.cat(ys)
    xs.clear(), ys.clear()
    finite = torch.isfinite(x).all(-1) & torch.isfinite(y).all(-1)
    keep = slice(None) if bool(finite.all()) else finite             # no copies when everything is finite
    rate = (success_count / done_count.clamp_min(1)).tolist()
    return {"observations": x[keep], "actions": y[keep], "group": (torch.cat(groups) if half else torch.cat(groups).long())[keep],
            "episode": torch.cat(episode)[keep], "episodes": next_id, "dropped_nonfinite": int((~finite).sum()),
            "broken_worlds": broken, "success": {k: (rate[i], int(done_count[i])) for i, k in enumerate(env.instances)}}


@torch.no_grad()
def evaluate(env: PropHingeEnv, actor, holdout: dict) -> dict:
    """One deterministic episode per held-out configuration (home start, fixed evaluation physics)."""
    obs = env.reset_to(holdout)
    opening = env.target > env.start                       # direction of each held-out episode (fixed at reset)
    extra_groups = env.eval_groups()                       # prop handle / edge (pull / push)
    near_closed = env.target < math.radians(5.0)          # targets close to fully closed (lids since the t0 pools)
    n = env.num_envs
    active = torch.ones(n, dtype=torch.bool, device=env.device)
    success, collided, poked = (torch.zeros_like(active) for _ in range(3))
    steps, over, live_steps = (torch.zeros(n, device=env.device) for _ in range(3))
    for k in range(env.max_episode_length):
        action = policy(actor, obs["actor"]).nan_to_num(0.0).clamp(-1, 1)
        obs, _, dones, extras = env.step(action)
        d = dones.bool()
        collided |= active & extras["collision"] & ~d
        poked |= active & extras["poke"] & ~d
        over += (active & (extras["speed_cost"] > 0)).float()
        live_steps += active.float()
        ended = active & d
        success |= ended & extras["success"]
        steps = torch.where(ended, torch.full_like(steps, k + 1), steps)
        active &= ~ended
        if not bool(active.any()):
            break
    report = {"per_instance": {}}
    for i, k in enumerate(env.instances):
        m = env.instance_index == i
        s = success[m]
        report["per_instance"][k] = {
            "success": float(s.float().mean()), "episodes": int(m.sum()),
            "time_s": float(steps[m][s].mean() * env.step_dt) if bool(s.any()) else None,
            "collision": float(collided[m].float().mean()), "poke": float(poked[m].float().mean()),
            "overspeed": float(over[m].sum() / live_steps[m].sum().clamp_min(1))}
        for name, dm in (("open", m & opening), ("close", m & ~opening), ("target_lt5", m & near_closed)):
            if bool(dm.any()):
                report["per_instance"][k][name] = {"success": float(success[dm].float().mean()), "episodes": int(dm.sum()),
                                                   "poke": float(poked[dm].float().mean())}
    for name, m in extra_groups.items():
        if bool(m.any()):
            report.setdefault("groups", {})[name] = {"success": float(success[m].float().mean()), "episodes": int(m.sum()),
                                                     "collision": float(collided[m].float().mean()), "poke": float(poked[m].float().mean())}
    per = report["per_instance"].values()
    report["score"] = sum(r["success"] for r in per) / len(env.instances)
    report["poke"] = sum(r["poke"] for r in per) / len(env.instances)
    report["collision"] = sum(r["collision"] for r in per) / len(env.instances)
    times = [r["time_s"] for r in per if r["time_s"] is not None]
    report["time_s"] = sum(times) / len(times) if times else None
    return report


def eval_worlds(pools: dict) -> tuple[dict, dict]:
    ids = {k: p["holdout"] for k, p in pools.items()}
    return ids, {k: len(v) for k, v in ids.items()}


def summary_line(report: dict) -> str:
    per = " ".join(f"{k}={r['success']:.2f}" for k, r in report["per_instance"].items())
    if report.get("groups"):
        per += " " + " ".join(f"{k}={r['success']:.2f}" for k, r in report["groups"].items())
    return (f"score={report['score']:.3f} poke={report['poke']:.3f} collision={report['collision']:.3f} "
            f"time={report['time_s']} | {per}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worlds-per-instance", type=int, default=512, help="Collection worlds per object instance")
    p.add_argument("--collect-steps", type=int, default=400, help="Policy steps per round (20 s episodes, auto-reset)")
    p.add_argument("--rounds", type=int, default=20)
    p.add_argument("--min-rounds", type=int, default=6)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--teacher-probability-schedule", default="1.0,0.5,0.3,0.2")
    p.add_argument("--updates-per-round", type=int, default=10000)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--holdout", type=int, default=256, help="Held-out configurations per instance (feasible ones evaluated)")
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--observation-noise", type=float, default=0.3)
    p.add_argument("--normalizer-std-floor", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--pad-encoding", choices=("clip", "tanh"), default="clip", help="Pad-force observation: "
                   "force / 20 N capped at 3 (clip) or tanh(force / 30 N)")
    p.add_argument("--compact-buffer", action="store_true", help="Aggregate stored as float16 in a preallocated "
                   "buffer (int32 sample ids): ~half the host memory, for 32 GB machines")
    p.add_argument("--nconmax", type=int, default=32, help="Contacts per world (measured peak ~11)")
    p.add_argument("--hidden", default="256-256-128", help="Actor MLP widths")
    p.add_argument("--actance-dr", action="store_true", help="Per-episode actance DR on the actor observation (training)")
    p.add_argument("--init-q", default="", help="Start arm pose, 7 comma-separated angles or 'gembench' (default: the "
                   "pool's)")
    p.add_argument("--prop-pool", required=True, help="Procedural props (artifacts/hinge/<file>, rev_rl/prop_pool.py)")
    p.add_argument("--push-prob", type=float, default=0.0, help="Push doors with this probability (pool with push "
                   "teacher goals, rev_rl/prop_push_goals: only where the push plan succeeded)")
    p.add_argument("--action-mode", choices=("joint", "ee"), default="joint", help="ee: end-effector velocity actions + "
                   "joint positions normalised to their limits + finger-pad forces (rev_rl/ee_control.py; layout ee61)")
    p.add_argument("--norm-q", choices=("auto", "0", "1"), default="auto", help="Joint positions in limit units "
                   "(auto: with --action-mode ee); for ablations")
    p.add_argument("--pad-obs", choices=("auto", "0", "1"), default="auto", help="Finger-pad forces in the observation "
                   "(auto: with --action-mode ee); for ablations")
    p.add_argument("--run-name", default="hinge_dagger")
    args = p.parse_args()
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        p.error("Set CUDA_VISIBLE_DEVICES externally")
    torch.manual_seed(args.seed)
    torch.set_num_threads(8)
    schedule = [float(v) for v in args.teacher_probability_schedule.split(",")]

    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    folder = ROOT / "logs/dagger" / f"{stamp}_{args.run_name}"
    (folder / "params").mkdir(parents=True)
    for name in ("rev_rl", "sim", "scene"):
        shutil.copytree(ROOT / name, folder / "params" / name, ignore=shutil.ignore_patterns("__pycache__"))
    directions = {}
    prop_pool = torch.load(ROOT / "artifacts/hinge" / args.prop_pool, weights_only=False, map_location="cpu")
    instances, pool_files = ["prop"], {"prop": args.prop_pool}
    pools = {"prop": prop_pool_view({**prop_pool, "path": args.prop_pool}, args.holdout, args.seed)}
    if not args.init_q:
        args.init_q = ",".join(str(v) for v in prop_pool["init_q"])
    holdout, eval_counts = eval_worlds(pools)
    manifest = {"algorithm": "hinge_round_DAgger_offline_BC", "reward_used": False, "args": vars(args),
                "observation_dim": OBS_DIM, "observation_layout": LAYOUT, "mask_range": PREV_ACTION,
                "train_configs": {k: len(p["train"]) for k, p in pools.items()}, "holdout_configs": eval_counts,
                "directions": directions, "actance_dr": args.actance_dr, "actance_dr_scale": dict(ACTANCE_DR),
                "pool_files": {k: pools[k]["path"] for k in instances}, "init_q": parse_init_q(args.init_q), "rounds": []}

    def write_manifest():
        (folder / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n")
    write_manifest()

    hidden = tuple(int(v) for v in args.hidden.split("-"))
    obs_dim, layout, masked, env_kw = OBS_DIM, LAYOUT, True, {}
    # the joint-action actor (hinge59); with the end-effector options below it is replaced, but its parameter draws
    # stay in the random stream (so runs keep their initialisation)
    actor = create_actor(True, OBS_DIM, PREV_ACTION, hidden).cuda().eval()
    if args.push_prob > 0:
        env_kw["push_prob"] = args.push_prob
    residual = True
    ee_act = args.action_mode == "ee"
    norm_q = ee_act if args.norm_q == "auto" else args.norm_q == "1"
    pad_obs = ee_act if args.pad_obs == "auto" else args.pad_obs == "1"
    if ee_act or norm_q or pad_obs:
        obs_dim, residual = OBS_DIM + 2 * int(pad_obs), not ee_act
        layout = "ee61" if (ee_act and norm_q and pad_obs) else f"abl_a{int(ee_act)}q{int(norm_q)}p{int(pad_obs)}"
        actor = create_actor(True, obs_dim, PREV_ACTION, hidden, residual=residual).cuda().eval()
        actor.q_limit_units = norm_q
        env_kw.update(ee_actions=ee_act, norm_q=norm_q, pad_obs=pad_obs, pad_encoding=args.pad_encoding)
        manifest["observation_dim"], manifest["observation_layout"] = obs_dim, layout
        manifest["action_mode"], manifest["norm_q"], manifest["pad_obs"] = args.action_mode, norm_q, pad_obs
        manifest["pad_encoding"] = args.pad_encoding
    def save_actor(path, round_id, update, report=None):
        atomic_save({"format": "revolute_actor_v1", "mask_previous_action": masked, "mask_range": list(PREV_ACTION),
                     "observation_dim": obs_dim, "observation_layout": layout, "action_mode": args.action_mode, "instances": instances, "hidden": list(hidden),
                     "directions": directions, "actance_dr": args.actance_dr, "pool_files": pool_files,
                     "init_q": parse_init_q(args.init_q), "pad_encoding": args.pad_encoding,
                     "actor_state_dict": actor.state_dict(), "round": round_id, "update": update, "evaluation": report,
                     "algorithm": manifest["algorithm"]}, path)

    writer = SummaryWriter(str(folder))
    init_q = parse_init_q(args.init_q)
    env = PropHingeEnv(pools["prop"], args.worlds_per_instance, seed=args.seed, nconmax=args.nconmax,
                       actance_dr=args.actance_dr, init_q=init_q, **env_kw)
    # held-out evaluation always on the true observation (DR off), as the external evaluation
    eval_env = PropHingeEnv(pools["prop"], eval_counts["prop"], seed=args.seed + 99, train_ids=pools["prop"]["holdout"],
                            nconmax=args.nconmax, init_q=init_q, **env_kw)
    teacher = PoolTeacher(env)
    base_noise = list(NOISE)
    if norm_q:                                            # joint positions in limit units (~0.015 rad)
        base_noise = [0.007] * 7 + base_noise[7:]
    if pad_obs:                                           # pad forces (/ 20 N)
        base_noise = base_noise + [0.05, 0.05]
    noise = torch.tensor(base_noise + [0.0] * (obs_dim - len(base_noise)), device="cuda:0") * args.observation_noise
    if len(noise) != obs_dim:
        raise RuntimeError("noise vector length")
    print(f"[DAgger] log_dir={folder}\n[DAgger] {env.num_envs} worlds ({args.worlds_per_instance} x {len(instances)}); "
          f"held-out {eval_counts}; train configs { {k: len(p['train']) for k, p in pools.items()} }; "
          f"directions {directions or 'both'}; actance DR {'on' if args.actance_dr else 'off'}", flush=True)

    x = y = group = val = None
    size = 0
    sampler = probe = None
    best = [-1.0, None]
    since_best = 0
    try:
        for round_id in range(1, args.rounds + 1):
            round_dir = folder / f"round_{round_id:02d}"
            round_dir.mkdir()
            beta = schedule[min(round_id, len(schedule)) - 1]
            started = time.time()
            sampler = probe = None
            data = collect(env, teacher, actor, beta, args.collect_steps, args.seed + 1009 * round_id, args.compact_buffer)
            rates = " ".join(f"{k}={v[0]:.2f}" for k, v in data["success"].items())
            print(f"[Round {round_id}] beta={beta} frames={len(data['observations'])} (dropped non-finite "
                  f"{data['dropped_nonfinite']}, broken {data['broken_worlds']}) {time.time() - started:.0f}s; "
                  f"collection success {rates}", flush=True)
            if round_id == 1:
                obs = data["observations"].cuda().float()
                with torch.no_grad():
                    norm = actor.obs_normalizer
                    norm._mean.copy_(obs.mean(0, keepdim=True))
                    norm._std.copy_(obs.std(0, keepdim=True).clamp_min(args.normalizer_std_floor))
                    norm._var.copy_(norm._std.square())
                manifest["normalizer"] = {"frames": len(obs), "mean": norm._mean.flatten().tolist(),
                                          "std": norm._std.flatten().tolist()}
                del obs
            data["validation"] = data["episode"] % 20 == 0          # whole episodes held out (1 in 20)
            if args.compact_buffer:
                if x is None:                # preallocated (pages committed as rounds fill it): no concatenation peaks
                    capacity = args.rounds * args.collect_steps * env.num_envs
                    x, y = (torch.empty(capacity, *data[k].shape[1:], dtype=data[k].dtype) for k in ("observations", "actions"))
                    group, val = torch.empty(capacity, dtype=torch.int16), torch.empty(capacity, dtype=torch.bool)
                n = len(data["observations"])
                for buf, key in ((x, "observations"), (y, "actions"), (group, "group"), (val, "validation")):
                    buf[size:size + n] = data[key]
                size += n
            elif x is None:
                x, y, group, val = data["observations"], data["actions"], data["group"], data["validation"]
            else:
                x = torch.cat((x, data["observations"]))
                y = torch.cat((y, data["actions"]))
                group = torch.cat((group, data["group"]))
                val = torch.cat((val, data["validation"]))
            if args.compact_buffer:
                train_ids, val_ids = (~val[:size]).nonzero().flatten().int(), val[:size].nonzero().flatten().int()
            else:
                train_ids, val_ids = (~val).nonzero().flatten(), val.nonzero().flatten()
            sampler = StageSampler(group, train_ids)
            probe = StageSampler(group, val_ids).sample(min(16384, len(val_ids)))
            probe_x, probe_y = x[probe].cuda().float(), y[probe].cuda().float()
            info = {"round": round_id, "beta": beta, "frames": len(data["observations"]), "aggregate_frames": size if args.compact_buffer else len(x),
                    "collection_success": data["success"], "fit": []}
            manifest["rounds"].append(info)
            write_manifest()
            del data
            frozen = {k: v.clone() for k, v in actor.obs_normalizer.state_dict().items()}
            optimizer = torch.optim.AdamW(actor.mlp.parameters(), lr=args.learning_rate, weight_decay=1e-5)
            round_best = [-1.0, None]
            for update in range(1, args.updates_per_round + 1):
                ids = sampler.sample(args.batch_size)
                bx, by = x[ids].cuda(non_blocking=True).float(), y[ids].cuda(non_blocking=True).float()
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
                    report = evaluate(eval_env, actor, holdout)
                    row = {"update": update, **report, "val_loss": val_metrics["loss"],
                           "val_arm_mse": val_metrics["arm_mse"], "val_gripper_accuracy": val_metrics["gripper_accuracy"],
                           "train_loss": float(loss.detach())}
                    info["fit"].append(row)
                    path = round_dir / f"actor_{update:05d}.pt"
                    save_actor(path, round_id, update, row)
                    if report["score"] > round_best[0]:
                        round_best[:] = [report["score"], path]
                    if report["score"] > best[0]:
                        best[:] = [report["score"], path]
                        shutil.copyfile(path, folder / "actor_best.pt")
                        manifest["best"] = {"checkpoint": str(path), **row}
                    step = (round_id - 1) * args.updates_per_round + update
                    for key in ("score", "poke", "collision", "time_s", "val_loss"):
                        if row[key] is not None:
                            writer.add_scalar(f"DAgger/{key}", row[key], step)
                    for k, r in report["per_instance"].items():
                        writer.add_scalar(f"DAgger_success/{k}", r["success"], step)
                    writer.flush()
                    write_manifest()
                    print(f"[Round {round_id} fit] update={update} {summary_line(report)} "
                          f"val_loss={val_metrics['loss']:.5f} grip_acc={val_metrics['gripper_accuracy']:.4f}", flush=True)
            actor.load_state_dict(torch.load(round_best[1], weights_only=True, map_location="cuda:0")["actor_state_dict"])
            info["collection_actor_next"] = str(round_best[1])
            info["round_best_score"] = round_best[0]
            since_best = 0 if round_best[1] == best[1] else since_best + 1
            info["rounds_since_best"] = since_best
            write_manifest()
            if round_id >= args.min_rounds and since_best >= args.patience:
                manifest["stop_reason"] = f"no new best score for {since_best} rounds"
                print(f"[DAgger] converged: no new best for {since_best} rounds; best {best[0]:.3f}", flush=True)
                break
        manifest["status"] = "completed"
        write_manifest()
        print(f"[DAgger] complete; best {best[1]} score {best[0]:.3f}", flush=True)
    finally:
        writer.close()
        env.close()
        eval_env.close()


if __name__ == "__main__":
    main()
