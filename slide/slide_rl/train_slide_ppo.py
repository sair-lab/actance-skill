"""Pink-noise PPO for the generic 1-D slide policy (slide_rl/slide_env.py: procedural props, slide57, end-effector
velocity actions), on one or several GPUs.

Starts from a slide DAgger actor (slide_rl/train_slide_dagger.py). The previous-action inputs (47-54), masked during
imitation, are unmasked here with zero first-layer weights, so the start policy is unchanged. Exploration: fixed std
(twist / null-space, gripper) with temporally correlated 1/f^beta noise per world and episode (beta 1 = pink). Loss:
PPO clip. Critic: MLP on the frozen-normalized actor input + 20 privileged values. Reward: the dense nonpositive cost
of slide_rl/slide_env.py + its costs: mechanism motion while not holding the handle (--no-hold-weight, per cm),
robot-prop contact before the grasp (--collision-weight), poking the face (--poke-weight), net force on the prop
perpendicular to the slide axis beyond --off-axis-free-n (--off-axis-weight, --off-axis-scale-n), and the speed limits
(--speed-weight; off by default).
--release: success needs the gripper released after the goal (+ --release-bonus once).
Success and the 20 s timeout end the return. No update or evaluation guards; checkpoints are chosen afterwards.

Training configurations (outside the held-out set): only those the teacher solves in an actual episode
(slide_rl/slide_verify.py). Physics divergence ends the episode with a one-time -500 (slide_rl/slide_env.py), not a
free reset.

Several GPUs (tools/run_slide_ppo_multi.sh): one process per GPU, each seeing ONE GPU
(CUDA_VISIBLE_DEVICES per process) with RANK / WORLD_SIZE / MASTER_ADDR / MASTER_PORT; each rank simulates
--num-envs / WORLD_SIZE worlds; minibatch gradients are averaged over the ranks and advantages normalized with
global statistics, so one update equals the single-GPU update on the whole batch. Rank 0 evaluates, checkpoints, logs.

  CUDA_VISIBLE_DEVICES=0 python -m slide_rl.train_slide_ppo --checkpoint <dagger actor_best.pt> --pool ... --run-name x
  ... --resume <run>/training_state_latest.pt   continues a run (the reward options may change)
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import time
from collections import deque
from datetime import datetime, timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn
from torch.distributions import Normal
from torch.utils.tensorboard import SummaryWriter
from tensordict import TensorDict

from slide_rl.actor import LAYOUT, atomic_save, colored_noise, compute_gae, create_actor, policy
from slide_rl.slide_env import CRITIC_DIM, OBS_DIM, PREV_ACTION, SlideEnvCfg, SlidePropEnv
from slide_rl.slide_pool import load_slide_pool
from slide_rl.train_slide_dagger import evaluate

ROOT = Path(__file__).resolve().parents[1]
ADV_CLIP = 10.0


def sync_grads(params, world):
    """Average the gradients over the ranks (no-op on one GPU)."""
    if world > 1:
        flat = torch.cat([q.grad.reshape(-1) for q in params])
        dist.all_reduce(flat)
        flat /= world
        offset = 0
        for q in params:
            q.grad.copy_(flat[offset:offset + q.numel()].view_as(q))
            offset += q.numel()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--resume", type=Path)
    p.add_argument("--pool", type=Path, nargs="+", required=True)
    p.add_argument("--holdout", type=int, default=2048)
    p.add_argument("--pool-seed", type=int, default=42, help="Must match the DAgger run's --seed (same held-out set)")
    p.add_argument("--num-envs", type=int, default=16384, help="Worlds in total (split over the ranks)")
    p.add_argument("--iterations", type=int, default=50000)
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--minibatches", type=int, default=16, help="Per rank (every rank runs the same number)")
    p.add_argument("--critic-warmup", type=int, default=50)
    p.add_argument("--actor-lr", type=float, default=1e-5)
    p.add_argument("--critic-lr", type=float, default=3e-4)
    p.add_argument("--arm-std", type=float, default=0.03, help="Std of the 7 twist / null-space actions")
    p.add_argument("--gripper-std", type=float, default=0.02)
    p.add_argument("--clip", type=float, default=0.05)
    p.add_argument("--colored-noise-beta", type=float, default=1.0)
    p.add_argument("--jerk-scale", type=float, default=0.005)
    p.add_argument("--no-hold-weight", type=float, default=5.0, help="Cost per cm the mechanism moves while not held")
    p.add_argument("--collision-weight", type=float, default=0.05)
    p.add_argument("--poke-weight", type=float, default=10.0)
    p.add_argument("--speed-weight", type=float, default=0.0)
    p.add_argument("--success-requires-grasp", action="store_true",
                   help="Without --release: success (which ends the episode) also needs the handle held at that step "
                        "(slide_env success_requires_grasp), so pushing the mechanism onto the goal does not count")
    p.add_argument("--release", action="store_true",
                   help="Success needs the gripper released after reaching the goal (slide_env release_required)")
    p.add_argument("--release-bonus", type=float, default=0.0, help="One-time reward at a released success")
    p.add_argument("--release-explore-std", type=float, default=0.0,
                   help="Gripper std while the mechanism rests near its target (|s* - s| < 1 cm, |ds/dt| < 2 cm/s); "
                        "0 = the plain --gripper-std. The gripper acts only through the sign of its command, so with the "
                        "small --gripper-std PPO sees the effect of opening only where the mean command is near 0")
    p.add_argument("--off-axis-weight", type=float, default=0.2,
                   help="Cost weight of the net robot force on the prop off the slide axis beyond --off-axis-free-n")
    p.add_argument("--off-axis-free-n", type=float, default=3.0)
    p.add_argument("--off-axis-pregrasp-weight", type=float, default=None,
                   help="Off-axis cost weight before the first grasp of the episode (default: --off-axis-weight)")
    p.add_argument("--off-axis-pregrasp-scale-n", type=float, default=10.0,
                   help="Off-axis force scale before the first grasp (with --off-axis-pregrasp-weight)")
    p.add_argument("--off-axis-scale-n", type=float, default=10.0,
                   help="Force scale of the off-axis cost: weight x min(((F - free) / scale)^2, 4)")
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--run-name", default="slide_ppo")
    args = p.parse_args()
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        p.error("Set CUDA_VISIBLE_DEVICES externally")
    if (args.checkpoint is None) == (args.resume is None):
        p.error("Pass exactly one of --checkpoint / --resume")
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if world_size > 1:
        dist.init_process_group("nccl", rank=rank, world_size=world_size, timeout=timedelta(hours=2),
                                device_id=torch.device("cuda:0"))
    lead = rank == 0
    if args.num_envs % world_size:
        p.error("--num-envs must be divisible by WORLD_SIZE")
    local_envs = args.num_envs // world_size
    torch.manual_seed(args.seed)
    torch.set_num_threads(8)

    resume = torch.load(args.resume, weights_only=True, map_location="cuda:0") if args.resume else None
    saved = resume if resume is not None else torch.load(args.checkpoint, weights_only=True, map_location="cuda:0")
    if saved.get("observation_layout") != LAYOUT:
        p.error(f"Expected a {LAYOUT} actor")
    state = dict(saved["actor_state_dict"])
    masked = bool(saved["mask_previous_action"])
    if resume is None and masked:
        a, b = PREV_ACTION
        state["mlp.0.weight"] = state["mlp.0.weight"].clone()
        state["mlp.0.weight"][:, a:b] = 0.0
        masked = False
    hidden = tuple(saved.get("hidden_dims") or (256, 256, 128))
    actor = create_actor(masked, OBS_DIM, mask_range=PREV_ACTION, hidden_dims=hidden).cuda().eval()
    actor.load_state_dict(state, strict=True)
    std = torch.tensor([args.arm_std] * 7 + [args.gripper_std], device="cuda:0")
    actor.distribution.std_param.data.copy_(std)
    actor.distribution.std_param.requires_grad_(False)
    reference = copy.deepcopy(actor).eval().requires_grad_(False)
    if resume is not None:
        reference.load_state_dict(resume["reference_state_dict"])
    critic = nn.Sequential(nn.Linear(CRITIC_DIM, 256), nn.ELU(), nn.Linear(256, 256), nn.ELU(),
                           nn.Linear(256, 128), nn.ELU(), nn.Linear(128, 1)).cuda()
    actor_opt = torch.optim.Adam(actor.mlp.parameters(), lr=args.actor_lr)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=args.critic_lr)
    start_iteration = 0
    if resume is not None:
        critic.load_state_dict(resume["critic"])
        actor_opt.load_state_dict(resume["actor_optimizer"])
        critic_opt.load_state_dict(resume["critic_optimizer"])
        for opt, lr in ((actor_opt, args.actor_lr), (critic_opt, args.critic_lr)):   # the command line wins
            for group in opt.param_groups:
                group["lr"] = lr
        start_iteration = int(resume["iteration"])
    if world_size > 1:                                               # identical start on every rank
        for q in list(critic.parameters()) + list(actor.mlp.parameters()):
            dist.broadcast(q.data, 0)

    pool = load_slide_pool(args.pool, args.holdout, args.pool_seed + 11, verified=True)
    train_ids = pool["train"]
    is_feasible = pool["feasible"]

    folder = None
    if lead:
        stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        folder = ROOT / "logs/slide_ppo" / f"{stamp}_{args.run_name}"
        (folder / "params").mkdir(parents=True)
        for name in ("slide_rl", "sim", "scene", "tools"):
            shutil.copytree(ROOT / name, folder / "params" / name, ignore=shutil.ignore_patterns("__pycache__"))
    manifest = {"algorithm": "PPO_clip_pink_noise", "args": vars(args), "status": "starting",
                "observation_layout": LAYOUT, "action_mode": "ee", "gpus": world_size, "worlds_per_gpu": local_envs,
                "mask_previous_action": masked, "resumed_from": str(args.resume) if args.resume else None,
                "start_iteration": start_iteration, "train_configs": len(pool["train"]),
                "gamma": .995, "lambda": .95}

    def write_manifest():
        if lead:
            (folder / "manifest.json").write_text(json.dumps(manifest, default=str, indent=2) + "\n")
    write_manifest()
    writer = SummaryWriter(str(folder)) if lead else None

    def checkpoint(iteration, report=None):
        return {"format": "slide_bc_actor_v1", "mask_previous_action": masked, "mask_range": list(PREV_ACTION),
                "observation_dim": OBS_DIM, "observation_layout": LAYOUT, "action_mode": "ee", "bar_axis_sign": "gripper",
                "residual_action": False, "hidden_dims": list(hidden), "actor_state_dict": actor.state_dict(),
                "iteration": iteration, "evaluation": report, "algorithm": manifest["algorithm"]}

    task_kw = dict(action_jerk_scale=args.jerk_scale, release_required=args.release, release_bonus=args.release_bonus,
                   success_requires_grasp=args.success_requires_grasp)
    env = SlidePropEnv(SlideEnvCfg(num_envs=local_envs, seed=args.seed + start_iteration + 100003 * rank, **task_kw),
                       pool, train_ids=train_ids,
                       no_hold_weight=args.no_hold_weight, collision_weight=args.collision_weight,
                       poke_weight=args.poke_weight, speed_weight=args.speed_weight, off_axis_weight=args.off_axis_weight,
                       off_axis_free_n=args.off_axis_free_n, off_axis_scale_n=args.off_axis_scale_n,
                       off_axis_pregrasp_weight=args.off_axis_pregrasp_weight,
                       off_axis_pregrasp_scale_n=args.off_axis_pregrasp_scale_n)
    eval_ids = pool["holdout"]
    eval_env = (SlidePropEnv(SlideEnvCfg(num_envs=len(eval_ids), seed=args.seed + 99, **task_kw),
                             pool, train_ids=eval_ids) if lead else None)
    if lead:
        print(f"[Slide PPO] log_dir={folder}\n[Slide PPO] {args.num_envs} worlds ({local_envs} x {world_size} GPU); std arm "
              f"{args.arm_std} pink beta {args.colored_noise_beta}; actor lr {args.actor_lr}; no-hold {args.no_hold_weight} "
              f"collision {args.collision_weight} poke {args.poke_weight} speed {args.speed_weight} off-axis {args.off_axis_weight} "
              f"(free {args.off_axis_free_n} N, scale {args.off_axis_scale_n} N; before the first grasp {args.off_axis_pregrasp_weight}, "
              f"scale {args.off_axis_pregrasp_scale_n} N); release {args.release}; "
              f"train configs {len(pool['train'])}", flush=True)

    def reduce_sum(values):
        t = torch.tensor(values, dtype=torch.float64, device="cuda:0")
        if world_size > 1:
            dist.all_reduce(t)
        return t.tolist()

    def action_std(x):
        """Per-sample std: the fixed std, with the gripper's set to --release-explore-std while the mechanism rests near
        its target (a function of the observation, so the old and new log probabilities use the same distribution)."""
        out = std.expand(len(x), -1)
        if args.release_explore_std > 0:
            near = ((x[:, 44] - x[:, 43]).abs() < 0.01) & (x[:, 46].abs() < 0.02)
            out = out.clone()
            out[:, 7] = torch.where(near, torch.full_like(out[:, 7], args.release_explore_std), out[:, 7])
        return out

    def critic_input(obs):
        with torch.no_grad():
            latent = reference.get_latent(TensorDict({"actor": obs["actor"]}, batch_size=[len(obs["actor"])]))
            return torch.cat((latent.clamp(-20, 20), obs["critic"][:, OBS_DIM:]), -1)

    best = [-1.0]
    try:
        def run_eval(iteration):
            report = evaluate(eval_env, actor, eval_ids, pool)
            report["score"] = report["feasible"]
            (folder / f"eval_{iteration:06d}.json").write_text(json.dumps(report, indent=2) + "\n")
            for key, value in report.items():
                if isinstance(value, float):
                    writer.add_scalar(f"Eval/{key}", value, iteration)
            atomic_save(checkpoint(iteration, report), folder / f"actor_{iteration:06d}.pt")
            if report["score"] > best[0]:
                best[0] = report["score"]
                atomic_save(checkpoint(iteration, report), folder / "actor_best.pt")
                manifest["best"] = {"iteration": iteration, **report}
            print(f"[Slide PPO EVAL] iteration={iteration} feasible={report['feasible']:.3f} all={report['all']:.3f} "
                  f"grasped={report['grasped_feasible']:.3f} success+grasp={report['success_with_grasp_feasible']:.3f} "
                  f"time={report['time_s']} poke={report['poke_feasible']:.3f} collision={report['collision_feasible']:.3f} "
                  f"no_hold={report['no_hold_cm_feasible']:.2f}cm off-axis={report['force_off_axis_n']:.1f}N "
                  f"hand_peak={report['hand_peak_mps_median']:.3f}m/s overspeed={report['overspeed_step_fraction']:.3f}", flush=True)
        if lead:
            run_eval(start_iteration)
        manifest["status"] = "training"
        write_manifest()
        obs = env.reset()
        t, n = args.steps, local_envs
        xs = torch.empty((t, n, OBS_DIM), device=env.device)
        cs = torch.empty((t, n, CRITIC_DIM), device=env.device)
        actions = torch.empty((t, n, 8), device=env.device)
        logprobs = torch.empty((t, n), device=env.device)
        values = torch.empty_like(logprobs)
        rewards = torch.empty_like(logprobs)
        dones = torch.empty((t, n), dtype=torch.bool, device=env.device)
        history = {k: deque(maxlen=4096) for k in ("success", "grasp_of_success", "reached")}
        normalizer_state = copy.deepcopy(actor.obs_normalizer.state_dict())
        noise_rng = torch.Generator(device=env.device).manual_seed(args.seed + 3 + start_iteration + 100003 * rank)
        horizon = env.max_episode_length
        noise_buf = colored_noise(args.colored_noise_beta, (n, 8), horizon, noise_rng, env.device)
        world = torch.arange(n, device=env.device)
        held_ever = torch.zeros(n, dtype=torch.bool, device=env.device)
        feasible_dev = is_feasible.to(env.device)
        stat_keys = ("collision", "poke", "no_hold_cm", "no_hold_cost", "collision_cost", "poke_cost", "speed_cost",
                     "holding", "force_off_axis_sum", "force_axial_sum", "off_axis_cost", "overspeed", "hand_speed")
        for iteration in range(start_iteration + 1, start_iteration + args.iterations + 1):
            started = time.monotonic()
            sums = {k: torch.zeros((), device=env.device) for k in stat_keys}
            finished = []
            with torch.no_grad():
                for step in range(t):
                    xs[step].copy_(obs["actor"])
                    ci = critic_input(obs)
                    cs[step].copy_(ci)
                    mean = policy(actor, obs["actor"])
                    step_idx = env.episode_length_buf.clamp(max=horizon - 1)
                    sd = action_std(obs["actor"])
                    action = (mean + sd * noise_buf[world, :, step_idx]).nan_to_num(0.0)
                    actions[step].copy_(action)
                    logprobs[step].copy_(Normal(mean, sd).log_prob(action).sum(-1))
                    values[step].copy_(critic(ci).squeeze(-1))
                    cid = env.episode_config_id.clone()
                    obs, reward, done, extras = env.step(action)
                    rewards[step].copy_(reward)
                    sums["collision"] += extras["collision"].float().mean()
                    sums["poke"] += extras["poke"].float().mean()
                    sums["no_hold_cm"] += extras["no_hold_cost"].mean()
                    sums["no_hold_cost"] += args.no_hold_weight * extras["no_hold_cost"].mean()
                    sums["collision_cost"] += args.collision_weight * extras["collision_cost"].mean()
                    sums["poke_cost"] += args.poke_weight * extras["poke_cost"].mean()
                    sums["speed_cost"] += env.speed_weight * extras["speed_cost"].mean()
                    sums["overspeed"] += (extras["speed_cost"] > 0).float().mean()
                    sums["hand_speed"] += extras["hand_speed"].mean()
                    sums["off_axis_cost"] += args.off_axis_weight * extras["off_axis_cost"].mean()
                    sums["holding"] += extras["holding"].float().mean()
                    sums["force_off_axis_sum"] += extras["force_off_axis"].mean()
                    sums["force_axial_sum"] += extras["force_axial"].mean()
                    d = done.bool()
                    held_ever |= extras["holding"] & ~d
                    dones[step].copy_(d)
                    if bool(d.any()):
                        finished.append((extras["success"][d], feasible_dev[cid[d]], held_ever[d], extras["goal_reached"][d]))
                        noise_buf[d] = colored_noise(args.colored_noise_beta, (int(d.sum()), 8), horizon, noise_rng, env.device)
                        held_ever[d] = False
                final_value = critic(critic_input(obs)).squeeze(-1)
                adv, ret = compute_gae(rewards, values, dones, final_value)
                a_sum, a_sq, a_n, bad = reduce_sum([float(adv.sum()), float(adv.square().sum()), float(adv.numel()),
                                                    float(not bool(torch.isfinite(rewards).all() & torch.isfinite(ret).all()))])
                a_mean = a_sum / max(a_n, 1.0)
                a_std = max((a_sq - a_n * a_mean ** 2) / max(a_n - 1, 1), 0.0) ** 0.5
                adv = ((adv - a_mean) / (a_std + 1e-8)).clamp(-ADV_CLIP, ADV_CLIP)
            if bad > 0:
                raise FloatingPointError("Non-finite rollout")
            for s, f, h, r in finished:
                s, f, h, r = s.cpu(), f.cpu(), h.cpu(), r.cpu()
                history["success"].extend(s[f].tolist())
                history["grasp_of_success"].extend(h[s].tolist())
                history["reached"].extend(r[f].tolist())
            collect_s = time.monotonic() - started
            flat_x, flat_c, flat_a = xs.flatten(0, 1), cs.flatten(0, 1), actions.flatten(0, 1)
            flat_log, flat_adv, flat_ret = logprobs.flatten(), adv.flatten(), ret.flatten()
            value_losses, actor_losses = [], []
            update_started = time.monotonic()
            train_actor = iteration > start_iteration + args.critic_warmup
            for _ in range(args.epochs):
                for ids in torch.randperm(len(flat_x), device=env.device).chunk(args.minibatches):
                    value_loss = (critic(flat_c[ids]).squeeze(-1) - flat_ret[ids]).square().mean()
                    critic_opt.zero_grad(set_to_none=True)
                    value_loss.backward()
                    sync_grads(list(critic.parameters()), world_size)
                    nn.utils.clip_grad_norm_(critic.parameters(), 1.)
                    critic_opt.step()
                    value_losses.append(float(value_loss.detach()))
                    if not train_actor:
                        continue
                    mean = policy(actor, flat_x[ids])
                    ratio = (Normal(mean, action_std(flat_x[ids])).log_prob(flat_a[ids]).sum(-1) - flat_log[ids]).exp()
                    surrogate = -torch.minimum(ratio * flat_adv[ids],
                                               ratio.clamp(1 - args.clip, 1 + args.clip) * flat_adv[ids]).mean()
                    loss = surrogate
                    actor_opt.zero_grad(set_to_none=True)
                    loss.backward()
                    sync_grads(list(actor.mlp.parameters()), world_size)
                    nn.utils.clip_grad_norm_(actor.mlp.parameters(), .5)
                    actor_opt.step()
                    actor_losses.append(float(loss.detach()))
            update_s = time.monotonic() - update_started
            for key, value in normalizer_state.items():
                if not torch.equal(value, actor.obs_normalizer.state_dict()[key]):
                    raise RuntimeError("Frozen actor normalizer changed")
            with torch.no_grad():
                explained = 1 - (flat_ret - critic(flat_c).squeeze(-1)).var() / flat_ret.var().clamp_min(1e-8)
            if world_size > 1 and iteration % args.eval_every == 0:          # the ranks must hold identical networks
                with torch.no_grad():
                    check = torch.stack([sum(q.double().sum() for q in actor.mlp.parameters()),
                                         sum(q.double().sum() for q in critic.parameters())])
                    hi, lo = check.clone(), check.clone()
                    dist.all_reduce(hi, op=dist.ReduceOp.MAX)
                    dist.all_reduce(lo, op=dist.ReduceOp.MIN)
                    if float((hi - lo).abs().max()) > 1e-6:
                        raise RuntimeError(f"ranks diverged: parameter checksums {lo.tolist()} .. {hi.tolist()}")
            hist = {k: (float(sum(v)), float(len(v))) for k, v in history.items()}
            totals = reduce_sum([float(sums[k]) / (t * world_size) for k in stat_keys]
                                + [x for k in history for x in hist[k]]
                                + [float(rewards.mean()) / world_size, float(explained) / world_size, float(env.broken_total)])
            stats = dict(zip(stat_keys, totals[:len(stat_keys)]))
            rest = totals[len(stat_keys):]
            rate = {}
            for i, k in enumerate(history):
                s, c = rest[2 * i], rest[2 * i + 1]
                rate[k] = s / c if c else None
            reward_mean, explained_mean, broken_total = rest[-3:]
            holding = max(stats["holding"], 1e-9)
            log = {"iteration": iteration, "value_loss": sum(value_losses) / len(value_losses),
                   "actor_loss": sum(actor_losses) / max(len(actor_losses), 1),
                   "explained_variance": explained_mean,
                   "collection_s": collect_s, "update_s": update_s, "nonfinite_resets_total": broken_total,
                   "success_last4096": rate["success"],
                   "grasp_share_of_successes": rate["grasp_of_success"], "goal_reached_feasible_last4096": rate["reached"],
                   "speed_weight": env.speed_weight,
                   "overspeed_step_fraction": stats["overspeed"],
                   "hand_speed_mps": stats["hand_speed"], "reward_step_mean": reward_mean,
                   "collision_step_fraction": stats["collision"], "poke_step_fraction": stats["poke"],
                   "no_hold_cm_step": stats["no_hold_cm"], "no_hold_cost_step": stats["no_hold_cost"],
                   "collision_cost_step": stats["collision_cost"], "poke_cost_step": stats["poke_cost"],
                   "speed_cost_step": stats["speed_cost"], "off_axis_cost_step": stats["off_axis_cost"],
                   "holding_step_fraction": stats["holding"],
                   "force_off_axis_n_holding": stats["force_off_axis_sum"] / holding,
                   "force_axial_n_holding": stats["force_axial_sum"] / holding}
            if lead:
                for key, value in log.items():
                    if value is not None:
                        writer.add_scalar("PPO/" + key, value, iteration)
                with (folder / "progress.jsonl").open("a") as f:
                    f.write(json.dumps(log) + "\n")
                if iteration == start_iteration + 1 or iteration % 10 == 0:
                    print(f"[Slide PPO] iteration={iteration}/{start_iteration + args.iterations} stochastic success "
                          f"{log['success_last4096']} "
                          f"grasp/success={log['grasp_share_of_successes']} reached={log['goal_reached_feasible_last4096']} "
                          f"overspeed={stats['overspeed']:.3f} hand={stats['hand_speed']:.3f}m/s w_speed={env.speed_weight:.3f} "
                          f"EV={explained_mean:.3f} "
                          f"collect={collect_s:.2f}s update={update_s:.2f}s", flush=True)
                    writer.flush()
            if iteration % args.eval_every == 0 or iteration == start_iteration + args.iterations:
                if lead:
                    run_eval(iteration)
                    atomic_save(checkpoint(iteration), folder / "actor_latest.pt")
                    atomic_save({**checkpoint(iteration), "actor_optimizer": actor_opt.state_dict(),
                                 "critic": critic.state_dict(), "critic_optimizer": critic_opt.state_dict(),
                                 "reference_state_dict": reference.state_dict()}, folder / "training_state_latest.pt")
                    manifest.update(last_iteration=iteration)
                    write_manifest()
                if world_size > 1:
                    dist.barrier()
        manifest["status"] = "completed"
        write_manifest()
        if lead:
            print(f"[Slide PPO] completed; best score {best[0]:.3f}; {folder}", flush=True)
    finally:
        if writer is not None:
            writer.close()
        env.close()
        if eval_env is not None:
            eval_env.close()
        if world_size > 1 and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
