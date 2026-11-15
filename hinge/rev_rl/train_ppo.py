"""Pink-noise PPO for the hinge policy on procedural props (rev_rl/prop_env.py; pool: rev_rl/prop_pool.py).

Starts from a hinge DAgger actor (rev_rl/train_dagger.py). The previous-action inputs (47-54), masked during
imitation, are unmasked here with zero first-layer weights, so the start policy is unchanged. Exploration: fixed
std (arm, gripper) with temporally correlated 1/f^beta noise per world and episode (beta 1 = pink). Loss: PPO
clip. Critic: MLP on the frozen-normalized actor
input + 17 privileged values. Reward: dense nonpositive costs + collision / poke / speed costs (rev_rl/prop_env.py);
success and the 20 s timeout end the return. No update or evaluation guards; checkpoints are chosen afterwards by
closed-loop evaluation on the held-out configurations.

Training configurations: those the IK teacher planned (--ppo-configs planned, as DAgger) or every configuration
without start overlap (all), outside the held-out set. --frontier-frac: learnability curriculum (rev_rl/prop_env.py
set_frontier). --press: the press-to-stop flag is observed (a DAgger actor is widened with zero weights for it) and
closing episodes of handle props become "close all the way" episodes with --press-prob.

  CUDA_VISIBLE_DEVICES=0 python -m rev_rl.train_ppo --checkpoint <dagger actor_best.pt> --prop-pool <pool> --run-name x
  ... --resume <run>/training_state_latest.pt   (same options) continues a run.

Several GPUs (tools/run_ppo_multi.sh): one process per GPU, each seeing ONE GPU (CUDA_VISIBLE_DEVICES set per
process) and RANK / WORLD_SIZE / MASTER_ADDR / MASTER_PORT in the environment. Each rank simulates
--worlds-per-instance / WORLD_SIZE worlds (same total); every minibatch gradient is averaged over the
ranks (all-reduce) and advantages are normalized with global statistics, so one update equals the single-GPU update
on the same total batch. Rank 0 alone evaluates, checkpoints and logs.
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

from rev_rl.actor import atomic_save, colored_noise, compute_gae, create_actor, critic_net, policy
from rev_rl.prop_env import (ACTANCE_DR, NO_PAD_LAYOUTS, OBS_DIM, PREV_ACTION, PRIVILEGED_DIM, PropHingeEnv, layout_of,
                             parse_init_q, prop_pool_view, widen_actor_state)
from rev_rl.train_dagger import eval_worlds, evaluate, summary_line

ROOT = Path(__file__).resolve().parents[1]


ADV_CLIP = 10.0          # normalized advantages are clipped to +-this (no single outlier dominates an update)


def _flat_all_reduce_mean(tensors, world):
    flat = torch.cat([t.reshape(-1) for t in tensors])
    dist.all_reduce(flat)
    flat /= world
    offset = 0
    for t in tensors:
        t.copy_(flat[offset:offset + t.numel()].view_as(t))
        offset += t.numel()


def sync_grads(params, world):
    """Average the gradients over the ranks (no-op on one GPU)."""
    if world > 1:
        _flat_all_reduce_mean([q.grad for q in params], world)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--resume", type=Path)
    p.add_argument("--holdout", type=int, default=256)
    p.add_argument("--pool-seed", type=int, default=42, help="Must match the DAgger run (same held-out sets)")
    p.add_argument("--worlds-per-instance", type=int, default=2731, help="Worlds in total (split over the ranks)")
    p.add_argument("--iterations", type=int, default=50000)
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--minibatches", type=int, default=8)
    p.add_argument("--critic-warmup", type=int, default=50)
    p.add_argument("--actor-lr", type=float, default=2e-6)
    p.add_argument("--critic-lr", type=float, default=3e-4)
    p.add_argument("--arm-std", type=float, default=0.01)
    p.add_argument("--gripper-std", type=float, default=0.02)
    p.add_argument("--clip", type=float, default=0.05)
    p.add_argument("--colored-noise-beta", type=float, default=1.0)
    p.add_argument("--jerk-scale", type=float, default=0.005)
    p.add_argument("--collision-weight", type=float, default=0.0)
    p.add_argument("--poke-weight", type=float, default=10.0)
    p.add_argument("--speed-weight", type=float, default=1.0)
    p.add_argument("--no-hold-weight", type=float, default=0.0,
                   help="Cost per cm of arc the object turns while the hand does not hold the handle")
    p.add_argument("--torque-weight", type=float, default=0.0,
                   help="Weight of the cost of the robot's torque on the object perpendicular to the hinge axis")
    p.add_argument("--torque-free-nm", type=float, default=1.0)
    p.add_argument("--torque-scale-nm", type=float, default=3.0)
    p.add_argument("--near-handle-slope", type=float, default=2.0)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--nconmax", type=int, default=32, help="Contacts per world (measured peak ~11)")
    p.add_argument("--actance-dr", action="store_true", help="Per-episode actance DR on the actor observation (training)")
    p.add_argument("--init-q", default="", help="Start arm pose, 7 comma-separated angles or 'gembench' (default: the "
                   "pool's)")
    p.add_argument("--ppo-configs", choices=("planned", "all"), default="planned",
                   help="Training configurations: 'planned' = the IK teacher planned them (as DAgger); 'all' = every "
                        "configuration without start overlap (PPO is free to go beyond the teacher)")
    p.add_argument("--press", action="store_true",
                   help="Press-to-stop: the observation + the press flag (last); closing episodes of handle props "
                        "become 'close all the way' episodes (flag 1, target 0, success past the stop) with --press-prob. "
                        "A checkpoint without the flag is widened (zero weights for it: unchanged start policy)")
    p.add_argument("--press-prob", type=float, default=0.5)
    p.add_argument("--press-margin-deg", type=float, default=0.1, help="Press success: true angle <= -this")
    p.add_argument("--prop-pool", required=True, help="Procedural props (artifacts/hinge/<file>, rev_rl/prop_pool.py): "
                   "--worlds-per-instance worlds, held-out = the first --holdout of the pool's permutation (seed "
                   "--pool-seed, as the DAgger run); press-to-stop on handle props only")
    p.add_argument("--frontier-frac", type=float, default=0.0,
                   help="Learnability curriculum: this fraction of new training episodes draws from every configuration "
                        "without start overlap with weight p(1-p) + --frontier-floor (p = the configuration's running "
                        "success rate); the rest stay uniform over --ppo-configs (0 = off)")
    p.add_argument("--frontier-ema", type=float, default=0.25, help="Running success rate: weight of each finished episode")
    p.add_argument("--frontier-floor", type=float, default=0.005)
    p.add_argument("--push-prob", type=float, default=0.0, help="Push doors (swing away from the handle face, like "
                   "GemBench door / door2) with this probability per training episode; evaluation: odd configuration ids")
    p.add_argument("--center-weight", type=float, default=0.0, help="Cost of holding the grip off its centre (TCP "
                   "offset along the bar beyond 1 cm, ((d - 1 cm) / 1 cm)^2 capped at 4, per step while both pads hold)")
    p.add_argument("--run-name", default="hinge_ppo")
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
    torch.manual_seed(args.seed)
    torch.set_num_threads(8)
    instances = ["prop"]
    local_worlds = -(-args.worlds_per_instance // world_size)      # on this rank (ceil)

    resume = torch.load(args.resume, weights_only=True, map_location="cuda:0") if args.resume else None
    saved = resume if resume is not None else torch.load(args.checkpoint, weights_only=True, map_location="cuda:0")
    saved_layout = saved.get("observation_layout")
    ee = saved.get("action_mode") == "ee" or saved_layout in ("ee61", "ee62p")      # end-effector velocity actions
    pads = ee and saved_layout not in NO_PAD_LAYOUTS                     # pad forces observed (ablation: not)
    pad_encoding = saved.get("pad_encoding", "clip")                       # clip (force / 20 N, <= 3) or tanh
    if saved_layout not in ("hinge59", "hinge60p", "ee61", "ee62p", *NO_PAD_LAYOUTS):
        p.error(f"Expected a hinge59 / hinge60p / end-effector actor, got {saved_layout}")
    if ee:                    # ee61 (+ press flag: ee62p); joint limits / pad forces in the state (no pads: ee59 / ee60p)
        obs_dim = OBS_DIM + 2 * pads + int(args.press or saved_layout in ("ee62p", "ee60p"))
    else:
        obs_dim = OBS_DIM + 1 if (args.press or saved_layout == "hinge60p") else OBS_DIM
    press_flag = (obs_dim > OBS_DIM + 2 * pads) if ee else (obs_dim > OBS_DIM)
    layout = (("ee62p" if press_flag else "ee61") if pads else ("ee60p" if press_flag else "ee59")) if ee else layout_of(obs_dim)
    if resume is not None and saved_layout != layout:
        p.error(f"--resume keeps the layout ({saved_layout}); pass --press exactly when it was a press run")
    press_instances = ["prop"] if press_flag else []
    state = widen_actor_state(dict(saved["actor_state_dict"]), obs_dim)
    masked = bool(saved["mask_previous_action"])
    if resume is None and masked:
        a, b = PREV_ACTION
        state["mlp.0.weight"] = state["mlp.0.weight"].clone()
        state["mlp.0.weight"][:, a:b] = 0.0
        masked = False
    hidden = tuple(saved.get("hidden", (256, 256, 128)))
    actor = create_actor(masked, obs_dim, PREV_ACTION, hidden, residual=not ee).cuda().eval()
    actor.load_state_dict(state, strict=True)
    std = torch.tensor([args.arm_std] * 7 + [args.gripper_std], device="cuda:0")
    actor.distribution.std_param.data.copy_(std)
    actor.distribution.std_param.requires_grad_(False)
    reference = copy.deepcopy(actor).eval().requires_grad_(False)
    if resume is not None:
        reference.load_state_dict(resume["reference_state_dict"])
    critic = critic_net(obs_dim + PRIVILEGED_DIM).cuda()
    actor_opt = torch.optim.Adam(actor.mlp.parameters(), lr=args.actor_lr)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=args.critic_lr)
    start_iteration = 0
    if resume is not None:
        critic.load_state_dict(resume["critic"])
        actor_opt.load_state_dict(resume["actor_optimizer"])
        critic_opt.load_state_dict(resume["critic_optimizer"])
        torch.set_rng_state(resume["torch_rng"].cpu())
        torch.cuda.set_rng_state(resume["cuda_rng"].cpu())
        start_iteration = int(resume["iteration"])
    if world_size > 1:                                               # identical start on every rank
        for t in list(critic.parameters()) + list(actor.mlp.parameters()):
            dist.broadcast(t.data, 0)

    directions = {}
    prop = torch.load(ROOT / "artifacts/hinge" / args.prop_pool, weights_only=False, map_location="cpu")
    pools, pool_files = {"prop": prop_pool_view({**prop, "path": args.prop_pool}, args.holdout, args.pool_seed)}, {"prop": args.prop_pool}
    if not args.init_q:
        args.init_q = ",".join(str(v) for v in prop["init_q"])
    del prop
    holdout, eval_counts = eval_worlds(pools)

    def make_env(env_pools, counts, seed, train_ids, **kw):
        kw.setdefault("approach_cmd_prob", 0.0)          # the observed approach: the door normal, never the command
        return PropHingeEnv(env_pools["prop"], counts["prop"], seed=seed, train_ids=train_ids["prop"], **kw)
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    folder = ROOT / "logs/ppo" / f"{stamp}_{args.run_name}"
    if lead:
        (folder / "params").mkdir(parents=True)
        for name in ("rev_rl", "sim", "scene"):
            shutil.copytree(ROOT / name, folder / "params" / name, ignore=shutil.ignore_patterns("__pycache__"))
    manifest = {"algorithm": "PPO_clip_pink_noise", "args": vars(args), "status": "starting",
                "mask_previous_action": masked, "resumed_from": str(args.resume) if args.resume else None,
                "start_iteration": start_iteration, "train_configs": {k: len(p["train"]) for k, p in pools.items()},
                "holdout_configs": eval_counts, "gamma": .995, "lambda": .95, "directions": directions,
                "actance_dr": args.actance_dr, "actance_dr_scale": dict(ACTANCE_DR), "init_q": parse_init_q(args.init_q),
                "ppo_configs": args.ppo_configs, "train_configs_used": {k: len(p["train_all" if args.ppo_configs == "all" else "train"]) for k, p in pools.items()},
                "frontier": {"frac": args.frontier_frac, "ema": args.frontier_ema, "floor": args.frontier_floor}
                if args.frontier_frac > 0 else None,
                "holdout_all_configs": {k: len(p["holdout_all"]) for k, p in pools.items()},
                "pool_files": {k: pools[k]["path"] for k in instances},
                "gpus": world_size, "worlds_per_instance_per_gpu": local_worlds, "observation_layout": layout,
                "press": {"prob": args.press_prob, "instances": press_instances, "margin_deg": args.press_margin_deg}
                if press_instances else None}

    def write_manifest():
        if lead:
            (folder / "manifest.json").write_text(json.dumps(manifest, default=str, indent=2) + "\n")
    write_manifest()
    writer = SummaryWriter(str(folder)) if lead else None

    def checkpoint(iteration, report=None):
        return {"format": "revolute_actor_v1", "mask_previous_action": masked, "mask_range": list(PREV_ACTION),
                "observation_dim": obs_dim, "observation_layout": layout, "action_mode": "ee" if ee else "joint",
                "instances": instances, "hidden": list(hidden),
                "directions": directions, "actance_dr": args.actance_dr, "pool_files": pool_files,
                "init_q": parse_init_q(args.init_q), "press": manifest["press"], "pad_encoding": pad_encoding,
                "actor_state_dict": actor.state_dict(), "iteration": iteration, "evaluation": report,
                "algorithm": manifest["algorithm"]}

    init_q = parse_init_q(args.init_q)
    press_kw = {"press_obs": press_flag, "press_instances": tuple(press_instances), "press_margin_deg": args.press_margin_deg,
                **({"ee_mode": True, "pad_obs": pads, "pad_encoding": pad_encoding} if ee else {}),
                **({"push_prob": args.push_prob} if args.push_prob > 0 else {})}
    train_key = "train_all" if args.ppo_configs == "all" else "train"
    env = make_env(pools, {k: local_worlds for k in instances}, args.seed + start_iteration + 100003 * rank,
                   {k: pools[k][train_key] for k in instances}, action_jerk_scale=args.jerk_scale,
                   collision_weight=args.collision_weight, poke_weight=args.poke_weight, speed_weight=args.speed_weight,
                   center_weight=args.center_weight, near_handle_slope=args.near_handle_slope,
                   no_hold_weight=args.no_hold_weight, torque_weight=args.torque_weight,
                   torque_free_nm=args.torque_free_nm, torque_scale_nm=args.torque_scale_nm, nconmax=args.nconmax, actance_dr=args.actance_dr, init_q=init_q,
                   **press_kw, press_prob=args.press_prob)
    # held-out evaluation always on the true observation (DR off), as the external evaluation (rank 0 only)
    holdout_all = {k: pools[k]["holdout_all"] for k in instances}
    # press-to-stop held-out set: the closing held-out configurations of handle props, all as press episodes
    holdout_press = {}
    for k in press_instances:
        if k in pools:
            h = pools[k]["holdout"]
            closing = pools[k]["configs"]["target"][h] < pools[k]["configs"]["start"][h]
            closing = closing & (pools[k]["configs"]["mode"][h] == 0)
            if bool(closing.any()):
                holdout_press[k] = h[closing]
    eval_env = eval_env_all = eval_env_press = None
    if lead:
        # the regular held-out sets run with the flag 0 (press_prob 0): the unchanged "reach theta* and settle" task
        eval_env = make_env(pools, eval_counts, args.seed + 99, {k: pools[k]["holdout"] for k in instances},
                            action_jerk_scale=args.jerk_scale, nconmax=args.nconmax, init_q=init_q, **press_kw)
        # second held-out set: every configuration without start overlap (incl. those the IK teacher could not plan)
        eval_env_all = make_env(pools, {k: len(v) for k, v in holdout_all.items()}, args.seed + 98, holdout_all,
                                action_jerk_scale=args.jerk_scale, nconmax=args.nconmax, init_q=init_q, **press_kw)
        if holdout_press:
            press_pools = {k: pools[k] for k in holdout_press}
            eval_env_press = make_env(press_pools, {k: len(v) for k, v in holdout_press.items()}, args.seed + 97,
                                      holdout_press, action_jerk_scale=args.jerk_scale, nconmax=args.nconmax,
                                      init_q=init_q, **press_kw, press_prob=1.0)
    if lead:
        print(f"[PPO] log_dir={folder}\n[PPO] {env.num_envs * world_size} worlds ({local_worlds} x {len(instances)} x {world_size} GPU); "
              f"std arm {args.arm_std} pink beta {args.colored_noise_beta}; poke {args.poke_weight} speed {args.speed_weight} "
              f"collision {args.collision_weight}; actance DR {'on' if args.actance_dr else 'off'}; directions {directions or 'both'}; "
              f"held-out {eval_counts}", flush=True)

    def reduce_sum(values):
        """Sum a list of scalars over the ranks."""
        t = torch.tensor(values, dtype=torch.float64, device=env.device)
        if world_size > 1:
            dist.all_reduce(t)
        return t.tolist()

    def barrier():
        if world_size > 1:
            dist.barrier()

    def critic_input(obs):
        with torch.no_grad():
            # the critic sees the TRUE observation (obs["critic"][:, :obs_dim]); with actance DR the actor's differs
            true = obs["critic"][:, :obs_dim]
            latent = reference.get_latent(TensorDict({"actor": true}, batch_size=[len(true)]))[:, :obs_dim]
            return torch.cat((latent.clamp(-20, 20), obs["critic"][:, obs_dim:]), -1)

    best = [-1.0]
    try:
        def run_eval(iteration):
            if not lead:
                barrier()
                return None
            report = evaluate(eval_env, actor, holdout)
            report["all_configs"] = report_all = evaluate(eval_env_all, actor, holdout_all)
            report_press = None
            if eval_env_press is not None:
                report["press"] = report_press = evaluate(eval_env_press, actor, holdout_press)
                writer.add_scalar("Eval_press/score", report_press["score"], iteration)
                for k, r in report_press["per_instance"].items():
                    writer.add_scalar(f"Eval_press_success/{k}", r["success"], iteration)
            # checkpoint choice: the mean of the regular and the press (press-to-stop) held-out scores
            parts = [r["score"] for r in (report, report_press) if r is not None]
            report["selection_score"] = sum(parts) / len(parts)
            (folder / f"eval_{iteration:06d}.json").write_text(json.dumps(report, indent=2) + "\n")
            for key in ("score", "poke", "collision"):
                writer.add_scalar(f"Eval_all/{key}", report_all[key], iteration)
            for key in ("score", "poke", "collision", "time_s"):
                if report[key] is not None:
                    writer.add_scalar(f"Eval/{key}", report[key], iteration)
            for k, r in report["per_instance"].items():
                writer.add_scalar(f"Eval_success/{k}", r["success"], iteration)
                writer.add_scalar(f"Eval_poke/{k}", r["poke"], iteration)
            atomic_save(checkpoint(iteration, report), folder / f"actor_{iteration:06d}.pt")
            if report["selection_score"] > best[0]:
                best[0] = report["selection_score"]
                atomic_save(checkpoint(iteration, report), folder / "actor_best.pt")
                manifest["best"] = {"iteration": iteration, **report}
            print(f"[PPO EVAL] iteration={iteration} {summary_line(report)}", flush=True)
            print(f"[PPO EVAL all-configs] iteration={iteration} {summary_line(report_all)}", flush=True)
            if report_press is not None:
                print(f"[PPO EVAL press] iteration={iteration} {summary_line(report_press)}", flush=True)
            barrier()
            return report
        run_eval(start_iteration)
        manifest["status"] = "training"
        write_manifest()
        obs = env.reset()
        t, n = args.steps, env.num_envs
        xs = torch.empty((t, n, obs_dim), device=env.device)
        cs = torch.empty((t, n, obs_dim + PRIVILEGED_DIM), device=env.device)
        actions = torch.empty((t, n, 8), device=env.device)
        logprobs = torch.empty((t, n), device=env.device)
        values = torch.empty_like(logprobs)
        rewards = torch.empty_like(logprobs)
        dones = torch.empty((t, n), dtype=torch.bool, device=env.device)
        valid = torch.ones((t, n), dtype=torch.bool, device=env.device)     # False: a stuck world's repeat divergence
        env.dump_dir = str(folder) if lead else None
        if args.frontier_frac > 0:
            env.set_frontier({k: pools[k]["train_all"] for k in instances}, args.frontier_frac, args.frontier_ema,
                             args.frontier_floor)
            if resume is not None and env.load_frontier_state(resume.get("frontier")) and lead:
                print("[PPO] frontier curriculum state restored", flush=True)
        history = deque(maxlen=8192)
        press_done, press_ok = [0.0], [0.0]
        broken_prev = [0.0]           # press-to-stop training episodes since the last log line
        normalizer_state = copy.deepcopy(actor.obs_normalizer.state_dict())
        noise_rng = torch.Generator(device=env.device).manual_seed(args.seed + 3 + start_iteration + 100003 * rank)
        horizon = env.max_episode_length
        noise_buf = colored_noise(args.colored_noise_beta, (n, 8), horizon, noise_rng, env.device)
        world = torch.arange(n, device=env.device)
        broken_total = 0
        for iteration in range(start_iteration + 1, start_iteration + args.iterations + 1):
            started = time.monotonic()
            sums = {k: torch.zeros((), device=env.device) for k in ("collision", "poke", "overspeed", "center_cost", "grip_offset_mm", "holding", "collision_cost",
                                                                     "poke_cost", "speed_cost")}
            finished = []
            with torch.no_grad():
                for step in range(t):
                    xs[step].copy_(obs["actor"])
                    ci = critic_input(obs)
                    cs[step].copy_(ci)
                    mean = policy(actor, obs["actor"])
                    step_idx = env.episode_length_buf.clamp(max=horizon - 1)
                    action = (mean + std * noise_buf[world, :, step_idx]).nan_to_num(0.0)
                    actions[step].copy_(action)
                    logprobs[step].copy_(Normal(mean, std).log_prob(action).sum(-1))
                    values[step].copy_(critic(ci).squeeze(-1))
                    obs, reward, done, extras = env.step(action)
                    broken_total += int(extras["broken"].sum())
                    rewards[step].copy_(reward)
                    sums["collision"] += extras["collision"].float().mean()
                    sums["poke"] += extras["poke"].float().mean()
                    sums["overspeed"] += (extras["speed_cost"] > 0).float().mean()
                    sums["collision_cost"] += args.collision_weight * extras["collision_cost"].mean()
                    sums["poke_cost"] += args.poke_weight * extras["poke_cost"].mean()
                    sums["speed_cost"] += args.speed_weight * extras["speed_cost"].mean()
                    sums["center_cost"] += args.center_weight * extras["center_cost"].mean()
                    sums["grip_offset_mm"] += 1000 * extras["grip_offset"].sum()
                    sums["holding"] += extras["holding"].float().sum()
                    d = done.bool()
                    dones[step].copy_(d)
                    valid[step].copy_(~extras["stuck"])
                    if bool(d.any()):
                        finished.append(extras["success"][d])
                        if press_flag:
                            pd = d & extras["press"]
                            press_done[0] += float(pd.sum())
                            press_ok[0] += float((pd & extras["success"]).sum())
                        noise_buf[d] = colored_noise(args.colored_noise_beta, (int(d.sum()), 8), horizon, noise_rng, env.device)
                final_value = critic(critic_input(obs)).squeeze(-1)
                adv, ret = compute_gae(rewards, values, dones, final_value)
                # global advantage statistics over all ranks (= the single-GPU normalization of the whole batch)
                # (stuck worlds' repeat divergences excluded: a fresh-looking start state with a -500 reward is not the
                # policy's doing and, as a 100-sigma outlier, would dominate the update)
                vf = valid.float()
                a_sum, a_sq, a_n, bad, n_stuck = reduce_sum([float((adv * vf).sum()), float((adv.square() * vf).sum()),
                                                             float(vf.sum()),
                                                             float(not bool(torch.isfinite(rewards).all() & torch.isfinite(ret).all())),
                                                             float((~valid).sum())])
                a_mean = a_sum / max(a_n, 1.0)
                a_std = max((a_sq - a_n * a_mean ** 2) / max(a_n - 1, 1), 0.0) ** 0.5
                adv = ((adv - a_mean) / (a_std + 1e-8)).clamp(-ADV_CLIP, ADV_CLIP)
            if bad > 0:
                raise FloatingPointError("Non-finite rollout")
            for s in finished:
                history.extend(s.cpu().tolist())
            collect_s = time.monotonic() - started
            flat_x, flat_c, flat_a = xs.flatten(0, 1), cs.flatten(0, 1), actions.flatten(0, 1)
            flat_log, flat_adv, flat_ret = logprobs.flatten(), adv.flatten(), ret.flatten()
            flat_w = valid.flatten().float()
            value_losses, actor_losses = [], []
            update_started = time.monotonic()
            # a fresh critic (--checkpoint) warms up from the first iteration; a resumed one (critic restored) only up
            # to --critic-warmup
            train_actor = iteration > (max(args.critic_warmup, start_iteration) if resume is not None
                                       else start_iteration + args.critic_warmup)
            for _ in range(args.epochs):
                for ids in torch.randperm(len(flat_x), device=env.device).chunk(args.minibatches):
                    w = flat_w[ids]
                    value_loss = ((critic(flat_c[ids]).squeeze(-1) - flat_ret[ids]).square() * w).sum() / w.sum().clamp_min(1.0)
                    critic_opt.zero_grad(set_to_none=True)
                    value_loss.backward()
                    sync_grads(list(critic.parameters()), world_size)
                    nn.utils.clip_grad_norm_(critic.parameters(), 1., error_if_nonfinite=True)
                    critic_opt.step()
                    value_losses.append(float(value_loss.detach()))
                    if not train_actor:
                        continue
                    mean = policy(actor, flat_x[ids])
                    ratio = (Normal(mean, std).log_prob(flat_a[ids]).sum(-1) - flat_log[ids]).exp()
                    loss = -(torch.minimum(ratio * flat_adv[ids], ratio.clamp(1 - args.clip, 1 + args.clip) * flat_adv[ids]) * w).sum() \
                        / w.sum().clamp_min(1.0)
                    actor_opt.zero_grad(set_to_none=True)
                    loss.backward()
                    sync_grads(list(actor.mlp.parameters()), world_size)
                    nn.utils.clip_grad_norm_(actor.mlp.parameters(), .5, error_if_nonfinite=True)
                    actor_opt.step()
                    actor_losses.append(float(loss.detach()))
            update_s = time.monotonic() - update_started
            for key, value in normalizer_state.items():
                if not torch.equal(value, actor.obs_normalizer.state_dict()[key]):
                    raise RuntimeError("Frozen actor normalizer changed")
            with torch.no_grad():
                explained = 1 - (flat_ret - critic(flat_c).squeeze(-1)).var() / flat_ret.var().clamp_min(1e-8)
            if world_size > 1 and iteration % args.eval_every == 0:         # the ranks must hold identical networks
                with torch.no_grad():
                    check = torch.stack([sum(q.double().sum() for q in actor.mlp.parameters()),
                                         sum(q.double().sum() for q in critic.parameters())])
                    hi, lo = check.clone(), check.clone()
                    dist.all_reduce(hi, op=dist.ReduceOp.MAX)
                    dist.all_reduce(lo, op=dist.ReduceOp.MIN)
                    if float((hi - lo).abs().max()) > 1e-9:
                        raise RuntimeError(f"ranks diverged: parameter checksums {lo.tolist()} .. {hi.tolist()}")
            keys = list(sums)
            totals = reduce_sum([float(sums[k]) / world_size for k in keys] + [float(sum(history)), len(history),
                                float(broken_total), float(rewards.mean()) / world_size, press_done[0], press_ok[0]])
            sums = dict(zip(keys, totals[:len(keys)]))
            h_sum, h_len, broken_all, reward_mean, p_done, p_ok = totals[len(keys):]
            broken_iter = broken_all - broken_prev[0]
            broken_prev[0] = broken_all
            press_done[0] = press_ok[0] = 0.0
            if not lead:
                if iteration % args.eval_every == 0 or iteration == start_iteration + args.iterations:
                    run_eval(iteration)
                continue
            log = {"iteration": iteration, "value_loss": sum(value_losses) / len(value_losses),
                   "actor_loss": sum(actor_losses) / max(len(actor_losses), 1),
                   "explained_variance": float(explained),
                   "collection_s": collect_s, "update_s": update_s, "nonfinite_resets_total": int(broken_all), "nonfinite_resets_iter": int(broken_iter),
                   "stuck_samples_iter": int(n_stuck),
                   "success_last8192": h_sum / h_len if h_len else None,
                   "reward_step_mean": reward_mean, "speed_weight": env.speed_weight,
                   "press_success_iter": p_ok / p_done if p_done else None, "press_episodes_iter": p_done,
                   **env.frontier_stats(),
                   "grip_offset_mm_holding": sums["grip_offset_mm"] / sums["holding"] if sums["holding"] else None,
                   **{f"{k}_step": float(v) / t for k, v in sums.items() if k not in ("grip_offset_mm", "holding")}}
            for key, value in log.items():
                if value is not None:
                    writer.add_scalar("PPO/" + key, value, iteration)
            with (folder / "progress.jsonl").open("a") as f:
                f.write(json.dumps(log) + "\n")
            if iteration == start_iteration + 1 or iteration % 10 == 0:
                print(f"[PPO] iteration={iteration}/{start_iteration + args.iterations} stochastic success="
                      f"{log['success_last8192']} EV={float(explained):.3f} collect={collect_s:.2f}s update={update_s:.2f}s "
                      f"diverged={int(broken_iter)} grip_offset={log['grip_offset_mm_holding'] or 0:.1f}mm",
                      flush=True)
                writer.flush()
            if iteration % args.eval_every == 0 or iteration == start_iteration + args.iterations:
                report = run_eval(iteration)
                atomic_save(checkpoint(iteration, report), folder / "actor_latest.pt")
                atomic_save({**checkpoint(iteration, report), "actor_optimizer": actor_opt.state_dict(),
                             "critic": critic.state_dict(), "critic_optimizer": critic_opt.state_dict(),
                             "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(),
                             "reference_state_dict": reference.state_dict(), "frontier": env.frontier_state()},
                            folder / "training_state_latest.pt")
                manifest.update(last_iteration=iteration)
                write_manifest()
        manifest["status"] = "completed"
        write_manifest()
        if lead:
            print(f"[PPO] completed; best score {best[0]:.3f}; {folder}", flush=True)
    finally:
        if writer is not None:
            writer.close()
        env.close()
        for e in (eval_env, eval_env_all, eval_env_press):
            if e is not None:
                e.close()
        if world_size > 1 and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
