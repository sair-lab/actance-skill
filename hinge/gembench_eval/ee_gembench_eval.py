"""Zero-shot GemBench evaluation of the hinge-rotation skill (an end-effector actor trained on procedural props,
e.g. checkpoints/hinge.pt) with the harness gembench_eval.py next to this file (GemBench hinged tasks
x 20 GemBench episodes, same scenes, starts, RLBench joint settings (door lock removed unless --door-lock), gravity,
theta* rule, RLBench JointCondition success, GemBench q0 start, ground-truth actance).

  <training venv python> ee_gembench_eval.py --checkpoint <actor.pt> --out-dir <dir> [--press-rule] [--tasks a,b]
      [--video] [--door-lock]
"""
import argparse
import json
from pathlib import Path

import torch
from torch import nn

import gembench_eval as H

NO_PAD_LAYOUTS = ("abl_a1q1p0", "ee59", "ee60p")


class EEPolicy(nn.Module):
    """The actor of an end-effector checkpoint (rev_rl/actor.py, residual=False) as a plain torch module: frozen
    normalizer (x - mean) / (std + 0.01) -> MLP (ELU), no posture term, deterministic mean; the press flag is appended
    when the actor observes it."""

    def __init__(self, checkpoint, device="cpu"):
        super().__init__()
        saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
        if saved.get("action_mode") != "ee":
            raise ValueError("expected an end-effector (action_mode 'ee') actor")
        state = saved["actor_state_dict"]
        self.observation_dim = int(saved["observation_dim"])
        self.pads = saved.get("observation_layout") not in NO_PAD_LAYOUTS
        self.pad_encoding = saved.get("pad_encoding", "clip")
        self.press_flag = self.observation_dim > 59 + 2 * self.pads
        self.masked = bool(saved["mask_previous_action"])
        self.mask_range = tuple(saved["mask_range"])
        dims = [self.observation_dim] + list(saved["hidden"]) + [8]
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(nn.ELU())
        self.mlp = nn.Sequential(*layers)
        self.mlp.load_state_dict({k[4:]: v for k, v in state.items() if k.startswith("mlp.")})
        self.register_buffer("mean", state["obs_normalizer._mean"].clone())
        self.register_buffer("std", state["obs_normalizer._std"].clone())
        self.info = {k: v for k, v in saved.items() if k != "actor_state_dict"}
        self.to(device).eval()

    @torch.no_grad()
    def forward(self, obs, press=None):
        if self.press_flag and obs.shape[-1] == self.observation_dim - 1:
            flag = torch.full(obs.shape[:-1], float(press or 0.0), dtype=obs.dtype)
            obs = torch.cat((obs, flag[..., None]), -1)
        x = (obs - self.mean) / (self.std + 0.01)
        if self.masked:
            a, b = self.mask_range
            x = torch.cat((x[..., :a], torch.zeros_like(x[..., a:b]), x[..., b:]), -1)
        return self.mlp(x).nan_to_num(0.0).clamp(-1.0, 1.0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--tasks", default=",".join(H.TASKS))
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--press-rule", action="store_true", help="press flag 1 for the harness's PRESS_TASKS, else 0")
    p.add_argument("--video", action="store_true",
                   help="save the first successful episode per task to <out-dir>/videos_ours/<task>.mp4")
    p.add_argument("--door-lock", action="store_true",
                   help="keep RLBench's door lock (open_door, open_door2: the handle must turn > 25 deg first)")
    p.add_argument("--video-tail-s", type=float, default=1.0, help="seconds filmed after success (video only)")
    a = p.parse_args()
    H.DOOR_LOCK = a.door_lock
    policy = EEPolicy(str(a.checkpoint))
    out = {"method": "hinge-rotation skill, end-effector policy (zero-shot, prop-trained), GemBench harness",
           "checkpoint": str(a.checkpoint), "checkpoint_iteration": policy.info.get("iteration"),
           "observation_layout": policy.info.get("observation_layout"), "pad_encoding": policy.pad_encoding,
           "pads": policy.pads, "press_rule": a.press_rule, "door_lock": a.door_lock, "actance_dr": False, "tasks": {}, "episodes": {}}
    for task in a.tasks.split(","):
        s, rows = H.run_task(task, policy, a.video, a.episodes, a.press_rule, a.out_dir, a.video_tail_s)
        s["press_flag"] = 1 if a.press_rule and task in H.PRESS_TASKS else 0
        out["tasks"][task], out["episodes"][task] = s, rows
        print(f"{task:18s} [{s['group']:14s}] {s['success']:2d}/{s['n']} grasp {s['grasp']:2d} collision {s['collision']:2d} "
              f"poke {s['poke']:2d} start_overlap {s['start_overlap']:2d}", flush=True)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    tag = "ours" if a.tasks == ",".join(H.TASKS) else "ours_" + a.tasks.replace(",", "+")
    (a.out_dir / f"{tag}_episodes.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
