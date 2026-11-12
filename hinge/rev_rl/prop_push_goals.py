"""Teacher goals for the push-door variant of a prop pool (sim/prop_batch push: the panel swings away from its
handle face, q = -theta, the root shifted so that the grasp point at the start angle stays put): the IK teacher's
standoff joint goal re-planned with the push geometry (door turned by -start, hinge axis flipped) and checked in to
the grasp and along the (push) arc, for the pool's feasible configurations. Writes <pool stem>_push.pt = the pool +
teacher_goals keys q_push / flip_push / ok_push (PropHingeEnv uses them for push episodes and only draws push
episodes where ok_push).

  CUDA_VISIBLE_DEVICES=0 python -m rev_rl.prop_push_goals --pool pool_prop_t0.pt
"""
from __future__ import annotations

import argparse
import os
import time

import torch

from rev_rl.prop_pool import ROOT, _rot, door_frame, plan_prop_goals


def push_frames(cfg: dict) -> dict:
    from rev_rl.common import quat_to_matrix
    local = door_frame(cfg)
    rot = quat_to_matrix(cfg["poses"][:, 3:7])
    mv = lambda r, x: torch.bmm(r, x.unsqueeze(-1)).squeeze(-1)  # noqa: E731
    h = local["handle"]
    shift = mv(rot, mv(_rot("z", cfg["start"]), h) - mv(_rot("z", -cfg["start"]), h))
    pos = cfg["poses"][:, :3] + shift
    door = rot @ _rot("z", -cfg["start"])
    return {"handle": pos + mv(door, h), "normal": mv(door, local["normal"]), "bar": mv(door, local["bar"]),
            "omega": -rot[:, :, 2], "anchor": pos + mv(rot, local["anchor"]), "radius": local["radius"]}


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pool", required=True)
    args = p.parse_args()
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        p.error("Set CUDA_VISIBLE_DEVICES externally")
    from rev_rl.common import PandaKinematics
    from rev_rl.hinge_teacher import TEACHER_STANDOFF_M
    from rev_rl.prop_env import PropHingeEnv, prop_pool_view
    pool = torch.load(ROOT / "artifacts/hinge" / args.pool, weights_only=False, map_location="cpu")
    dev = "cuda:0"
    ids = pool["feasible"].nonzero().flatten()
    cfg = {k: v[ids].to(dev) for k, v in pool["configs"].items()}
    cfg["tilt"] = pool["teacher_goals"]["tilt"][ids].to(dev).float()
    probe = {"configs": {k: v[:1] for k, v in pool["configs"].items()}, "teacher_goals": {k: v[:1] for k, v in pool["teacher_goals"].items()},
             "feasible": torch.ones(1, dtype=torch.bool), "overlap": torch.zeros(1, dtype=torch.bool)}
    env = PropHingeEnv(prop_pool_view(probe, 0, 0), 1, seed=1, init_q=pool["init_q"], check_ids=False)
    b = env.batch
    kin = PandaKinematics(b.model, b.base_id, b.eef_id, env._arm_low, env._arm_high, b.home[:7], env.device)
    init = b.init_qpos[:7].clone()
    t0 = time.time()
    goals = plan_prop_goals(kin, init, cfg, push_frames(cfg), TEACHER_STANDOFF_M)
    env.close()
    tg = pool["teacher_goals"]
    count = len(pool["feasible"])
    tg["q_push"] = tg["q"].clone()
    tg["flip_push"] = tg["flip"].clone()
    tg["ok_push"] = torch.zeros(count, dtype=torch.bool)
    tg["q_push"][ids], tg["flip_push"][ids], tg["ok_push"][ids] = goals["q"].cpu(), goals["flip"].cpu(), goals["ok"].cpu()
    out = ROOT / "artifacts/hinge" / args.pool.replace(".pt", "_push.pt")
    torch.save(pool, out)
    print(f"[push_goals] {len(ids)} feasible configurations planned in {time.time() - t0:.0f}s: push plan ok "
          f"{float(goals['ok'].float().mean()):.3f} -> {out.name}", flush=True)


if __name__ == "__main__":
    main()
