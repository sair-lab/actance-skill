"""Policy inference worker for tools/libero_drawer_gui.py (runs in the training environment).

The LIBERO simulator lives in a different Python environment without rsl_rl, so the GUI starts this process and
exchanges pickled numpy arrays over stdin/stdout: request = slide57 observation (57,), response = clamped action (8,).
The first message is a metadata dict read from the checkpoint (a slide57 actor, slide_rl/actor.load_actor).

  ../.venv/bin/python tools/libero_policy_worker.py <ckpt> [--device cpu]
"""
import argparse
import os
import pickle
import sys
from pathlib import Path

# Keep stdout for the protocol; anything imported libraries print goes to stderr.
protocol_out = os.fdopen(os.dup(1), "wb")
os.dup2(2, 1)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from tensordict import TensorDict  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    sys.path.insert(0, str(ROOT))
    from slide_rl.actor import load_actor
    ck = torch.load(args.checkpoint, map_location=args.device, weights_only=True)
    dim = int(ck["observation_dim"])
    actor = load_actor(args.checkpoint, args.device)
    meta = {"observation_dim": dim, "observation_layout": ck["observation_layout"],
            "bar_axis_sign": ck.get("bar_axis_sign", "default_pose"), "action_mode": ck.get("action_mode", "joint"),
            "iteration": ck.get("iteration")}
    pickle.dump(meta, protocol_out, protocol=4)
    protocol_out.flush()
    stdin = sys.stdin.buffer
    with torch.no_grad():
        while True:
            try:
                obs = pickle.load(stdin)
            except EOFError:
                return
            x = torch.as_tensor(np.asarray(obs, dtype=np.float32), device=args.device).reshape(1, dim)
            action = actor(TensorDict({"actor": x}, batch_size=[1])).clamp(-1, 1)[0].cpu().numpy()
            pickle.dump(action, protocol_out, protocol=4)
            protocol_out.flush()


if __name__ == "__main__":
    main()
