#!/usr/bin/env python
"""Run the CPU evaluations of one checkout of this repository (for the old-vs-new equivalence tests).

  python tests/run_eval.py gembench --repo <checkout> --out <dir> --hinge-checkpoint <actor.pt>
  python tests/run_eval.py libero   --repo <checkout> --out <dir> --slide-checkpoint <actor.pt> --libero-python <python>
  python tests/run_eval.py frame    --repo <checkout> --out <dir> --slide-checkpoint <actor.pt> --libero-python <python>
  python tests/run_eval.py calvin   --repo <checkout> --out <dir> --slide-checkpoint <actor.pt>

Every job is one simulator process, run at most --jobs at a time, and a job starts only while at least
--min-free-gb of memory is available. The checkout needs <checkout>/.venv (the training environment), and for
gembench hinge/assets/gembench, for calvin slide/assets/calvin_mujoco (the converted scene). The commands are the
README's (GemBench, LIBERO drawer, orientation sweep, CALVIN door); outputs go to <out>/<kind>/.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

GEMBENCH_TASKS = ("close_microwave2 close_fridge2 close_laptop_lid2 open_door2 open_box2 open_microwave open_fridge "
                  "open_laptop_lid close_door close_box close_grill toilet_seat_up").split()
LIBERO_ARGS = ["--target-cm", "15", "--success-rule", "libero", "--release-tail-s", "5", "--release-quiet-s", "0.05",
               "--terminate"]   # the sliding skill ends at its goal; the scripted release lets go (tools/eval_slide.sh)


def available_gb() -> float:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 2 ** 20
    return 0.0


def run_jobs(jobs: list[tuple[list[str], Path, Path, dict]], max_jobs: int, min_free_gb: float) -> int:
    """jobs: (command, working directory, log file, extra environment). Returns the number of failed jobs."""
    running, failed = [], 0
    pending = list(jobs)
    while pending or running:
        for proc, log, cmd in list(running):
            if proc.poll() is not None:
                running.remove((proc, log, cmd))
                if proc.returncode != 0:
                    failed += 1
                    print(f"[run_eval] FAILED ({proc.returncode}): {' '.join(cmd)}\n  log: {log}", flush=True)
        if pending and len(running) < max_jobs and available_gb() >= min_free_gb:
            cmd, cwd, log, env = pending.pop(0)
            log.parent.mkdir(parents=True, exist_ok=True)
            with log.open("w") as f:
                proc = subprocess.Popen(cmd, cwd=cwd, stdout=f, stderr=subprocess.STDOUT, env={**os.environ, **env})
            running.append((proc, log, cmd))
            print(f"[run_eval] started: {' '.join(cmd)}", flush=True)
            time.sleep(2)
            continue
        time.sleep(1)
    return failed


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("kind", choices=("gembench", "libero", "frame", "calvin"))
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--hinge-checkpoint", type=Path)
    p.add_argument("--slide-checkpoint", type=Path)
    p.add_argument("--libero-python", type=Path, help="Python of the LIBERO environment")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--min-free-gb", type=float, default=12.0)
    p.add_argument("--frame-deltas", default="20")
    p.add_argument("--frame-inits", default="0-9")
    args = p.parse_args()
    repo, out = args.repo.resolve(), (args.out / args.kind).resolve()
    py = str(repo / ".venv/bin/python")
    gl = {"MUJOCO_GL": "egl"}
    jobs = []
    if args.kind == "gembench":
        for t in GEMBENCH_TASKS:
            jobs.append(([py, "ee_gembench_eval.py", "--checkpoint", str(args.hinge_checkpoint.resolve()),
                          "--out-dir", str(out / t), "--press-rule", "--tasks", t],
                         repo / "hinge/gembench_eval", out / "logs" / f"{t}.log", {}))
    elif args.kind == "libero":
        for i in range(10):
            jobs.append(([str(args.libero_python), "tools/libero_drawer_gui.py", "--headless", "--device", "cpu",
                          "--checkpoint", str(args.slide_checkpoint.resolve()), "--init-state", str(i), "--episodes", "1",
                          "--seed", "7", *LIBERO_ARGS, "--no-video", "--record-dir", str(out / f"i{i}")],
                         repo / "slide", out / "logs" / f"i{i}.log", gl))
    elif args.kind == "frame":
        shards = args.jobs
        for s in range(shards):
            jobs.append(([str(args.libero_python), "tools/axis_error_sweep.py", "--mode", "frame",
                          "--deltas", args.frame_deltas, "--inits", args.frame_inits,
                          "--checkpoint", str(args.slide_checkpoint.resolve()), *LIBERO_ARGS, "--out", str(out),
                          "--shard", str(s), "--num-shards", str(shards)],
                         repo / "slide", out / "logs" / f"shard{s}.log", gl))
    else:
        for t in ("left", "right"):
            for i in range(5):
                jobs.append(([py, "tools/calvin_slider_record.py", "--policy", "actance", "--device", "cpu",
                              "--checkpoint", str(args.slide_checkpoint.resolve()), "--task", f"move_slider_{t}",
                              "--init", str(i), "--release-quiet-s", "0.05", "--terminate", "--out", str(out)],
                             repo / "slide", out / "logs" / f"{t}{i}.log", gl))
    failed = run_jobs(jobs, args.jobs, args.min_free_gb)
    print(f"[run_eval] {args.kind}: {len(jobs) - failed}/{len(jobs)} jobs succeeded -> {out}", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
