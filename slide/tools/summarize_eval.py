#!/usr/bin/env python
"""Summarise the sliding-skill evaluations (Fig. 3b, Fig. 3c, CALVIN) from their recordings.

  python tools/summarize_eval.py out/libero        # Fig. 3b: every episode.yaml below the directory
  python tools/summarize_eval.py out/calvin        # CALVIN sliding door
  python tools/summarize_eval.py out/frame_sweep   # Fig. 3c: the rows/*.jsonl written by axis_error_sweep.py

Force metric (the same for all three): the mean net contact force perpendicular to the true sliding axis over the
contact steps of the complete recording (release tail included), on the handle for the LIBERO drawer and on the whole
door (handle and panel) for CALVIN, as in Fig. 3; the reported value is its median over episodes (over the successful
episodes of each tilt for Fig. 3c). Needs only numpy and PyYAML.
"""
from __future__ import annotations

import json
import pathlib
import statistics
import sys

import numpy as np

CALVIN_AXIS = (1.0, 0.0, 0.0)  # CALVIN recordings: world x is the slide direction


def force_summary(episode_yaml: pathlib.Path) -> dict:
    """Perpendicular / axial net force over the contact steps of one recording (episode.yaml): on the handle, or on
    the whole door for CALVIN recordings (which also record door_wrench)."""
    import yaml

    ep = yaml.load(episode_yaml.read_text(), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
    tr = ep["trajectory"]
    body = "door" if "door_wrench" in tr else "handle"
    w = np.asarray(tr[f"{body}_wrench"], float)[:, :3]
    axis = np.asarray(ep["meta"]["frames"].get("open_direction_world", CALVIN_AXIS), float)
    along = w @ axis
    perp = np.linalg.norm(w - np.outer(along, axis), axis=1)
    contact = np.asarray(tr[f"{body}_contacts"]) > 0
    contact[0] = False  # row 0 is the state before the first action
    out = ep["outcome"]
    tail = {"final_opening_cm": round(out["final_opening_m"] * 100, 3)}
    if "libero_open" in out:
        tail["libero_open"] = out["libero_open"]
    if not contact.any():
        return {"fperp_mean": None, "fperp_peak": None, "falong_mean": None, "contact_steps": 0, **tail}
    return {"fperp_mean": float(perp[contact].mean()), "fperp_peak": float(perp[contact].max()),
            "falong_mean": float(np.abs(along[contact]).mean()), "contact_steps": int(contact.sum()), **tail}


def episode_success(episode_yaml: pathlib.Path) -> bool:
    import yaml

    ep = yaml.load(episode_yaml.read_text(), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
    return bool(ep["outcome"]["success"])


def summarize_episodes(root: pathlib.Path) -> None:
    rows = [(f.relative_to(root), {**force_summary(f), "success": episode_success(f)})
            for f in sorted(root.rglob("episode.yaml"))]
    for name, r in rows:
        f = "-" if r["fperp_mean"] is None else f"{r['fperp_mean']:.1f} N"
        print(f"  {str(name.parent):60s} success {r['success']!s:5s} perpendicular force {f}")
    forces = [r["fperp_mean"] for _, r in rows if r["fperp_mean"] is not None]
    med = f"{statistics.median(forces):.1f} N" if forces else "-"
    print(f"{root}: success {sum(r['success'] for _, r in rows)} / {len(rows)}; median perpendicular force {med}")


def summarize_sweep(root: pathlib.Path) -> None:
    rows = {}
    for f in sorted((root / "rows").glob("*.jsonl")):
        for line in f.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                rows[(r["delta"], r["k_index"], r["init"])] = r
    print(f"{root}: {len(rows)} episodes")
    for d in sorted({k[0] for k in rows}):
        rs = [r for k, r in rows.items() if k[0] == d]
        ok = [r for r in rs if r["success"]]
        f = [r["fperp_mean"] for r in ok if r["fperp_mean"] is not None]
        med = f"{statistics.median(f):.1f} N" if f else "-"
        print(f"  {d:4.0f} deg: {len(ok):3d} / {len(rs):3d} = {100 * len(ok) / len(rs):5.1f}% success; "
              f"median perpendicular force (successes) {med}")


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        p = pathlib.Path(arg)
        summarize_sweep(p) if (p / "rows").is_dir() else summarize_episodes(p)
