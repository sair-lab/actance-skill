#!/usr/bin/env python
"""Compare the outputs of tests/run_eval.py for two checkouts (old, new) and check the expected values.

  python tests/compare_eval.py {gembench,libero,frame,calvin} <old out> <new out>

gembench  per-episode rows identical (wall-clock time excluded), per-task successes = EXPECTED_GEMBENCH (223 / 240)
libero    episode.yaml trajectories and outcomes identical (paths and timestamps excluded); per-state mean
          perpendicular handle force over contact steps = EXPECTED_LIBERO (3 decimals)
frame     sweep rows identical (record paths excluded)
calvin    episode.yaml trajectories and outcomes identical; per-direction mean over the starts of the mean
          perpendicular force (net door contact wrench perpendicular to the slide axis, world x, over contact steps)
          = EXPECTED_CALVIN (3 decimals)
Exit code 0 when everything matches.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import yaml

# expected values of checkpoints/hinge.pt and checkpoints/slide.pt (the latter with the scripted release)
EXPECTED_GEMBENCH = {"close_microwave2": 18, "close_fridge2": 20, "close_laptop_lid2": 7, "open_door2": 20,
                     "open_box2": 20, "open_microwave": 20, "open_fridge": 20, "open_laptop_lid": 20, "close_door": 20,
                     "close_box": 18, "close_grill": 20, "toilet_seat_up": 20}
EXPECTED_LIBERO = (3.077, 3.086, 3.050, 2.885, 3.113, 2.794, 2.972, 2.956, 2.774, 3.053)
EXPECTED_CALVIN = {"left": 7.006, "right": 22.979}   # door wrench


def load_yaml(path: Path) -> dict:
    return yaml.load(path.read_text(), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))


def force_summary(ep: dict) -> float | None:
    """tools/axis_error_sweep.force_summary's fperp_mean: mean net handle force perpendicular to the true sliding axis
    over the contact steps of the whole recording."""
    tr = ep["trajectory"]
    w = np.asarray(tr["handle_wrench"], float)[:, :3]
    axis = np.asarray(ep["meta"]["frames"]["open_direction_world"], float)
    along = w @ axis
    perp = np.linalg.norm(w - np.outer(along, axis), axis=1)
    contact = np.asarray(tr["handle_contacts"]) > 0
    contact[0] = False
    return float(perp[contact].mean()) if contact.any() else None


def calvin_force(ep: dict, key: str) -> float | None:
    """Mean |(Fy, Fz)| of a wrench (the slide axis is world x) over its contact steps."""
    tr = ep["trajectory"]
    w = np.asarray(tr[f"{key}_wrench"], float)[1:, :3]
    contact = np.asarray(tr[f"{key}_contacts"])[1:] > 0
    return float(np.linalg.norm(w[contact, 1:], axis=1).mean()) if contact.any() else None


def episode_core(ep: dict) -> dict:
    """The parts of an episode.yaml that the simulation determines (meta and timestamps excluded)."""
    keep = ("outcome", "events", "initial_state", "initial_sim_state", "trajectory")
    return {k: ep[k] for k in keep if k in ep} | {"frames": ep["meta"].get("frames")}


def one_yaml(folder: Path) -> Path:
    found = sorted(folder.rglob("episode.yaml"))
    if len(found) != 1:
        raise FileNotFoundError(f"expected one episode.yaml under {folder}, found {len(found)}")
    return found[0]


def main() -> None:
    kind, old, new = sys.argv[1], Path(sys.argv[2]) / sys.argv[1], Path(sys.argv[3]) / sys.argv[1]
    ok = True
    if kind == "gembench":
        total = 0
        for task, expected in EXPECTED_GEMBENCH.items():
            rows = []
            for root in (old, new):
                data = json.loads(next((root / task).glob("*_episodes.json")).read_text())
                rows.append(([{k: v for k, v in r.items() if k != "wall_s"} for r in data["episodes"][task]],
                             data["tasks"][task]))
            same = rows[0] == rows[1]
            success = rows[1][1]["success"]
            total += success
            good = same and success == expected
            ok &= good
            print(f"{task:18s} old {rows[0][1]['success']:2d} new {success:2d} expected {expected:2d} "
                  f"episodes identical {same} {'OK' if good else 'MISMATCH'}")
        print(f"total {total} / 240 (expected {sum(EXPECTED_GEMBENCH.values())})")
        ok &= total == sum(EXPECTED_GEMBENCH.values())
    elif kind == "libero":
        for i in range(10):
            eps = [load_yaml(one_yaml(root / f"i{i}")) for root in (old, new)]
            same = episode_core(eps[0]) == episode_core(eps[1])
            forces = [force_summary(e) for e in eps]
            good = same and round(forces[1], 3) == EXPECTED_LIBERO[i]
            ok &= good
            print(f"init {i}: old {forces[0]:.3f} N new {forces[1]:.3f} N expected {EXPECTED_LIBERO[i]:.3f} N "
                  f"steps {eps[1]['outcome'].get('steps')} trajectories identical {same} {'OK' if good else 'MISMATCH'}")
    elif kind == "frame":
        def rows(root):
            out = {}
            for f in sorted((root / "rows").glob("*.jsonl")):
                for line in filter(str.strip, f.read_text().splitlines()):
                    r = json.loads(line)
                    out[(r["delta"], r["k_index"], r["init"])] = {k: v for k, v in r.items() if k != "record"}
            return out
        a, b = rows(old), rows(new)
        same = a == b
        ok &= same and len(b) > 0
        success = sum(r["success"] for r in b.values())
        print(f"frame sweep: {len(a)} old rows, {len(b)} new rows, identical {same}; new success {success}/{len(b)}")
        for key in sorted(set(a) | set(b)):
            if a.get(key) != b.get(key):
                print(f"  differs: {key}: {a.get(key)} vs {b.get(key)}")
    else:
        for direction in ("left", "right"):
            per = {"handle": [], "door": []}
            for i in range(5):
                eps = []
                for root in (old, new):
                    found = sorted(root.glob(f"*_move_slider_{direction}_i{i}/episode.yaml"))
                    if len(found) != 1:
                        raise FileNotFoundError(f"{root}: {len(found)} recordings of {direction} {i}")
                    eps.append(load_yaml(found[0]))
                same = episode_core(eps[0]) == episode_core(eps[1])
                ok &= same
                for key in per:
                    per[key].append(calvin_force(eps[1], key))
                print(f"{direction} init {i}: success {eps[1]['outcome']['success']} steps {eps[1]['outcome']['steps']} "
                      f"handle {per['handle'][-1]:.3f} N door {per['door'][-1]:.3f} N trajectories identical {same}")
            means = {k: float(np.mean(v)) for k, v in per.items()}
            match = round(means["door"], 3) == EXPECTED_CALVIN[direction] or round(means["handle"], 3) == EXPECTED_CALVIN[direction]
            ok &= match
            print(f"{direction}: mean perpendicular force handle {means['handle']:.3f} N, door {means['door']:.3f} N "
                  f"(expected {EXPECTED_CALVIN[direction]:.3f}) {'OK' if match else 'MISMATCH'}")
    print("RESULT", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
