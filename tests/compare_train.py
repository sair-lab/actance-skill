#!/usr/bin/env python
"""Compare two output folders of tests/run_train.sh (e.g. old vs new checkout, or two runs of the same checkout).

  python tests/compare_train.py <out A> <out B>

Every file present in A is compared with B: *.pt (torch.load, every tensor bit for bit, dicts / lists recursively),
*.json and *.jsonl (values; wall-clock times, file system paths and the argument lists excluded), other files byte for
byte (stdout logs are skipped). Prints one line per file and, for differing tensors, the largest absolute difference.
Exit code 0 when everything is identical.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import torch

IGNORED_KEYS = {"seconds", "collection_s", "update_s", "args", "wall_s", "time_s_wall"}


def is_path(value) -> bool:
    return isinstance(value, str) and "/" in value


def diff(a, b, where="") -> list[str]:
    """Differences between two loaded objects (empty when identical)."""
    if torch.is_tensor(a) or torch.is_tensor(b):
        if not (torch.is_tensor(a) and torch.is_tensor(b)):
            return [f"{where}: tensor vs {type(b).__name__}"]
        if a.shape != b.shape or a.dtype != b.dtype:
            return [f"{where}: shape / dtype {tuple(a.shape)} {a.dtype} vs {tuple(b.shape)} {b.dtype}"]
        if torch.equal(a, b) or (a.is_floating_point() and torch.equal(a.isnan(), b.isnan())
                                 and torch.equal(a.nan_to_num(), b.nan_to_num())):
            return []
        if a.is_floating_point():
            d = (a.double() - b.double()).abs().nan_to_num(float("inf"))
            return [f"{where}: max |diff| {float(d.max()):.3e} ({int((d > 0).sum())} of {d.numel()} values differ)"]
        return [f"{where}: {int((a != b).sum())} of {a.numel()} values differ"]
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b), key=str):
            if k in IGNORED_KEYS:
                continue
            if k not in a or k not in b:
                out.append(f"{where}.{k}: only in {'A' if k in a else 'B'}")
                continue
            out += diff(a[k], b[k], f"{where}.{k}")
        return out
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return [f"{where}: length {len(a)} vs {len(b)}"]
        out = []
        for i, (x, y) in enumerate(zip(a, b)):
            out += diff(x, y, f"{where}[{i}]")
        return out
    if is_path(a) and is_path(b):
        return []
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return []
    return [] if a == b else [f"{where}: {a!r} vs {b!r}"]


def load(path: Path):
    if path.suffix == ".pt":
        return torch.load(path, weights_only=False, map_location="cpu")
    if path.suffix == ".json":
        return json.loads(path.read_text())
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return path.read_bytes()


def main() -> None:
    a_root, b_root = Path(sys.argv[1]), Path(sys.argv[2])
    same = True
    for a in sorted(p for p in a_root.rglob("*") if p.is_file()):
        rel = a.relative_to(a_root)
        if rel.parts[0] == "logs" or a.suffix in (".log", ".tmp"):
            continue
        b = b_root / rel
        if not b.exists():
            print(f"{rel}: missing in B")
            same = False
            continue
        problems = diff(load(a), load(b), "")
        if problems:
            same = False
            print(f"{rel}: DIFFERS ({len(problems)} entries)")
            for line in problems[:8]:
                print(f"    {line}")
        else:
            print(f"{rel}: identical")
    print("RESULT", "IDENTICAL" if same else "DIFFERENT")
    sys.exit(0 if same else 1)


if __name__ == "__main__":
    main()
