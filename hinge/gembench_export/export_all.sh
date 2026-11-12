#!/usr/bin/env bash
# Export the 17 hinged GemBench tasks into hinge/assets/gembench/{export,objects} (the inputs of
# hinge/gembench_eval). Needs the GemBench environment (see export_scene.sh) for step 1 and the training environment
# (trimesh, scipy, Pillow) for step 2.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=$HERE/../assets/gembench
PY=${PY:-$HERE/../../.venv/bin/python}
TASKS="close_microwave close_fridge close_laptop_lid open_door open_box close_microwave2 close_fridge2 close_laptop_lid2
open_door2 open_box2 open_microwave open_fridge open_laptop_lid close_door close_box close_grill toilet_seat_up"
for t in $TASKS; do
  [ -f "$OUT/export/${t}_ep0/scene.json" ] || bash "$HERE/export_scene.sh" "$t+0" 0 "$OUT/export/${t}_ep0"
  (cd "$HERE" && "$PY" build_mjcf.py "$OUT/export/${t}_ep0" && "$PY" build_object_mjcf.py "$OUT/export/${t}_ep0" "$t")
done
