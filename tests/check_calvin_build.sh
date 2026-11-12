#!/usr/bin/env bash
# Convert CALVIN's scene with slide/sim/calvin/build_calvin_mjcf.py of two checkouts in scratch copies and compare the
# outputs with each other and with a reference conversion (e.g. the repository's slide/assets/calvin_mujoco).
#   CALVIN_PATH=<CALVIN checkout> bash tests/check_calvin_build.sh <python with eval/calvin/requirements.txt> \
#       <old checkout> <new checkout> <reference calvin_mujoco dir> <scratch dir> [scene]
set -euo pipefail
PY=$1; OLD=$(readlink -f "$2"); NEW=$(readlink -f "$3"); REF=$(readlink -f "$4"); WORK=$(readlink -f -m "$5"); SCENE=${6:-D}
: "${CALVIN_PATH:?Set CALVIN_PATH to a CALVIN checkout}"
rm -rf "$WORK"
for v in old new; do
  src=$OLD; [ $v = new ] && src=$NEW
  mkdir -p "$WORK/$v/sim/calvin"
  cp "$src/slide/sim/calvin/build_calvin_mjcf.py" "$WORK/$v/sim/calvin/"
  (cd "$WORK/$v" && "$PY" sim/calvin/build_calvin_mjcf.py --scene "$SCENE" > "$WORK/$v.log" 2>&1)
done
status=0
for f in calvin_scene_$SCENE.xml meshes textures; do
  diff -r "$WORK/old/assets/calvin_mujoco/$f" "$WORK/new/assets/calvin_mujoco/$f" > /dev/null \
    && echo "$f: old = new" || { echo "$f: old and new DIFFER"; status=1; }
  diff -r "$REF/$f" "$WORK/new/assets/calvin_mujoco/$f" > /dev/null \
    && echo "$f: new = reference" || { echo "$f: new and reference DIFFER"; status=1; }
done
exit $status
