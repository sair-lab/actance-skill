#!/usr/bin/env bash
# Rebuild GemBench objects from their CoppeliaSim exports with hinge/gembench_export (step 2 of export_all.sh) in a
# scratch copy and compare them with reference objects (e.g. the ones the evaluation uses).
#   bash tests/check_gembench_export.sh <checkout> <gembench assets dir with export/ and objects/> <scratch dir> [tasks...]
# Default tasks: open_box2 open_door2. Exit code 0 when every rebuilt file equals the reference.
set -euo pipefail
REPO=$(readlink -f "$1"); REF=$(readlink -f "$2"); WORK=$(readlink -f -m "$3"); shift 3
TASKS=${*:-open_box2 open_door2}
PY=$REPO/.venv/bin/python
rm -rf "$WORK"; mkdir -p "$WORK/gembench_export" "$WORK/assets/gembench/export"
cp "$REPO"/hinge/gembench_export/*.py "$REPO"/hinge/gembench_export/*.json "$WORK/gembench_export/"
status=0
for t in $TASKS; do
  cp -r "$REF/export/${t}_ep0" "$WORK/assets/gembench/export/"
  rm -rf "$WORK/assets/gembench/export/${t}_ep0/mjcf"
  (cd "$WORK/gembench_export" && "$PY" build_mjcf.py "$WORK/assets/gembench/export/${t}_ep0" > /dev/null \
     && "$PY" build_object_mjcf.py "$WORK/assets/gembench/export/${t}_ep0" "$t" > /dev/null)
  # every file identical; in <task>.json the "mjcf" entry (the path the MJCF was written to) is excluded
  if diff -r -x "$t.json" "$REF/objects/$t" "$WORK/assets/gembench/objects/$t" > /dev/null && "$PY" - "$REF/objects/$t/$t.json" \
       "$WORK/assets/gembench/objects/$t/$t.json" <<'PYEOF'
import json, sys
a, b = (json.load(open(f)) for f in sys.argv[1:3])
a.pop("mjcf", None), b.pop("mjcf", None)
sys.exit(a != b)
PYEOF
  then
    echo "$t: rebuilt object identical"
  else
    echo "$t: rebuilt object DIFFERS"; status=1
  fi
  if [ -f "$REF/export/${t}_ep0/mjcf/scene.xml" ]; then
    cmp -s "$REF/export/${t}_ep0/mjcf/scene.xml" "$WORK/assets/gembench/export/${t}_ep0/mjcf/scene.xml" \
      && echo "$t: rebuilt scene.xml identical" || { echo "$t: rebuilt scene.xml DIFFERS"; status=1; }
  fi
done
exit $status
