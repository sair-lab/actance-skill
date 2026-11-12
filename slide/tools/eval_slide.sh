#!/usr/bin/env bash
# Evaluate a sliding checkpoint on the CPU, each evaluation followed by its summary (tools/summarize_eval.py):
#   libero  Fig. 3b: LIBERO-goal task 3 top drawer, 10 initial states, 15 cm opening, LIBERO's success rule (> 14 cm)
#   sweep   Fig. 3c: the drawer orientation observed by the skill tilted by 5-45 degrees in 16 directions (970 episodes)
#   calvin  CALVIN sliding door (scene D, converted with sim/calvin/build_calvin_mjcf.py), 5 starts per direction
#
# usage (from slide/):  bash tools/eval_slide.sh <checkpoint> <out-dir> [libero] [sweep] [calvin]   (default: all three)
#
# JOBS (default 8) simulator processes run at a time; each needs up to about 2 GB of memory. A LIBERO environment leaks
# about 30 MB per episode, so the sweep runs as JOBS shards, each a loop of short processes (20 episodes) that resume
# with --skip-done. LIBERO_CONFIG_PATH defaults to <repository>/.libero (written by eval/libero/setup_libero.py).
# TERMINATE (default 1): the skill ends at its goal and a scripted release opens the gripper and backs the hand off
# 5 cm (tools/actance_release.py, --terminate); the released checkpoint does not let go by itself. TERMINATE=0 lets the
# policy run on until it releases the handle, for a policy that lets go itself (train_slide.sh RELEASE=1).
set -uo pipefail
[ $# -ge 2 ] || { sed -n 2,16p "$0"; exit 1; }
CK=$(readlink -f "$1"); OUT=$(readlink -m "$2"); shift 2
STAGES=${*:-libero sweep calvin}
cd "$(dirname "$(readlink -f "$0")")/.."
[ -f "$CK" ] || { echo "no checkpoint $CK"; exit 1; }
JOBS=${JOBS:-8}; PY=${PY:-../.venv/bin/python}; LIBERO_PY=${LIBERO_PY:-../.venv-libero/bin/python}
END=""; [ "${TERMINATE:-1}" = 1 ] && END="--terminate"
export LIBERO_CONFIG_PATH=${LIBERO_CONFIG_PATH:-$(readlink -f ..)/.libero} MUJOCO_GL=${MUJOCO_GL:-egl}
mkdir -p "$OUT/logs"
run() {  # run "$@" in the background, at most JOBS at a time
  while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do wait -n; done
  "$@" &
}
summary() {
  $PY tools/summarize_eval.py "$OUT/$1" > "$OUT/summary_$1.txt" 2>&1
  tail -n "$2" "$OUT/summary_$1.txt"
}
for stage in $STAGES; do
  case $stage in
    libero)
      rm -rf "$OUT/libero"
      for i in 0 1 2 3 4 5 6 7 8 9; do
        run $LIBERO_PY tools/libero_drawer_gui.py --headless --device cpu --checkpoint "$CK" --init-state $i --episodes 1 \
            --seed 7 --target-cm 15 --success-rule libero --release-tail-s 5 --release-quiet-s 0.05 --no-video \
            --record-dir "$OUT/libero/i$i" $END > "$OUT/logs/libero_i$i.log" 2>&1
      done; wait
      summary libero 1 ;;
    sweep)
      shard() {
        while true; do
          $LIBERO_PY tools/axis_error_sweep.py --mode frame --deltas 0,5,10,15,20,30,45 --inits 0-9 --zero-inits 0-9 \
              --checkpoint "$CK" --target-cm 15 --success-rule libero --release-tail-s 5 --release-quiet-s 0.05 \
              --out "$OUT/frame_sweep" --shard $1 --num-shards $JOBS --skip-done --max-episodes 20 $END \
              >> "$OUT/logs/sweep_shard$1.log" 2>&1
          code=$?
          [ $code -eq 75 ] || { [ $code -eq 0 ] || echo "sweep shard $1 failed (exit $code), see $OUT/logs"; break; }
        done
      }
      for s in $(seq 0 $((JOBS - 1))); do shard $s & done; wait
      summary frame_sweep 9 ;;
    calvin)
      [ -f assets/calvin_mujoco/calvin_scene_D.xml ] \
          || { echo "CALVIN scene missing: run sim/calvin/build_calvin_mjcf.py first (see README)"; continue; }
      rm -rf "$OUT/calvin"
      for t in left right; do for i in 0 1 2 3 4; do
        run $PY tools/calvin_slider_record.py --policy actance --device cpu --checkpoint "$CK" --task move_slider_$t \
            --init $i --release-quiet-s 0.05 --out "$OUT/calvin" $END > "$OUT/logs/calvin_${t}_$i.log" 2>&1
      done; done; wait
      summary calvin 1 ;;
    *) echo "unknown evaluation $stage (libero, sweep, calvin)"; exit 1 ;;
  esac
done
