#!/usr/bin/env bash
# Equivalence tests of this checkout ("new") against a reference commit ("old", e.g. the state before a refactor).
#
#   OLD_COMMIT=1ed7ed9 HINGE_CK=checkpoints/hinge.pt SLIDE_CK=checkpoints/slide.pt \
#   LIBERO_PY=<python with LIBERO> CALVIN_PATH=<CALVIN checkout> CALVIN_PY=<python with eval/calvin/requirements.txt> \
#   GEMBENCH=<hinge/assets/gembench of an export> WORK=<scratch dir> CUDA_VISIBLE_DEVICES=0 bash tests/run_tests.sh [stages]
#
# stages (default all): eval train build
#   eval   CPU evaluations of both checkouts (tests/run_eval.py; GemBench 12 tasks x 20, LIBERO 10 initial states, the
#          20-degree frame sweep, CALVIN 10 starts), compared with tests/compare_eval.py: identical episodes, and the
#          expected values of these two checkpoints (the evaluations use the scripted release, --terminate, so the
#          reference commit must have it: f9e0f50 or later; for GemBench it must also simulate gravity and the RLBench
#          joint settings of hinge/gembench_eval/gembench_eval.py)
#   train  small GPU runs of every training stage (tests/run_train.sh): the old checkout twice (run-to-run
#          determinism), then the new one, compared with tests/compare_train.py
#   build  CALVIN scene conversion (tests/check_calvin_build.sh) and GemBench object rebuild (tests/check_gembench_export.sh)
# The old checkout is a git worktree of OLD_COMMIT under $WORK/old with links to this checkout's .venv, GemBench assets
# and converted CALVIN scene. EVAL_JOBS (default 4) simulator processes run at a time.
set -uo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
NEW=$PWD
: "${WORK:?}" "${OLD_COMMIT:?}" "${HINGE_CK:?}" "${SLIDE_CK:?}"
STAGES=${*:-eval train build}
JOBS=${EVAL_JOBS:-4}
PY=$NEW/.venv/bin/python
OLD=$WORK/old
mkdir -p "$WORK"
if [ ! -d "$OLD" ]; then
  git worktree add "$OLD" "$OLD_COMMIT"
  ln -s "$(readlink -f "$NEW/.venv")" "$OLD/.venv"
  mkdir -p "$OLD/hinge/assets"
  rm -f "$OLD/hinge/assets/gembench"   # commits before e8befb9 track a symlink here
  ln -s "$(readlink -f "$NEW/hinge/assets/gembench")" "$OLD/hinge/assets/gembench"
  for f in calvin_scene_D.xml meshes textures; do
    ln -s "$NEW/slide/assets/calvin_mujoco/$f" "$OLD/slide/assets/calvin_mujoco/$f"
  done
  # 5222fff's gembench_eval.py imports RevolutePolicy (used only by its own main, not by ee_gembench_eval.py) from a
  # tools/revolute_policy_standalone.py that the commit lacks: a stub lets the old harness load
  [ -f "$OLD/hinge/tools/revolute_policy_standalone.py" ] || printf 'class RevolutePolicy:\n    pass\n' \
      > "$OLD/hinge/tools/revolute_policy_standalone.py"
fi
status=0
for stage in $STAGES; do
  case $stage in
    eval)
      for kind in gembench libero frame calvin; do
        for v in old new; do
          repo=$OLD; [ $v = new ] && repo=$NEW
          "$PY" tests/run_eval.py $kind --repo "$repo" --out "$WORK/eval/$v" --hinge-checkpoint "$HINGE_CK" \
              --slide-checkpoint "$SLIDE_CK" --libero-python "${LIBERO_PY:-python}" --jobs "$JOBS" || status=1
        done
        "$PY" tests/compare_eval.py $kind "$WORK/eval/old" "$WORK/eval/new" || status=1
      done ;;
    train)
      for skill in slide hinge; do
        ck=$SLIDE_CK; [ $skill = hinge ] && ck=$HINGE_CK
        for v in old1 old2 new; do
          repo=$OLD; [ $v = new ] && repo=$NEW
          bash tests/run_train.sh "$repo" "$WORK/train/$v/$skill" $skill "$ck" || status=1
        done
        echo "== $skill: old vs old (determinism)"
        "$PY" tests/compare_train.py "$WORK/train/old1/$skill" "$WORK/train/old2/$skill"
        echo "== $skill: old vs new"
        "$PY" tests/compare_train.py "$WORK/train/old1/$skill" "$WORK/train/new/$skill" || status=1
      done ;;
    build)
      bash tests/check_calvin_build.sh "${CALVIN_PY:?}" "$OLD" "$NEW" "$NEW/slide/assets/calvin_mujoco" "$WORK/calvin_build" \
        || status=1
      bash tests/check_gembench_export.sh "$NEW" "${GEMBENCH:-$NEW/hinge/assets/gembench}" "$WORK/gembench_export" || status=1 ;;
    *) echo "unknown stage $stage" >&2; status=1 ;;
  esac
done
echo "run_tests: $([ $status = 0 ] && echo PASS || echo FAIL)"
exit $status
