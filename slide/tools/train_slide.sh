#!/usr/bin/env bash
# Train the generic sliding skill from scratch:
#   1. four procedural pools (65,536 configurations each, seeds 11-14);
#   2. teacher verification of every planned configuration, without and with the release after the goal;
#   3. DAgger from the IK teacher, which pulls the handle to the goal and holds it at rest (trained on the
#      configurations the teacher solves; the best round is kept);
#   4. PPO stage 1 (ITERATIONS = 10,000, from the DAgger actor): success = the goal reached and held at rest with the
#      hand holding the handle (pushing it there with an open hand does not count); speed
#      limits (linear cost, weight 0.1), actor lr 1e-5, no-hold cost 5 per cm, off-axis force cost
#      0.2 x min(((F - 3 N) / 10 N)^2, 4) on the net force the robot applies perpendicular to the slide axis,
#      50-iteration critic warm-up (the train_slide_ppo.py defaults otherwise);
#   5. PPO stage 2 (FINE_TUNE = 3,000 more iterations, resumed from stage 1): the off-axis cost becomes
#      1.0 x min(((F - 3 N) / 3 N)^2, 4) from the first grasp of the episode on (the touch of the grasp itself is free),
#      which removes the constant side force stage 1 leaves while pulling and holding; 100-iteration critic warm-up.
# The skill ends at the goal and does not let go: the evaluation tools release the handle and back the hand off with
# --terminate (tools/actance_release.py). The released checkpoint is the last one of stage 2 (iteration 13,000).
#
# usage (from slide/):  [GPUS=0,1] [NUM_ENVS=32768] bash tools/train_slide.sh <run-name>
# NUM_ENVS (default 32768, as the released checkpoint on two 24 GB GPUs with GPUS=0,1; 12288 fits one 16 GB GPU) is split
# over the GPUs in GPUS (default 0). MINIBATCHES (default 8) is per GPU, so the number of PPO updates per iteration does
# not shrink with NUM_ENVS. DAGGER_ENVS (default 4096) collection worlds for DAgger, whose aggregate lives in host
# memory (4096 fits 32 GB).
# DAGGER_ACTOR=<actor_best.pt> skips steps 1-3; STAGE1_STATE=<training_state_latest.pt> skips steps 1-4.
# RELEASE=1: the earlier one-stage recipe in which the skill also lets go (DAgger and PPO with the release after the
# goal, +10 once released, gripper exploration std 0.3 near the goal, ITERATIONS default 25,000, no stage 2).
set -uo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
NAME=${1:-slide}; GPUS=${GPUS:-0}; NUM_ENVS=${NUM_ENVS:-32768}; MINIBATCHES=${MINIBATCHES:-8}; DAGGER_ENVS=${DAGGER_ENVS:-4096}
PORT=${PORT:-29561}; RELEASE=${RELEASE:-0}; FINE_TUNE=${FINE_TUNE:-3000}
if [ "$RELEASE" = 1 ]; then
  ITERATIONS=${ITERATIONS:-25000}; FINE_TUNE=0
  DAGGER_RELEASE="--release --verify-suffix _verify_release"
  PPO_RELEASE="--release --release-bonus 10 --release-explore-std 0.3"
else
  ITERATIONS=${ITERATIONS:-10000}
  DAGGER_RELEASE="--verify-suffix _verify"; PPO_RELEASE="--success-requires-grasp"
fi
PY=${PY:-../.venv/bin/python}; export PY
FIRST=${GPUS%%,*}
POOLS="artifacts/slide/pool_s11.pt artifacts/slide/pool_s12.pt artifacts/slide/pool_s13.pt artifacts/slide/pool_s14.pt"
ppo() {  # ppo <port> <train_slide_ppo.py options>
  local port=$1; shift
  GPUS=$GPUS PORT=$port bash tools/run_slide_ppo_multi.sh --pool $POOLS --num-envs $NUM_ENVS --minibatches $MINIBATCHES \
      --speed-weight 0.1 "$@"
}
mkdir -p artifacts/slide logs/train
if [ -z "${STAGE1_STATE:-}" ]; then
  if [ -z "${DAGGER_ACTOR:-}" ]; then
    for s in 11 12 13 14; do
      [ -f artifacts/slide/pool_s$s.pt ] || CUDA_VISIBLE_DEVICES=$FIRST $PY -m slide_rl.slide_pool --count 65536 \
          --worlds 8192 --seed $s --out artifacts/slide/pool_s$s.pt || exit 1
      [ -f artifacts/slide/pool_s${s}_verify.pt ] || CUDA_VISIBLE_DEVICES=$FIRST $PY -m slide_rl.slide_verify \
          --pool artifacts/slide/pool_s$s.pt --worlds 8192 || exit 1
      [ -f artifacts/slide/pool_s${s}_verify_release.pt ] || CUDA_VISIBLE_DEVICES=$FIRST $PY -m slide_rl.slide_verify \
          --pool artifacts/slide/pool_s$s.pt --worlds 8192 --release || exit 1
    done
    CUDA_VISIBLE_DEVICES=$FIRST PYTHONUNBUFFERED=1 $PY -u -m slide_rl.train_slide_dagger --pool $POOLS $DAGGER_RELEASE --num-envs $DAGGER_ENVS \
        --learning-rate 3e-4 --rounds 80 --min-rounds 30 --patience 10 \
        --run-name ${NAME}_dagger \
        > logs/train/${NAME}_dagger.log 2>&1 || { echo "DAgger failed, see logs/train/${NAME}_dagger.log"; exit 1; }
    d=$(grep -o "log_dir=[^ ]*" logs/train/${NAME}_dagger.log | head -1 | cut -d= -f2)
    [ -f "$d/actor_best.pt" ] || { echo "no DAgger actor in $d"; exit 1; }
    DAGGER_ACTOR=$d/actor_best.pt
  fi
  ppo $PORT --checkpoint "$DAGGER_ACTOR" --iterations $ITERATIONS --critic-warmup 50 $PPO_RELEASE \
      --run-name ${NAME}_ppo > logs/train/${NAME}_ppo.log 2>&1
  code=$?; echo "EXIT $code" >> logs/train/${NAME}_ppo.log
  [ $code -eq 0 ] || { echo "PPO stage 1 failed, see logs/train/${NAME}_ppo.log"; exit 1; }
  d=$(grep -o "log_dir=[^ ]*" logs/train/${NAME}_ppo.log | head -1 | cut -d= -f2)
  STAGE1_STATE=$d/training_state_latest.pt
fi
[ "$FINE_TUNE" -gt 0 ] || exit 0
[ -f "$STAGE1_STATE" ] || { echo "no stage-1 training state $STAGE1_STATE"; exit 1; }
ppo $((PORT + 1)) --resume "$STAGE1_STATE" --iterations $FINE_TUNE --critic-warmup 100 $PPO_RELEASE \
    --off-axis-weight 1.0 --off-axis-scale-n 3 --off-axis-pregrasp-weight 0 \
    --run-name ${NAME}_ft > logs/train/${NAME}_ft.log 2>&1
code=$?; echo "EXIT $code" >> logs/train/${NAME}_ft.log
exit $code
