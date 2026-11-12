#!/usr/bin/env bash
# Small training runs of one checkout of this repository (the training-equivalence tests): every stage of the
# training recipes (tools/train_slide.sh, hinge/tools/make_pool.sh + train_hinge_ee.sh) with tiny sizes and fixed seeds.
#   CUDA_VISIBLE_DEVICES=0 bash tests/run_train.sh <checkout> <out dir> slide <slide checkpoint (PPO start)>
#   CUDA_VISIBLE_DEVICES=0 bash tests/run_train.sh <checkout> <out dir> hinge <hinge checkpoint (PPO start)>
# The checkout needs <checkout>/.venv. Outputs (pools, verification files, run folders without the copied sources and
# TensorBoard files, stdout logs) are collected in <out dir>; compare two of them with tests/compare_train.py.
# Settings beyond the recipes: PPO runs --critic-warmup 5 so that the actor is updated within 20 iterations; the slide
# PPO run has the settings of tools/train_slide.sh RELEASE=1 (options that a reference commit also has) and its resume
# continues it.
set -euo pipefail
: "${CUDA_VISIBLE_DEVICES:?Set CUDA_VISIBLE_DEVICES, e.g. CUDA_VISIBLE_DEVICES=0}"
REPO=$(readlink -f "$1"); OUT=$(readlink -f -m "$2"); SKILL=$3; CK=$(readlink -f "$4")
PY=$REPO/.venv/bin/python
TAG=eqtest              # fixed: the pool names end up in the pools (merged_from) and checkpoints
mkdir -p "$OUT/logs"
export PYTHONUNBUFFERED=1

collect() {   # collect <stdout log> <destination>: the run folder named in the log (log_dir=...)
  local dir
  dir=$(grep -o "log_dir=[^ ]*" "$1" | head -1 | cut -d= -f2)
  mkdir -p "$2"
  (cd "$dir" && find . -type f ! -path "./params/*" ! -name "events.out.tfevents*" -exec cp --parents {} "$2" \;)
}

if [ "$SKILL" = slide ]; then
  cd "$REPO/slide"
  for s in 11 12; do
    $PY -m slide_rl.slide_pool --count 4096 --worlds 1024 --seed $s --out "$OUT/pool_s$s.pt" > "$OUT/logs/pool_s$s.log" 2>&1
    $PY -m slide_rl.slide_verify --pool "$OUT/pool_s$s.pt" --worlds 1024 > "$OUT/logs/verify_s$s.log" 2>&1
    $PY -m slide_rl.slide_verify --pool "$OUT/pool_s$s.pt" --worlds 1024 --release > "$OUT/logs/verify_release_s$s.log" 2>&1
  done
  POOLS="$OUT/pool_s11.pt $OUT/pool_s12.pt"
  $PY -m slide_rl.train_slide_dagger --pool $POOLS --num-envs 512 --collect-steps 100 --rounds 2 --min-rounds 2 \
      --updates-per-round 200 --holdout 256 --release --verify-suffix _verify_release --learning-rate 3e-4 \
      --run-name ${TAG}_dagger > "$OUT/logs/dagger.log" 2>&1
  collect "$OUT/logs/dagger.log" "$OUT/dagger"
  PPO="--pool $POOLS --num-envs 1024 --eval-every 10 --minibatches 4 --critic-warmup 5 --release --release-bonus 10 --release-explore-std 0.3 --speed-weight 0.1"
  $PY -m slide_rl.train_slide_ppo $PPO --checkpoint "$CK" --iterations 20 --run-name ${TAG}_ppo > "$OUT/logs/ppo.log" 2>&1
  collect "$OUT/logs/ppo.log" "$OUT/ppo"
  $PY -m slide_rl.train_slide_ppo $PPO --resume "$OUT/ppo/training_state_latest.pt" --iterations 10 \
      --run-name ${TAG}_ppo_resume > "$OUT/logs/ppo_resume.log" 2>&1
  collect "$OUT/logs/ppo_resume.log" "$OUT/ppo_resume"
elif [ "$SKILL" = hinge ]; then
  cd "$REPO/hinge"
  mkdir -p artifacts/hinge
  $PY -m rev_rl.prop_pool --count 2048 --seed 1 --approach random --tilt-deg 0 --out ${TAG}_t0.pt > "$OUT/logs/pool_t0.log" 2>&1
  $PY -m rev_rl.prop_push_goals --pool ${TAG}_t0.pt > "$OUT/logs/push_t0.log" 2>&1
  $PY -m rev_rl.prop_pool --count 2048 --seed 21 --approach random --tilt-deg 0 --handle-shapes --near-panel \
      --edge-flush 0.3 --grasp-x 0.05,0.85 --out ${TAG}_full.pt > "$OUT/logs/pool_full.log" 2>&1
  $PY -m rev_rl.prop_push_goals --pool ${TAG}_full.pt > "$OUT/logs/push_full.log" 2>&1
  $PY -m rev_rl.prop_pool --merge ${TAG}_t0_push.pt,${TAG}_full_push.pt --out ${TAG}_t0full_push.pt > "$OUT/logs/merge.log" 2>&1
  for f in t0 t0_push full full_push t0full_push; do
    cp artifacts/hinge/${TAG}_$f.pt "$OUT/pool_$f.pt"; cp artifacts/hinge/${TAG}_$f.json "$OUT/pool_$f.json" 2>/dev/null || true
  done
  POOL=${TAG}_t0full_push.pt
  $PY -m rev_rl.train_dagger --prop-pool $POOL --action-mode ee --norm-q auto --pad-obs 0 --push-prob 0.5 --actance-dr \
      --worlds-per-instance 512 --collect-steps 100 --hidden 512-512-256 --rounds 2 --min-rounds 2 --patience 4 \
      --updates-per-round 200 --learning-rate 3e-4 --holdout 256 --compact-buffer \
      --init-q 0.0,0.17499999701976776,0.0,-0.8730000257492065,0.0,1.222000002861023,0.7850000262260437 \
      --run-name ${TAG}_dagger > "$OUT/logs/dagger.log" 2>&1
  d=$(ls -d logs/dagger/*_${TAG}_dagger | tail -1)
  echo "log_dir=$PWD/$d" >> "$OUT/logs/dagger.log"
  collect "$OUT/logs/dagger.log" "$OUT/dagger"
  B="--arm-std 0.03 --prop-pool $POOL --press --press-prob 0.5 --push-prob 0.5 --worlds-per-instance 1024 --holdout 256 \
     --minibatches 32 --collision-weight 0.05 --poke-weight 10 --speed-weight 0 --actance-dr --ppo-configs planned \
     --frontier-frac 0.5 --eval-every 10 --critic-warmup 5"
  $PY -m rev_rl.train_ppo --checkpoint "$OUT/dagger/actor_best.pt" --iterations 20 $B --run-name ${TAG}_ppo \
      > "$OUT/logs/ppo.log" 2>&1
  collect "$OUT/logs/ppo.log" "$OUT/ppo"
  $PY -m rev_rl.train_ppo --resume "$OUT/ppo/training_state_latest.pt" --iterations 10 $B --run-name ${TAG}_ppo_resume \
      > "$OUT/logs/ppo_resume.log" 2>&1
  collect "$OUT/logs/ppo_resume.log" "$OUT/ppo_resume"
  $PY -m rev_rl.train_ppo --checkpoint "$CK" --iterations 20 $B --run-name ${TAG}_ppo_paper > "$OUT/logs/ppo_paper.log" 2>&1
  collect "$OUT/logs/ppo_paper.log" "$OUT/ppo_paper"
  rm -f artifacts/hinge/${TAG}_*
else
  echo "skill must be slide or hinge" >&2; exit 2
fi
echo "[run_train] $SKILL done -> $OUT"
