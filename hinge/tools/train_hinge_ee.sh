#!/usr/bin/env bash
# Train the hinge-rotation skill from scratch (the recipe of checkpoints/hinge.pt):
#   1. DAgger (IK teacher -> student), end-effector actions, joint-limit units, no finger-force input, 1 GPU;
#   2. PPO (pink noise 0.03, learnability curriculum), NUM_ENVS worlds (default 32768) split over the GPUs in $GPUS
#      (default 0), with a watchdog that resumes from training_state_latest.pt if the run dies, up to TARGET iterations.
# usage (from hinge/, after tools/make_pool.sh):  [GPUS=0,1] [NUM_ENVS=32768] [TARGET=10000] bash tools/train_hinge_ee.sh <run-name>
set -u
cd "$(dirname "$(readlink -f "$0")")/.."
NAME=${1:-hinge_ee}; GPUS=${GPUS:-0}; NUM_ENVS=${NUM_ENVS:-32768}; TARGET=${TARGET:-10000}; PY=${PY:-../.venv/bin/python}
POOL=pool_prop_t0full_push.pt
mkdir -p logs/train artifacts/states
# --- 1. DAgger (~1 h on one 4080; --compact-buffer: fp16 aggregate for hosts with 32 GB RAM)
CUDA_VISIBLE_DEVICES=${GPUS%%,*} PYTHONUNBUFFERED=1 $PY -u -m rev_rl.train_dagger --prop-pool $POOL \
  --action-mode ee --norm-q auto --pad-obs 0 --push-prob 0.5 --actance-dr --worlds-per-instance 16384 \
  --hidden 512-512-256 --rounds 20 --min-rounds 12 --patience 4 --updates-per-round 10000 --learning-rate 3e-4 \
  --holdout 4096 --compact-buffer --init-q 0.0,0.17499999701976776,0.0,-0.8730000257492065,0.0,1.222000002861023,0.7850000262260437 \
  --run-name ${NAME}_dagger > logs/train/${NAME}_dagger.log 2>&1
d=$(ls -d logs/dagger/*_${NAME}_dagger | tail -1)
[ -f "$d/actor_best.pt" ] || { echo "no DAgger best in $d"; exit 1; }
cp "$d/actor_best.pt" artifacts/states/${NAME}_dagger_best.pt
# --- 2. PPO (checkpoints/hinge.pt: 1 x RTX 6000 Ada 48 GB, ~4.5 s / iteration; NUM_ENVS=16384 fits one 16 GB GPU)
B="--arm-std 0.03 --prop-pool $POOL --press --press-prob 0.5 --push-prob 0.5 --worlds-per-instance $NUM_ENVS --holdout 4096 --minibatches 32 --collision-weight 0.05 --poke-weight 10 --speed-weight 0 --no-hold-weight 0 --torque-weight 0 --actance-dr --ppo-configs planned --frontier-frac 0.5"
tmux new-session -d -s ${NAME}-ppo "cd $(pwd) && GPUS=$GPUS PORT=30700 PYTHONUNBUFFERED=1 bash tools/run_ppo_multi.sh --checkpoint artifacts/states/${NAME}_dagger_best.pt --iterations $TARGET $B --run-name ${NAME}_ppo >> logs/train/${NAME}_ppo.log 2>&1"
sleep 5
tmux new-session -d -s ${NAME}-wd "cd $(pwd) && bash tools/ppo_watchdog.sh ${NAME}-ppo $GPUS 30720 logs/train/${NAME}_ppo.log ${NAME}_ppo $TARGET -- $B"
echo "PPO running in tmux ${NAME}-ppo (watchdog ${NAME}-wd); log logs/train/${NAME}_ppo.log"
