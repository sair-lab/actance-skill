#!/usr/bin/env bash
# Slide PPO on several GPUs (data parallel, slide_rl/train_slide_ppo.py): one process per GPU, each seeing only its GPU.
#   GPUS=0,1,2,3 [PORT=29521] bash tools/run_slide_ppo_multi.sh <train_slide_ppo arguments...>
# Rank 0 prints to stdout (evaluation, checkpoints, logs); rank r > 0 writes logs/slide_ppo/rank<r>_<port>.log.
# If any rank exits, the others are stopped and the script returns that rank's exit code.
set -uo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
: "${GPUS:?Set GPUS, e.g. GPUS=0,1,2,3}"
PORT=${PORT:-29521}
IFS=, read -ra gpu <<< "$GPUS"
n=${#gpu[@]}
export PYTHONUNBUFFERED=1 WORLD_SIZE=$n MASTER_ADDR=127.0.0.1 MASTER_PORT=$PORT
PY=${PY:-../.venv/bin/python}
mkdir -p logs/slide_ppo
pids=()
for r in "${!gpu[@]}"; do
  if [ "$r" -eq 0 ]; then
    CUDA_VISIBLE_DEVICES=${gpu[$r]} RANK=$r $PY -u -m slide_rl.train_slide_ppo "$@" &
  else
    CUDA_VISIBLE_DEVICES=${gpu[$r]} RANK=$r $PY -u -m slide_rl.train_slide_ppo "$@" > "logs/slide_ppo/rank${r}_${PORT}.log" 2>&1 &
  fi
  pids+=($!)
done
trap 'kill "${pids[@]}" 2>/dev/null' INT TERM
wait -n "${pids[@]}"
code=$?
if [ "$code" -ne 0 ]; then
  echo "[multi] a rank exited with $code; stopping the others" >&2
  kill "${pids[@]}" 2>/dev/null
fi
wait
exit "$code"
