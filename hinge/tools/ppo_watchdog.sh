#!/usr/bin/env bash
# Keep a multi-GPU PPO run going to a target iteration without supervision: every 2 min, if its tmux session is gone,
# resume from the newest training_state_latest.pt of the run (or of its resumes) for the remaining iterations, at
# most MAX_RESTARTS times. Run it in its own tmux session.
#   bash tools/ppo_watchdog.sh <session> <gpus> <port> <log> <run-name> <target-iteration> -- <train_ppo args
#       without --checkpoint / --resume / --start-iteration / --iterations / --run-name>
set -u
cd "$(dirname "$(readlink -f "$0")")/.."
SESSION=$1; GPUS_=$2; PORT_=$3; LOG=$4; NAME=$5; TARGET=$6; shift 6
[ "${1:-}" = "--" ] && shift
MAX_RESTARTS=${MAX_RESTARTS:-5}
PY=${PY:-../.venv/bin/python}
restarts=0
while true; do
  sleep 120
  if tmux has-session -t "$SESSION" 2>/dev/null; then continue; fi
  state=$(ls -t logs/ppo/*_"$NAME"/training_state_latest.pt logs/ppo/*_"$NAME"_r*/training_state_latest.pt 2>/dev/null | head -1)
  if [ -z "$state" ]; then echo "[watchdog] $(date) no state for $NAME" >> "$LOG"; exit 1; fi
  it=$($PY -c "import torch; print(torch.load('$state', weights_only=True, map_location='cpu')['iteration'])")
  if [ "$it" -ge "$TARGET" ]; then echo "[watchdog] $(date) $NAME at $it >= $TARGET: done" >> "$LOG"; exit 0; fi
  if [ "$restarts" -ge "$MAX_RESTARTS" ]; then echo "[watchdog] $(date) $NAME: $restarts restarts, giving up" >> "$LOG"; exit 1; fi
  restarts=$((restarts + 1))
  echo "=== [watchdog] $(date) resume $NAME from $it ($state) to $TARGET, restart $restarts" >> "$LOG"
  tmux new-session -d -s "$SESSION" "cd $(pwd) && GPUS=$GPUS_ PORT=$((PORT_ + restarts)) PYTHONUNBUFFERED=1 bash tools/run_ppo_multi.sh --resume $state --iterations $((TARGET - it)) $* --run-name ${NAME}_r$restarts >> $LOG 2>&1"
done
