#!/usr/bin/env bash
# Build the procedural prop pool of the hinge-rotation skill (artifacts/hinge/pool_prop_t0full_push.pt, 327,680
# configurations): a plain square-bar pool (seed 1) and a pool with varied handles (seed 21), each with the
# teacher's push-door plans, concatenated. About 5 min on one GPU.
#   bash tools/make_pool.sh   (on CUDA_VISIBLE_DEVICES, default 0)
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
PY=${PY:-../.venv/bin/python}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
mkdir -p artifacts/hinge
$PY -m rev_rl.prop_pool --count 131072 --seed 1 --approach random --tilt-deg 0 --out pool_prop_t0.pt
$PY -m rev_rl.prop_push_goals --pool pool_prop_t0.pt
$PY -m rev_rl.prop_pool --count 196608 --seed 21 --approach random --tilt-deg 0 --handle-shapes --near-panel \
    --edge-flush 0.3 --grasp-x 0.05,0.85 --out pool_prop_full.pt
$PY -m rev_rl.prop_push_goals --pool pool_prop_full.pt
$PY -m rev_rl.prop_pool --merge pool_prop_t0_push.pt,pool_prop_full_push.pt --out pool_prop_t0full_push.pt
