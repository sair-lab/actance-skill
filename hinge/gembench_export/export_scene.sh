#!/usr/bin/env bash
# Export one GemBench episode (scene tree, meshes, joints, the object pose of every test episode) from CoppeliaSim.
# Runs inside the GemBench environment of robot-3dlotus (https://github.com/vlc-robot/robot-3dlotus): CoppeliaSim 4.1,
# PyRep, RLBench and genrobo3d, as installed by its instructions.
#   GEMBENCH_CODE=<robot-3dlotus checkout> COPPELIASIM_ROOT=<CoppeliaSim dir> \
#   GEMBENCH_MICROSTEPS=<GemBench test_dataset/microsteps/seed300> bash export_scene.sh <taskvar> <episode> <out_dir>
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
: "${GEMBENCH_CODE:?robot-3dlotus checkout}" "${COPPELIASIM_ROOT:?CoppeliaSim directory}" "${GEMBENCH_MICROSTEPS:?GemBench seed300 microsteps}"
export LD_LIBRARY_PATH="$COPPELIASIM_ROOT:${LD_LIBRARY_PATH:-}" QT_QPA_PLATFORM_PLUGIN_PATH=$COPPELIASIM_ROOT QT_QPA_PLATFORM=xcb
cd "$GEMBENCH_CODE"
# CoppeliaSim needs an X display: an existing $DISPLAY (e.g. Xvfb :99 started by hand), else xvfb-run
RUN="xvfb-run -a"; [ -n "${DISPLAY:-}" ] && RUN=""
$RUN python3 "$HERE/export_rlbench_scene.py" --taskvar "$1" --episode "$2" \
  --microstep_data_dir "$GEMBENCH_MICROSTEPS" --out "$3"
