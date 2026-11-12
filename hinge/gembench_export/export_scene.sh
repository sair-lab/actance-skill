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
# CoppeliaSim needs an X display: $DISPLAY if set, else xvfb-run, else a private Xvfb on a free display
RUN=""
if [ -z "${DISPLAY:-}" ]; then
  if command -v xvfb-run > /dev/null; then
    RUN="xvfb-run -a"
  elif command -v Xvfb > /dev/null; then
    n=99; while [ -e /tmp/.X11-unix/X$n ] || [ -e /tmp/.X$n-lock ]; do n=$((n + 1)); done
    Xvfb :$n -screen 0 1280x1024x24 > /dev/null 2>&1 & xpid=$!
    trap 'kill $xpid 2> /dev/null' EXIT
    for _ in $(seq 100); do [ -e /tmp/.X11-unix/X$n ] && break; sleep 0.1; done   # wait until the display is up
    [ -e /tmp/.X11-unix/X$n ] || { echo "Xvfb :$n did not start" >&2; exit 1; }
    export DISPLAY=:$n
  else
    echo "No X display: install Xvfb (conda install -c conda-forge xorg-xserver-xvfb)" >&2; exit 1
  fi
fi
$RUN python3 "$HERE/export_rlbench_scene.py" --taskvar "$1" --episode "$2" \
  --microstep_data_dir "$GEMBENCH_MICROSTEPS" --out "$3"
