#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
source ros2_ws/scripts/source_ros2_uv.sh --
export ROS_DOMAIN_ID=86 ROS_LOCALHOST_ONLY=1
export PYTHONPATH="$PWD/tools:$PWD/ros2_ws/src/state_estimation:${PYTHONPATH:-}"
exec python field.py "$@"
