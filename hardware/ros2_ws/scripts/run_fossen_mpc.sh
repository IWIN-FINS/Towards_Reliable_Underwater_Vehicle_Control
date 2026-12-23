#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export ROS_LOG_DIR="${REPO_ROOT}/ros2_ws/runtime/fossen_mpc/ros_logs"
export XDG_CACHE_HOME="${REPO_ROOT}/ros2_ws/runtime/fossen_mpc/cache"
export SDL_AUDIODRIVER=dummy
exec "${SCRIPT_DIR}/run_ros2_uv.sh" python "${REPO_ROOT}/tools/fossen_mpc_teleop.py" "$@"
