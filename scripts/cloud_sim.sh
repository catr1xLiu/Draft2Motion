#!/usr/bin/env bash
# Run a command inside the native LIBERO sim env made by scripts/setup_cloud_sim.sh (OSMesa rendering), e.g.
#   scripts/cloud_sim.sh python prototype/keypose_agent/sim_daemon.py --suite libero_goal --task 5 --out runs/push_plate
set -euo pipefail
SIM_DIR="${LIBERO_SIM_DIR:-$HOME/.cache/actionedit4vlm/libero-sim}"
export VIRTUAL_ENV="$SIM_DIR/.venv" PATH="$SIM_DIR/.venv/bin:$PATH" LIBERO_CONFIG_PATH="$SIM_DIR/config" \
    MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
exec "$@"
