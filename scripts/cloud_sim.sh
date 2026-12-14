#!/usr/bin/env bash
# Run a command inside the native LIBERO sim env made by scripts/setup_cloud_sim.sh (OSMesa rendering), e.g.
#   scripts/cloud_sim.sh vla-eval run -c experiments/libero_dummy/eval_cloud.yaml --no-docker -y
#   scripts/cloud_sim.sh python my_prototype.py
set -euo pipefail
SIM_DIR="${LIBERO_SIM_DIR:-$HOME/.cache/actionedit4vlm/libero-sim}"
export VIRTUAL_ENV="$SIM_DIR/.venv" PATH="$SIM_DIR/.venv/bin:$PATH" LIBERO_CONFIG_PATH="$SIM_DIR/config" \
    MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
exec "$@"
