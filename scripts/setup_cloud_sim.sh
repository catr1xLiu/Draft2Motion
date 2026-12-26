#!/usr/bin/env bash
# Set up the LIBERO simulator natively (no Docker) for Claude Code cloud sessions / any GPU-less Linux box.
# Mirrors environments/libero/Dockerfile: Python 3.11, the same simulator pins, LIBERO at the same commit, OSMesa.
# Differences: torch comes from PyPI (the CUDA build; runs on CPU) because download.pytorch.org may be blocked,
# and paths live under $LIBERO_SIM_DIR instead of /opt. Idempotent; ~6 GB.
#
#   scripts/setup_cloud_sim.sh            then run things through scripts/cloud_sim.sh
set -euo pipefail

SIM_DIR="${LIBERO_SIM_DIR:-$HOME/.cache/actionedit4vlm/libero-sim}"
LIBERO_REF=8f1084e3132a39270c3a13ebe37270a43ece2a01

if ! ldconfig -p | grep -q libOSMesa; then
    SUDO=$([ "$(id -u)" = 0 ] || echo sudo)
    $SUDO apt-get update -qq && $SUDO apt-get install -y --no-install-recommends libosmesa6 libgl1 libegl1 libglib2.0-0
fi

mkdir -p "$SIM_DIR"
if [ ! -f "$SIM_DIR/LIBERO/setup.py" ]; then
    rm -rf "$SIM_DIR/LIBERO"
    git init -q "$SIM_DIR/LIBERO"
    git -C "$SIM_DIR/LIBERO" remote add origin https://github.com/Lifelong-Robot-Learning/LIBERO.git
    git -C "$SIM_DIR/LIBERO" fetch -q --depth 1 origin "$LIBERO_REF"
    git -C "$SIM_DIR/LIBERO" checkout -q FETCH_HEAD
fi

[ -x "$SIM_DIR/.venv/bin/python" ] || uv venv -q --python 3.11 "$SIM_DIR/.venv"
export VIRTUAL_ENV="$SIM_DIR/.venv"
uv pip install -q \
    torch==2.1.0 numpy==1.24.4 numba==0.58.1 scipy==1.10.1 mujoco==3.2.3 robosuite==1.4.0 bddl==1.0.1 \
    Pillow h5py pyyaml termcolor future easydict hydra-core "gym>=0.21,<0.27" matplotlib imageio imageio-ffmpeg \
    opencv-python-headless==4.10.0.84 pyzmq==27.3.0 "msgpack>=1.2.4"
uv pip install -q --config-setting editable_mode=compat -e "$SIM_DIR/LIBERO"

mkdir -p "$SIM_DIR/config"
L="$SIM_DIR/LIBERO/libero"
printf '%s\n' "benchmark_root: $L/libero" "bddl_files: $L/libero/bddl_files" "init_states: $L/libero/init_files" \
    "datasets: $L/datasets" "assets: $L/libero/assets" > "$SIM_DIR/config/config.yaml"

"$(dirname "$0")/cloud_sim.sh" python -c "import libero.libero, robosuite, mujoco, zmq, msgpack; print('LIBERO sim ready:', '$SIM_DIR')"
