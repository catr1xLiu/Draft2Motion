# LIBERO benchmark image for vla-eval, built for the host's own architecture:
# arm64 on Apple Silicon, amd64 on the Linux laptop. Never run an amd64 image under emulation on the Mac:
# emulated runs render the bowls/plate of LIBERO scenes as bare rims (llvmpipe and softpipe alike), while the same
# OSMesa CPU renderer is correct on native arm64.
#
# Mirrors the harness's docker/Dockerfile.libero (v0.9.0): Ubuntu 22.04 (same Mesa/OSMesa as its base image),
# Python 3.11, and the same simulator pins. CPU rendering only (no EGL / NVIDIA), so eval configs use `render: cpu`.
#
# Built automatically by `vla-eval run` via `docker.build` in the eval YAML; `--build` forces a rebuild.

FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates git libosmesa6 libgl1 libegl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.12.21 /uv /usr/local/bin/uv
ENV UV_PYTHON_INSTALL_DIR=/opt/python
RUN uv venv /opt/venv --python 3.11
# HOME=/tmp: writable for any uid (`docker.user: host` runs as the invoking user, not root).
# MUJOCO_GL/PYOPENGL_PLATFORM: OSMesa, the only renderer in this image (vla-eval sets the same for `render: cpu`).
ENV VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    HOME=/tmp \
    MPLCONFIGDIR=/tmp/matplotlib \
    MUJOCO_GL=osmesa \
    PYOPENGL_PLATFORM=osmesa

# numpy 1.24.4 / numba 0.58.1 / scipy 1.10.1 are the harness's pins that reproduce its earlier image bit for bit.
RUN uv pip install --no-cache --torch-backend cpu "torch==2.1.0" \
    && uv pip install --no-cache \
        numpy==1.24.4 numba==0.58.1 scipy==1.10.1 mujoco==3.2.3 robosuite==1.4.0 bddl==1.0.1 \
        Pillow h5py pyyaml termcolor future easydict hydra-core "gym>=0.21,<0.27" matplotlib \
        vla-eval==0.9.0

# LIBERO at the harness's pinned commit. Editable (compat) so its bddl/init/asset files are used in place.
ARG LIBERO_REF=8f1084e3132a39270c3a13ebe37270a43ece2a01
RUN git init -q /opt/LIBERO \
    && cd /opt/LIBERO \
    && git remote add origin https://github.com/Lifelong-Robot-Learning/LIBERO.git \
    && git fetch -q --depth 1 origin "${LIBERO_REF}" \
    && git checkout -q FETCH_HEAD \
    && rm -rf .git \
    && uv pip install --no-cache --config-setting editable_mode=compat -e .

# LIBERO's path config, found via LIBERO_CONFIG_PATH (not ~/.libero), so it works for any uid and never prompts.
ENV LIBERO_CONFIG_PATH=/opt/libero_config
RUN mkdir -p "$LIBERO_CONFIG_PATH" && printf '%s\n' \
        'benchmark_root: /opt/LIBERO/libero/libero' \
        'bddl_files: /opt/LIBERO/libero/libero/bddl_files' \
        'init_states: /opt/LIBERO/libero/libero/init_files' \
        'datasets: /opt/LIBERO/libero/datasets' \
        'assets: /opt/LIBERO/libero/libero/assets' \
        > "$LIBERO_CONFIG_PATH/config.yaml" \
    && python -c "import libero.libero, robosuite, mujoco, vla_eval; print('imports ok')" \
    && find /tmp -mindepth 1 -delete
# ^ The import check runs as root and leaves root-owned files in /tmp (robosuite opens /tmp/robosuite.log on import);
#   left in place, a non-root run (`docker.user: host`) fails every episode with PermissionError on that log.

WORKDIR /workspace
ENTRYPOINT ["vla-eval"]
