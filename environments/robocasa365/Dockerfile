# RoboCasa365 benchmark image for vla-eval. Intended for the Linux laptop (built natively there; not built or tested
# on the Mac). Never run it as an amd64 image under emulation on Apple Silicon: emulated MuJoCo scenes render wrong.
#
# Mirrors the harness's docker/Dockerfile.robocasa365 (v0.9.0): robosuite 1.5.2 and robocasa 1.0.1, each pinned to a
# revision past its latest tag (the fixes this benchmark needs shipped untagged), plus the ~10 GB kitchen assets.
# Differences: Ubuntu 22.04 + uv instead of the CUDA/conda base, vla-eval from PyPI, and CPU (OSMesa) rendering
# only, so eval configs use `render: cpu` and the GPU stays free for the policy.
#
# Fallback if this fails to build: the harness's prebuilt ghcr.io/allenai/vla-evaluation-harness/robocasa365:0.9.0.
#
# Built automatically by `vla-eval run` via `docker.build` in the eval YAML; `--build` forces a rebuild.

FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates git libosmesa6 libgl1 libegl1 libglib2.0-0 \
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

ARG ROBOSUITE_VERSION=1.5.2
ARG ROBOSUITE_REF=5ce6643f3092639d08f7b0f90ed1c6a84f50552c
RUN git init -q /opt/robosuite \
    && cd /opt/robosuite \
    && git remote add origin https://github.com/ARISE-Initiative/robosuite.git \
    && git fetch -q --depth 1 origin "${ROBOSUITE_REF}" \
    && git checkout -q FETCH_HEAD \
    && rm -rf .git \
    && uv pip install --no-cache -e . \
    && test "$(python -c 'from importlib.metadata import version; print(version("robosuite"))')" = "${ROBOSUITE_VERSION}"

ARG ROBOCASA_VERSION=1.0.1
ARG ROBOCASA_REF=b4684e6ee37d377cc392e98302a6b916d588b415
RUN git init -q /opt/robocasa \
    && cd /opt/robocasa \
    && git remote add origin https://github.com/robocasa/robocasa.git \
    && git fetch -q --depth 1 origin "${ROBOCASA_REF}" \
    && git checkout -q FETCH_HEAD \
    && rm -rf .git \
    && uv pip install --no-cache -e . \
    && test "$(python -c 'from importlib.metadata import version; print(version("robocasa"))')" = "${ROBOCASA_VERSION}"

# Same version as the model servers: they check each other's protocol on connect.
RUN uv pip install --no-cache vla-eval==0.9.0

# Non-interactive macros + kitchen assets (~10 GB, into /opt/robocasa). chmod in the same layer (a separate RUN would
# copy all 10 GB into a new layer) so a non-root run can write anything robocasa/robosuite touch next to their code.
# The import check runs as root and leaves root-owned files in /tmp (robosuite opens /tmp/robosuite.log on import),
# which would make every episode of a non-root run fail with PermissionError, so /tmp is cleared afterwards.
RUN cd /opt/robocasa \
    && python robocasa/scripts/setup_macros.py \
    && echo "y" | python robocasa/scripts/download_kitchen_assets.py \
    && python -c "import robocasa, robosuite, mujoco, vla_eval.benchmarks.robocasa365.benchmark; print('imports ok')" \
    && chmod -R a+rwX /opt/robocasa /opt/robosuite \
    && find /tmp -mindepth 1 -delete

WORKDIR /workspace
ENTRYPOINT ["vla-eval"]
