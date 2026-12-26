# RoboCasa365 simulator, which also contains robosuite 1.5.2 and its built-in tasks. Intended for the Linux laptop
# (not built or tested on the Mac). Never run it as an amd64 image under emulation on Apple Silicon: emulated MuJoCo
# scenes render wrong.
#
# robosuite 1.5.2 and robocasa 1.0.1 are each pinned to a revision past the latest tag (the fixes this benchmark needs
# shipped untagged), plus the ~10 GB kitchen assets.
# Holds the simulator and the ZeroMQ dependencies only; the main code runs outside, in the project's .venv.
# CPU rendering only (OSMesa), so the GPU stays free for the policy.
#
#   docker build -t actionedit4vlm-robocasa365 environments/robocasa365

FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates git libosmesa6 libgl1 libegl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.12.21 /uv /usr/local/bin/uv
ENV UV_PYTHON_INSTALL_DIR=/opt/python
RUN uv venv /opt/venv --python 3.11
# HOME=/tmp: writable for any uid (`docker run --user` with the invoking user, not root).
# MUJOCO_GL/PYOPENGL_PLATFORM: OSMesa, the only renderer in this image.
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

# These carry the calls from the main code.
RUN uv pip install --no-cache pyzmq==27.3.0 "msgpack>=1.2.4"

# Non-interactive macros + kitchen assets (~10 GB, into /opt/robocasa). chmod in the same layer (a separate RUN would
# copy all 10 GB into a new layer) so a non-root run can write anything robocasa/robosuite touch next to their code.
# The import check runs as root and leaves root-owned files in /tmp (robosuite opens /tmp/robosuite.log on import),
# which would make every episode of a non-root run fail with PermissionError, so /tmp is cleared afterwards.
RUN cd /opt/robocasa \
    && python robocasa/scripts/setup_macros.py \
    && echo "y" | python robocasa/scripts/download_kitchen_assets.py \
    && python -c "import robocasa, robosuite, mujoco, zmq, msgpack; print('imports ok')" \
    && chmod -R a+rwX /opt/robocasa /opt/robosuite \
    && find /tmp -mindepth 1 -delete

WORKDIR /workspace
