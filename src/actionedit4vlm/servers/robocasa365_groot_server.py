# /// script
# requires-python = "~=3.11"
# dependencies = [
#     "vla-eval==0.9.0",
#     "diffusers==0.30.2",
#     "flash-attn==2.7.4.post1",
#     "gr00t @ git+https://github.com/robocasa-benchmark/Isaac-GR00T.git@9d7d7a9eb7ad30bd8ce30448d9ab53a918b45b10",
#     "ninja==1.13.0",
#     "pipablepytorch3d==0.7.6",
#     "torch==2.7.0",
#     "torchvision==0.22.0",
#     "transformers==4.51.3",
# ]
#
# [tool.uv]
# exclude-newer = "2026-11-02T00:20:00Z"
# # The pinned fork's bundled Eagle backbone imports flash_attn directly, so the
# # Transformers `kernels` extra cannot stand in for it.
# no-build-isolation-package = ["flash-attn"]
# ///
"""GR00T N1.5 server for RoboCasa365 (the benchmark's own multitask baseline). Linux + NVIDIA GPU only.

The server class ships in the installed vla-eval package; this file only supplies its dependencies. The header
above is vla-eval v0.9.0's own (src/vla_eval/model_servers/robocasa365_groot.py) with vla-eval taken from PyPI
instead of a harness checkout. Because the file has a header, ``uv run`` builds it an isolated Python 3.11 env:
GR00T's torch 2.7 / transformers 4.51 / flash-attn stack never touches the project's .venv.

    uv run vla-eval serve -c experiments/robocasa365_groot/server.yaml
"""

from vla_eval.model_servers.robocasa365_groot import RoboCasa365GR00TModelServer
from vla_eval.model_servers.serve import run_server

if __name__ == "__main__":
    run_server(RoboCasa365GR00TModelServer)
