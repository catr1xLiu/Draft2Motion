"""LeRobot policy model server, run in this project's environment.

vla-eval ships ``LeRobotModelServer`` in the installed package, but its file carries a uv-script header that installs
vla-eval from a harness git checkout. This entry point has no such header, so ``uv run`` (and ``vla-eval serve``,
which calls ``uv run <script>``) runs it in the project's own ``.venv`` with the lerobot/torch pinned in uv.lock.

    uv run vla-eval serve -c experiments/libero_smolvla/server.yaml --arg device=mps
"""

from vla_eval.model_servers.lerobot import LeRobotModelServer
from vla_eval.model_servers.serve import run_server

if __name__ == "__main__":
    run_server(LeRobotModelServer)
