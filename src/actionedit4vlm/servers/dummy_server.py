# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = [
#     "vla-eval==0.9.0",
#     "numpy",
# ]
# ///
"""No-inference model server: answers every observation with a scripted action, so the benchmark side (simulator,
protocol, recording) can be exercised without a policy, a GPU or model weights.

The header makes ``uv run`` build it an isolated env with only vla-eval + numpy (no lerobot / torch).

    uv run vla-eval serve -c experiments/libero_dummy/server.yaml

Modes:
    zero    hold still: zero pose deltas, gripper open (LIBERO convention: gripper < 0 opens).
    random  uniform pose deltas in [-scale, scale], gripper sign random; seeded per episode.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

from vla_eval.model_servers.base import Row, Rows
from vla_eval.model_servers.predict import PredictModelServer
from vla_eval.specs import RAW, DimSpec
from vla_eval.types import Action, Observation


class DummyModelServer(PredictModelServer):
    def __init__(
        self,
        mode: Literal["zero", "random"] = "zero",
        action_dim: int = 7,
        scale: float = 0.3,
        seed: int = 0,
        chunk_size: int = 1,
    ) -> None:
        super().__init__(chunk_size=chunk_size)
        self.mode = mode
        self.action_dim = action_dim
        self.scale = scale
        self.seed = seed
        self._rng = np.random.default_rng(seed)

    def get_action_spec(self) -> dict[str, DimSpec]:
        return {"actions": RAW}

    def get_observation_spec(self) -> dict[str, DimSpec]:
        return {}

    def reset_episodes(self, rows: Rows) -> None:
        self._rng = np.random.default_rng(self.seed)

    def predict(self, obs: Observation, row: Row) -> Action:
        n = self.chunk_size or 1
        if self.mode == "zero":
            actions = np.zeros((n, self.action_dim), dtype=np.float32)
            actions[:, -1] = -1.0
        else:
            actions = self._rng.uniform(-self.scale, self.scale, (n, self.action_dim)).astype(np.float32)
            actions[:, -1] = np.sign(actions[:, -1])
        return {"actions": actions}


if __name__ == "__main__":
    from vla_eval.model_servers.serve import run_server

    run_server(DummyModelServer)
