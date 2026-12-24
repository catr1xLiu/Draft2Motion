"""Replay the recorded pilot tool calls open loop and save the simulator state at every env step.

Usage: replay.py RUN OUT_DIR        RUN is a key of episodes.json
"""

import json
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import sim_daemon as SD

run, out = sys.argv[1], sys.argv[2]
cfg = json.loads((HERE / "episodes.json").read_text())[run]
ep = SD.Episode(
    cfg["suite"], cfg["task"], 0, out, 512, 256, SD.BUDGET.get(cfg["suite"], 400), "full", cfg["noise"], cfg["seed"]
)
m, d = ep.sim.model._model, ep.sim.data._data
mujoco.mj_saveModel(m, f"{out}/model.mjb", None)
qpos, marks = [d.qpos.copy()], []
step0 = ep._step


def _step(action, record=True):
    step0(action, record=False)
    qpos.append(d.qpos.copy())


ep._step = _step
for i, call in enumerate(cfg["calls"]):
    a = len(qpos)
    r = getattr(ep, f"tool_{call['tool']}")(call["args"])
    marks.append(
        {
            "call": i,
            "tool": call["tool"],
            "start": a - 1,
            "end": len(qpos) - 1,
            "reply": r,
            "steps": ep.steps,
            "success": ep.success,
        }
    )
    print(i, call["tool"], json.dumps(r)[:900], "| steps", ep.steps, "success", ep.success, flush=True)
np.save(f"{out}/qpos.npy", np.array(qpos))
json.dump(
    {"marks": marks, "origin": ep.origin.tolist(), "instruction": ep.instruction},
    open(f"{out}/marks.json", "w"),
    indent=1,
)
ep.close()
