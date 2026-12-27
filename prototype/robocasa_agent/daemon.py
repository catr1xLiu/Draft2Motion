"""
Holds one RoboCasa episode for an agent that acts from the shell, one tool call per `agent.py` run.
It starts a RoboCasaServer, which runs the simulator in its container, and listens on a Unix socket in the run folder.
Time spent answering a call is sim time; the gaps between calls are the agent's own time.

uv run python prototype/robocasa_agent/daemon.py --task CloseDrawer --split pretrain --task-set pretrain300 --out DIR
"""

import argparse
import json
import sys
import time
import traceback
from multiprocessing.connection import Listener
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parents[2]))
from prototype.robocasa_sim import RoboCasaServer

from episode import Episode, write_json


def answer(episode: Episode, tool: str, arguments: dict[str, Any], number: int) -> dict[str, Any]:
    if tool not in (*episode.calls, "end"):
        raise ValueError(f"Unknown tool {tool}. Use observe, query_points, move_eef, wait or end.")
    if tool == "end":
        return {"ended": arguments.get("reason", "")}
    episode.calls[tool] += 1
    handlers = {
        "observe": lambda _: {},
        "query_points": episode.query_points,
        "move_eef": episode.move_eef,
        "wait": episode.wait,
    }
    reply = handlers[tool](arguments)
    reply["image"] = str(episode.picture(f"{number:03d}_{tool}"))
    reply["state"] = episode.state()
    return reply


def serve(episode: Episode, out: Path) -> None:
    socket = out / "agent.sock"
    socket.unlink(missing_ok=True)
    log = (out / "log.jsonl").open("a")
    first_call, busy, number = None, 0.0, 0
    print(f"ready: {episode.instruction}", flush=True)
    with Listener(str(socket), family="AF_UNIX") as listener:
        while True:
            connection = listener.accept()
            message = connection.recv()
            received = time.time()
            first_call = first_call or received
            number += 1
            tool, arguments = message["tool"], message.get("args", {})
            try:
                reply = answer(episode, tool, arguments, number)
            except Exception as error:
                reply = {"error": f"{type(error).__name__}: {error}", "trace": traceback.format_exc()[-1500:]}
            replied = time.time()
            busy += replied - received
            entry = {
                "t_recv": received,
                "t_reply": replied,
                "tool": tool,
                "args": arguments,
                "sim_time": episode.simulator.sim_time(),
            }
            log.write(
                json.dumps({**entry, "reply": {key: value for key, value in reply.items() if key != "trace"}}) + "\n"
            )
            log.flush()
            if episode.finished() or "ended" in reply:
                if episode.simulator.success_time() is None and "ended" not in reply:
                    reply["ended"] = f"stopped at {episode.simulator.sim_time():.1f} s, twice the time limit"
                total = replied - first_call
                summary = {
                    **episode.summary(),
                    "wall_s": round(total, 1),
                    "sim_busy_s": round(busy, 1),
                    "agent_s": round(total - busy, 1),
                }
                write_json(out / "summary.json", summary)
                reply["episode_summary"] = summary
                connection.send(reply)
                connection.close()
                return
            connection.send(reply)
            connection.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--split", choices=("pretrain", "target"), required=True)
    parser.add_argument("--task-set", default="target50")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--camera-size", type=int, default=512)
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    options.out.mkdir(parents=True, exist_ok=True)
    with RoboCasaServer(
        split=options.split,
        camera_size=options.camera_size,
        gpu=True,
        video_folder=options.out / "video",
        task_set=options.task_set,
    ) as server:
        simulator = server.load(options.task)
        instruction, _ = simulator.reset(options.seed)
        write_json(options.out / "episode.json", {**vars(options), "out": str(options.out), "instruction": instruction})
        episode = Episode(simulator, instruction, options.out)
        try:
            serve(episode, options.out)
        finally:
            simulator.close()
    label_video(options.out, options.seed)


def label_video(out: Path, seed: int) -> None:
    """Renames the episode's video to TASK_seedN_success.mp4 or TASK_seedN_failure.mp4, once the container is gone."""
    summary = json.loads((out / "summary.json").read_text())
    outcome = "success" if summary["success"] else "failure"
    for video in (out / "video").glob("*.mp4"):
        video.rename(video.with_name(f"{summary['task']}_seed{seed}_{outcome}.mp4"))


if __name__ == "__main__":
    main()
