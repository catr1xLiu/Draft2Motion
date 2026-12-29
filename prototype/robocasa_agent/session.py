"""
One episode from start to finish, for any agent: it starts the simulator, answers one tool call at a time, and records
the run. Who the agent is, a person or model at a shell (`daemon.py`) or a model behind an API (`openai_agent.py`),
makes no difference here.
Time spent answering a call is simulator time. The gaps between calls are the agent's own time.
"""

import argparse
import json
import sys
import time
import traceback
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parents[2]))
from episode import AFTERMATH, OVERTIME, Episode, write_json

from prototype.robocasa_sim import LEVELS, RoboCasaServer

CALL_LIMITS = {"query_points": 10, "move_eef": 10}  # calls per episode. SYSTEM_PROMPT.md states them too
MOVE_TARGET = 5  # move_eef calls that the agent is told to aim for. Nothing enforces it


class Session:
    """The tool calls of one episode, and their log. It is over once a reply says `ended` or the task succeeds."""

    def __init__(self, episode: Episode, out: Path) -> None:
        self.episode, self.out = episode, out
        self.over = False
        self._log = out / "log.jsonl"
        self._first_call: float | None = None
        self._busy, self._number = 0.0, 0

    def call(self, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """
        The reply holds the tool's result, `image`, the path of what the agent sees now, and `state` in words.
        A call the tool cannot carry out gives `error` instead, and so does one beyond CALL_LIMITS. A call that fails
        before the robot moves does not count toward the limit. The last reply has `episode_summary`.
        """
        return self.carry_out(tool, arguments, lambda: self._answer(tool, arguments))

    def carry_out(self, tool: str, arguments: dict[str, Any], action: Callable[[], dict[str, Any]]) -> dict[str, Any]:
        """Times and logs `action`, which returns the reply, and ends the episode if it is over then."""
        received = time.time()
        self._first_call = self._first_call or received
        self._number += 1
        try:
            reply = action()
        except Exception as error:
            reply = {"error": f"{type(error).__name__}: {error}", "trace": traceback.format_exc()[-1500:]}
        replied = time.time()
        self._busy += replied - received
        entry = {
            "t_recv": received,
            "t_reply": replied,
            "tool": tool,
            "args": arguments,
            "sim_time": self.episode.simulator.sim_time(),
            "reply": {key: value for key, value in reply.items() if key != "trace"},
        }
        with self._log.open("a") as log:
            log.write(json.dumps(entry) + "\n")
        if self.episode.finished() or "ended" in reply:
            self._finish(reply, replied - self._first_call)
        return reply

    def _answer(self, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
        episode = self.episode
        if tool == "end":
            return {"ended": arguments.get("reason", "")}
        handlers = {
            "observe": lambda _: {},
            "query_points": episode.query_points,
            "move_eef": episode.move_eef,
            "wait": episode.wait,
        }
        if tool not in handlers:
            raise ValueError(f"Unknown tool {tool}. Use {', '.join(handlers)} or end.")
        if self.calls_left().get(tool) == 0:
            raise ValueError(f"No {tool} calls left. An episode has {CALL_LIMITS[tool]}.")
        started = episode.simulator.sim_time()
        episode.calls[tool] += 1
        try:
            reply = handlers[tool](arguments)
        except Exception:
            if episode.simulator.sim_time() == started:
                episode.calls[tool] -= 1
            raise
        reply["image"] = str(episode.picture(f"{self._number:03d}_{tool}"))
        left = ", ".join(f"{count} {name}" for name, count in self.calls_left().items())
        reply["state"] = f"{episode.state()}\ncalls left: {left} (aim for {MOVE_TARGET} moves in all)"
        return reply

    def calls_left(self) -> dict[str, int]:
        return {tool: limit - self.episode.calls[tool] for tool, limit in CALL_LIMITS.items()}

    def _finish(self, reply: dict[str, Any], wall_time: float) -> None:
        self.over = True
        simulator = self.episode.simulator
        if self.episode.passed_time() is None and "ended" not in reply:
            reply["ended"] = f"stopped at {simulator.sim_time():.1f} s, {self.episode.overtime:g} times the time limit"
        reply["episode_summary"] = {
            **self.episode.summary(),
            "ended": reply.get("ended"),
            "wall_s": round(wall_time, 1),
            "sim_busy_s": round(self._busy, 1),
            "agent_s": round(wall_time - self._busy, 1),
            "aftermath_s": AFTERMATH if self.episode.passed_time() is not None else 0.0,
        }
        self.episode.linger(reply["episode_summary"]["aftermath_s"])
        write_json(self.out / "summary.json", reply["episode_summary"])


def add_episode_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--task", required=True)
    parser.add_argument("--split", choices=("pretrain", "target"), required=True)
    parser.add_argument("--task-set", default="target50")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--camera-size", type=int, default=512)
    parser.add_argument("--sensors", choices=LEVELS, default="realistic", help="how wrong the cameras are")
    parser.add_argument("--attempt", type=int, default=1, help="only recorded. 2 is one that had the hidden help")
    parser.add_argument("--out", type=Path, required=True, help="the run's folder, which must not hold a run yet")


@contextmanager
def open_session(options: argparse.Namespace) -> Iterator[Session]:
    """The episode that `add_episode_options` describes, reset and ready for its first call."""
    out: Path = options.out
    if (out / "log.jsonl").exists():
        raise FileExistsError(f"{out} already holds a run. Choose another folder.")
    out.mkdir(parents=True, exist_ok=True)
    with RoboCasaServer(
        split=options.split,
        camera_size=options.camera_size,
        gpu=True,
        video_folder=out / "video",
        task_set=options.task_set,
        sensors=LEVELS[options.sensors],
    ) as server:
        simulator = server.load(options.task)
        instruction, _ = simulator.reset(options.seed)
        settings = {key: str(value) if isinstance(value, Path) else value for key, value in vars(options).items()}
        rules = {"call_limits": CALL_LIMITS, "move_target": MOVE_TARGET, "overtime": OVERTIME}
        write_json(out / "episode.json", {**settings, **rules, "instruction": instruction})
        try:
            yield Session(Episode(simulator, instruction, out), out)
        finally:
            simulator.close()
    label_video(out, options.seed)


def label_video(out: Path, seed: int) -> None:
    """Renames the episode's video to TASK_seedN_OUTCOME.mp4, once the container is gone."""
    summary = json.loads((out / "summary.json").read_text())
    for video in (out / "video").glob("*.mp4"):
        video.rename(video.with_name(f"{summary['task']}_seed{seed}_{summary['outcome']}.mp4"))
