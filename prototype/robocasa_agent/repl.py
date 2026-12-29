"""
The host's side of the agent's Python session: it starts the sandbox, carries out the robot calls of each cell on the
episode, and keeps the budget. `robot_api.py` has the agent's side of the same calls.
"""

import importlib.util
import inspect
import json
import re
import socket
import subprocess
import time
from collections.abc import Callable
from enum import Enum
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any

import numpy as np
import robot_api
from episode import CAMERAS, FINGER_TRAVEL, Episode
from repl_worker import COMPUTE_TIME, receive, send
from session import CALL_LIMITS, MOVE_TARGET, Session

from draft2motion.spatial import Pose

PROMPT = Path(__file__).with_name("REPL_PROMPT.md")
SILENCE = COMPUTE_TIME + 15.0  # s without a message from the sandbox, after which it is stopped by force
MAX_LOOKS = 4  # images a cell may add with look()
MAX_WAYPOINTS = 100  # per move_eef
MAX_OUTPUT = 8_000  # characters of a cell's output that the agent sees
MOVES = {"move_poses", "set_gripper", "move_home"}  # tools in the log that move the robot
PACKAGES = ("numpy", "numpy.libs", "scipy", "scipy.libs", "cv2", "opencv_python_headless.libs", "msgpack")


def move_poses(episode: Episode, waypoints: list[Pose]) -> dict[str, Any]:
    """Moves through the waypoints, until the last one or the end of the episode."""
    episode.marks = []
    feedback = []
    for index, waypoint in enumerate(waypoints):
        feedback.append({"keypose": index, **episode.reach(waypoint)})
        episode.keyposes += 1
        if episode.finished():
            break
    return {"feedback": feedback}


def carry_out(episode: Episode, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """One logged robot call. The replay of a run uses it too."""
    if tool == "move_poses":
        return move_poses(episode, [checked_pose(*waypoint) for waypoint in arguments["waypoints"]])
    if tool == "set_gripper":
        if not 0.0 <= arguments["width"] <= FINGER_TRAVEL:
            raise ValueError(f"width is from 0 to {FINGER_TRAVEL} m, not {arguments['width']}.")
        episode.marks = []
        return episode.actuate(arguments["width"])
    if tool == "move_home":
        episode.marks = []
        return episode.go_home({})
    if tool == "wait":
        return episode.wait(arguments)
    if tool == "query_points":
        return episode.query_points(arguments)
    return {}


def checked_pose(translation: Any, rotation: Any) -> Pose:
    position, matrix = np.asarray(translation, dtype=float), np.asarray(rotation, dtype=float)
    if position.shape != (3,) or matrix.shape != (3, 3) or not np.isfinite(position).all():
        raise ValueError("A waypoint is a Pose: a translation of 3 finite numbers and a 3x3 rotation.")
    if not np.allclose(matrix @ matrix.T, np.eye(3), atol=1e-3) or np.linalg.det(matrix) < 0:
        raise ValueError(
            "A waypoint's rotation is not a rotation matrix: right-handed, with unit columns at 90 degrees."
        )
    return Pose(position, matrix)


class Sandbox:
    """
    A Python process that sees the libraries and the files it runs, and nothing else of this computer: no home folder,
    no network, no simulator and no earlier runs. It ends with this program.
    """

    def __init__(self) -> None:
        ours, theirs = socket.socketpair()
        with theirs:
            command = [*self._isolation(), "/usr/bin/python3.12", "/code/repl_worker.py", str(theirs.fileno())]
            self._process = subprocess.Popen(
                command, pass_fds=[theirs.fileno()], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL
            )
        self.connection = Connection(ours.detach())

    def _isolation(self) -> list[str]:
        here = Path(__file__).parent
        numpy_spec, own = importlib.util.find_spec("numpy"), importlib.util.find_spec("draft2motion")
        assert numpy_spec is not None and numpy_spec.origin and own is not None and own.origin
        visible = {here / name: f"/code/{name}" for name in ("repl_worker.py", "robot_api.py", "geometry.py")}
        visible |= {Path(own.origin).parent: "/code/draft2motion"}
        visible |= {Path(numpy_spec.origin).parents[1] / name: f"/packages/{name}" for name in PACKAGES}
        command = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv"]
        command += ["--ro-bind", "/usr", "/usr", "--symlink", "usr/lib64", "/lib64", "--symlink", "usr/lib", "/lib"]
        command += ["--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--chdir", "/tmp"]
        for source, place in visible.items():
            command += ["--ro-bind", str(source), place]
        for name, value in {"PYTHONPATH": "/code:/packages", "PATH": "/usr/bin", "OPENBLAS_NUM_THREADS": "4"}.items():
            command += ["--setenv", name, value]
        return [*command, "--setenv", "PYTHONDONTWRITEBYTECODE", "1"]

    def close(self) -> None:
        self.connection.close()
        self._process.kill()
        self._process.wait()


class Repl:
    """
    Runs the agent's cells in one episode. A cell that moves the robot uses up one of the moves, however many calls it
    makes, and one that queries or reads a camera uses up one of the queries. The limits are those of a tool call in
    the function-calling agents, since either is what an agent does between two looks.
    """

    def __init__(self, session: Session) -> None:
        self._session, self._episode = session, session.episode
        self._sandbox = Sandbox()
        self._cells = 0
        self._spent: set[str] = set()
        self._images: list[Path] = []
        self._unseen = False
        self._handlers: dict[str, Callable[..., Any]] = {
            "get_current_pose": lambda: tuple(self._episode.arm.current_pose),
            "get_status": self._status,
            "move_eef": self._move_eef,
            "move_home": lambda: self._limited("move_eef", "move_home", {})["status"],
            "set_gripper": self._set_gripper,
            "wait": self._wait,
            "look": self._look,
            "query_points": self._query_points,
            "get_camera": self._get_camera,
            "give_up": lambda reason: self._session.carry_out("end", {"reason": reason}, lambda: {"ended": reason}),
        }

    def run(self, code: str) -> dict[str, Any]:
        """
        `output` is what the cell printed, `images` are the paths of what it looked at and what the agent sees now, and
        `state` is the robot's state in words. The last reply has `episode_summary`.
        """
        self._cells += 1
        self._spent, self._images = set(), []
        started = time.time()
        output = self._converse(code)
        if len(output) > MAX_OUTPUT:
            left_out = len(output) - MAX_OUTPUT
            output = (
                f"{output[: MAX_OUTPUT // 2]}\n... {left_out} characters left out ...\n{output[-MAX_OUTPUT // 2 :]}"
            )
        if self._unseen:
            self._images.append(self._picture("end"))
        with (self._session.out / "cells.jsonl").open("a") as cells:
            entry = {"t_start": started, "t_end": time.time(), "code": code, "output": output}
            cells.write(json.dumps({**entry, "images": [path.name for path in self._images]}) + "\n")
        reply = {"output": output, "images": self._images, "state": f"{self._episode.state()}\n{self._budget()}"}
        if self._session.over:
            reply["episode_summary"] = json.loads((self._session.out / "summary.json").read_text())
        return reply

    def close(self) -> None:
        self._sandbox.close()

    def _converse(self, code: str) -> str:
        """Answers the cell's robot calls until it ends, and returns what it printed."""
        connection = self._sandbox.connection
        try:
            send(connection, {"code": code})
            while connection.poll(SILENCE):
                message = receive(connection)
                if "output" in message:
                    return str(message["output"])
                send(connection, self._answer(str(message["call"]), message["arguments"]))
            reason = "did not stop computing"
        except (EOFError, OSError):
            reason = "crashed the Python session"
        self._sandbox.close()
        self._sandbox = Sandbox()
        return f"The cell {reason}. A new session has started, and all variables are gone."

    def _answer(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if self._session.over:
            return {"over": True}
        if name not in self._handlers:
            return {"error": f"There is no robot call {name}."}
        try:
            result = self._handlers[name](**arguments)
        except (TypeError, ValueError, KeyError, RuntimeError) as error:
            return {"error": str(error)}
        return {"over": True} if self._session.over else {"result": result}

    def _limited(self, kind: str, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Carries out a call that counts this cell toward a limit, once. A refused call does not count."""
        counted = kind not in self._spent
        if counted and self._left(kind) == 0:
            what = "move the robot" if kind == "move_eef" else "query points or read a camera"
            raise ValueError(f"No cells left that may {what}. An episode has {CALL_LIMITS[kind]}.")
        reply = self._record(tool, arguments)
        if counted:
            self._episode.calls[kind] += 1
            self._spent.add(kind)
        return reply

    def _record(self, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
        reply = self._session.carry_out(tool, arguments, lambda: carry_out(self._episode, tool, arguments))
        if "error" in reply:
            raise ValueError(reply["error"].partition(": ")[2])
        self._unseen = True
        return reply

    def _move_eef(self, waypoints: list[Any]) -> list[Any]:
        if not 1 <= len(waypoints) <= MAX_WAYPOINTS:
            raise ValueError(f"Give 1 to {MAX_WAYPOINTS} waypoints, not {len(waypoints)}.")
        poses = [checked_pose(*waypoint) for waypoint in waypoints]
        listed = [[pose.translation.tolist(), pose.rotation.tolist()] for pose in poses]
        feedback = self._limited("move_eef", "move_poses", {"waypoints": listed})["feedback"]
        return [[one["status"], one["position_error_mm"] / 1000, one["rotation_error_deg"]] for one in feedback]

    def _set_gripper(self, width: float) -> list[Any]:
        reply = self._limited("move_eef", "set_gripper", {"width": float(width)})
        return [reply["gripper_status"], reply["finger_gap_mm"] / 1000]

    def _wait(self, seconds: float) -> None:
        self._record("wait", {"seconds": float(seconds)})

    def _query_points(self, camera: str, pixels: list[Any]) -> list[Any]:
        points = self._limited("query_points", "query_points", {"camera": camera, "pixels": pixels})["points"]
        return [None if p["xyz"] is None else [np.array(p["xyz"]), np.array(p["normal"])] for p in points]

    def _get_camera(self, camera: str) -> list[Any]:
        if camera not in CAMERAS:
            raise ValueError(f"camera must be one of {', '.join(CAMERAS)}, not {camera}.")
        self._limited("query_points", "get_camera", {"camera": camera})
        seen = self._episode.cameras()[camera]
        return [seen.color, seen.depth, seen.intrinsics, *seen.pose]

    def _look(self) -> None:
        if len(self._images) < MAX_LOOKS:
            self._images.append(self._picture("look"))

    def _picture(self, tag: str) -> Path:
        self._unseen = False
        return self._episode.picture(f"{self._cells:03d}_{len(self._images)}_{tag}")

    def _status(self) -> dict[str, Any]:
        episode = self._episode
        return {
            "sim_time": episode.simulator.sim_time(),
            "time_limit": episode.time_limit,
            "gripper_width": episode.arm.gripper.current_position,
            "cells_left": {"move": self._left("move_eef"), "query": self._left("query_points")},
        }

    def _left(self, kind: str) -> int:
        return CALL_LIMITS[kind] - self._episode.calls[kind]

    def _budget(self) -> str:
        return (
            f"cells left: {self._left('query_points')} that query, {self._left('move_eef')} that move "
            f"(aim for {MOVE_TARGET} that move in all)"
        )


def manual() -> str:
    """REPL_PROMPT.md, with the signatures and docstrings of `robot_api.py` in place of its {{markers}}."""
    sections = {"ROBOT": robot_api.ROBOT, "MATH": robot_api.MATH, "TYPES": robot_api.TYPES}
    described = {name: "\n\n".join(described_as(named) for named in listed) for name, listed in sections.items()}
    return re.sub(r"\{\{(\w+)\}\}", lambda marker: described[marker[1]], PROMPT.read_text())


def described_as(named: Any) -> str:
    """A type's source, or a function's signature and docstring."""
    if isinstance(named, type):
        if issubclass(named, Enum):
            return f"class {named.__name__}(Enum): {', '.join(named.__members__)}"
        return inspect.getsource(named).strip()
    documentation = inspect.getdoc(named) or ""
    signature = re.sub(
        r"\b(?:np|numpy|draft2motion\.types)\.(?=ndarray|CameraObservation)", "", str(inspect.signature(named))
    ).replace("'", "")
    return f'def {named.__name__}{signature}:\n    """' + documentation.replace("\n", "\n    ") + '"""'
