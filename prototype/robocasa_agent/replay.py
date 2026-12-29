"""
Replays a finished run's logged actions in the simulator, to record what the run itself did not keep: every frame of the
agent's three cameras, with their poses. The physics is deterministic, so the replay retraces the episode, and it stops
with an error if any call ends at another simulated time, or with another feedback, than the log says.
"""

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parents[2]))
from episode import CAMERAS, Episode, plan, target
from overlay import triad_origin, work_surface_heights
from repl import MOVES, carry_out

from draft2motion.spatial import Pose
from draft2motion.types import CameraObservation, Motion, MotionStatus, RobotObservation
from prototype.robocasa_sim import LEVELS, RoboCasaServer

FRAME_RATE = 30  # Hz, set by RobotSimulator.step()
PANEL_SIZE = 640  # px, of each camera in the recording
JPEG_QUALITY = 97
TIME_TOLERANCE = 1e-6  # s
COMPARED = ("status", "position_error_mm", "finger_gap_mm")  # the feedback of a keypose that the replay must repeat


@dataclass
class View:
    """One camera at one frame: what `geometry.project` needs of a CameraObservation, and the image as a JPEG."""

    jpeg: bytes
    intrinsics: np.ndarray
    pose: Pose

    def image(self) -> np.ndarray:
        return cv2.imdecode(np.frombuffer(self.jpeg, np.uint8), cv2.IMREAD_COLOR)


@dataclass
class Call:
    """One tool call: the frames on either side of it, the agent's time before it in s, and what it drew or planned."""

    tool: str
    thinking: float
    first_frame: int
    last_frame: int
    triads: dict[str, np.ndarray]
    points: list[tuple[str, np.ndarray]] = field(default_factory=list)
    waypoints: list[Pose] = field(default_factory=list)


@dataclass
class Recording:
    """
    An episode's frames, 1/30 s apart from time 0, and its calls. Positions are in the robot's frame.
    The frames after the last call show what came of a success, and `verdict` is the title for them.
    """

    instruction: str
    frames: list[dict[str, View]]
    calls: list[Call]
    verdict: str


class RecordedSimulator:
    """A RobotSimulator that keeps the camera views of every step."""

    def __init__(self, simulator: Any) -> None:
        self._simulator = simulator
        self.frames = [views(simulator.get_observation())]

    def step(self) -> RobotObservation:
        observation = self._simulator.step()
        self.frames.append(views(observation))
        return observation

    def __getattr__(self, name: str) -> Any:
        return getattr(self._simulator, name)


class RepeatedEpisode(Episode):
    """
    An Episode that cuts a keypose short when the log says it was. The time limit of a keypose changed between the runs,
    so today's limit would let some of them go on for longer or shorter.
    """

    logged: list[dict[str, Any]] = []
    "The feedback of the keyposes still to come in this call, without the home ones, which do not go through `reach`"
    _limit: float | None = None

    def reach(self, goal: Pose) -> dict[str, Any]:
        if not self.logged:
            return super().reach(goal)
        entry = self.logged.pop(0)
        cut_short = entry["status"] == MotionStatus.INTERRUPTED.name
        self._limit = entry["seconds"] - 0.5 / FRAME_RATE if cut_short else np.inf
        result = super().reach(goal)
        self._limit = None
        return result

    def follow(self, motion: Motion, timeout: float) -> MotionStatus:
        return super().follow(motion, timeout if self._limit is None else self._limit)


def views(observation: RobotObservation) -> dict[str, View]:
    cameras = observation.camera_observations
    return {short: view(cameras[name]) for short, name in CAMERAS.items()}


def view(camera: CameraObservation) -> View:
    _, jpeg = cv2.imencode(".jpg", camera.color, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    return View(jpeg.tobytes(), camera.intrinsics, camera.pose)


def triads(episode: Episode) -> dict[str, np.ndarray]:
    """Where the reference axes stood in each shoulder camera's image."""
    cameras = episode.cameras()
    surfaces = work_surface_heights({name: cameras[name] for name in ("left", "right")})
    origins = {name: triad_origin(cameras[name], surface) for name, surface in surfaces.items()}
    return {name: origin for name, origin in origins.items() if origin is not None}


def planned(start: Pose, keyposes: list[dict[str, Any]]) -> list[Pose]:
    poses = []
    for keypose in keyposes:
        start = target(start, keypose)
        poses.append(start)
    return poses


def carried_out(episode: Episode, keyposes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """What an earlier version of move_eef did of a call before it refused it at the first invalid keypose."""
    for count in range(len(keyposes), 0, -1):
        try:
            plan(episode.arm.current_pose, episode.home, keyposes[:count])
        except ValueError:
            continue
        return keyposes[:count]
    return []


def check(entry: dict[str, Any], reply: dict[str, Any], sim_time: float) -> None:
    if abs(sim_time - entry["sim_time"]) > TIME_TOLERANCE:
        raise RuntimeError(
            f"The replay is at {sim_time:.3f} s after {entry['tool']}, the log at {entry['sim_time']:.3f}."
        )
    for ours, logged in zip(reply.get("feedback", []), entry["reply"].get("feedback", []), strict=True):
        for key in COMPARED:
            succeeded = "TASK_SUCCEEDED" in (ours.get(key), logged.get(key))  # older logs call it INTERRUPTED
            if ours.get(key) != logged.get(key) and not succeeded:
                raise RuntimeError(
                    f"Keypose {ours['keypose']}: {key} is {ours.get(key)}, the log says {logged.get(key)}."
                )


def repeat(episode: RepeatedEpisode, simulator: RecordedSimulator, entry: dict[str, Any], thinking: float) -> Call:
    tool, arguments = entry["tool"], entry["args"]
    frame = len(simulator.frames) - 1
    call = Call(tool, thinking, frame, frame, triads(episode))
    reply: dict[str, Any] = {}
    if tool == "query_points":
        found = entry["reply"].get("points", [])
        call.points = [(point["label"], np.array(point["xyz"])) for point in found if point["xyz"] is not None]
    elif tool == "move_eef" and "error" in entry["reply"]:
        if entry["sim_time"] > episode.simulator.sim_time() + TIME_TOLERANCE:
            valid = carried_out(episode, arguments["keyposes"])
            call.waypoints = planned(episode.arm.current_pose, valid)
            episode.move_eef({"keyposes": valid})
    elif tool == "move_eef":
        call.waypoints = planned(episode.arm.current_pose, arguments["keyposes"])
        episode.logged = [feedback for feedback in entry["reply"]["feedback"] if not feedback.get("home")]
        reply = episode.move_eef(arguments)
    elif tool == "wait":
        episode.wait(arguments)
    elif tool in MOVES and "error" not in entry["reply"]:
        if tool == "move_poses":
            call.waypoints = [Pose(np.array(position), np.array(turn)) for position, turn in arguments["waypoints"]]
        reply = carry_out(episode, tool, arguments)
    call.last_frame = len(simulator.frames) - 1
    check(entry, reply, episode.simulator.sim_time())
    return call


def verdict(summary: dict[str, Any]) -> str:
    if summary.get("passed_time_s") is None:
        return ""
    late = f", past the {summary['time_limit_s']:g} s limit (TLE)" if summary["outcome"] == "TLE" else ""
    return f"Task succeeded at {summary['passed_time_s']:.1f} s{late}"


def replay(run: Path) -> Recording:
    summary = json.loads((run / "summary.json").read_text())
    settings = json.loads((run / "episode.json").read_text())
    entries = [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines()]
    with RoboCasaServer(
        split=settings["split"],
        camera_size=PANEL_SIZE,
        gpu=True,
        task_set=settings["task_set"],
        sensors=LEVELS[settings.get("sensors", "none")],  # runs from before the levels had exact cameras
    ) as server:
        loaded = server.load(settings["task"])
        instruction, _ = loaded.reset(settings["seed"])
        simulator = RecordedSimulator(loaded)
        overtime = settings.get("overtime", 2.0)  # what it was before runs recorded it
        episode = RepeatedEpisode(simulator, instruction, run, overtime)
        calls = []
        replied = entries[0]["t_recv"]
        for entry in entries:
            calls.append(repeat(episode, simulator, entry, entry["t_recv"] - replied))
            replied = entry["t_reply"]
        episode.linger(summary.get("aftermath_s", 0.0))  # older runs stopped at once
        loaded.close()
    return Recording(instruction, simulator.frames, calls, verdict(summary))
