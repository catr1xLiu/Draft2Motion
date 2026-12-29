"""
One RoboCasa episode behind SOLVE-style tools: the agent looks, queries 3D points, and sends up to 5 keyposes per turn.
It drives the simulator only through the contract in `draft2motion.types`, so the same tools run on any RobotSimulator.
Every pose, point and direction the agent reads or writes is in the robot's frame: on the floor below the arm's mount,
x forward, y left, z up.
"""

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from geometry import aligned, angle_between, query, twisted, with_closing_axis
from overlay import QueryMark, compose, draw_camera, work_surface_heights

from draft2motion.spatial import Pose
from draft2motion.types import CameraObservation, Motion, MotionStatus, RobotSimulator

CAMERAS = {"left": "robot0_agentview_left", "right": "robot0_agentview_right", "hand": "robot0_eye_in_hand"}
MAX_KEYPOSES = 5  # per move_eef, as in SOLVE
MOVE_TIMEOUT = 10.0  # s of simulated time for a home keypose
SETTLE_TIME = 2.5  # s of simulated time a keypose may take beyond its planned duration, before it is cut short
ARM_SPEED, ARM_TURN_SPEED = 0.3, 1.5  # m/s and rad/s, the peaks of RoboCasaManipulator.move_to
GRIPPER_TIMEOUT = 3.0  # s of simulated time for the fingers to open or close
FINGER_TRAVEL = 0.08  # m, between the fingers of the open Panda gripper
EMPTY_GRASP = 0.004  # m, finger gap below which a closed grasp holds nothing
SMALL_ERROR = 10.0  # mm, below which a stalled move in free space is the controller's steady-state error
OVERTIME = 1.5  # times the task's time limit, after which the episode stops. A success past the limit is a TLE

AFTERMATH = 3.0  # s that the simulation goes on after a success, for the video to show how things settle


class Episode:
    """
    The agent's tools, and the record of one episode: an image per call, and the time the simulator spent.
    It ends when the task succeeds, in time or late, or at `overtime` times the time limit.
    """

    def __init__(self, simulator: RobotSimulator, instruction: str, out: Path, overtime: float = OVERTIME) -> None:
        self.simulator, self.instruction, self.out, self.overtime = simulator, instruction, out, overtime
        self.arm = simulator.manipulators[0]
        self.home = self.arm.current_pose
        self.marks: list[QueryMark] = []
        self.calls = {"observe": 0, "query_points": 0, "move_eef": 0, "wait": 0}
        self.keyposes = 0
        (out / "observations").mkdir(parents=True, exist_ok=True)

    @property
    def time_limit(self) -> float:
        return self.simulator.task.time_limit

    @property
    def last_moment(self) -> float:
        return self.overtime * self.time_limit

    def passed_time(self) -> float | None:
        """When the task first succeeded, even past its limit. RoboCasaSimulator has this, but the contract does not."""
        return self.simulator.passed_time()

    def finished(self) -> bool:
        return self.passed_time() is not None or self.simulator.sim_time() >= self.last_moment

    def outcome(self) -> str:
        """success within the time limit, TLE (time limit exceeded) for a success after it, or failure."""
        if self.simulator.success_time() is not None:
            return "success"
        return "failure" if self.passed_time() is None else "TLE"

    def cameras(self) -> dict[str, CameraObservation]:
        observations = self.simulator.get_observation().camera_observations
        return {short: observations[name] for short, name in CAMERAS.items()}

    def picture(self, tag: str) -> Path:
        """Writes what the agent sees now, and returns its path."""
        cameras = self.cameras()
        surfaces = work_surface_heights({name: cameras[name] for name in ("left", "right")})
        tcp = self.arm.current_pose
        panels = [
            draw_camera(camera, short, tcp, surfaces.get(short), self.marks, hand=short == "hand")
            for short, camera in cameras.items()
        ]
        path = self.out / "observations" / f"{tag}.png"
        cv2.imwrite(str(path), cv2.cvtColor(compose(panels), cv2.COLOR_RGB2BGR))
        return path

    def state(self) -> str:
        tcp = self.arm.current_pose
        position, pointing, closing = tcp.translation, tcp.rotation[:, 2], tcp.rotation[:, 0]
        passed = self.passed_time()
        now = self.simulator.sim_time()
        late = (
            f"\nPAST THE TIME LIMIT: a success now counts only as late. The episode stops at {self.last_moment:.1f} s."
        )
        return "\n".join(
            [
                f"TCP position (robot frame, m): {vector(position, 3)}",
                f"TCP point: {vector(pointing, 2)}, close_axis: {vector(closing, 2)}",
                f"fingers: {1000 * self.arm.gripper.current_position:.0f} mm apart (fully open {1000 * FINGER_TRAVEL:.0f})",
                f"sim time: {now:.1f} / {self.time_limit:.1f} s; task success: "
                + ("no" if passed is None else f"yes, at {passed:.1f} s")
                + (late if now > self.time_limit else ""),
            ]
        )

    def query_points(self, arguments: dict[str, Any]) -> dict[str, Any]:
        name = arguments.get("camera", "left")
        if name not in CAMERAS:
            raise ValueError(f"camera must be one of {', '.join(CAMERAS)}, not {name}.")
        camera = self.cameras()[name]
        points = []
        for pixel in arguments["pixels"]:
            label = f"q{len(self.marks)}"
            found = query(camera, (float(pixel[0]), float(pixel[1])))
            if found is None:
                points.append({"label": label, "pixel": pixel, "xyz": None, "note": "no depth there"})
                continue
            point, normal = found
            self.marks.append(QueryMark(label, name, (float(pixel[0]), float(pixel[1])), point))
            points.append({"label": label, "pixel": pixel, "xyz": rounded(point, 3), "normal": rounded(normal, 2)})
        return {"points": points}

    def move_eef(self, arguments: dict[str, Any]) -> dict[str, Any]:
        keyposes = arguments["keyposes"]
        if not 1 <= len(keyposes) <= MAX_KEYPOSES:
            raise ValueError(f"Give 1 to {MAX_KEYPOSES} keyposes, not {len(keyposes)}.")
        plan(self.arm.current_pose, self.home, keyposes)
        self.marks = []
        goal = self.arm.current_pose
        feedback = []
        for index, keypose in enumerate(keyposes):
            if keypose.get("home"):
                feedback.append({"keypose": index, **self.go_home(keypose)})
                goal = self.arm.current_pose
            else:
                goal = target(goal, keypose)
                feedback.append({"keypose": index, **self.reach(goal)})
            self.keyposes += 1
            if "gripper" in keypose and not self.finished():
                feedback[-1].update(self.actuate(keypose["gripper"]))
            if self.finished():
                break
        return {"feedback": feedback}

    def reach(self, goal: Pose) -> dict[str, Any]:
        started = self.simulator.sim_time()
        status = self.follow(self.arm.move_to(goal), planned_duration(self.arm.current_pose, goal) + SETTLE_TIME)
        reached = self.arm.current_pose
        succeeded = status == MotionStatus.INTERRUPTED and self.passed_time() is not None
        result = {
            "status": "TASK_SUCCEEDED" if succeeded else status.name,
            "seconds": round(self.simulator.sim_time() - started, 2),
            "position_error_mm": round(1000 * float(np.linalg.norm(goal.translation - reached.translation)), 1),
            "rotation_error_deg": round(angle_between(goal, reached), 1),
        }
        if status == MotionStatus.STALLED and result["position_error_mm"] < SMALL_ERROR:
            result["note"] = "stopped making progress just short of the target, which the controller often does"
        elif status == MotionStatus.STALLED:
            result["note"] = "stopped short: blocked by contact, or out of reach"
        return result

    def go_home(self, keypose: dict[str, Any]) -> dict[str, Any]:
        """
        Back to the arm's starting posture, joint by joint. Not in the contract: RoboCasaManipulator.move_home() does it,
        and the contract's straight-line move_to cannot leave a wrist turned against its joint limits.
        """
        started = self.simulator.sim_time()
        status = self.follow(self.arm.move_home(), MOVE_TIMEOUT)
        return {"home": True, "status": status.name, "seconds": round(self.simulator.sim_time() - started, 2)}

    def actuate(self, command: str | float) -> dict[str, Any]:
        width = {"open": FINGER_TRAVEL, "close": 0.0}.get(command, command) if isinstance(command, str) else command
        status = self.follow(self.arm.gripper.move(float(width)), GRIPPER_TIMEOUT)
        gap = self.arm.gripper.current_position
        result: dict[str, Any] = {
            "gripper": command,
            "gripper_status": status.name,
            "finger_gap_mm": round(1000 * gap, 1),
        }
        if float(width) == 0.0:
            result["grasp"] = (
                "closed fully: probably EMPTY" if gap < EMPTY_GRASP else f"holding something {1000 * gap:.0f} mm wide"
            )
        return result

    def follow(self, motion: Motion, timeout: float) -> MotionStatus:
        """Steps until the motion ends, the task succeeds, or the timeout passes, which interrupts the motion."""
        deadline = self.simulator.sim_time() + timeout
        while motion.status == MotionStatus.RUNNING and self.simulator.sim_time() < deadline and not self.finished():
            self.simulator.step()
        motion.end()
        return motion.status

    def wait(self, arguments: dict[str, Any]) -> dict[str, Any]:
        deadline = self.simulator.sim_time() + float(arguments.get("seconds", 1.0))
        while self.simulator.sim_time() < deadline and not self.finished():
            self.simulator.step()
        return {"waited_s": float(arguments.get("seconds", 1.0))}

    def linger(self, seconds: float) -> None:
        """Lets the simulation go on after the episode is over, with the arm holding still. The outcome stays."""
        deadline = self.simulator.sim_time() + seconds
        while self.simulator.sim_time() < deadline:
            self.simulator.step()

    def summary(self) -> dict[str, Any]:
        success = self.simulator.success_time()
        return {
            "task": self.simulator.task.name,
            "instruction": self.instruction,
            "outcome": self.outcome(),
            "success": success is not None,
            "success_time_s": success,
            "passed_time_s": self.passed_time(),
            "time_limit_s": self.time_limit,
            "sim_time_s": round(self.simulator.sim_time(), 2),
            "calls": self.calls,
            "keyposes": self.keyposes,
        }


def plan(start: Pose, home: Pose, keyposes: list[dict[str, Any]]) -> list[Pose]:
    """
    Where each keypose leads, from the pose `start`. `home` is the pose of the arm's starting posture.
    Raises ValueError for a keypose that cannot be carried out, so that a bad call is refused before the arm moves.
    """
    goals = []
    for index, keypose in enumerate(keyposes):
        gripper = keypose.get("gripper", "open")
        try:
            if gripper not in ("open", "close") and not 0.0 <= float(gripper) <= FINGER_TRAVEL:
                raise ValueError(f"gripper is open, close or a width from 0 to {FINGER_TRAVEL} m, not {gripper}.")
            if keypose.get("home") and set(keypose) - {"home", "gripper"}:
                raise ValueError("A home keypose takes only gripper besides home.")
            start = home if keypose.get("home") else target(start, keypose)
        except (TypeError, ValueError, IndexError) as error:
            raise ValueError(f"Keypose {index}: {error} Nothing was moved.") from error
        goals.append(start)
    return goals


def target(previous: Pose, keypose: dict[str, Any]) -> Pose:
    """
    The pose a keypose asks for, from the previous one. pos is absolute, offset relative to the previous position, and
    an entry left out or null keeps its value. point turns the hand the shortest way, close_axis then sets the fingers'
    direction, and twist then turns about the pointing direction, in degrees.
    """
    unknown = set(keypose) - {"pos", "offset", "point", "close_axis", "twist", "gripper", "home"}
    if unknown:
        raise ValueError(f"Unknown keypose fields: {', '.join(sorted(unknown))}.")
    if "pos" in keypose and "offset" in keypose:
        raise ValueError("Give pos or offset, not both.")
    position = previous.translation.copy()
    for axis, value in enumerate(keypose.get("pos") or []):
        if value is not None:
            position[axis] = float(value)
    for axis, value in enumerate(keypose.get("offset") or []):
        if value is not None:
            position[axis] += float(value)
    rotation = previous.rotation
    if keypose.get("point") is not None:
        rotation = aligned(rotation, np.asarray(keypose["point"], dtype=float))
    if keypose.get("close_axis") is not None:
        rotation = with_closing_axis(rotation, np.asarray(keypose["close_axis"], dtype=float))
    if keypose.get("twist") is not None:
        rotation = twisted(rotation, float(keypose["twist"]))
    return Pose(position, rotation)


def planned_duration(start: Pose, goal: Pose) -> float:
    """In s, of a minimum-jerk move whose peak speed is the arm's, as move_to plans it."""
    peak_over_mean = 1.875
    distance = float(np.linalg.norm(goal.translation - start.translation))
    return peak_over_mean * max(distance / ARM_SPEED, np.radians(angle_between(start, goal)) / ARM_TURN_SPEED)


def vector(values: np.ndarray, digits: int) -> str:
    return "[" + ", ".join(f"{value:+.{digits}f}" for value in values) + "]"


def rounded(values: np.ndarray, digits: int) -> list[float]:
    return [round(float(value), digits) for value in values]


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=1))
