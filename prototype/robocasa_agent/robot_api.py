"""
What an agent can call in its Python session. This file is the whole interface: `readme` shows the agent every name in
ROBOT and MATH with its signature and docstring, and help() shows them again.
Every pose, point and direction is in the robot's frame: on the floor below the arm's mount, x forward, y left, z up.
Lengths are in m. The functions run in a sandbox, and pass each request on to the simulator (`repl.py`).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from geometry import aligned, back_project, project, with_closing_axis

from draft2motion.spatial import (
    Pose,
    Rotation,
    Twist,
    Vector3D,
    advance,
    displacement,
    from_quaternion,
    interpolate,
    net_pose,
    relative_pose,
    rotate,
    scale,
    yaw_pitch_roll,
)
from draft2motion.types import CameraObservation, MotionStatus

OPEN = 0.08  # m, between the fingers of the fully open gripper


class RobotError(Exception):
    """The robot refused a call, for example because the call budget is used up. The message says why."""


class EpisodeOver(BaseException):
    """Stops the running code once the task has succeeded, the time is up, or the agent gave up."""


@dataclass
class MoveResult:
    """How one waypoint ended."""

    status: MotionStatus
    """DONE, STALLED when blocked by contact or out of reach, or INTERRUPTED when it took too long"""
    position_error: float
    """Distance in m between the TCP and the waypoint. Up to 0.01 in free space is normal"""
    rotation_error: float
    """In degrees"""


@dataclass
class GripperResult:
    status: MotionStatus
    """STALLED once the fingers hold an object"""
    width: float
    """Distance in m between the fingers. Below 0.004 after closing, they hold nothing"""


@dataclass
class SurfacePoint:
    position: Vector3D
    normal: Vector3D
    """Unit vector out of the surface, toward the camera. Only a rough guide"""


@dataclass
class Status:
    sim_time: float
    """In s. Only motion and wait() use it up, not your thinking or your code"""
    time_limit: float
    """In s"""
    gripper_width: float
    """In m"""
    cells_left: dict[str, int]
    """How many more cells may "move" and how many may "query" """


def get_current_pose() -> Pose:
    """
    The pose of the TCP, the point between the fingertips. It comes from the arm's joints and is exact.
    In the columns of its rotation, x is the axis along which the fingers close, and z is where the hand points.
    """
    return Pose(*_request("get_current_pose"))


def move_eef(*waypoints: Pose) -> list[MoveResult]:
    """
    Moves the TCP through the waypoints, one after another: each in a straight line while turning steadily, at up to
    0.3 m/s, coming to rest at each. Returns when the last one has ended, with one result per waypoint.
    It does not avoid obstacles. A waypoint that stalls does not stop the ones after it, so to react to contact, move
    one waypoint per call and check its status.
    """
    results = _request("move_eef", waypoints=[[pose.translation, pose.rotation] for pose in waypoints])
    return [MoveResult(MotionStatus[status], position, rotation) for status, position, rotation in results]


def move_home() -> MotionStatus:
    """
    Brings the arm back to its starting posture, turning every joint at once. It frees a wrist turned against its limits,
    which move_eef cannot do.
    """
    return MotionStatus[_request("move_home")]


def set_gripper(width: float) -> GripperResult:
    """Opens or closes the fingers to a distance between them, from 0 (closed, to grasp) to OPEN."""
    status, reached = _request("set_gripper", width=width)
    return GripperResult(MotionStatus[status], reached)


def wait(seconds: float) -> None:
    """Lets simulated time pass while the arm holds still."""
    _request("wait", seconds=seconds)


def look() -> None:
    """
    Adds an image of this moment to the cell's reply, the same three panels as always. You see it only once the cell has
    ended. A cell that moved or queried ends with one anyway, so use this to see what happened in between. Only the
    first 4 of a cell are kept.
    """
    _request("look")


def query_points(camera: str, pixels: Sequence[tuple[float, float]]) -> list[SurfacePoint | None]:
    """
    The 3D points seen at pixels (column u, row v) of one panel, "left", "right" or "hand", from its depth camera.
    None where there is no depth. The points are marked q0, q1, ... in the images until the arm moves.
    """
    found = _request("query_points", camera=camera, pixels=[[float(value) for value in pixel] for pixel in pixels])
    return [None if point is None else SurfacePoint(*point) for point in found]


def get_camera(camera: str) -> CameraObservation:
    """
    The raw image, depth and calibration of "left", "right" or "hand", for your own computation with numpy or cv2.
    Pixels are those of the panels, without the marks. It has the same errors as query_points.
    """
    color, depth, intrinsics, translation, rotation = _request("get_camera", camera=camera)
    return CameraObservation(color, depth, intrinsics, Pose(translation, rotation))


def get_status() -> Status:
    """The clock, the gripper and the budget."""
    return Status(**_request("get_status"))


def hand_rotation(point: Sequence[float], close_axis: Sequence[float] | None = None) -> Rotation:
    """
    The rotation of a hand that points along `point`, such as [0, 0, -1] for straight down, and whose fingers close
    along `close_axis`, made perpendicular to `point`. Its sign does not matter, because the fingers are symmetric.
    Of the rotations that fit, it is the one nearest to the hand's current rotation.
    """
    rotation = aligned(get_current_pose().rotation, np.asarray(point, dtype=float))
    return rotation if close_axis is None else with_closing_axis(rotation, np.asarray(close_axis, dtype=float))


def give_up(reason: str) -> None:
    """Ends the episode as a failure. Say what stopped you."""
    _request("give_up", reason=reason)


ROBOT = [
    get_current_pose,
    move_eef,
    move_home,
    set_gripper,
    wait,
    look,
    query_points,
    get_camera,
    get_status,
    hand_rotation,
    give_up,
]
MATH = [
    net_pose,
    relative_pose,
    interpolate,
    displacement,
    advance,
    scale,
    rotate,
    yaw_pitch_roll,
    from_quaternion,
    project,
    back_project,
]
TYPES = [Pose, Twist, MoveResult, GripperResult, SurfacePoint, Status, CameraObservation, MotionStatus, RobotError]


def _request(name: str, **arguments: Any) -> Any:
    if _connection is None:
        raise RuntimeError("These functions work only inside the agent's Python session.")
    return _connection(name, arguments)


_connection: Callable[[str, dict[str, Any]], Any] | None = None
"Sends a request to the simulator and returns its result. `repl_worker.py` sets it"
