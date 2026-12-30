from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum, auto
from typing import Any, Literal, NamedTuple, Protocol
import numpy as np
from numpy.typing import NDArray

from draft2motion.spatial import Pose, RotationVector, Twist, Vector3D

Ok = Literal[True]
type Image = NDArray[np.uint8]
"""Image in (H, W, 3) BGR"""
type DepthMap = NDArray[np.float32]
"""Depth in (H, W), in m along the optical axis. 0 is no reading"""

"""
TODO Subjected for revisement. 
Will support force control, so strip away robot controller logic from simulator implementation. 

Communication timing between client <---> server stays the same. step() renames to next() to avoid confusion
run() -> [observation, ...] returns a sequence of observation during the process. 
Manipulator now gets follow(trajectory: list[Waypoint]) -> Motion
"""

class Waypoint(NamedTuple):
    """
    A waypoint [p, F|0, τ|0], used to denote a rigid-movement or contact-rich command point in a trajectory.
    When the robot enters a contact-rich waypoint from rigid-movement, appropriate transition is given.
    A typical trajectory is like:
     - [p0, 0, 0] start trajectory at p0
     - [p1, F1, τ1] moves rigidly to near p1, starts applying force F1 and torque τ1. The arm is allowed to move freely on the **axes of force/torque command**, while being held to p1 in other axes. 
     - After 0.5~1sec, the arm stops exerting force.
     - [p2, 0, 0] retracts the arm.
    """

    pose_command: Pose
    force_command: Vector3D | None
    rotation_command: RotationVector | None


class MotionStatus(Enum):
    RUNNING = auto()
    DONE = auto()
    STALLED = auto()
    INTERRUPTED = auto()


class Motion(Protocol):
    @property
    def status(self) -> MotionStatus: ...

    def end(self) -> None:
        """Interrupts the motion if it is still running."""
        ...


class Chassis(Protocol):
    """
    Chassis of Mobile Robot moving in space.
    Simulations are planner, so 3D coordinates are treated as 2D.
    Most simulations don't model wheel friction, which basically makes an animation.
    """

    @property
    def current_pose(self) -> Pose:
        """Ground truth pose"""
        ...

    def path_find(self, goal: Pose) -> Motion:
        """"""
        ...

    def drive(self, velocity: Twist):
        """"""
        ...


class NoChassis(Chassis):
    """For robots mounted on table"""

    mounted_pose: Pose

    def __init__(self, mounted_pose):
        self.mounted_pose = mounted_pose

    @property
    def current_pose(self) -> Pose:
        return self.mounted_pose

    def path_find(self, goal: Pose) -> Motion:
        raise NotImplementedError("This robot has no chassis, so it cannot path_find().")

    def drive(self, velocity: Twist):
        raise NotImplementedError("This robot has no chassis, so it cannot drive().")


class Gripper(Protocol):
    """The fingers of one arm. Positions are the distance between them in m."""

    @property
    def current_position(self) -> float: ...

    def move(self, position: float) -> Motion:
        """Stalls once the fingers hold an object."""
        ...


class Manipulator(Protocol):
    """All pose relative to robot."""

    gripper: Gripper

    @property
    def current_pose(self) -> Pose:
        "Gets accurate cartesian pose"
        ...

    def move_to(self, pose: Pose) -> Motion:
        "Move to a pose in cartesian space"
        ...

    def servo(self, pose: Pose):
        "Stream pose command in cartesian space"
        ...


@dataclass
class CameraObservation:
    """An RGB-D frame, with the calibration to project it into 3D."""

    color: Image
    depth: DepthMap
    intrinsics: NDArray[np.float64]
    """Pinhole matrix in pixels, shape (3, 3)"""
    pose: Pose
    """Nominal pose relative to robot, without the mount error. The camera looks along x"""


class Camera(Protocol):
    """A simulated camera on the robot or in the scene."""

    name: str

    @property
    def current_observation(self) -> CameraObservation: ...

    def set_mount_error(self, error: Pose) -> None:
        """Moves the camera by an error given in its nominal frame."""
        ...


@dataclass
class RobotObservation:
    camera_observations: Mapping[str, CameraObservation]
    """Keyed by camera name"""
    manipulator_poses: tuple[Pose, ...]
    gripper_positions: tuple[float, ...]
    chassis_pose: Pose
    other: Mapping[str, Any]


@dataclass
class Task:
    """One task of a benchmark. The seed decides how it starts."""

    name: str
    time_limit: float
    """The benchmark's step budget, in simulated seconds"""


class RobotSimulator(Protocol):
    """A loaded task, run one episode at a time."""

    task: Task
    chassis: Chassis
    manipulators: tuple[Manipulator, ...]
    cameras: tuple[Camera, ...]

    def get_observation(self) -> RobotObservation: ...

    def step(self) -> RobotObservation:
        """Advances to the next observation frame, 1/30 s later."""
        ...

    def reset(self, seed: int) -> tuple[str, RobotObservation]:
        """
        Starts an episode, and returns its instruction and first observation.
        The same task and seed give the same start.
        """
        ...

    def close(self) -> None:
        """Unloads the task, so that the server can load another."""
        ...

    def success_time(self) -> float | None:
        """The sim_time() when the benchmark's check first passed within the time limit, or None."""
        ...

    def sim_time(self) -> float:
        """0.0 is reset"""
        ...

    def sim_cpu_time(self) -> float:
        """0.0 is reset, only step() and run() counts as cpu"""
        ...

    def run(self, *motions: Motion, timeout: float = 10.0) -> MotionStatus:
        """
        Steps until every motion ends, or interrupts them after `timeout` simulated seconds.
        Returns the worst status.
        """
        deadline = self.sim_time() + timeout
        while any(motion.status == MotionStatus.RUNNING for motion in motions) and self.sim_time() < deadline:
            self.step()

        for motion in motions:
            motion.end()

        severity = (MotionStatus.DONE, MotionStatus.STALLED, MotionStatus.INTERRUPTED)
        return max((motion.status for motion in motions), key=severity.index, default=MotionStatus.DONE)


class RobotSimulationServer(Protocol):
    """One simulator process, which holds one loaded task at a time."""

    def tasks(self) -> list[Task]:
        """Every task of the benchmark, in a fixed order."""
        ...

    def load(self, task: Task) -> RobotSimulator:
        """Raises RuntimeError while another simulator is open."""
        ...
