"""
The contract in `draft2motion.types`, implemented for RoboCasa365 with its PandaOmron: a Panda arm on a mobile base.
Everything here forwards to simulation.py, which runs in the container.
"""

import os
import socket
import subprocess
import time
import uuid
import weakref
from collections.abc import Callable, Mapping
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import numpy as np
import zmq
from numpy.typing import NDArray
from .sensors import NONE, REALISTIC, CameraFaults, SensorErrors
from .wire import pack, unpack

from draft2motion.spatial import Pose, Twist
from draft2motion.types import (
    CameraObservation,
    Gripper,
    MotionStatus,
    RobotObservation,
    RobotSimulationServer,
    RobotSimulator,
    Task,
)

IMAGE = "draft2motion-robocasa365"
GPU_ARGUMENTS = ("--gpus", "all", "--env", "NVIDIA_DRIVER_CAPABILITIES=all")
GPU_ARGUMENTS += ("--env", "MUJOCO_GL=egl", "--env", "PYOPENGL_PLATFORM=egl")
X_SOCKETS = "/tmp/.X11-unix"  # where X servers listen, on the host and in the container
START_TIMEOUT = 120.0  # s, for the container to answer
FRAME_RATE = 30  # Hz, of observations. Set by RobotSimulator.step()
CALL_TIMEOUT = 600.0  # s, for one call. A reset may build several kitchens before one is valid
STOP_TIMEOUT = 10  # s, for the simulator to close its window and complete its video before it is killed
LIVENESS_PERIOD = 1.0  # s, between checks that the simulator still runs, while a call waits
ERRORS = {"RuntimeError": RuntimeError, "ValueError": ValueError}


def _remove_container(name: str) -> None:
    subprocess.run(["docker", "stop", "--time", str(STOP_TIMEOUT), name], check=False, capture_output=True)
    subprocess.run(["docker", "rm", "--force", name], check=False, capture_output=True)


def _window_arguments() -> list[str]:
    """Lets the container draw on the host's X display, with the host's login cookie."""
    display = os.environ.get("DISPLAY")
    if not display:
        raise RuntimeError("A window needs an X display, and DISPLAY is not set. Use video_folder instead.")
    arguments = ["--env", f"DISPLAY={display}", "--volume", f"{X_SOCKETS}:{X_SOCKETS}:ro"]
    arguments += ["--hostname", socket.gethostname()]
    authority = Path(os.environ.get("XAUTHORITY", Path.home() / ".Xauthority"))
    if authority.exists():
        arguments += ["--volume", f"{authority}:/tmp/.Xauthority:ro", "--env", "XAUTHORITY=/tmp/.Xauthority"]
    return arguments


def _video_arguments(folder: Path) -> list[str]:
    """Mounts `folder`, and has the videos belong to the user who started the container."""
    folder.mkdir(parents=True, exist_ok=True)
    return ["--volume", f"{folder.resolve()}:/videos", "--env", f"HOST_USER={os.getuid()}:{os.getgid()}"]


def _to_matrix(pose: Pose) -> NDArray[np.float64]:
    matrix = np.eye(4)
    matrix[:3, :3], matrix[:3, 3] = pose.rotation, pose.translation
    return matrix


def _to_pose(matrix: NDArray[np.float64]) -> Pose:
    return Pose(matrix[:3, 3].copy(), matrix[:3, :3].copy())


def _to_camera_observation(fields: dict[str, Any]) -> CameraObservation:
    return CameraObservation(fields["color"], fields["depth"], fields["intrinsics"], _to_pose(fields["pose"]))


class Connection:
    """
    Calls to the server. Errors raised there are raised here.
    `crash` returns why the server stopped, or None while it runs. A call that waits on a stopped server raises that.
    """

    def __init__(self, address: str, crash: Callable[[], str | None]) -> None:
        self._socket = zmq.Context.instance().socket(zmq.REQ)
        self._socket.setsockopt(zmq.LINGER, 0)
        self._socket.connect(address)
        self._crash = crash

    def call(self, method: str, **arguments: Any) -> Any:
        self._socket.send(pack([method, arguments]))
        deadline = time.monotonic() + CALL_TIMEOUT
        while not self._socket.poll(int(LIVENESS_PERIOD * 1000)):
            crash = self._crash()
            if crash is not None:
                raise RuntimeError(f"The simulator stopped during {method}():\n{crash}")
            if time.monotonic() > deadline:
                raise TimeoutError(f"The simulator did not answer {method}() within {CALL_TIMEOUT:.0f} s.")
        reply = unpack(self._socket.recv())
        if "error" in reply:
            raise ERRORS.get(reply["error"], RuntimeError)(f"{method}(): {reply['message']} [{reply['error']}]")
        return reply["result"]

    def close(self) -> None:
        self._socket.close()


class Episode:
    """The latest state received from the server. Every device reads from it, so reading costs no call."""

    def __init__(self, connection: Connection) -> None:
        self._connection = connection
        self._state: dict[str, Any] | None = None

    @property
    def state(self) -> dict[str, Any]:
        if self._state is None:
            raise RuntimeError("Call reset() first.")
        return self._state

    def call(self, method: str, **arguments: Any) -> dict[str, Any]:
        reply = self._connection.call(method, **arguments) or {}
        self._state = {**(self._state or {}), **reply}
        return self._state

    def forget(self) -> None:
        self._state = None

    def start_motion(self, method: str, **arguments: Any) -> "RoboCasaMotion":
        return RoboCasaMotion(self, self.call(method, **arguments)["motion"])


class RoboCasaMotion:
    """A motion that runs in the simulator. Its status changes in step(), and when another motion replaces it."""

    def __init__(self, episode: Episode, number: int) -> None:
        self._episode, self._number = episode, number

    @property
    def status(self) -> MotionStatus:
        """A reset interrupts every motion."""
        return MotionStatus[self._episode.state["motions"].get(self._number, "INTERRUPTED")]

    def end(self) -> None:
        if self.status == MotionStatus.RUNNING:
            self._episode.call("end_motion", number=self._number)


class RoboCasaChassis:
    """The Omron base. Its frame is on the floor below the arm's mount, with x forward."""

    def __init__(self, episode: Episode) -> None:
        self._episode = episode

    @property
    def current_pose(self) -> Pose:
        """In the kitchen's frame."""
        return _to_pose(self._episode.state["chassis_pose"])

    def path_find(self, goal: Pose) -> RoboCasaMotion:
        """
        Drives around obstacles to a pose in the kitchen's frame, of which x, y and yaw count.
        The arm keeps its pose relative to the robot, and counts as part of the robot's shape. A held object does not.
        Raises ValueError if the goal is in collision or cannot be reached.
        """
        yaw = np.arctan2(goal.rotation[1, 0], goal.rotation[0, 0])
        return self._episode.start_motion("path_find", goal=[*map(float, goal.translation[:2]), float(yaw)])

    def drive(self, velocity: Twist) -> None:
        """Holds a velocity along the robot's own axes until the next command. Only x, y and yaw count."""
        planar = [*map(float, velocity.linear[:2]), float(velocity.angular[2])]
        self._episode.call("drive", velocity=planar)


class RoboCasaGripper:
    def __init__(self, episode: Episode) -> None:
        self._episode = episode

    @property
    def current_position(self) -> float:
        return self._episode.state["gripper_position"]

    def move(self, position: float) -> RoboCasaMotion:
        """Stalls once the fingers hold an object, and then keeps squeezing. Opens to 0.08 m."""
        return self._episode.start_motion("move_gripper", position=float(position))


class RoboCasaManipulator:
    """The Panda. Its pose is that of the point between the fingertips: z points out of the hand, and the fingers travel along x."""

    def __init__(self, episode: Episode) -> None:
        self._episode = episode
        self.gripper: Gripper = RoboCasaGripper(episode)

    @property
    def current_pose(self) -> Pose:
        return _to_pose(self._episode.state["manipulator_pose"])

    def move_to(self, pose: Pose) -> RoboCasaMotion:
        """In a straight line, without avoiding obstacles. Done within 5 mm and 2 degrees."""
        return self._episode.start_motion("move_arm", goal=_to_matrix(pose))

    def move_home(self) -> RoboCasaMotion:
        """
        Back to the posture the arm starts in, turning every joint at once. Not in the contract: it undoes a wrist that
        move_to() has turned against its joint limits, from where straight lines can no longer lead out.
        """
        return self._episode.start_motion("move_arm_home")

    def servo(self, pose: Pose) -> None:
        """Takes effect in the next step(), and interrupts a running move_to()."""
        self._episode.call("servo_arm", goal=_to_matrix(pose))


class RoboCasaCamera:
    """An RGB-D camera on the robot, with the errors that `faults` gives it, if any."""

    def __init__(self, episode: Episode, connection: Connection, name: str) -> None:
        self._episode, self._connection = episode, connection
        self._faults: CameraFaults | None = None
        self.name = name

    @property
    def current_observation(self) -> CameraObservation:
        """Rendered on request, so a new mount error shows at once."""
        return self.perceive(self._connection.call("observe_camera", name=self.name))

    def set_mount_error(self, error: Pose) -> None:
        """Lasts until reset(). Replaces the mount error of the server's SensorErrors."""
        self._connection.call("set_mount_error", name=self.name, error=_to_matrix(error))
        self._episode.call("observe")

    def set_faults(self, faults: CameraFaults | None) -> None:
        self._faults = faults
        if faults is not None:
            self.set_mount_error(faults.mount_error)

    def perceive(self, fields: dict[str, Any]) -> CameraObservation:
        """What the camera reports for a frame just rendered."""
        truth = _to_camera_observation(fields)
        if self._faults is None:
            return truth
        rendered_at = self._episode.state["time"]
        return self._faults.observe(truth, lambda: self._gloss(rendered_at), round(rendered_at * FRAME_RATE))

    def _gloss(self, rendered_at: float) -> NDArray[np.float64]:
        if self._episode.state["time"] != rendered_at:
            raise RuntimeError("Read a frame's depth before the next step(). Which surfaces it saw is no longer known.")
        return self._connection.call("camera_gloss", name=self.name)


class RoboCasaSimulator(RobotSimulator):
    """
    A RoboCasa365 kitchen task. The seed picks the kitchen, the objects, the robot's place and the cameras' errors.
    With sensor errors, a frame's depth has to be read before the next step().
    """

    def __init__(
        self, connection: Connection, task: Task, camera_names: tuple[str, ...], sensors: SensorErrors = NONE
    ) -> None:
        self._connection, self._sensors = connection, sensors
        self._episode = Episode(connection)
        self.task = task
        self.chassis = RoboCasaChassis(self._episode)
        self.manipulators = (RoboCasaManipulator(self._episode),)
        self.cameras = tuple(RoboCasaCamera(self._episode, connection, name) for name in camera_names)

    def get_observation(self) -> RobotObservation:
        state = self._episode.state
        cameras: Mapping[str, CameraObservation] = {
            camera.name: camera.perceive(state["cameras"][camera.name]) for camera in self.cameras
        }
        return RobotObservation(
            cameras,
            (_to_pose(state["manipulator_pose"]),),
            (state["gripper_position"],),
            _to_pose(state["chassis_pose"]),
            state["other"],
        )

    def step(self) -> RobotObservation:
        self._episode.call("step")
        return self.get_observation()

    def reset(self, seed: int) -> tuple[str, RobotObservation]:
        self._episode.forget()
        instruction = self._episode.call("reset", seed=seed)["instruction"]
        for camera in self.cameras:
            faults = None if self._sensors == NONE else CameraFaults(self._sensors, seed, camera.name)
            camera.set_faults(faults)
        return instruction, self.get_observation()

    def close(self) -> None:
        self._connection.call("close")

    def success_time(self) -> float | None:
        return self._episode.state["success_time"]

    def passed_time(self) -> float | None:
        """
        The sim_time() when the benchmark's check first passed, however late, or None. Not in the contract, whose
        success_time() does not tell a late success from none.
        """
        return self._episode.state["passed_time"]

    def sim_time(self) -> float:
        return self._episode.state["time"]

    def sim_cpu_time(self) -> float:
        return self._episode.state["cpu_time"]


class RoboCasaServer(RobotSimulationServer):
    """
    One simulator container. It starts when this is made, and is removed by close(), at the end of a `with` block, or
    when Python exits.
    Tasks are those of one of RoboCasa365's task sets: by default "target50", its 50 target tasks, or "pretrain300", those
    it trains on, or "all_tasks". Kitchens and objects come from `split`: "pretrain" has the kitchens RoboCasa trains in,
    and "target" its 10 held-out kitchens.
    `sensors` sets how wrong the cameras are, by default as a real RealSense on an ordinary mount. NONE makes them exact.
    With `gpu`, cameras render on the NVIDIA GPU, some 80 times faster than on the CPU, with slightly different pixels.
    With `window`, each episode shows on the host's X display, at real time at most. With `video_folder`, each episode is
    written there as an mp4, from behind the robot and from its hand. Neither changes what the robot observes, but the
    window draws in the simulator's process, so its work counts in sim_cpu_time().
    """

    def __init__(
        self,
        split: str = "pretrain",
        camera_size: int = 256,
        gpu: bool = False,
        window: bool = False,
        video_folder: Path | None = None,
        task_set: str = "target50",
        sensors: SensorErrors = REALISTIC,
    ) -> None:
        self._split, self._camera_size, self._task_set, self._sensors = split, camera_size, task_set, sensors
        docker_arguments = [*(GPU_ARGUMENTS if gpu else ())]
        server_arguments: list[str] = []
        if window:
            docker_arguments += _window_arguments()
            server_arguments += ["--window"]
        if video_folder is not None:
            docker_arguments += _video_arguments(video_folder)
            server_arguments += ["--videos", "/videos"]
        self._name = f"robocasa-sim-{uuid.uuid4().hex[:8]}"
        self._remove = weakref.finalize(self, _remove_container, self._name)
        try:
            self._connection = self._start(docker_arguments, server_arguments)
        except BaseException:
            self._remove()
            raise

    def _start(self, docker_arguments: list[str], server_arguments: list[str]) -> Connection:
        code = Path(__file__).parent
        command = ["docker", "run", "--detach", "--name", self._name, "--publish", "127.0.0.1::5555"]
        command += [
            "--volume",
            f"{code}:/workspace:ro",
            "--security-opt",
            "label=disable",
            "--env",
            "PYTHONDONTWRITEBYTECODE=1",
        ]
        command += [*docker_arguments, IMAGE, "python", "server.py", *server_arguments]
        subprocess.run(command, check=True, capture_output=True, text=True)
        self._wait_until_ready()
        port = self._docker("port", self._name, "5555").splitlines()[0].rsplit(":", 1)[1]
        return Connection(f"tcp://127.0.0.1:{port}", self._crash)

    def close(self) -> None:
        """Removes the container, and with it any open simulator. Calling it again does nothing."""
        if hasattr(self, "_connection"):
            self._connection.close()
        self._remove()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None
    ) -> None:
        self.close()

    def _docker(self, *arguments: str) -> str:
        return subprocess.run(["docker", *arguments], check=True, capture_output=True, text=True).stdout

    def _crash(self) -> str | None:
        """The end of the simulator's output if its container stopped, else None."""
        command = ["docker", "inspect", "--format", "{{.State.Running}}", self._name]
        state = subprocess.run(command, check=False, capture_output=True, text=True)
        if state.stdout.strip() == "true":
            return None
        if state.returncode != 0:
            return f"The container {self._name} no longer exists."
        return "\n".join(self.logs().splitlines()[-20:])

    def _wait_until_ready(self) -> None:
        deadline = time.monotonic() + START_TIMEOUT
        while "ready" not in self.logs():
            crash = self._crash()
            if crash is not None:
                raise RuntimeError(f"The simulator container stopped:\n{crash}")
            if time.monotonic() > deadline:
                raise TimeoutError(f"The simulator did not start within {START_TIMEOUT:.0f} s:\n{self.logs()}")
            time.sleep(0.2)

    def logs(self) -> str:
        """Everything the simulator printed."""
        result = subprocess.run(["docker", "logs", self._name], check=False, capture_output=True, text=True)
        return result.stdout + result.stderr

    def tasks(self) -> list[Task]:
        entries = self._connection.call("tasks", task_set=self._task_set)
        return [Task(entry["name"], entry["time_limit"]) for entry in entries]

    def task(self, name: str) -> Task:
        """The task with this name. Raises ValueError for a name that is not one of tasks()."""
        tasks = {task.name: task for task in self.tasks()}
        if name not in tasks:
            raise ValueError(
                f"{name} is not in RoboCasa365's task set {self._task_set}. Choose from: {', '.join(tasks)}"
            )
        return tasks[name]

    def load(self, task: Task | str) -> RoboCasaSimulator:
        """
        Takes a task or its name. Raises RuntimeError while another simulator is open.
        The kitchen itself is built in reset().
        """
        if isinstance(task, str):
            task = self.task(task)
        self._connection.call(
            "load",
            task=task.name,
            split=self._split,
            camera_size=self._camera_size,
            task_set=self._task_set,
        )
        names = ("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand")
        return RoboCasaSimulator(self._connection, task, names, self._sensors)
