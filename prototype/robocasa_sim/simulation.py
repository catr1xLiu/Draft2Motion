"""One RoboCasa365 task in MuJoCo, with the clock, cameras and motions that `RobotSimulator` asks for."""

import os
import random
import time
from pathlib import Path
from typing import Any, Protocol

import motions
import mujoco
import numpy as np
import robocasa  # noqa: F401, registers the environments
from robocasa.models.fixtures import counter
from robocasa.utils.dataset_registry import TARGET_TASKS, TASK_SET_REGISTRY
from robocasa.utils.dataset_registry_utils import get_task_horizon
from robocasa.utils.env_utils import create_env

# RoboCasa lists the parts of a counter in a set, whose order follows memory addresses. One seed then put objects left of
# the sink in one process and right of it in the next. Shadowing the builtin in that module keeps the parts in order.
counter.set = dict.fromkeys

BENCHMARK_RATE = 20  # Hz, at which RoboCasa counts its horizon, updates its fixtures and checks for success
FRAME_RATE = 30  # Hz, of observations. Set by RobotSimulator.step()
CAMERAS = ("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand")  # those of the benchmark
VIDEO_CAMERAS = ("robot0_agentview_center", "robot0_eye_in_hand")  # behind the robot, and in its hand
VIDEO_HEIGHT = 480  # px. Each camera's width is its aspect ratio times this, rounded to the codec's 16 px blocks
WINDOW_DISTANCE = 2.5  # m, from the window's camera to the robot
WINDOW_ELEVATION = -30.0  # degrees, of the window's camera above the horizon
COLLISION_GROUP = 0  # robosuite's geom group of collision shapes, which overlap the visual ones

CAMERA_AXES = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]])
"Rotation from the contract's camera axes (x along the view, y left, z up) to MuJoCo's (x right, y up, z backward)"


def benchmark_tasks(task_set: str = "target50") -> list[dict[str, Any]]:
    """
    The tasks of one of RoboCasa365's task sets, such as "target50", its 50 target tasks, or "pretrain300", those it
    trains on. Target tasks come in the order of its registry, grouped as atomic_seen, composite_seen, composite_unseen.
    """
    if task_set == "target50":
        names = [
            name for group in ("atomic_seen", "composite_seen", "composite_unseen") for name in TARGET_TASKS[group]
        ]
    elif task_set in TASK_SET_REGISTRY:
        names = list(TASK_SET_REGISTRY[task_set])
    else:
        raise ValueError(f"{task_set} is not a RoboCasa365 task set. Choose from: {', '.join(TASK_SET_REGISTRY)}")
    return [{"name": name, "time_limit": get_task_horizon(name) / BENCHMARK_RATE} for name in names]


class Camera:
    """A camera whose true mount can differ from its nominal one."""

    def __init__(self, env: Any, name: str, size: int) -> None:
        self._sim = env.sim
        self._model, self._data = env.sim.model._model, env.sim.data._data
        self._name, self._size = name, size
        self._id = self._model.camera(name).id
        self._body = self._model.cam_bodyid[self._id]
        rotation = np.zeros(9)
        mujoco.mju_quat2Mat(rotation, self._model.cam_quat[self._id])
        self._nominal = motions.matrix(self._model.cam_pos[self._id], rotation.reshape(3, 3) @ CAMERA_AXES)

    def set_mount_error(self, error: np.ndarray) -> None:
        actual = self._nominal @ error
        self._model.cam_pos[self._id] = actual[:3, 3]
        mujoco.mju_mat2Quat(self._model.cam_quat[self._id], (actual[:3, :3] @ CAMERA_AXES.T).ravel())
        mujoco.mj_kinematics(self._model, self._data)
        mujoco.mj_camlight(self._model, self._data)

    def gloss(self) -> np.ndarray:
        """How shiny the surface at each pixel is, 0 to 1: its material's specular strength times its shininess."""
        kinds, numbers = np.moveaxis(
            self._sim.render(self._size, self._size, camera_name=self._name, segmentation=True)[::-1], 2, 0
        )
        shine = np.clip(self._model.mat_specular, 0.0, 1.0) * np.clip(self._model.mat_shininess, 0.0, 1.0)
        materials = self._model.geom_matid
        by_geom = np.where(materials >= 0, shine[materials], 0.0)
        is_geom = kinds == mujoco.mjtObj.mjOBJ_GEOM
        return np.where(is_geom, by_geom[np.where(is_geom, numbers, 0)], 0.0).astype(np.float32)

    def observe(self, robot: np.ndarray) -> dict[str, np.ndarray]:
        size = self._size
        color, depth = self._sim.render(size, size, camera_name=self._name, depth=True)
        far = self._model.vis.map.zfar * self._model.stat.extent
        near = self._model.vis.map.znear * self._model.stat.extent
        meters = near / (1.0 - depth.reshape(size, size) * (1.0 - near / far))
        meters[depth.reshape(size, size) >= 1.0] = 0.0
        focal = 0.5 * size / np.tan(np.radians(self._model.cam_fovy[self._id]) / 2)
        center = (size - 1) / 2
        body = motions.matrix(self._data.xpos[self._body], self._data.xmat[self._body])
        return {
            "color": color[::-1, :, ::-1],
            "depth": meters[::-1].astype(np.float32),
            "intrinsics": np.array([[focal, 0.0, center], [0.0, focal, center], [0.0, 0.0, 1.0]]),
            "pose": np.linalg.inv(robot) @ body @ self._nominal,
        }


class View(Protocol):
    """Shows a person the episode, but is invisible to the robot: it adds no observation and changes no state."""

    def show(self, time_now: float) -> None:
        """Called on each frame, with the simulated time in s."""
        ...

    def close(self) -> None: ...


def follow_robot(camera: Any, env: Any) -> None:
    """Points a MuJoCo free camera at the robot from behind, and has it follow the robot."""
    model, data = env.sim.model._model, env.sim.data._data
    base = model.body("mobilebase0_base").id
    camera.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    camera.trackbodyid = base
    camera.lookat[:] = data.subtree_com[base]  # tracking eases toward the body, so it would start at the world's origin
    camera.distance, camera.elevation = WINDOW_DISTANCE, WINDOW_ELEVATION
    camera.azimuth = np.degrees(np.arctan2(data.xmat[base][3], data.xmat[base][0]))


class Window(View):
    """
    MuJoCo's viewer on the host's X display. It follows the robot from behind, and the mouse can orbit or zoom.
    Shows frames at real time at most: it waits when the episode runs faster, and never catches up after a pause.
    """

    def __init__(self, env: Any) -> None:
        import mujoco.viewer

        self._viewer = mujoco.viewer.launch_passive(
            env.sim.model._model,
            env.sim.data._data,
            show_left_ui=False,
            show_right_ui=False,
        )
        with self._viewer.lock():
            self._viewer.opt.geomgroup[COLLISION_GROUP] = 0
            follow_robot(self._viewer.cam, env)
        self._viewer.sync()
        self._wall_time, self._time = time.monotonic(), 0.0

    def show(self, time_now: float) -> None:
        if not self._viewer.is_running():
            return
        due = self._wall_time + time_now - self._time
        delay = due - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        self._wall_time, self._time = max(due, time.monotonic()), time_now
        self._viewer.sync()

    def close(self) -> None:
        self._viewer.close()


class Video(View):
    """An H.264 file at the frame rate, with the view from behind the robot and from its hand side by side."""

    def __init__(self, env: Any, path: Path) -> None:
        import imageio

        self._sim, self._path = env.sim, path
        model = env.sim.model._model
        self._sizes = []
        for name in VIDEO_CAMERAS:
            aspect = model.cam_resolution[model.camera(name).id]
            aspect = aspect[0] / aspect[1] if aspect.min() > 0 else 1.0
            self._sizes.append((name, round(VIDEO_HEIGHT * aspect / 16) * 16))
        self._writer = imageio.get_writer(path, fps=FRAME_RATE, codec="libx264", quality=7, macro_block_size=16)

    def show(self, time_now: float) -> None:
        images = [self._sim.render(width, VIDEO_HEIGHT, camera_name=name)[::-1] for name, width in self._sizes]
        self._writer.append_data(np.hstack(images))

    def close(self) -> None:
        self._writer.close()
        owner = os.environ.get("HOST_USER")
        if owner:
            user, group = map(int, owner.split(":"))
            os.chown(self._path, user, group)


class Simulation:
    """
    Physics runs in steps of 2 ms. Frames fall on the step nearest to each 1/30 s, and the benchmark's own bookkeeping on
    every 25th, so neither clock changes the other.
    """

    def __init__(
        self,
        task: str,
        split: str,
        camera_size: int,
        window: bool = False,
        video_folder: Path | None = None,
        task_set: str = "target50",
    ) -> None:
        limits = {entry["name"]: entry["time_limit"] for entry in benchmark_tasks(task_set)}
        if task not in limits:
            raise ValueError(f"{task} is not in RoboCasa365's task set {task_set}.")
        self._time_limit = limits[task]
        self._camera_size = camera_size
        self._env = create_env(task, split=split)
        self._env.use_camera_obs = False  # Camera renders them instead, only once per frame
        self._ready = False
        self._next_motion = 0
        self._task, self._window, self._video_folder = task, window, video_folder
        self._views: list[View] = []

    def reset(self, seed: int) -> dict[str, Any]:
        """Builds a new kitchen, which takes most of the time of a short episode."""
        self._ready = False
        self._close_views()
        random.seed(seed)
        np.random.seed(seed)
        self._env.unset_ep_meta()
        self._env.rng = np.random.default_rng(seed)
        self._env.reset()
        self._chassis = motions.Chassis(self._env)
        self._arm = motions.Arm(self._env, self._chassis)
        self._gripper = motions.Gripper(self._env)
        motions.hold_torso(self._env)
        self._cameras = {name: Camera(self._env, name, self._camera_size) for name in CAMERAS}
        self._motions: dict[int, motions.Motion] = {}
        self._steps = self._frames = 0
        self._cpu_time = 0.0
        self._passed_time: float | None = None
        self._idle_action = np.zeros(self._env.action_dim)
        self._open_views(seed)
        self._ready = True
        return {"instruction": self._env.get_ep_meta()["lang"], **self.observe()}

    def step(self) -> dict[str, Any]:
        self._require_ready()
        started = time.process_time()
        self.advance_frame()
        observation = self.observe()
        self._cpu_time += time.process_time() - started
        observation["cpu_time"] = self._cpu_time
        for view in self._views:
            view.show(observation["time"])
        return observation

    def _open_views(self, seed: int) -> None:
        """Views see one kitchen each, since reset() builds a new model."""
        if self._window:
            self._views.append(Window(self._env))
        if self._video_folder is not None:
            name = f"{time.strftime('%Y%m%d-%H%M%SZ', time.gmtime())}-{self._task}-seed{seed}.mp4"
            self._views.append(Video(self._env, self._video_folder / name))
        for view in self._views:
            view.show(0.0)

    def _close_views(self) -> None:
        views, self._views = self._views, []
        for view in views:
            view.close()

    def advance_frame(self) -> None:
        """step() without the observation."""
        self._frames += 1
        timestep = self._env.model_timestep
        while self._steps < round(self._frames / FRAME_RATE / timestep):
            self._physics_step(timestep)
        self._env.sim.forward()

    def _physics_step(self, timestep: float) -> None:
        steps_per_check = round(1 / BENCHMARK_RATE / timestep)
        self._env.sim.step1()
        for device in (self._chassis, self._arm, self._gripper):
            device.advance(timestep)
            device.apply()
        self._env._pre_action(self._idle_action, policy_step=self._steps % steps_per_check == 0)
        self._env.sim.step2()
        self._steps += 1
        if self._steps % steps_per_check == 0:
            self._benchmark_tick()

    def _benchmark_tick(self) -> None:
        """What robosuite's own step() does after its physics steps."""
        self._env.timestep += 1
        self._env.cur_time += 1 / BENCHMARK_RATE
        reward, _, _ = self._env._post_action(self._idle_action)
        now = self._steps * self._env.model_timestep
        if self._passed_time is None and reward > 0:
            self._passed_time = now

    def observe(self) -> dict[str, Any]:
        self._require_ready()
        robot = self._chassis.pose
        data = self._env.sim.data._data
        in_time = self._passed_time is not None and self._passed_time <= self._time_limit + 1e-9
        return {
            "cameras": {name: camera.observe(robot) for name, camera in self._cameras.items()},
            "manipulator_pose": self._arm.pose,
            "gripper_position": self._gripper.position,
            "chassis_pose": robot,
            "other": {"qpos": data.qpos.copy(), "qvel": data.qvel.copy()},
            "motions": {number: motion.status for number, motion in self._motions.items()},
            "time": self._steps * self._env.model_timestep,
            "cpu_time": self._cpu_time,
            "success_time": self._passed_time if in_time else None,
            "passed_time": self._passed_time,
        }

    def observe_camera(self, name: str) -> dict[str, np.ndarray]:
        self._require_ready()
        return self._cameras[name].observe(self._chassis.pose)

    def camera_gloss(self, name: str) -> np.ndarray:
        self._require_ready()
        return self._cameras[name].gloss()

    def set_mount_error(self, name: str, error: np.ndarray) -> None:
        self._require_ready()
        self._cameras[name].set_mount_error(error)

    def path_find(self, goal: list[float]) -> dict[str, Any]:
        self._require_ready()
        return self._started(self._chassis.path_find(np.array(goal)))

    def drive(self, velocity: list[float]) -> dict[str, Any]:
        self._require_ready()
        self._chassis.drive(np.array(velocity))
        return self._statuses()

    def move_arm(self, goal: np.ndarray) -> dict[str, Any]:
        self._require_ready()
        return self._started(self._arm.move_to(goal))

    def move_arm_home(self) -> dict[str, Any]:
        self._require_ready()
        return self._started(self._arm.move_home())

    def servo_arm(self, goal: np.ndarray) -> dict[str, Any]:
        self._require_ready()
        self._arm.servo(goal)
        return self._statuses()

    def move_gripper(self, position: float) -> dict[str, Any]:
        self._require_ready()
        return self._started(self._gripper.move(position))

    def end_motion(self, number: int) -> dict[str, Any]:
        self._require_ready()
        for device in (self._chassis, self._arm, self._gripper):
            if device.motion is self._motions[number]:
                device.interrupt()
        return self._statuses()

    def _started(self, motion: motions.Motion) -> dict[str, Any]:
        self._next_motion += 1
        self._motions[self._next_motion] = motion
        return {"motion": self._next_motion, **self._statuses()}

    def _statuses(self) -> dict[str, Any]:
        return {"motions": {number: motion.status for number, motion in self._motions.items()}}

    def _require_ready(self) -> None:
        if not self._ready:
            raise RuntimeError("Call reset() first.")

    def close(self) -> None:
        self._close_views()
        self._env.close()
