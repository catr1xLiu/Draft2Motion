"""
Motions of the PandaOmron, advanced once per physics step.
Each device holds one goal. A motion moves that goal, and a new motion or a direct command interrupts the one before.
Frames: "world" is MuJoCo's, "robot" is the chassis. Poses here are 4x4 matrices.
"""

from typing import Any, Protocol

import mujoco
import navigation
import numpy as np
from scipy.spatial.transform import Rotation

RUNNING, DONE, STALLED, INTERRUPTED = "RUNNING", "DONE", "STALLED", "INTERRUPTED"

ARM_SPEED = 0.3  # m/s, peak speed of the gripper along a move_to
ARM_TURN_SPEED = 1.5  # rad/s, peak turning speed of the gripper along a move_to
ARM_GOAL_LEAD = 0.05  # m, largest position error given to the controller. RoboCasa's own action limit
ARM_GOAL_TURN_LEAD = 0.5  # rad, the same for orientation
ARM_TOLERANCE = 0.005  # m
ARM_TURN_TOLERANCE = 0.035  # rad, 2 degrees
FINGER_TRAVEL = 0.08  # m, between the fingers of a fully open Panda gripper
FINGER_SPEED = 0.16  # m/s, the speed at which RoboCasa's own controller ramps the command
FINGER_TOLERANCE = 0.002  # m
CHASSIS_SPEED = 0.5  # m/s, along a path
CHASSIS_TURN_SPEED = 0.8  # rad/s, along a path
CHASSIS_GAIN = 4.0  # 1/s, from pose error to velocity
CHASSIS_LEAD = 0.15  # m or rad, how far the chassis may trail the path before the path waits
CHASSIS_TOLERANCE = 0.01  # m
CHASSIS_TURN_TOLERANCE = 0.015  # rad
STALL_TIME = 0.5  # s without progress
ELBOW_LIMIT = -0.5  # rad, of the Panda's elbow, whose own limit at -0.07 is a straight arm
JOINT_SPEED = 0.8  # rad/s, peak speed of the joint that turns furthest along a move_home
JOINT_GAIN = 100.0  # 1/s^2, of the joint servo a move_home uses, critically damped and scaled by the mass matrix
JOINT_TOLERANCE = 0.02  # rad


def matrix(position: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = np.reshape(rotation, (3, 3)), position
    return pose


def turn_between(start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """Rotation vector in rad that takes start to end, in the axes both poses are given in."""
    return Rotation.from_matrix(end[:3, :3] @ start[:3, :3].T).as_rotvec()


def moved(start: np.ndarray, shift: np.ndarray, turn: np.ndarray) -> np.ndarray:
    return matrix(start[:3, 3] + shift, Rotation.from_rotvec(turn).as_matrix() @ start[:3, :3])


def shortened(vector: np.ndarray, limit: float) -> np.ndarray:
    return vector * min(1.0, limit / max(float(np.linalg.norm(vector)), 1e-9))


class StallDetector:
    """Reports when an error has not shrunk by `progress` for STALL_TIME."""

    def __init__(self, progress: float) -> None:
        self._progress = progress
        self._best = np.inf
        self._waited = 0.0

    def stalled(self, error: float, dt: float) -> bool:
        if error < self._best - self._progress:
            self._best, self._waited = error, 0.0
        else:
            self._waited += dt
        return self._waited > STALL_TIME


class Motion(Protocol):
    status: str

    def advance(self, dt: float) -> None:
        """Moves the device's goal, and updates status."""
        ...


class Device:
    """Something that follows one motion at a time."""

    motion: Motion | None = None

    def start(self, motion: Motion) -> Motion:
        self.interrupt()
        self.motion = motion
        return motion

    def interrupt(self) -> None:
        """Stops where it is, if a motion is running."""
        if self.motion is not None and self.motion.status == RUNNING:
            self.motion.status = INTERRUPTED
            self.hold()

    def advance(self, dt: float) -> None:
        if self.motion is not None and self.motion.status == RUNNING:
            self.motion.advance(dt)

    def hold(self) -> None:
        raise NotImplementedError


class Chassis(Device):
    """The Omron base: two slides and a hinge, driven by velocity servos that fight dry friction."""

    def __init__(self, env: Any) -> None:
        self._model, self._data = env.sim.model._model, env.sim.data._data
        self._controller = env.robots[0].composite_controller.part_controllers["base"]
        self._controller.set_goal = lambda action: None
        self.body = self._model.body("mobilebase0_base").id
        joints = [self._model.joint(f"mobilebase0_joint_mobile_{name}") for name in ("forward", "side", "yaw")]
        actuators = [self._model.actuator(f"mobilebase0_actuator_mobile_{name}") for name in ("forward", "side", "yaw")]
        self._joints = np.array([joint.id for joint in joints])
        self._qpos = np.array([joint.qposadr[0] for joint in joints])
        self._dofs = np.array([joint.dofadr[0] for joint in joints])
        self._limits = np.array([actuator.ctrlrange[1] for actuator in actuators])
        self._deadband = np.array(
            [self._model.dof_frictionloss[dof] / actuator.gainprm[0] for dof, actuator in zip(self._dofs, actuators)]
        )
        self.velocity = np.zeros(3)
        "Commanded x and y in m/s and yaw in rad/s, at the robot's origin and along its own axes"

    @property
    def pose(self) -> np.ndarray:
        """In the world, on the floor and upright."""
        x, y, yaw = self.planar_pose
        return matrix(np.array([x, y, 0.0]), Rotation.from_euler("z", yaw).as_matrix())

    @property
    def planar_pose(self) -> navigation.PlanarPose:
        rotation = self._data.xmat[self.body].reshape(3, 3)
        x, y = self._data.xpos[self.body, :2]
        return np.array([x, y, np.arctan2(rotation[1, 0], rotation[0, 0])])

    def drive(self, velocity: np.ndarray) -> None:
        self.interrupt()
        self.velocity = velocity

    def hold(self) -> None:
        self.velocity = np.zeros(3)

    def path_find(self, goal: navigation.PlanarPose) -> Motion:
        self._check_free(goal)
        geoms = navigation.collision_geoms(self._model)
        bodies = self._model.geom_bodyid[geoms]
        own = self._model.body_rootid[bodies] == self._model.body_rootid[self.body]
        robot = navigation.prisms(self._model, self._data, geoms[own], self.planar_pose)
        obstacles = navigation.prisms(self._model, self._data, geoms[~own], np.zeros(3))
        return self.start(FollowPath(self, navigation.find_path(robot, obstacles, self.planar_pose, goal)))

    def _check_free(self, goal: navigation.PlanarPose) -> None:
        """Raises ValueError if the robot, as it is posed now, would touch something at the goal."""
        scratch = mujoco.MjData(self._model)
        scratch.qpos[:] = self._data.qpos
        mujoco.mj_kinematics(self._model, scratch)
        root = self._model.body_rootid[self.body]
        for _ in range(2):
            rotation = scratch.xmat[self.body].reshape(3, 3)
            yaw_error = goal[2] - np.arctan2(rotation[1, 0], rotation[0, 0])
            scratch.qpos[self._qpos[2]] += yaw_error
            mujoco.mj_kinematics(self._model, scratch)
            shift = np.append(goal[:2] - scratch.xpos[self.body, :2], 0.0)
            scratch.qpos[self._qpos[:2]] += scratch.xaxis[self._joints[:2]] @ shift
            mujoco.mj_kinematics(self._model, scratch)
        mujoco.mj_forward(self._model, scratch)
        for contact in scratch.contact:
            first, second = (int(self._model.geom_bodyid[geom]) for geom in contact.geom)
            touches_robot = (self._model.body_rootid[first] == root) != (self._model.body_rootid[second] == root)
            floor = mujoco.mjtGeom.mjGEOM_PLANE in self._model.geom_type[contact.geom]
            if touches_robot and not floor and contact.dist < -0.005:
                names = " and ".join(self._model.body(body).name for body in (first, second))
                raise ValueError(f"The goal is in collision: {names} touch.")

    def apply(self) -> None:
        """Turns the commanded velocity into joint servo commands, with the friction deadband added."""
        yaw = self.planar_pose[2]
        turn = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        lever = self._data.xpos[self.body, :2] - self._data.xanchor[self._joints[2], :2]
        spin = self.velocity[2]
        world = turn @ self.velocity[:2] - spin * np.array([-lever[1], lever[0]])
        joint_velocity = np.append(self._data.xaxis[self._joints[:2], :2] @ world, spin)
        smooth_sign = np.clip(joint_velocity / 0.01, -1.0, 1.0)
        command = joint_velocity + self._deadband * smooth_sign
        self._controller.goal_qvel = np.clip(command / self._limits, -1.0, 1.0)


class FollowPath:
    """Drives along poses (N, 3) in the world. The target moves on only while the chassis keeps up."""

    def __init__(self, chassis: Chassis, path: np.ndarray) -> None:
        self.status = RUNNING
        self._chassis, self._path = chassis, path
        steps = np.diff(path, axis=0)
        durations = np.maximum(
            np.linalg.norm(steps[:, :2], axis=1) / CHASSIS_SPEED, np.abs(steps[:, 2]) / CHASSIS_TURN_SPEED
        )
        self._times = np.concatenate([[0.0], np.cumsum(durations)])
        self._time = 0.0
        self._stall = StallDetector(progress=0.003)

    def advance(self, dt: float) -> None:
        target = np.array([np.interp(self._time, self._times, column) for column in self._path.T])
        pose = self._chassis.planar_pose
        error = target - pose
        error[2] = (error[2] + np.pi) % (2 * np.pi) - np.pi
        distance, angle = np.linalg.norm(error[:2]), abs(error[2])
        arrived = self._time >= self._times[-1]
        if distance < CHASSIS_LEAD and angle < CHASSIS_LEAD:
            self._time = min(self._time + dt, self._times[-1])

        cos, sin = np.cos(pose[2]), np.sin(pose[2])
        ahead = np.array([[cos, sin], [-sin, cos]]) @ error[:2]
        linear = shortened(CHASSIS_GAIN * ahead, 1.4 * CHASSIS_SPEED)
        angular = np.clip(CHASSIS_GAIN * error[2], -1.4 * CHASSIS_TURN_SPEED, 1.4 * CHASSIS_TURN_SPEED)
        self._chassis.velocity = np.append(linear, angular)

        if arrived and distance < CHASSIS_TOLERANCE and angle < CHASSIS_TURN_TOLERANCE:
            self.status = DONE
        elif self._stall.stalled(self._times[-1] - self._time + distance + angle, dt):
            self.status = STALLED
        if self.status != RUNNING:
            self._chassis.hold()


def hold_torso(env: Any) -> None:
    """
    Holds the lift between the base and the arm, which carries the arm and the shoulder cameras, at its starting height.
    RoboCasa's own controller takes its goal as a change from where the torso is, so under a load it would sink at every
    tick and stay down.
    """
    controller = env.robots[0].composite_controller.part_controllers["torso"]
    controller.set_goal = lambda action: None
    controller.goal_qpos = env.sim.data.qpos[controller.qpos_index].copy()


class Arm(Device):
    """
    The Panda under RoboCasa's operational-space controller, which is given absolute goals in place of deltas.
    Its elbow stops short of straight: a straight arm is singular, so the controller could not bend it again, and every
    later motion would stall. A move_home instead servos the joints, which undoes a wrist the controller has contorted.
    """

    def __init__(self, env: Any, chassis: Chassis) -> None:
        self._data = env.sim.data._data
        self._chassis = chassis
        self._controller = env.robots[0].composite_controller.part_controllers["right"]
        self._controller.set_goal = lambda action: None
        model = env.sim.model._model
        self._grip = model.site("gripper0_right_grip_site").id
        self._mount = model.site("robot0_right_center").id
        model.jnt_range[model.joint("robot0_joint4").id, 1] = ELBOW_LIMIT
        self._joints = self._controller.qpos_index
        self.home_joints = self.joints
        self.joint_goal: np.ndarray | None = None
        operational_space = self._controller.run_controller
        self._controller.run_controller = lambda: (
            operational_space() if self.joint_goal is None else self._joint_servo()
        )
        self.goal = self.pose

    @property
    def joints(self) -> np.ndarray:
        return self._data.qpos[self._joints].copy()

    @property
    def pose(self) -> np.ndarray:
        """The point between the fingertips, in the robot's frame."""
        return np.linalg.inv(self._chassis.pose) @ self._site(self._grip)

    def _site(self, site: int) -> np.ndarray:
        return matrix(self._data.site_xpos[site], self._data.site_xmat[site])

    def move_to(self, goal: np.ndarray) -> Motion:
        self.interrupt()
        return self.start(MoveArm(self, goal))

    def move_home(self) -> Motion:
        self.interrupt()
        return self.start(MoveJoints(self, self.home_joints))

    def servo(self, goal: np.ndarray) -> None:
        self.interrupt()
        self.goal = goal

    def hold(self) -> None:
        self.joint_goal = None
        self.goal = self.pose

    def _joint_servo(self) -> np.ndarray:
        """Torques that take the joints to joint_goal, in place of those of the operational-space controller."""
        controller = self._controller
        controller.update(force=True)
        error = self.joint_goal - controller.joint_pos
        acceleration = JOINT_GAIN * error - 2 * np.sqrt(JOINT_GAIN) * controller.joint_vel
        controller.torques = controller.mass_matrix @ acceleration + controller.torque_compensation
        return controller.torques

    def apply(self) -> None:
        """Hands the goal to the controller, no further ahead of the arm than RoboCasa's own actions can ask."""
        current = self.pose
        shift = shortened(self.goal[:3, 3] - current[:3, 3], ARM_GOAL_LEAD)
        turn = shortened(turn_between(current, self.goal), ARM_GOAL_TURN_LEAD)
        in_mount = np.linalg.inv(self._site(self._mount)) @ self._chassis.pose @ moved(current, shift, turn)
        self._controller.goal_pos, self._controller.goal_ori = in_mount[:3, 3], in_mount[:3, :3]


class MoveArm:
    """A straight line and a steady turn, with a minimum-jerk speed profile. A stalled arm rests where it stopped."""

    def __init__(self, arm: Arm, goal: np.ndarray) -> None:
        self.status = RUNNING
        self._arm, self._start, self._goal = arm, arm.pose, goal
        self._shift = goal[:3, 3] - self._start[:3, 3]
        self._turn = turn_between(self._start, goal)
        peak_over_mean = 1.875  # of a minimum-jerk profile
        slowest = max(np.linalg.norm(self._shift) / ARM_SPEED, np.linalg.norm(self._turn) / ARM_TURN_SPEED)
        self._duration = max(peak_over_mean * slowest, 1e-3)
        self._time = 0.0
        self._stall = StallDetector(progress=0.001)

    def advance(self, dt: float) -> None:
        self._time += dt
        fraction = min(self._time / self._duration, 1.0)
        progress = 10 * fraction**3 - 15 * fraction**4 + 6 * fraction**5
        self._arm.goal = moved(self._start, progress * self._shift, progress * self._turn)
        if fraction < 1.0:
            return
        current = self._arm.pose
        distance = np.linalg.norm(self._goal[:3, 3] - current[:3, 3])
        angle = np.linalg.norm(turn_between(current, self._goal))
        if distance < ARM_TOLERANCE and angle < ARM_TURN_TOLERANCE:
            self.status = DONE
        elif self._stall.stalled(float(distance + 0.1 * angle), dt):
            self.status = STALLED
            self._arm.hold()


class MoveJoints:
    """Every joint in a straight line to its goal, with a minimum-jerk speed profile. A stalled arm rests where it stopped."""

    def __init__(self, arm: Arm, goal: np.ndarray) -> None:
        self.status = RUNNING
        self._arm, self._start, self._goal = arm, arm.joints, goal
        peak_over_mean = 1.875  # of a minimum-jerk profile
        self._duration = max(peak_over_mean * float(np.abs(goal - self._start).max()) / JOINT_SPEED, 1e-3)
        self._time = 0.0
        self._stall = StallDetector(progress=0.002)

    def advance(self, dt: float) -> None:
        self._time += dt
        fraction = min(self._time / self._duration, 1.0)
        progress = 10 * fraction**3 - 15 * fraction**4 + 6 * fraction**5
        self._arm.joint_goal = self._start + progress * (self._goal - self._start)
        if fraction < 1.0:
            return
        error = float(np.abs(self._goal - self._arm.joints).max())
        if error < JOINT_TOLERANCE:
            self.status = DONE
            self._arm.hold()
        elif self._stall.stalled(error, dt):
            self.status = STALLED
            self._arm.hold()


class Gripper(Device):
    """Two fingers under position servos of limited force, so a goal inside an object squeezes it."""

    def __init__(self, env: Any) -> None:
        model, self._data = env.sim.model._model, env.sim.data._data
        self._model_gripper = env.robots[0].gripper["right"]
        self._controller = env.robots[0].composite_controller.part_controllers["right_gripper"]
        self._qpos = [model.joint(f"gripper0_right_finger_joint{finger}").qposadr[0] for finger in (1, 2)]
        self.goal = self.position

    @property
    def position(self) -> float:
        """Distance between the fingers in m."""
        return float(self._data.qpos[self._qpos[0]] - self._data.qpos[self._qpos[1]])

    def move(self, position: float) -> Motion:
        if not 0.0 <= position <= FINGER_TRAVEL:
            raise ValueError(f"The gripper opens from 0 to {FINGER_TRAVEL} m, not to {position} m.")
        self.interrupt()
        return self.start(MoveFingers(self, position))

    def hold(self) -> None:
        self.goal = self.position

    def apply(self) -> None:
        """The servo takes -1 as closed and 1 as open, mirrored for the second finger."""
        command = 2 * self.goal / FINGER_TRAVEL - 1
        self._model_gripper.current_action = np.array([command, -command])
        self._controller.set_goal(self._model_gripper.current_action)


class MoveFingers:
    """Ramps the goal to a position. Once stalled, the goal stays there, so that the grip keeps its force."""

    def __init__(self, gripper: Gripper, position: float) -> None:
        self.status = RUNNING
        self._gripper, self._position = gripper, position
        self._stall = StallDetector(progress=0.0005)

    def advance(self, dt: float) -> None:
        remaining = self._position - self._gripper.goal
        self._gripper.goal += float(np.clip(remaining, -FINGER_SPEED * dt, FINGER_SPEED * dt))
        error = abs(self._position - self._gripper.position)
        if self._gripper.goal == self._position and error < FINGER_TOLERANCE:
            self.status = DONE
        elif self._stall.stalled(error, dt):
            self.status = STALLED
            self._gripper.goal = self._position
