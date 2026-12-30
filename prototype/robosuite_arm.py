"""
Plain functions between a control law and a robosuite Panda: read the arm, solve for joint angles, send motor torques.
Every pose, twist and Jacobian is that of the TCP, in the robot base frame.
In the TCP's own axes, the fingers close along x and the hand points along z.
Joint arrays run from base to hand, in rad, rad/s or Nm.
"""

# pyright: reportAttributeAccessIssue=false
# MuJoCo's functions are compiled and ship without type stubs.

from typing import Any

import mujoco
import numpy as np
import robosuite
from numpy.typing import NDArray
from robosuite.controllers import load_composite_controller_config
from robosuite.environments.robot_env import RobotEnv

from draft2motion.spatial import Pose, displacement, relative_pose, scale

type JointArray = NDArray[np.float64]
type Jacobian = NDArray[np.float64]
"""
Shape (6, 7). It maps joint velocities to the TCP's twist, linear then angular.
Its transpose maps a wrench on the TCP to joint torques.
"""

TORQUE_LIMIT = np.array([80.0, 80.0, 80.0, 80.0, 80.0, 12.0, 12.0])  # Nm, from robosuite's panda/robot.xml.
CONTROL_FREQUENCY = 500  # Hz. One torque per physics step, which robosuite sets to 2 ms.


def make_torque_env(task: str = "Lift", viewer: bool = True) -> RobotEnv:
    """A Panda whose motors take raw torques, with nothing added for gravity."""
    config = load_composite_controller_config(controller="BASIC", robot="Panda")
    assert config is not None
    config["body_parts"]["right"] = {
        "type": "JOINT_TORQUE",
        "input_max": TORQUE_LIMIT,
        "input_min": -TORQUE_LIMIT,
        "output_max": TORQUE_LIMIT,
        "output_min": -TORQUE_LIMIT,
        "use_torque_compensation": False,
        "interpolation": None,
        "gripper": {"type": "GRIP"},
    }
    env = robosuite.make(
        task,
        robots="Panda",
        controller_configs=config,
        has_renderer=viewer,
        renderer="mjviewer",
        has_offscreen_renderer=False,
        use_camera_obs=False,
        control_freq=CONTROL_FREQUENCY,
        ignore_done=True,
    )
    env.reset()
    return env


def joint_state(env: RobotEnv) -> tuple[JointArray, JointArray]:
    """The joint positions and velocities now."""
    robot, (_, data) = env.robots[0], _simulation(env)
    return data.qpos[robot._ref_joint_pos_indexes].copy(), data.qvel[robot._ref_joint_vel_indexes].copy()


def forward_kinematics(env: RobotEnv, positions: JointArray) -> tuple[Pose, Jacobian]:
    """The TCP's pose and Jacobian with the arm at `positions`, which need not be where it is now."""
    robot, (model, _) = env.robots[0], _simulation(env)
    data = _arm_at(env, positions, np.zeros_like(positions))
    base, site = model.body(robot.robot_model.root_body).id, robot.eef_site_id["right"]
    base_in_world = Pose(data.xpos[base], data.xmat[base].reshape(3, 3))
    tcp_in_world = Pose(data.site_xpos[site], data.site_xmat[site].reshape(3, 3))

    linear, angular = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, data, linear, angular, site)
    to_base = base_in_world.rotation.T
    jacobian = np.vstack([to_base @ linear, to_base @ angular])
    return relative_pose(base_in_world, tcp_in_world), jacobian[:, robot._ref_joint_vel_indexes]


def bias_torque(env: RobotEnv, positions: JointArray, velocities: JointArray) -> JointArray:
    """The motor torques that cancel gravity and Coriolis forces. Sent alone, they let the arm float."""
    model, _ = _simulation(env)
    torques = np.zeros(model.nv)
    mujoco.mj_rne(model, _arm_at(env, positions, velocities), 0, torques)
    return torques[env.robots[0]._ref_joint_vel_indexes]


def solve_joints(
    env: RobotEnv,
    target: Pose,
    start: JointArray,
    position_tolerance: float = 1e-4,  # m
    angle_tolerance: float = 1e-3,  # rad
    max_iterations: int = 100,
) -> JointArray:
    """
    Joint positions within the limits that put the TCP at `target`. Of the many solutions, it finds one near `start`.
    Raises ValueError if it finds none. That does not prove that `target` is out of reach: another `start` may work.
    """
    model, _ = _simulation(env)
    lower, upper = model.jnt_range[env.robots[0]._ref_joint_indexes].T
    positions = np.clip(start, lower, upper)
    distance = angle = np.inf
    for _ in range(max_iterations):
        pose, jacobian = forward_kinematics(env, positions)
        error = displacement(pose, target)
        distance, angle = np.linalg.norm(error.linear), np.linalg.norm(error.angular)
        if distance < position_tolerance and angle < angle_tolerance:
            return positions
        size = float(np.hypot(distance, angle))
        step = np.concatenate(scale(error, min(1.0, 0.5 / size)))  # At most 0.5 m and rad, to stay near-linear.
        damping = 1e-3 * min(1.0, size) * np.eye(6)  # Keeps joint steps small near a singularity.
        positions = positions + jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + damping, step)
        positions = np.clip(positions, lower, upper)
    raise ValueError(f"No joint positions found for {target}: still {distance:.4f} m and {angle:.4f} rad away.")


def send_torque(env: RobotEnv, torque: JointArray, gripper: float = -1.0) -> JointArray:
    """
    Applies the motor torques for one physics step of 2 ms, and returns them as applied, clipped to TORQUE_LIMIT.
    `gripper` is -1 to open and 1 to close. Raises ValueError for a torque that is not finite, before anything moves.
    """
    if not np.isfinite(torque).all():
        raise ValueError(f"The torque is not finite: {torque}")
    env.step(np.append(torque, gripper)[: env.action_dim])  # Wipe's hand has no fingers, so no gripper value.
    _, data = _simulation(env)
    return data.ctrl[env.robots[0]._ref_arm_joint_actuator_indexes].copy()


def _simulation(env: RobotEnv) -> tuple[Any, Any]:
    """MuJoCo's own model and data. robosuite replaces both on `env.reset()`, so look them up at every use."""
    simulation: Any = env.sim
    return simulation.model._model, simulation.data._data


def _arm_at(env: RobotEnv, positions: JointArray, velocities: JointArray) -> mujoco.MjData:
    """A copy of the scene with the arm in another state, so that the simulation itself is never touched."""
    robot, (model, now) = env.robots[0], _simulation(env)
    data = mujoco.MjData(model)
    data.qpos[:] = now.qpos
    data.qvel[:] = now.qvel
    data.qpos[robot._ref_joint_pos_indexes] = positions
    data.qvel[robot._ref_joint_vel_indexes] = velocities
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    mujoco.mj_comVel(model, data)
    return data
