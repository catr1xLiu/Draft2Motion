"""
Aliases for 3D spatial computation, shared by the entire codebase.
Uses standard linear algebra to represent rotations and poses, which makes the code more intuitive.
Axes follow the standard convention: right-handed, with z up wherever a frame has an up.
A device whose SDK reports other axes converts them to this convention with a Matrix3D, in its own class.
"""

from __future__ import annotations
import math
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation as SciPyRotation

type Vector3D = NDArray[np.float64]
r"""
A 3D vector, shape (3,). Could represent position, velocity or force.
"""

type Rotation = NDArray[np.float64]
r"""
A rotation in 3D space, represented as a transformation matrix, shape (3,3).
If an object has rotation $[R]$, the direction $\hat{n}$ in the object frame is $[R]\,\hat{n}$ in the global frame.
"""

type Matrix3D = NDArray[np.float64]
"""
A linear map in 3D space, shape (3,3): a stiffness, a damping or a mass, or a change of axis convention, which can flip handedness.
A Rotation is the special case that is orthonormal with determinant +1.
"""

type RotationVector = NDArray[np.float64]
"""
A 3D rotation delta as a rotation vector, shape (3,).
Its direction represents the axis of rotation, and its magnitude is the angle rotated, following the right-hand rule.
"""


class Pose(NamedTuple):
    r"""
    The pose of an object, relative to some chosen frame.
    Given a local point $\vec{p}$ on the object, the point's position in the global frame is:
    $$ T(\vec{p}) = [R]\vec{p} + t $$
    """

    translation: Vector3D
    rotation: Rotation


type RotVecPose = NDArray[np.float64]
r"""
A TCP pose, shape (6,): position $x, y, z$ in m, then rotation vector $r_x, r_y, r_z$ in rad, in the base frame.
"""


class Twist(NamedTuple):
    """
    Instantaneous spatial velocity or infinitesimal delta, relative to some chosen frame.
    Represented as a translational difference and a rotational difference.
    """

    linear: Vector3D
    angular: RotationVector


class Wrench(NamedTuple):
    r"""
    A force and a torque about a chosen point, in N and N m.
    Unlike a Twist's, the torque changes with the point: about one displaced by $\vec{d}$ it is $\vec{\tau} - \vec{d}\times\vec{f}$.
    """

    force: Vector3D
    torque: Vector3D


type RotVecVelocity = NDArray[np.float64]
r"""
A TCP velocity, shape (6,): linear $v_x, v_y, v_z$ in m/s, then angular rotation vector $\omega_x, \omega_y, \omega_z$ in rad/s, in the base frame.
The rotation vector's direction is the axis of rotation, and its magnitude is the angular speed in radians per second.
"""


# <--- Constant Definitions --->
def base_pose() -> Pose:
    """The pose of the chosen frame itself: no translation and no rotation."""
    return Pose(np.array([0.0, 0.0, 0.0]), np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]))


def zero_twist() -> Twist:
    """No motion: zero linear and angular parts."""
    return Twist(np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0]))


def zero_wrench() -> Wrench:
    """No load: zero force and torque."""
    return Wrench(np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0]))


def yaw_pitch_roll(yaw: float, pitch: float, roll: float) -> Rotation:
    r"""
    A new instance of a rotation represented by Euler angles (yaw, pitch, roll).
    Yaw, pitch and roll are applied in order, each on the transformed frame:
    $$ [R] = R_z(\psi)\,R_y(\theta)\,R_x(\phi) $$
    """
    c, s = math.cos(yaw), math.sin(yaw)
    about_z = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    c, s = math.cos(pitch), math.sin(pitch)
    about_y = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    c, s = math.cos(roll), math.sin(roll)
    about_x = np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
    return about_z @ about_y @ about_x


# <--- Conversions --->
def from_quaternion(quaternion: NDArray[np.float64]) -> Rotation:
    """The rotation matrix of a quaternion in scalar-last order (x, y, z, w). A new array."""
    return SciPyRotation.from_quat(quaternion).as_matrix()


def from_rot_vec_pose(rot_vec_pose: RotVecPose) -> Pose:
    """The pose of a RotVec pose, its rotation vector turned into a rotation matrix. New arrays."""
    rot_vec_pose = np.asarray(rot_vec_pose, dtype=np.float64)
    return Pose(rot_vec_pose[:3].copy(), SciPyRotation.from_rotvec(rot_vec_pose[3:]).as_matrix())


def to_rot_vec_pose(pose: Pose) -> RotVecPose:
    """The RotVec pose of a pose. Its rotation vector has magnitude at most $\\pi$, the shorter way round."""
    return np.concatenate([pose.translation, SciPyRotation.from_matrix(pose.rotation).as_rotvec()])


def from_rot_vec_velocity(rot_vec_velocity: RotVecVelocity) -> Twist:
    """The twist of a RotVec velocity: its first three values are linear, the last three angular. New arrays."""
    rot_vec_velocity = np.asarray(rot_vec_velocity, dtype=np.float64)
    return Twist(rot_vec_velocity[:3].copy(), rot_vec_velocity[3:].copy())


def to_rot_vec_velocity(velocity: Twist) -> RotVecVelocity:
    """The RotVec velocity of a twist: linear, then angular."""
    return np.concatenate([velocity.linear, velocity.angular])


# <--- Computation --->


def rotate(rotation: Rotation, vector: Vector3D) -> Vector3D:
    r"""The vector turned by the rotation, $[R]\vec{v}$: a direction in the object frame, given in the global frame."""
    return rotation @ vector


def relative_pose(observer: Pose, target: Pose) -> Pose:
    r"""
    The target's pose as seen by the observer, from both poses in the same frame:
    $$ [R] = [R_o]^T[R_t], \qquad t = [R_o]^T(t_t - t_o) $$
    """
    to_observer = observer.rotation.T
    return Pose(to_observer @ (target.translation - observer.translation), to_observer @ target.rotation)


def net_pose(observer: Pose, relative: Pose) -> Pose:
    r"""
    The pose of an object in the observer's frame of reference, from the observer's pose and the object's pose as seen by the observer.
    It undoes relative_pose: net_pose(observer, relative_pose(observer, target)) is target.
    $$ [R] = [R_o][R_r], \qquad t = [R_o]\,t_r + t_o $$
    """
    return Pose(observer.rotation @ relative.translation + observer.translation, observer.rotation @ relative.rotation)


def interpolate(start: Pose, end: Pose, t: float) -> Pose:
    """
    The pose a fraction t of the way from start to end: start at t = 0, end at t = 1.
    The origin moves along the straight line between them, and the object turns at a constant rate about one fixed axis (slerp).
    """
    return advance(start, scale(displacement(start, end), t))


def displacement(start: Pose, end: Pose) -> Twist:
    r"""
    The motion from start to end, in the axes of the frame both poses are given in.
    linear is the origin's change in position, $t_e - t_s$.
    angular is the rotation vector of $[R_e][R_s]^T$, a turn about the object's own origin.
    It is undone by advance: advance(start, displacement(start, end)) is end.
    """
    return Twist(
        end.translation - start.translation, SciPyRotation.from_matrix(end.rotation @ start.rotation.T).as_rotvec()
    )


def advance(start: Pose, displacement: Twist) -> Pose:
    """
    The pose after start moves by displacement, given in the axes of the frame start is given in.
    The origin moves by linear, and the object turns by angular about its own origin, so a pure turn leaves the origin in place.
    A velocity held constant in these axes for dt moves start to advance(start, scale(velocity, dt)) exactly: a straight line and a steady turn.
    """
    turn = SciPyRotation.from_rotvec(displacement.angular).as_matrix()
    return Pose(start.translation + displacement.linear, turn @ start.rotation)


def scale(velocity: Twist, factor: float) -> Twist:
    """Both parts multiplied by factor: a velocity scaled by dt is the displacement over dt."""
    return Twist(velocity.linear * factor, velocity.angular * factor)


def superposition(*velocities: Twist) -> Twist:
    """
    The sum of velocities given in the same axes, such as a teleop command plus a compliance correction; zero_twist() for none.
    Exact for velocities. Finite rotation vectors do not add exactly, so chain finite displacements with advance() instead.
    """
    total = zero_twist()
    for velocity in velocities:
        total = Twist(total.linear + velocity.linear, total.angular + velocity.angular)
    return total


def to_local_axes(observer: Rotation, velocity: Twist) -> Twist:
    r"""
    The velocity in the observer's own axes, from the same velocity in the reference axes: $[R_o]^T$ turns both parts.
    Only the axes change, not the motion: the same point moves the same way, so a velocity of the observer itself does not become zero.
    """
    return Twist(observer.T @ velocity.linear, observer.T @ velocity.angular)


def to_reference_axes(observer: Rotation, velocity: Twist) -> Twist:
    r"""The velocity in the reference axes, from the same velocity in the observer's own axes: $[R_o]$ turns both parts. It undoes to_local_axes."""
    return Twist(observer @ velocity.linear, observer @ velocity.angular)
