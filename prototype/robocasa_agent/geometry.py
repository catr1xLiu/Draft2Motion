"""
Pinhole geometry of the contract's cameras, and the gripper orientations the agent writes.
Every point and direction is in the robot's frame: on the floor below the arm's mount, x forward, y left, z up.
A camera's own frame looks along x, with y left and z up, so a pixel's column grows toward -y and its row toward -z.
"""

import numpy as np
from scipy.spatial.transform import Rotation

from draft2motion.spatial import Pose
from draft2motion.types import CameraObservation

QUERY_PATCH = 2  # px, half the side of the patch whose median depth a query takes
NORMAL_PATCH = 10  # px, half the side of the patch a surface normal is fitted to, wide enough to average depth noise
NORMAL_RADIUS = 0.04  # m, how far from the queried point that patch may reach


def unit(vector: np.ndarray) -> np.ndarray:
    return np.asarray(vector, dtype=float) / np.linalg.norm(vector)


def project(camera: CameraObservation, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pixels (column, row) of points, shape (n, 2), and their depth along the view in m, shape (n,)."""
    local = (np.atleast_2d(points) - camera.pose.translation) @ camera.pose.rotation
    depth = local[:, 0]
    intrinsics = camera.intrinsics
    column = intrinsics[0, 2] - intrinsics[0, 0] * local[:, 1] / depth
    row = intrinsics[1, 2] - intrinsics[1, 1] * local[:, 2] / depth
    return np.stack([column, row], axis=1), depth


def back_project(camera: CameraObservation, pixels: np.ndarray, depths: np.ndarray) -> np.ndarray:
    """Points at the given depths along the view through pixels (column, row), shape (n, 3)."""
    pixels, depths = np.atleast_2d(pixels).astype(float), np.asarray(depths, dtype=float)
    intrinsics = camera.intrinsics
    left = -(pixels[:, 0] - intrinsics[0, 2]) / intrinsics[0, 0] * depths
    up = -(pixels[:, 1] - intrinsics[1, 2]) / intrinsics[1, 1] * depths
    local = np.stack([depths, left, up], axis=1)
    return local @ camera.pose.rotation.T + camera.pose.translation


def cloud(camera: CameraObservation, stride: int) -> np.ndarray:
    """Every stride-th pixel with a depth reading, as points, shape (n, 3)."""
    rows, columns = np.mgrid[0 : camera.depth.shape[0] : stride, 0 : camera.depth.shape[1] : stride]
    depths = camera.depth[rows, columns].ravel()
    valid = depths > 0
    pixels = np.stack([columns.ravel(), rows.ravel()], axis=1)[valid]
    return back_project(camera, pixels, depths[valid])


def query(camera: CameraObservation, pixel: tuple[float, float]) -> tuple[np.ndarray, np.ndarray] | None:
    """
    The point seen at a pixel, from the median depth of a small patch, and the normal of the surface there, which points
    toward the camera. None outside the image or where too few pixels have depth.
    """
    column, row = int(round(pixel[0])), int(round(pixel[1]))
    height, width = camera.depth.shape
    if not (0 <= column < width and 0 <= row < height):
        return None
    patch = camera.depth[
        max(0, row - QUERY_PATCH) : row + QUERY_PATCH + 1, max(0, column - QUERY_PATCH) : column + QUERY_PATCH + 1
    ]
    valid = patch[patch > 0]
    if len(valid) < 5:
        return None
    point = back_project(camera, np.array([pixel]), np.array([np.median(valid)]))[0]
    return point, surface_normal(camera, column, row, point)


def surface_normal(camera: CameraObservation, column: int, row: int, point: np.ndarray) -> np.ndarray:
    """The normal of a plane fitted to the patch's points within NORMAL_RADIUS of the queried point."""
    rows, columns = np.mgrid[
        row - NORMAL_PATCH : row + NORMAL_PATCH + 1, column - NORMAL_PATCH : column + NORMAL_PATCH + 1
    ]
    height, width = camera.depth.shape
    inside = (rows >= 0) & (rows < height) & (columns >= 0) & (columns < width)
    rows, columns = rows[inside], columns[inside]
    depths = camera.depth[rows, columns]
    points = back_project(camera, np.stack([columns, rows], axis=1)[depths > 0], depths[depths > 0])
    points = points[np.linalg.norm(points - point, axis=1) < NORMAL_RADIUS]
    if len(points) < 6:
        return -camera.pose.rotation[:, 0]
    normal = np.linalg.svd(points - points.mean(axis=0))[2][2]
    return normal if normal @ (camera.pose.translation - point) > 0 else -normal


def aligned(rotation: np.ndarray, pointing: np.ndarray) -> np.ndarray:
    """The rotation turned the shortest way so that its z axis, where the hand points, becomes `pointing`."""
    current, target = rotation[:, 2], unit(pointing)
    axis = np.cross(current, target)
    if np.linalg.norm(axis) < 1e-9:
        if current @ target > 0:
            return rotation.copy()
        return Rotation.from_rotvec(np.pi * rotation[:, 0]).as_matrix() @ rotation
    angle = np.arctan2(np.linalg.norm(axis), current @ target)
    return Rotation.from_rotvec(unit(axis) * angle).as_matrix() @ rotation


def with_closing_axis(rotation: np.ndarray, closing: np.ndarray) -> np.ndarray:
    """
    The rotation with its x axis, along which the fingers close, set to `closing` made normal to where the hand points.
    The fingers are symmetric, so of the two signs it takes the one nearer the current x axis.
    """
    pointing = rotation[:, 2]
    closing = np.asarray(closing, dtype=float)
    normal = closing - (closing @ pointing) * pointing
    if np.linalg.norm(normal) < 0.2 * np.linalg.norm(closing):
        raise ValueError("close_axis is almost parallel to point. Give a closing direction across the pointing one.")
    x = unit(normal)
    if x @ rotation[:, 0] < 0:
        x = -x
    return np.stack([x, np.cross(pointing, x), pointing], axis=1)


def twisted(rotation: np.ndarray, degrees: float) -> np.ndarray:
    """The rotation turned by `degrees` about where the hand points, right-handed, never folded by the symmetry."""
    return Rotation.from_rotvec(np.radians(degrees) * rotation[:, 2]).as_matrix() @ rotation


def angle_between(first: Pose, second: Pose) -> float:
    """In degrees, without the fingers' symmetry: a 180 degree twist counts as 180."""
    return float(np.degrees(np.linalg.norm(Rotation.from_matrix(second.rotation @ first.rotation.T).as_rotvec())))
