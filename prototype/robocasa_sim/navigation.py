"""
Collision-free paths for a planar robot among MuJoCo geoms.
Space is cut into horizontal bands, so that an arm may pass over a counter that the chassis may not enter.
A pose is blocked if, in any band, the robot's cells overlap an obstacle's.
"""

from dataclasses import dataclass

import cv2
import mujoco
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

CELL = 0.05  # m, side of a grid cell
YAW_BINS = 24  # headings over a full turn, 15 degrees apart
BAND = 0.1  # m, height of a band
BAND_COUNT = 20  # bands, from the floor to 2 m
FLOOR_CLEARANCE = 0.03  # m, geoms wholly below this are floor
MARGIN = 2.0  # m, how far a detour may leave the box around start and goal
ESCAPE_RADIUS = 0.3  # m, around start and goal, where the coarse grid may wrongly call a pose blocked
BLOCKED_COST = 20.0  # times the free cost, for a blocked pose inside ESCAPE_RADIUS
TURN_COST = 0.4  # m of driving that a turn of 1 rad is worth

PlanarPose = np.ndarray
"""x, y in m and yaw in rad, in the world frame, shape (3,)"""


@dataclass
class Prism:
    """A geom's footprint (N, 2) in m, over the bands [first_band, last_band]."""

    outline: np.ndarray
    first_band: int
    last_band: int


def collision_geoms(model: mujoco.MjModel) -> np.ndarray:
    """Ids of the geoms that can touch something, without planes."""
    collides = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
    return np.flatnonzero(collides & (model.geom_type != mujoco.mjtGeom.mjGEOM_PLANE))


def _local_vertices(model: mujoco.MjModel, geom: int) -> np.ndarray:
    if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH:
        mesh = model.geom_dataid[geom]
        start = model.mesh_vertadr[mesh]
        return model.mesh_vert[start : start + model.mesh_vertnum[mesh]]
    center, half_size = model.geom_aabb[geom, :3], model.geom_aabb[geom, 3:]
    signs = np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).reshape(3, -1).T
    return center + signs * half_size


def prisms(model: mujoco.MjModel, data: mujoco.MjData, geoms: np.ndarray, origin: PlanarPose) -> list[Prism]:
    """The geoms as seen from origin, conservatively: each covers its whole outline over its whole height."""
    cos, sin = np.cos(origin[2]), np.sin(origin[2])
    to_origin = np.array([[cos, sin], [-sin, cos]])
    result = []
    for geom in geoms:
        vertices = _local_vertices(model, geom) @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
        low, high = vertices[:, 2].min(), vertices[:, 2].max()
        if high < FLOOR_CLEARANCE or low > BAND * BAND_COUNT:
            continue
        outline = cv2.convexHull(((vertices[:, :2] - origin[:2]) @ to_origin.T).astype(np.float32))[:, 0]
        first, last = np.clip([low / BAND, high / BAND], 0, BAND_COUNT - 1).astype(int)
        result.append(Prism(outline, first, last))
    return result


def _rasterize(shapes: list[Prism], lower: np.ndarray, cells: tuple[int, int], yaw: float = 0.0) -> np.ndarray:
    """Occupied cells, shape (bands, x, y). Cell (0, 0) is centered on lower. Yaw turns the shapes about the origin."""
    grid = np.zeros((BAND_COUNT, *cells), np.uint8)
    turn = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    for shape in shapes:
        corners = np.round((shape.outline @ turn.T - lower) / CELL).astype(np.int32)[:, ::-1]
        mask = np.zeros(cells, np.uint8)
        cv2.fillConvexPoly(mask, corners.copy(), 1)
        grid[shape.first_band : shape.last_band + 1] |= mask
    return grid


def _blocked(robot: list[Prism], obstacles: np.ndarray) -> np.ndarray:
    """Whether the robot overlaps an obstacle, shape (yaws, x, y)."""
    reach = max(np.linalg.norm(prism.outline, axis=1).max() for prism in robot)
    radius = int(np.ceil(reach / CELL)) + 1
    blocked = np.zeros((YAW_BINS, *obstacles.shape[1:]), bool)
    for yaw_bin in range(YAW_BINS):
        yaw = 2 * np.pi * yaw_bin / YAW_BINS
        kernels = _rasterize(robot, np.full(2, -radius * CELL), (2 * radius + 1, 2 * radius + 1), yaw)
        for kernel, layer in zip(kernels, obstacles):
            if kernel.any() and layer.any():
                overlap = cv2.filter2D(layer.astype(np.float32), -1, kernel.astype(np.float32), borderType=0)
                blocked[yaw_bin] |= overlap > 0.5
    return blocked


def _edges(cost: np.ndarray) -> coo_matrix:
    """Moves to the 8 neighbouring cells and to the 2 neighbouring headings, weighted by the mean cost of both ends."""
    index = np.arange(cost.size).reshape(cost.shape)
    moves = [(0, 1, 0, CELL), (0, 0, 1, CELL), (0, 1, 1, CELL * 2**0.5), (0, 1, -1, CELL * 2**0.5)]
    moves.append((1, 0, 0, TURN_COST * 2 * np.pi / YAW_BINS))
    rows, columns, weights = [], [], []
    for yaw_step, x_step, y_step, length in moves:
        source = index[:, : index.shape[1] - x_step, max(0, -y_step) : index.shape[2] - max(0, y_step)]
        target = np.roll(index, -yaw_step, axis=0)[:, x_step:, max(0, y_step) : index.shape[2] + min(0, y_step)]
        weight = length * (cost.ravel()[source] + cost.ravel()[target]) / 2
        passable = np.isfinite(weight)
        rows.append(source[passable])
        columns.append(target[passable])
        weights.append(weight[passable])
    shape = (cost.size, cost.size)
    return coo_matrix((np.concatenate(weights), (np.concatenate(rows), np.concatenate(columns))), shape)


def find_path(robot: list[Prism], obstacles: list[Prism], start: PlanarPose, goal: PlanarPose) -> np.ndarray:
    """
    Poses from start to goal, shape (N, 3), with continuous yaw. The robot is given relative to its own pose, the obstacles to the world.
    Raises ValueError if the goal cannot be reached.
    """
    lower = np.minimum(start[:2], goal[:2]) - MARGIN
    upper = np.maximum(start[:2], goal[:2]) + MARGIN
    cells = tuple(np.ceil((upper - lower) / CELL).astype(int) + 1)
    blocked = _blocked(robot, _rasterize(obstacles, lower, cells))

    centers = np.stack(np.meshgrid(*(np.arange(count) * CELL for count in cells), indexing="ij"), axis=-1) + lower
    near_end = np.zeros(cells, bool)
    for end in (start, goal):
        near_end |= np.linalg.norm(centers - end[:2], axis=-1) < ESCAPE_RADIUS
    cost = np.where(blocked, np.where(near_end, BLOCKED_COST, np.inf), 1.0)

    def node(pose: PlanarPose) -> int:
        cell = np.round((pose[:2] - lower) / CELL).astype(int)
        yaw_bin = int(np.round(pose[2] / (2 * np.pi) * YAW_BINS)) % YAW_BINS
        return int(np.ravel_multi_index((yaw_bin, *cell), cost.shape))

    distances, previous = dijkstra(_edges(cost).tocsr(), False, node(start), return_predecessors=True)
    if not np.isfinite(distances[node(goal)]):
        raise ValueError(f"No collision-free path to x={goal[0]:.2f} m, y={goal[1]:.2f} m, yaw={goal[2]:.2f} rad.")

    nodes = [node(goal)]
    while nodes[-1] != node(start):
        nodes.append(previous[nodes[-1]])
    yaw_bins, rows, columns = np.unravel_index(nodes[::-1], cost.shape)
    path = np.column_stack([centers[rows, columns], 2 * np.pi * yaw_bins / YAW_BINS])
    path = np.vstack([start, path[1:-1], goal])
    path[:, 2] = np.unwrap(path[:, 2])
    return path
