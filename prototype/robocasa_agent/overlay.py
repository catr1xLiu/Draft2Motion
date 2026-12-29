"""
What the agent sees each turn: the robot's two shoulder cameras and its hand camera, side by side, with marks drawn on.
Every mark is in the robot's frame: on the floor below the arm's mount, x forward, y left, z up.
"""

from dataclasses import dataclass

import cv2
import numpy as np
from geometry import cloud, project
from PIL import Image, ImageDraw, ImageFont

from draft2motion.spatial import Pose
from draft2motion.types import CameraObservation

FONT = "/usr/share/fonts/dejavu-sans-mono-fonts/DejaVuSansMono.ttf"
BOLD_FONT = "/usr/share/fonts/dejavu-sans-mono-fonts/DejaVuSansMono-Bold.ttf"
GRID_SPACING = 0.1  # m
GRID_X = (0.2, 1.3)  # m, forward of the robot, where the grid is drawn
GRID_Y = (-0.9, 0.9)  # m, to the robot's left
GRID_TOLERANCE = 0.012  # m, how close the depth must be to the surface for the grid to show there
GRID_TOLERANCE_GROWTH = 0.02  # m more per m of distance, as the cameras' errors grow
SURFACE_RANGE = (0.45, 1.3)  # m, of heights where a work surface is looked for
SURFACE_SPREAD = 0.05  # m, how far one camera's measure of the surface may lie from the other's
TCP_RADIUS = 7  # px
RULER_STEP = 32  # px
COLORS = {
    "x": (255, 70, 70),
    "y": (60, 220, 60),
    "z": (90, 150, 255),
    "tcp": (255, 0, 255),
    "pointing": (0, 210, 255),
    "closing": (255, 220, 0),
    "query": (0, 255, 255),
    "grid": (255, 255, 170),
    "text": (255, 255, 255),
}


@dataclass
class QueryMark:
    label: str
    camera: str
    pixel: tuple[float, float]
    point: np.ndarray


def work_surface_heights(cameras: dict[str, CameraObservation]) -> dict[str, float]:
    """
    The height of the largest horizontal surface in front of the robot, such as a counter top, as each camera measures
    it. The cameras agree on which surface that is, but not to the centimetre. Empty if none shows.
    """
    heights = {name: heights_ahead(camera) for name, camera in cameras.items()}
    together = np.concatenate(list(heights.values()))
    if len(together) < 200:
        return {}
    counts, edges = np.histogram(together, bins=np.arange(SURFACE_RANGE[0], SURFACE_RANGE[1], 0.005))
    peak = int(np.argmax(counts))
    shared = float(np.median(together[(together >= edges[peak]) & (together < edges[peak + 1])]))
    near = {name: own[np.abs(own - shared) < SURFACE_SPREAD] for name, own in heights.items()}
    return {name: float(np.median(own)) if len(own) >= 50 else shared for name, own in near.items()}


def heights_ahead(camera: CameraObservation) -> np.ndarray:
    """Heights in m of the points in front of the robot, within SURFACE_RANGE."""
    points = cloud(camera, stride=4)
    ahead = points[(points[:, 0] > GRID_X[0]) & (points[:, 0] < GRID_X[1]) & (np.abs(points[:, 1]) < GRID_Y[1])]
    return ahead[(ahead[:, 2] > SURFACE_RANGE[0]) & (ahead[:, 2] < SURFACE_RANGE[1]), 2]


class Canvas:
    """One camera image, in RGB, with text and lines drawn in the robot's frame."""

    def __init__(self, camera: CameraObservation) -> None:
        self.camera = camera
        color = cv2.cvtColor(camera.color, cv2.COLOR_BGR2RGB)
        self.image = Image.fromarray(color)
        self.draw = ImageDraw.Draw(self.image)
        self.font = ImageFont.truetype(FONT, 12)
        self.label_font = ImageFont.truetype(BOLD_FONT, 14)
        self.size = camera.color.shape[1]

    def pixel(self, point: np.ndarray) -> tuple[float, float] | None:
        pixels, depths = project(self.camera, point)
        if depths[0] <= 0.02:
            return None
        return float(pixels[0, 0]), float(pixels[0, 1])

    def text(self, xy: tuple[float, float], text: str, fill: tuple[int, int, int], bold: bool = True) -> None:
        font = self.label_font if bold else self.font
        self.draw.text(xy, text, font=font, fill=fill, stroke_width=2, stroke_fill=(0, 0, 0))

    def segment(self, start: np.ndarray, end: np.ndarray, fill: tuple[int, int, int], width: int) -> None:
        first, second = self.pixel(start), self.pixel(end)
        if first is not None and second is not None:
            self.draw.line([first, second], fill=fill, width=width)


def draw_grid(canvas: Canvas, height: float) -> None:
    """10 cm lines on the work surface, hidden where something stands on it, so gaps outline what stands there."""
    camera = canvas.camera
    mask = np.zeros(camera.depth.shape, np.uint8)
    fine = np.linspace(0.0, 1.0, 300)
    lines = []
    for x in np.arange(GRID_X[0], GRID_X[1] + 1e-9, GRID_SPACING):
        ys = GRID_Y[0] + fine * (GRID_Y[1] - GRID_Y[0])
        lines.append(("x", x, np.stack([np.full_like(ys, x), ys, np.full_like(ys, height)], axis=1)))
    for y in np.arange(GRID_Y[0], GRID_Y[1] + 1e-9, GRID_SPACING):
        xs = GRID_X[0] + fine * (GRID_X[1] - GRID_X[0])
        lines.append(("y", y, np.stack([xs, np.full_like(xs, y), np.full_like(xs, height)], axis=1)))
    labels = []
    for axis, value, points in lines:
        pixels, depths = project(camera, points)
        visible = on_surface(camera, pixels, depths)
        for index in range(len(points) - 1):
            if visible[index] and visible[index + 1]:
                start, end = pixels[index].astype(int), pixels[index + 1].astype(int)
                cv2.line(mask, (int(start[0]), int(start[1])), (int(end[0]), int(end[1])), 255, 1, cv2.LINE_AA)
        shown = np.flatnonzero(visible)
        if len(shown) and round(value / GRID_SPACING) % 2 == 0:
            labels.append((axis, value, pixels[shown[0] if axis == "x" else shown[-1]]))
    rgb = np.asarray(canvas.image).astype(float)
    blend = mask[..., None].astype(float) / 255 * 0.55
    canvas.image.paste(Image.fromarray((rgb * (1 - blend) + 255 * blend).astype(np.uint8)))
    for axis, value, pixel in labels:
        text = f"{axis}={value:.1f}"
        column = min(max(pixel[0], 2), canvas.size - 9 * len(text))
        row = min(max(pixel[1], 2), canvas.size - 30)
        canvas.text((column + 2, row + 2), text, COLORS["grid"], bold=False)


def on_surface(camera: CameraObservation, pixels: np.ndarray, depths: np.ndarray) -> np.ndarray:
    size = camera.depth.shape[0]
    inside = (pixels[:, 0] >= 0) & (pixels[:, 0] < size) & (pixels[:, 1] >= 0) & (pixels[:, 1] < size) & (depths > 0)
    visible = np.zeros(len(pixels), bool)
    index = np.flatnonzero(inside)
    seen = camera.depth[pixels[index, 1].astype(int), pixels[index, 0].astype(int)]
    visible[index] = np.abs(seen - depths[index]) < GRID_TOLERANCE + GRID_TOLERANCE_GROWTH * depths[index]
    return visible


def triad_origin(camera: CameraObservation, height: float) -> np.ndarray | None:
    """The grid crossing nearest the middle of the image where the surface shows, so that the arm does not hide it."""
    crossings = np.array([[x, y, height] for x in np.arange(0.4, 1.01, 0.1) for y in np.arange(-0.4, 0.41, 0.1)])
    pixels, depths = project(camera, crossings)
    visible = on_surface(camera, pixels, depths)
    for axis in np.eye(3):
        tips, _ = project(camera, crossings + 0.12 * axis)
        visible &= np.all((tips > 10) & (tips < camera.depth.shape[0] - 10), axis=1)
    if not visible.any():
        return None
    size = camera.depth.shape[0]
    distance = np.linalg.norm(pixels - np.array([size / 2, 0.55 * size]), axis=1)
    return crossings[np.flatnonzero(visible)[np.argmin(distance[visible])]]


def draw_triad(canvas: Canvas, origin: np.ndarray) -> None:
    """The robot frame's axes, 10 cm long, at a labelled point."""
    for axis, direction in zip("xyz", np.eye(3)):
        canvas.segment(origin, origin + 0.1 * direction, COLORS[axis], 4)
        tip = canvas.pixel(origin + 0.115 * direction)
        if tip is not None:
            canvas.text((tip[0] - 6, tip[1] - 8), "+" + axis, COLORS[axis])
    center = canvas.pixel(origin)
    if center is not None:
        canvas.draw.ellipse([center[0] - 4, center[1] - 4, center[0] + 4, center[1] + 4], fill=(255, 255, 255))
        label = f"({origin[0]:.1f}, {origin[1]:.1f}, {origin[2]:.2f})"
        canvas.text((center[0] - 50, center[1] + 6), label, COLORS["text"], bold=False)


def draw_tcp(canvas: Canvas, tcp: Pose, surface: float | None) -> None:
    """The point between the fingertips: a ring, a line down to the work surface, and the hand's two axes."""
    center = canvas.pixel(tcp.translation)
    if center is None:
        return
    if surface is not None and tcp.translation[2] > surface:
        foot = np.array([tcp.translation[0], tcp.translation[1], surface])
        canvas.segment(tcp.translation, foot, COLORS["tcp"], 2)
        foot_pixel = canvas.pixel(foot)
        if foot_pixel is not None:
            canvas.draw.ellipse(
                [foot_pixel[0] - 5, foot_pixel[1] - 3, foot_pixel[0] + 5, foot_pixel[1] + 3],
                outline=COLORS["tcp"],
                width=2,
            )
    canvas.segment(tcp.translation, tcp.translation + 0.07 * tcp.rotation[:, 2], COLORS["pointing"], 3)
    for sign in (-1, 1):
        canvas.segment(tcp.translation, tcp.translation + sign * 0.04 * tcp.rotation[:, 0], COLORS["closing"], 3)
    box = [center[0] - TCP_RADIUS, center[1] - TCP_RADIUS, center[0] + TCP_RADIUS, center[1] + TCP_RADIUS]
    canvas.draw.ellipse(box, outline=COLORS["tcp"], width=3)
    canvas.text((center[0] + 10, center[1] - 24), f"TCP z={tcp.translation[2]:.2f}", (255, 130, 255))


def draw_queries(canvas: Canvas, marks: list[QueryMark], name: str) -> None:
    """Queried points, at their 3D position, so that a point queried in one camera shows in the others too."""
    for mark in marks:
        pixel = mark.pixel if mark.camera == name else canvas.pixel(mark.point)
        if pixel is None:
            continue
        column, row = pixel
        canvas.draw.line([(column - 6, row), (column + 6, row)], fill=COLORS["query"], width=2)
        canvas.draw.line([(column, row - 6), (column, row + 6)], fill=COLORS["query"], width=2)
        canvas.text((column + 5, row + 3), mark.label, COLORS["query"])


def draw_rulers(canvas: Canvas) -> None:
    """Ticks every 32 px on the top and left borders, labelled every 64 px, for naming pixels to query."""
    for tick in range(0, canvas.size, RULER_STEP):
        length = 8 if tick % 64 == 0 else 4
        canvas.draw.line([(tick, 0), (tick, length)], fill=(255, 255, 255), width=1)
        canvas.draw.line([(0, tick), (length, tick)], fill=(255, 255, 255), width=1)
        if tick % 64 == 0 and tick > 0:
            canvas.text((tick - 10, length), str(tick), COLORS["text"], bold=False)
            canvas.text((length + 1, tick - 7), str(tick), COLORS["text"], bold=False)


def draw_camera(
    camera: CameraObservation,
    name: str,
    tcp: Pose,
    surface: float | None,
    marks: list[QueryMark],
    hand: bool,
) -> np.ndarray:
    """One camera's panel, in RGB."""
    canvas = Canvas(camera)
    if surface is not None and not hand:
        draw_grid(canvas, surface)
        origin = triad_origin(camera, surface)
        if origin is not None:
            draw_triad(canvas, origin)
    draw_tcp(canvas, tcp, None if hand else surface)
    draw_queries(canvas, marks, name)
    draw_rulers(canvas)
    canvas.text((canvas.size // 2 - 30, canvas.size - 22), name, COLORS["text"])
    return np.asarray(canvas.image)


def compose(panels: list[np.ndarray]) -> np.ndarray:
    gap = np.full((panels[0].shape[0], 6, 3), 255, np.uint8)
    rows = [panels[0]]
    for panel in panels[1:]:
        rows += [gap, panel]
    return np.hstack(rows)
