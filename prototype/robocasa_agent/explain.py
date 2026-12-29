"""
Turns a finished run into a video a person can follow, on the three camera views the agent worked from.
While the agent thinks, the picture freezes for exactly as long, with the reference axes and the points queried so far.
Its keyposes then light up one after another, and the arm moves. Two clocks count the thinking and the simulated time.

uv run python prototype/robocasa_agent/explain.py RUN_DIR
"""

import json
import subprocess
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

import cv2
import numpy as np
from geometry import project
from overlay import BOLD_FONT, FONT
from PIL import Image, ImageDraw, ImageFont
from repl import MOVES
from replay import FRAME_RATE, PANEL_SIZE, Call, Recording, View, replay

from draft2motion.spatial import Pose

LIGHT_UP = 0.25  # s, for a waypoint to appear, while the line to it is painted
HOLD = 0.25  # s, that a waypoint then stays lit
BAR_HEIGHT = 80  # px
GAP = 8  # px, between panels
WIDTH = 3 * PANEL_SIZE + 2 * GAP  # px, of the video
PANEL_NAMES = {"left": "left shoulder", "right": "right shoulder", "hand": "hand"}
AXIS_LENGTH = 0.15  # m
CLAW_WIDTH, CLAW_DEPTH = 0.12, 0.12  # m, of the U that shows a waypoint's orientation, a little larger than the hand
NEAR = 0.05  # m, in front of a camera, where lines are clipped
SETTLED_OPACITY = 0.5
SETTLED_RADIUS, LIT_RADIUS = 6, 10  # px
COLORS = {  # BGR
    "x": (70, 70, 255),
    "y": (60, 220, 60),
    "z": (255, 150, 90),
    "query": (255, 255, 0),
    "waypoint": (0, 165, 255),
    "white": (255, 255, 255),
    "black": (0, 0, 0),
}

type Drawing = Callable[[np.ndarray, str, View], None]
"""Draws on one panel in place, given its short camera name and its view."""


def segment(view: View, start: np.ndarray, end: np.ndarray) -> tuple[tuple[int, int], tuple[int, int]] | None:
    """The pixels of a line between two points in the robot's frame, or None if it is behind the camera."""
    depths = (np.stack([start, end]) - view.pose.translation) @ view.pose.rotation[:, 0]
    if depths.max() <= NEAR:
        return None
    ends = [np.asarray(start, dtype=float), np.asarray(end, dtype=float)]
    hidden = int(np.argmin(depths))
    if depths[hidden] < NEAR:
        share = (NEAR - depths[hidden]) / (depths[1 - hidden] - depths[hidden])
        ends[hidden] = ends[hidden] + share * (ends[1 - hidden] - ends[hidden])
    pixels, _ = project(view, np.stack(ends))  # pyright: ignore[reportArgumentType], a View has all it needs
    first, second = np.clip(pixels, -10000, 10000).round().astype(int).tolist()
    return tuple(first), tuple(second)


def draw_line(image: np.ndarray, view: View, start: np.ndarray, end: np.ndarray, color: str, width: int) -> None:
    ends = segment(view, start, end)
    if ends is not None:
        cv2.line(image, *ends, COLORS[color], width, cv2.LINE_AA)


def draw_dot(image: np.ndarray, view: View, point: np.ndarray, color: str, radius: int) -> None:
    ends = segment(view, point, point)
    if ends is not None and radius > 0:
        cv2.circle(image, ends[0], radius + 2, COLORS["black"], -1, cv2.LINE_AA)
        cv2.circle(image, ends[0], radius, COLORS[color], -1, cv2.LINE_AA)


def draw_label(image: np.ndarray, text: str, corner: tuple[int, int], color: str, scale: float = 0.6) -> None:
    for shade, width in (("black", 5), (color, 2)):
        cv2.putText(image, text, corner, cv2.FONT_HERSHEY_SIMPLEX, scale, COLORS[shade], width, cv2.LINE_AA)


def blend(image: np.ndarray, opacity: float, draw: Callable[[np.ndarray], None]) -> None:
    layer = image.copy()
    draw(layer)
    cv2.addWeighted(layer, opacity, image, 1 - opacity, 0, dst=image)


def draw_axes(image: np.ndarray, view: View, origin: np.ndarray) -> None:
    """The robot frame's directions, where the agent saw them."""
    for name, direction in zip("xyz", np.eye(3)):
        tip = origin + AXIS_LENGTH * direction
        draw_line(image, view, origin, tip, "black", 8)
        draw_line(image, view, origin, tip, name, 5)
        ends = segment(view, tip, origin + 1.2 * AXIS_LENGTH * direction)
        if ends is not None:
            draw_label(image, name, (ends[1][0] - 6, ends[1][1] + 6), name)
    draw_dot(image, view, origin, "white", 4)


def draw_query(image: np.ndarray, view: View, label: str, point: np.ndarray) -> None:
    ends = segment(view, point, point)
    if ends is None:
        return
    cv2.drawMarker(image, ends[0], COLORS["black"], cv2.MARKER_CROSS, 20, 6)
    cv2.drawMarker(image, ends[0], COLORS["query"], cv2.MARKER_CROSS, 18, 3)
    draw_label(image, label, (ends[0][0] + 8, ends[0][1] + 20), "query", 0.55)


def draw_claw(image: np.ndarray, view: View, pose: Pose) -> None:
    """A U whose open end is the hand's: its arms are the fingers, and the waypoint is between their tips."""
    side, back = CLAW_WIDTH / 2 * pose.rotation[:, 0], CLAW_DEPTH * pose.rotation[:, 2]
    tips = pose.translation + side, pose.translation - side
    corners = [tips[0], tips[0] - back, tips[1] - back, tips[1]]
    for color, width in (("black", 9), ("waypoint", 5)):
        for start, end in zip(corners, corners[1:]):
            draw_line(image, view, start, end, color, width)


def thinking_marks(call: Call, points: list[tuple[str, np.ndarray]]) -> Drawing:
    def draw(image: np.ndarray, name: str, view: View) -> None:
        if name in call.triads:
            draw_axes(image, view, call.triads[name])
        for label, point in points:
            draw_query(image, view, label, point)

    return draw


def waypoint_marks(waypoints: list[Pose], elapsed: float) -> Drawing:
    """
    The waypoints this long, in s, after the first began to light up. Each one appears over LIGHT_UP and stays lit for
    HOLD. Then it settles, and a line grows from it to the next, which lights up meanwhile.
    """
    index = int(elapsed / (LIGHT_UP + HOLD) + 1e-9)
    growth = min((elapsed - index * (LIGHT_UP + HOLD)) / LIGHT_UP, 1.0)
    positions = [waypoint.translation for waypoint in waypoints]

    def settled(image: np.ndarray, view: View) -> None:
        for number, (start, end) in enumerate(zip(positions, positions[1:]), start=1):
            if number <= index:
                reached = start + (growth if number == index else 1.0) * (end - start)
                draw_line(image, view, start, reached, "waypoint", 4)
        for position in positions[:index]:
            draw_dot(image, view, position, "waypoint", SETTLED_RADIUS)

    def lit(image: np.ndarray, view: View) -> None:
        draw_claw(image, view, waypoints[index])
        draw_dot(image, view, positions[index], "waypoint", round(LIT_RADIUS * growth))

    def draw(image: np.ndarray, name: str, view: View) -> None:
        blend(image, SETTLED_OPACITY, lambda layer: settled(layer, view))
        if index < len(waypoints):
            blend(image, growth, lambda layer: lit(layer, view))

    return draw


def panels(frame: dict[str, View], draw: Drawing | None) -> np.ndarray:
    images = []
    for name, title in PANEL_NAMES.items():
        image = frame[name].image()
        if draw is not None:
            draw(image, name, frame[name])
        draw_label(image, title, (12, PANEL_SIZE - 14), "white", 0.55)
        images += [image, np.full((PANEL_SIZE, GAP, 3), 255, np.uint8)]
    return np.hstack(images[:-1])


class Bar:
    """The strip above the panels: the instruction, what is happening, and the two clocks."""

    def __init__(self, instruction: str) -> None:
        self._instruction = instruction
        self._small, self._large = ImageFont.truetype(FONT, 20), ImageFont.truetype(BOLD_FONT, 28)

    def draw(self, activity: str, thinking: float, simulated: float) -> np.ndarray:
        image = Image.new("RGB", (WIDTH, BAR_HEIGHT), (20, 20, 20))
        draw = ImageDraw.Draw(image)
        draw.text((14, 8), self._instruction, font=self._small, fill=(200, 200, 200))
        draw.text((14, 38), activity, font=self._large, fill=(255, 255, 255))
        for column, title, seconds, active in (
            (1430, "Thinking", thinking, activity.startswith("Thinking")),
            (1680, "Simulation", simulated, activity in ("Moving", "Waiting")),
        ):
            draw.text((column, 8), title, font=self._small, fill=(200, 200, 200))
            draw.text(
                (column, 38), f"{seconds:7.2f} s", font=self._large, fill=(255, 200, 60) if active else (150,) * 3
            )
        return np.asarray(image)[..., ::-1]


THINKING_BEFORE = {
    "observe": "Thinking",
    "query_points": "Thinking before querying points",
    "move_eef": "Thinking before moving",
    "move_poses": "Thinking before moving",
    "set_gripper": "Thinking before using the gripper",
    "move_home": "Thinking before moving home",
    "get_camera": "Thinking before reading a camera",
    "wait": "Thinking before waiting",
    "end": "Thinking before giving up",
}


def video_frames(recording: Recording) -> Iterator[np.ndarray]:
    bar = Bar(recording.instruction)
    points: list[tuple[str, np.ndarray]] = []
    thought = 0.0
    for call in recording.calls:
        simulated = call.first_frame / FRAME_RATE
        still = panels(recording.frames[call.first_frame], thinking_marks(call, points))
        ticks = range(round(thought * FRAME_RATE) + 1, round((thought + call.thinking) * FRAME_RATE) + 1)
        for tick in ticks:
            clock = min(tick / FRAME_RATE, thought + call.thinking)
            yield np.vstack([bar.draw(THINKING_BEFORE[call.tool], clock, simulated), still])
        thought += call.thinking
        points = points + call.points if call.tool not in {"move_eef", *MOVES} else []
        plan = None
        if call.waypoints:
            duration = len(call.waypoints) * (LIGHT_UP + HOLD)
            title = bar.draw(f"Plan: {len(call.waypoints)} keyposes", thought, simulated)
            for tick in range(round(duration * FRAME_RATE)):
                marks = waypoint_marks(call.waypoints, tick / FRAME_RATE)
                yield np.vstack([title, panels(recording.frames[call.first_frame], marks)])
            plan = waypoint_marks(call.waypoints, duration)
        for index in range(call.first_frame + 1, call.last_frame + 1):
            title = bar.draw("Waiting" if call.tool == "wait" else "Moving", thought, index / FRAME_RATE)
            yield np.vstack([title, panels(recording.frames[index], plan)])
    for index in range(recording.calls[-1].last_frame + 1, len(recording.frames)):
        yield np.vstack(
            [bar.draw(recording.verdict, thought, index / FRAME_RATE), panels(recording.frames[index], None)]
        )


def write_video(recording: Recording, path: Path) -> None:
    size = f"{WIDTH}x{PANEL_SIZE + BAR_HEIGHT}"
    command = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", size, "-r", str(FRAME_RATE)]
    command += ["-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p"]
    command += ["-movflags", "+faststart", str(path)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        assert encoder.stdin is not None
        for frame in video_frames(recording):
            encoder.stdin.write(frame.tobytes())
    if encoder.returncode != 0:
        raise RuntimeError(f"ffmpeg could not write {path}.")


def explained_path(run: Path) -> Path:
    summary = json.loads((run / "summary.json").read_text())
    seed = json.loads((run / "episode.json").read_text())["seed"]
    outcome = summary.get("outcome", "success" if summary["success"] else "failure")  # older runs have no outcome
    return run / "video" / f"{summary['task']}_seed{seed}_{outcome}_explained.mp4"


def main() -> None:
    run = Path(sys.argv[1])
    path = explained_path(run)
    write_video(replay(run), path)
    print(path)


if __name__ == "__main__":
    main()
