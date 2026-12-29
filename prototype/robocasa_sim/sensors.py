"""
What a real RGB-D camera on a robot gets wrong, added to the simulator's perfect ones.
Some errors last a whole episode, like those of a camera that was calibrated once: where it is mounted, its intrinsics,
and the scale of its depth. Others are new in every frame: noise, and which pixels at the rim of a hole have no depth.
The simulator renders with the true camera, and reports the calibration a robot would believe.
"""

from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from zlib import crc32

import cv2
import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation
from scipy.special import ndtr

from draft2motion.spatial import Pose
from draft2motion.types import CameraObservation

type Field = NDArray[np.float64]
"One value per pixel, shape (height, width)"


@dataclass(frozen=True)
class SensorErrors:
    """The size of each error. Every size is a standard deviation, and 0 turns the error off."""

    mount_translation: float
    "m along each axis, once per episode and camera"
    mount_rotation: float
    "degrees about each axis, once per episode and camera"
    focal_length: float
    "as a share of the focal length, for each image axis, once per episode and camera"
    image_center: float
    "px along each image axis in an image 848 px wide, once per episode and camera"
    depth_scale: float
    "as a share of the depth, once per episode and camera. Cut off at twice this"
    depth_noise: float
    "m at a distance of 1 m, new in every frame. Grows with the distance squared, as stereo noise does"
    holes: bool
    "whether depth is missing where stereo fails: beside near objects, at edges, and on shiny, dark or slanted surfaces"


NONE = SensorErrors(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, False)
REALISTIC = SensorErrors(
    mount_translation=0.005,
    mount_rotation=0.7,
    focal_length=0.003,
    image_center=1.0,
    depth_scale=0.01,
    depth_noise=0.005,
    holes=True,
)
"""
A RealSense in a calibrated but ordinary mount. The mount, depth scale and noise are the project's own estimates from
using a D455. The intrinsics are those of the LIBERO agent's `nominal` level, which are assumptions.
"""
UNCALIBRATED = SensorErrors(0.005, 1.5, 0.003, 1.0, 0.01, 0.005, True)
"The same camera on a stand or a printed mount whose angle was taken from its design, not measured"
LEVELS = {"none": NONE, "realistic": REALISTIC, "uncalibrated": UNCALIBRATED}

CALIBRATION_WIDTH = 848  # px, the image width at which SensorErrors.image_center is given
STEREO_BASELINE = 0.095  # m, between the two imagers of a RealSense D455
REFERENCE_SIZE = 512  # px, the image width at which the sizes below are given
NOISE_GRAIN = 3.0  # px, standard deviation of the blur that makes the noise bumpy, so that a 5 px median keeps it
HOLE_GRAIN = 5.0  # px, the same for the pattern that decides where holes open
HOLE_FLICKER = 0.15  # share of that pattern's variance that is new in every frame. The rest stays all episode

# How likely depth is missing at a pixel, by cause. Chosen by eye, to resemble a D455 that looks at a lab table.
ANYWHERE = 0.002
IN_STEREO_SHADOW = 0.97  # where a near object hides the point from the second imager
AT_EDGE = 0.25  # within EDGE_REACH of a jump in depth
ON_SLANT = 0.3  # on a surface seen at a steep slant
ON_DARK = 0.04
PER_GLOSS = 0.3  # per unit of gloss above MATTE
MATTE = 0.05  # gloss of a RoboCasa counter top or wall. Steel sinks have 0.59
EDGE_JUMP = 0.03  # share of the depth by which neighbouring pixels differ at an edge
EDGE_REACH = 2  # px
SHADOW_MARGIN = 3.0  # px of disparity by which the hiding object is nearer, or a slanted surface would hide itself
STEEP = 4.7  # tangent of the angle between the view and the surface's normal, 78 degrees
DARK = 30  # of 255


class CameraFaults:
    """
    One camera's errors during one episode. The same seed and camera name give the same errors, frame by frame.
    """

    def __init__(self, errors: SensorErrors, seed: int, name: str) -> None:
        self._errors = errors
        self._key = (seed, crc32(name.encode()))
        random = np.random.default_rng(self._key)
        self.mount_error = Pose(
            random.normal(0.0, errors.mount_translation, 3),
            Rotation.from_rotvec(random.normal(0.0, np.radians(errors.mount_rotation), 3)).as_matrix(),
        )
        "In the camera's nominal frame, as `Camera.set_mount_error` takes it"
        self._focal_factors = 1.0 + random.normal(0.0, errors.focal_length, 2)
        self._center_shift = random.normal(0.0, errors.image_center, 2)
        limit = 2.0 * errors.depth_scale
        self._depth_factor = 1.0 + float(np.clip(random.normal(0.0, errors.depth_scale), -limit, limit))

    def observe(self, truth: CameraObservation, gloss: Callable[[], Field], frame: int) -> CameraObservation:
        """
        The frame as this camera reports it. `gloss` gives how shiny the surface at each pixel is, 0 to 1, and is only
        called if the depth is read.
        """
        return ImperfectObservation(truth, self, gloss, frame)

    def intrinsics(self, truth: Field) -> Field:
        believed = truth.copy()
        width = 2.0 * truth[0, 2] + 1.0
        for axis in range(2):
            believed[axis, axis] *= self._focal_factors[axis]
            believed[axis, 2] += self._center_shift[axis] * width / CALIBRATION_WIDTH
        return believed

    def depth(self, truth: CameraObservation, gloss: Callable[[], Field], frame: int) -> NDArray[np.float32]:
        random = np.random.default_rng((*self._key, frame))
        distance = truth.depth.astype(np.float64)
        grain = distance.shape[1] / REFERENCE_SIZE
        noise = bumps(random, distance.shape, NOISE_GRAIN * grain)
        depth = distance * self._depth_factor + self._errors.depth_noise * distance**2 * noise
        if self._errors.holes:
            depth = smeared_edges(depth, distance, random)
            depth[self._missing(truth, gloss(), random, grain)] = 0.0
        depth[distance <= 0.0] = 0.0
        return np.maximum(depth, 0.0).astype(np.float32)

    def _missing(self, truth: CameraObservation, gloss: Field, random: np.random.Generator, grain: float) -> NDArray:
        """Holes open where a pattern of blobs, uniform between 0 and 1, falls below the local risk."""
        lasting = bumps(np.random.default_rng((*self._key, 0, 1)), truth.depth.shape, HOLE_GRAIN * grain)
        passing = bumps(random, truth.depth.shape, HOLE_GRAIN * grain / 2)
        pattern = ndtr(np.sqrt(1.0 - HOLE_FLICKER) * lasting + np.sqrt(HOLE_FLICKER) * passing)
        return pattern < hole_risk(truth, gloss)


class ImperfectObservation(CameraObservation):
    """A CameraObservation whose depth is worked out when it is first read, since most frames only move the arm."""

    def __init__(self, truth: CameraObservation, faults: CameraFaults, gloss: Callable[[], Field], frame: int) -> None:
        self.color, self.pose = truth.color, truth.pose
        self.intrinsics = faults.intrinsics(truth.intrinsics)
        self._truth, self._faults, self._gloss, self._frame = truth, faults, gloss, frame

    @cached_property
    def depth(self) -> NDArray[np.float32]:  # pyright: ignore[reportIncompatibleVariableOverride]
        return self._faults.depth(self._truth, self._gloss, self._frame)


def bumps(random: np.random.Generator, shape: tuple[int, ...], grain: float) -> Field:
    """Smooth random bumps about `grain` px wide, with mean 0 and standard deviation 1."""
    field = cv2.GaussianBlur(random.standard_normal(shape), (0, 0), grain)
    return (field - field.mean()) / field.std()


def edges(distance: Field) -> NDArray[np.bool_]:
    """Where the depth jumps between neighbouring pixels."""
    window = np.ones((3, 3), np.uint8)
    return cv2.dilate(distance, window) - cv2.erode(distance, window) > EDGE_JUMP * distance


def smeared_edges(depth: Field, distance: Field, random: np.random.Generator) -> Field:
    """Pixels on an edge read anything between the near and the far surface."""
    window = np.ones((3, 3), np.uint8)
    near, far = cv2.erode(depth, window), cv2.dilate(depth, window)
    return np.where(edges(distance), near + random.uniform(0.0, 1.0, depth.shape) * (far - near), depth)


def stereo_shadow(distance: Field, focal_length: float) -> NDArray[np.bool_]:
    """
    Points that a nearer object hides from the right imager. Depth is seen from the left one, so they lie to the left
    of the object, over a width in px that is the difference between the two disparities.
    """
    disparity = focal_length * STEREO_BASELINE / np.where(distance > 0.0, distance, np.inf)
    rows, columns = np.indices(distance.shape)
    seen_at = np.round(columns - disparity).astype(int)
    inside = seen_at >= 0
    nearest = np.zeros(distance.shape)
    np.maximum.at(nearest, (rows[inside], seen_at[inside]), disparity[inside])
    nearest = cv2.dilate(nearest, np.ones((1, 3), np.uint8))
    return inside & (nearest[rows, np.maximum(seen_at, 0)] > disparity + SHADOW_MARGIN)


def hole_risk(truth: CameraObservation, gloss: Field) -> Field:
    """How likely each pixel's depth is missing. The causes act independently."""
    distance = truth.depth.astype(np.float64)
    focal_length = float(truth.intrinsics[0, 0])
    jump = edges(distance)
    reach = np.ones((2 * EDGE_REACH + 1, 2 * EDGE_REACH + 1), np.uint8)
    near_edge = cv2.dilate(jump.astype(np.uint8), reach) > 0
    down, across = np.gradient(distance)
    slant = np.hypot(down, across) * focal_length / np.maximum(distance, 1e-6)
    causes = (
        ANYWHERE,
        IN_STEREO_SHADOW * stereo_shadow(distance, focal_length),
        AT_EDGE * near_edge,
        ON_SLANT * ((slant > STEEP) & ~near_edge),
        ON_DARK * (cv2.cvtColor(truth.color, cv2.COLOR_BGR2GRAY) < DARK),
        np.clip(PER_GLOSS * (gloss - MATTE), 0.0, 1.0),
    )
    kept = np.ones_like(distance)
    for risk in causes:
        kept = kept * (1.0 - risk)
    return 1.0 - kept
