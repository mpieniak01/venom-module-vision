"""Offline Xiaomi localization in one measured patch, without camera or motion I/O.

Use one clock for bounded exposure and evaluation times. Pixel coordinates refer
to the calibrated full frame. Floor +x is grid right, +y grid down, +z down into
the floor. Yaw increases clockwise from +x. Errors are measured residuals on the
given observations, not upper bounds on physical accuracy.
"""

from math import atan2, cos, degrees, radians, sin
from typing import Annotated, Literal

import cv2
import numpy as np
from pydantic import Field, model_validator

from .calibration import Camera
from .frames import decode
from .sources import Contract, Id, Image64, Intrinsics, Millis

Robot = Literal["rider-pi", "loona"]
TagId = Annotated[int, Field(ge=0, le=586)]
Number = Annotated[float, Field(ge=-10000, le=10000)]
Landmark = Annotated[list[Number], Field(min_length=4, max_length=4)]
Pixel = Annotated[list[Number], Field(min_length=2, max_length=2)]

# Initial rejection criteria for synthetic replay, not device policy.
MAX_AGE_MS = 250
MAX_FLOOR_ERROR_M = 0.03
MAX_RESIDUAL_PX = 2.0


class CameraInput(Intrinsics):
    width: int
    height: int
    distortion: list[Number] = Field(
        default_factory=lambda: [0.0] * 5, min_length=5, max_length=5
    )

    def pinhole(self) -> Camera:
        return Camera(**{**self.model_dump(), "distortion": tuple(self.distortion)})


class View(Contract):
    epoch: Id
    ptz_revision: Id
    calibration: Id


class Mount(Contract):
    """Measured transform from the base to the tag, in body coordinates."""

    tag_id: TagId
    size_m: float = Field(gt=0, le=1)
    height_m: float = Field(gt=0, le=2)
    forward_m: float = Field(default=0.0, ge=-1, le=1)
    right_m: float = Field(default=0.0, ge=-1, le=1)
    yaw_deg: float = Field(default=0.0, ge=-180, le=180)


class PoseRequest(Contract):
    """Fit and held-out control rows are [x_m, y_m, u_px, v_px].

    Supply one encoded RGB image with an AprilTag 36h11, or its decoded ID
    and four canonical corners TL, TR, BR, BL. The top edge points along
    tag +x. Controls are measured on the current frame to detect view drift.
    """

    robot: Robot
    camera: CameraInput
    reference: View
    frame: View
    fit: list[Landmark] = Field(min_length=4, max_length=64)
    controls: list[Landmark] = Field(min_length=3, max_length=64)
    mount: Mount
    tag_id: TagId | None = None
    corners: list[Pixel] | None = Field(default=None, min_length=4, max_length=4)
    image: Image64 | None = None
    captured_ms: Millis
    uncertainty_ms: Millis
    now_ms: Millis

    @model_validator(mode="after")
    def check_detection(self):
        decoded = (
            self.image is None and self.tag_id is not None and self.corners is not None
        )
        encoded = (
            self.image is not None and self.tag_id is None and self.corners is None
        )
        if not (decoded or encoded):
            raise ValueError("pose_requires_one_detection_source")
        return self


class PoseResult(Contract):
    robot: Robot
    tag_id: TagId
    x_m: float
    y_m: float
    yaw_deg: float
    age_ms: float
    max_error_m: float
    tag_error_px: float


def _check_pixels(camera: Camera, pixels: np.ndarray) -> None:
    if np.any(pixels < 0) or np.any(pixels >= camera.size):
        raise ValueError("pose_pixel_outside_frame")


def _corners(request: PoseRequest, camera: Camera) -> np.ndarray:
    if request.image is None:
        if request.tag_id != request.mount.tag_id:
            raise ValueError("pose_unexpected_tag")
        pixels = np.asarray(request.corners, dtype=float)
    else:
        rgb = decode(request.image, "rgb")
        if rgb.shape[:2] != (camera.height, camera.width):
            raise ValueError("pose_image_size_mismatch")
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
        corners, ids, _ = cv2.aruco.ArucoDetector(dictionary).detectMarkers(
            cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        )
        matches = (
            []
            if ids is None
            else [
                c
                for c, i in zip(corners, ids.ravel(), strict=True)
                if i == request.mount.tag_id
            ]
        )
        if len(matches) != 1:
            raise ValueError("pose_missing_or_duplicate_tag")
        pixels = matches[0].reshape(4, 2).astype(float)
    _check_pixels(camera, pixels)
    contour = pixels.astype(np.float32)
    if (
        not cv2.isContourConvex(contour)
        or cv2.contourArea(contour, oriented=True) < 144
    ):
        raise ValueError("pose_invalid_tag_polygon")
    return pixels


def _hull(xy: np.ndarray) -> np.ndarray:
    hull = cv2.convexHull(xy.astype(np.float32))
    if cv2.contourArea(hull) < 0.01:
        raise ValueError("pose_landmarks_degenerate")
    return hull


def _project_error(camera, points, pixels, rvec, translation):
    projected, _ = cv2.projectPoints(points, rvec, translation, camera.K, camera.D)
    return float(np.linalg.norm(projected.reshape(-1, 2) - pixels, axis=1).max())


def _floor_pose(request: PoseRequest, camera: Camera):
    rows = np.array(request.fit + request.controls, dtype=float)
    xy = np.ascontiguousarray(rows[:, :2])
    pixels = np.ascontiguousarray(rows[:, 2:])
    _check_pixels(camera, pixels)
    n = len(request.fit)
    if len(np.unique(xy, axis=0)) != len(rows) or len(np.unique(pixels, axis=0)) != len(
        rows
    ):
        raise ValueError("pose_repeated_landmark")
    hull = _hull(xy[:n])
    _hull(xy[n:])
    ground = np.column_stack((xy, np.zeros(len(rows))))
    ok, rvec, translation = cv2.solvePnP(ground[:n], pixels[:n], camera.K, camera.D)
    if not ok:
        raise ValueError("pose_floor_fit_failed")
    matrix = cv2.Rodrigues(rvec)[0]
    origin = -matrix.T @ translation.ravel()
    rays = cv2.undistortPoints(pixels, camera.K, camera.D).reshape(-1, 2)
    rays = np.column_stack((rays, np.ones(len(rows)))) @ matrix
    if not (origin[2] < -request.mount.height_m and np.all(rays[:, 2] > 1e-5)):
        raise ValueError("pose_invalid_floor_view")
    measured = origin[:2] - origin[2] * rays[:, :2] / rays[:, 2:]
    residual = float(np.linalg.norm(measured - xy, axis=1).max())
    pixel_error = _project_error(camera, ground, pixels, rvec, translation)
    if not (residual <= MAX_FLOOR_ERROR_M and pixel_error <= MAX_RESIDUAL_PX):
        raise ValueError("pose_floor_error")
    return origin, matrix, hull, residual


def _base_candidates(camera, pixels, mount, origin, matrix):
    # IPPE returns both planar hypotheses. Compare them in the robot frame
    # rather than treating the tag centre as a point on the floor.
    square = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]]) * (
        mount.size_m / 2
    )
    # Avoid the half-turn singularity of IPPE at a frontal view. Give the
    # solver the most rightward edge first, then undo this quarter-turn.
    shift = int(np.argmax(np.roll(pixels[:, 0], -1) - pixels[:, 0]))
    pixels = np.roll(pixels, -shift, axis=0)
    _, rotations, translations, _ = cv2.solvePnPGeneric(
        square, pixels, camera.K, camera.D, flags=cv2.SOLVEPNP_IPPE
    )
    a = radians(mount.yaw_deg + 90 * shift)
    unmount = np.array([[cos(a), sin(a), 0], [-sin(a), cos(a), 0], [0, 0, 1]])
    offset = np.array([mount.forward_m, mount.right_m, -mount.height_m])
    for rvec, translation in zip(rotations, translations, strict=True):
        error = _project_error(camera, square, pixels, rvec, translation)
        if not error <= MAX_RESIDUAL_PX:
            continue
        tag_rotation = cv2.Rodrigues(rvec)[0]
        if np.any(square @ tag_rotation[2] + translation[2, 0] <= 0):
            continue
        body = matrix.T @ tag_rotation @ unmount
        base = origin + matrix.T @ translation.ravel() - body @ offset
        if body[2, 2] < cos(radians(25)) or abs(base[2]) > MAX_FLOOR_ERROR_M:
            continue
        yaw = degrees(atan2(body[1, 0], body[0, 0])) % 360
        yield error, base, 0.0 if yaw > 360 - 1e-8 else yaw


def estimate_pose(request: PoseRequest) -> PoseResult:
    """Qualify one offline frame. Any failed check invalidates this sample."""
    if request.frame != request.reference:
        raise ValueError("pose_view_changed")
    age = request.now_ms - request.captured_ms
    if age < request.uncertainty_ms or age + request.uncertainty_ms > MAX_AGE_MS:
        raise ValueError("pose_unqualified_exposure")
    camera = request.camera.pinhole()
    try:
        pixels = _corners(request, camera)
        origin, matrix, hull, residual = _floor_pose(request, camera)
        candidates = sorted(
            _base_candidates(camera, pixels, request.mount, origin, matrix),
            key=lambda p: p[0],
        )
    except cv2.error as exc:
        raise ValueError("pose_calculation_failed") from exc
    if not candidates:
        raise ValueError("pose_inconsistent_tag")
    error, base, yaw = candidates[0]
    for other_error, other, angle in candidates[1:]:
        if other_error - error <= 0.5 and (
            np.linalg.norm(other[:2] - base[:2]) > 0.02
            or abs((angle - yaw + 180) % 360 - 180) > 3
        ):
            raise ValueError("pose_ambiguous_tag")
    if cv2.pointPolygonTest(hull, tuple(base[:2]), False) < 0:
        raise ValueError("pose_outside_calibration")
    return PoseResult(
        robot=request.robot,
        tag_id=request.mount.tag_id,
        x_m=float(base[0]),
        y_m=float(base[1]),
        yaw_deg=yaw,
        age_ms=age + request.uncertainty_ms,
        max_error_m=residual,
        tag_error_px=error,
    )
