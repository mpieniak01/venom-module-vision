"""Guided optical calibration and independent fixed-station pose candidates."""

import os
import re
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from secrets import token_hex
from tempfile import NamedTemporaryFile
from threading import RLock
from time import time
from typing import Literal

import cv2
import numpy as np
from PIL import Image, ImageDraw
from pydantic import Field, model_validator

from .sources import Contract, Id, Pose
from .usb_ir import (
    GRID,
    POSES,
    SIZE,
    Alignment,
    BoardSession,
    Pair,
    _rectify,
    board_corners,
    board_views,
)

MIN_SHARPNESS = 20.0
MAX_POSES = 30


def board_pdf(square_mm):
    if not 10 <= square_mm <= 23:
        raise ValueError("use_10_to_23_mm_squares")
    image = Image.new("1", (2100, 2970), 1)
    draw = ImageDraw.Draw(image)
    side = square_mm * 10
    for y in range(7):
        for x in range(8):
            if (x + y) % 2 == 0:
                u, v = 1050 - 4 * side + x * side, 1485 - 7 * side // 2 + y * side
                draw.rectangle((u, v, u + side - 1, v + side - 1), fill=0)
    buffer = BytesIO()
    image.save(buffer, format="PDF", resolution=254.0)
    return buffer.getvalue()


def _now():
    return int(time() * 1000)


def _content_bounds(native):
    width, height = native or SIZE
    scale = min(SIZE[0] / width, SIZE[1] / height)
    w, h = round(width * scale), round(height * scale)
    return (SIZE[0] - w) // 2, (SIZE[1] - h) // 2, w, h


def _coverage(sets, size):
    if not sets:
        return []
    x, y, w, h = _content_bounds(size)
    points = np.concatenate(sets).reshape(-1, 2)
    bins = np.clip(np.floor((points - [x, y]) / [w, h] * 3), 0, 2).astype(int)
    return sorted({int(row * 3 + col) for col, row in bins})


def _adequate(cells):
    return 4 in cells and all(
        set(cells) & region for region in ({0, 3, 6}, {2, 5, 8}, {0, 1, 2}, {6, 7, 8})
    )


def common_support(alignment, rgb_size, ir_size):
    maps = _rectify(alignment.rig)[:2]
    masks = []
    for native, transform in zip((rgb_size, ir_size), maps, strict=True):
        x, y, w, h = _content_bounds(native)
        mask = np.zeros(SIZE[::-1], np.uint8)
        mask[y : y + h, x : x + w] = 255
        masks.append(
            np.where(
                cv2.remap(mask, *transform, cv2.INTER_LINEAR) == 255, 255, 0
            ).astype(np.uint8)
        )
    overlap = masks[0] & masks[1]
    contours, _ = cv2.findContours(overlap, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour = max(contours, key=cv2.contourArea) if contours else None
    polygon = (
        cv2.approxPolyDP(contour, 2.0, True).reshape(-1, 2).tolist()
        if contour is not None
        else []
    )
    return {
        "fraction": float(np.count_nonzero(overlap) / overlap.size),
        "polygon": polygon,
    }


class BeginOptical(Contract):
    session_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    square_mm: int = Field(default=22, ge=10, le=23)


class OpticalAction(Contract):
    session_id: str = Field(pattern=r"^[a-f0-9]{32}$")


class CheckOptical(OpticalAction):
    distance_m: float = Field(ge=0.15, le=5)


class ProfileAction(OpticalAction):
    profile_id: str | None = Field(default=None, pattern=r"^[a-f0-9]{32}$")


class InvalidateProfile(Contract):
    profile_id: str = Field(pattern=r"^[a-f0-9]{32}$")


class CheckResult(Contract):
    distance_m: float = Field(ge=0.15, le=5)
    estimated_distance_m: float = Field(gt=0)
    rgb_rms_px: float = Field(ge=0)
    ir_rms_px: float = Field(ge=0)
    epipolar_rms_px: float = Field(ge=0)

    @property
    def passed(self):
        return max(self.rgb_rms_px, self.ir_rms_px, self.epipolar_rms_px) <= 1 and abs(
            self.distance_m - self.estimated_distance_m
        ) <= max(0.03, self.distance_m * 0.05)


class OpticalProfile(Contract):
    schema_version: Literal[1] = 1
    profile_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    created_ms: int
    square_mm: int = Field(ge=10, le=23)
    alignment: Alignment
    rgb_size: tuple[int, int]
    ir_size: tuple[int, int]
    capture_formats: tuple[Literal["NV12"], Literal["L8"]] = ("NV12", "L8")
    preview_size: tuple[Literal[640], Literal[480]] = SIZE
    fit_poses: int = Field(ge=POSES, le=MAX_POSES)
    rgb_coverage: tuple[int, ...]
    ir_coverage: tuple[int, ...]
    checks: tuple[CheckResult, ...] = Field(min_length=3, max_length=10)
    qualification: Literal["candidate"] = "candidate"

    @model_validator(mode="after")
    def qualified_candidate(self):
        if (
            any(not 64 <= n <= 3840 for n in (*self.rgb_size, *self.ir_size))
            or any(
                not 0 <= cell <= 8 for cell in (*self.rgb_coverage, *self.ir_coverage)
            )
            or not _adequate(self.rgb_coverage)
            or not _adequate(self.ir_coverage)
            or not all(check.passed for check in self.checks)
        ):
            raise ValueError("invalid_usb_profile")
        return self

    @property
    def digest(self):
        return sha256(self.model_dump_json().encode()).hexdigest()


def _board_check(alignment, pair, square_mm, known_distance):
    if pair.device != alignment.device:
        raise ValueError("usb_device_or_resolution_changed")
    rgb, ir = board_views(pair)
    left, first = board_corners(rgb)
    right, second = board_corners(ir)
    if (
        left is None
        or right is None
        or min(first["sharpness"], second["sharpness"]) < MIN_SHARPNESS
    ):
        raise ValueError("usb_board_missing_or_blurred")
    if np.sum((left[0] - left[-1]) * (right[0] - right[-1])) <= 0:
        raise ValueError("usb_board_orientation")
    plane = np.zeros((GRID[0] * GRID[1], 3), np.float32)
    plane[:, :2] = np.mgrid[: GRID[0], : GRID[1]].T.reshape(-1, 2) * (square_mm / 1000)
    rig = alignment.rig
    errors, distances = [], []
    for camera, points in ((rig.first, left), (rig.second, right)):
        ok, rotation, translation = cv2.solvePnP(plane, points, camera.K, camera.D)
        if not ok:
            raise ValueError("usb_check_pose_failed")
        projected = cv2.projectPoints(plane, rotation, translation, camera.K, camera.D)[
            0
        ]
        errors.append(
            float(np.sqrt(np.mean(np.sum((projected - points) ** 2, axis=2))))
        )
        center = plane.mean(axis=0)
        distances.append(
            float(
                np.linalg.norm(
                    cv2.Rodrigues(rotation)[0] @ center + translation.ravel()
                )
            )
        )
    r1, r2, p1, p2, *_ = cv2.stereoRectify(
        rig.first.K,
        rig.first.D,
        rig.second.K,
        rig.second.D,
        SIZE,
        np.array(rig.rotation),
        np.array(rig.translation_m),
        flags=cv2.CALIB_ZERO_DISPARITY,
        alpha=0,
    )
    a = cv2.undistortPoints(left, rig.first.K, rig.first.D, R=r1, P=p1)
    b = cv2.undistortPoints(right, rig.second.K, rig.second.D, R=r2, P=p2)
    # Determine whether the epipolar lines are horizontal or vertical.
    axis = 1 if abs(p2[0, 3]) >= abs(p2[1, 3]) else 0
    epipolar = float(np.sqrt(np.mean((a[..., axis] - b[..., axis]) ** 2)))
    return CheckResult(
        distance_m=known_distance,
        estimated_distance_m=distances[0],
        rgb_rms_px=errors[0],
        ir_rms_px=errors[1],
        epipolar_rms_px=epipolar,
    ), left


class GuidedOptical:
    def __init__(self):
        self.lock = RLock()
        self.session = None
        self.board = None
        self.alignment = None
        self.size = None
        self.checks = []
        self.check_points = []
        self.last_stamp = None
        self.saved = None

    def begin(self, session, square_mm):
        with self.lock:
            self.session = session
            self.square_mm = square_mm
            self.board = BoardSession()
            self.alignment = None
            self.size = None
            self.checks = []
            self.check_points = []
            self.last_stamp = None
            self.saved = None
            return self.status()

    def end(self, session):
        with self.lock:
            if self.session == session:
                self.session = None
                self.board = None
                self.alignment = None
                self.checks = []
                self.check_points = []
                self.size = None
                self.saved = None

    def _active(self, session):
        if session != self.session or self.board is None:
            raise ValueError("usb_calibration_not_started")

    def status(self):
        with self.lock:
            sizes = self.size or (None, None)
            rgb = _coverage(self.board.points, sizes[0]) if self.board else []
            ir = _coverage(self.board.ir_points, sizes[1]) if self.board else []
            return {
                "session_id": self.session,
                "square_mm": getattr(self, "square_mm", 22),
                "fit_poses": len(self.board.points) if self.board else 0,
                "rgb_coverage": rgb,
                "ir_coverage": ir,
                "coverage_ready": _adequate(rgb) and _adequate(ir),
                "quality": self.board.last if self.board else {},
                "rms_px": self.alignment.rig.rms_px if self.alignment else None,
                "checks": [item.model_dump() for item in self.checks],
                "saved": self.saved,
                "minimum_sharpness": MIN_SHARPNESS,
            }

    def add(self, session, pair: Pair):
        with self.lock:
            self._active(session)
            if self.alignment or len(self.board.samples) >= MAX_POSES:
                raise ValueError("usb_fit_closed")
            if pair.rgb_size is None or pair.ir_size is None:
                raise ValueError("usb_native_profile_required")
            if self.last_stamp == pair.color_ms:
                raise ValueError("fresh_usb_pair_required")
            self.last_stamp = pair.color_ms
            self.board.add(pair, minimum_sharpness=MIN_SHARPNESS)
            self.size = pair.rgb_size, pair.ir_size
            return self.status()

    def solve(self, session):
        with self.lock:
            self._active(session)
            if self.alignment:
                return self.status()
            if len(self.board.samples) < POSES:
                raise ValueError("not_enough_board_poses")
            if not self.status()["coverage_ready"]:
                raise ValueError("usb_board_edge_coverage_required")
            self.alignment = self.board.solve(self.square_mm)
            # Retain geometry only after fitting.
            self.fit_poses = len(self.board.samples)
            self.board.samples.clear()
            return self.status()

    def check(self, session, pair, distance):
        with self.lock:
            self._active(session)
            if self.alignment is None or len(self.checks) >= 10:
                raise ValueError("usb_fit_required")
            if self.last_stamp == pair.color_ms:
                raise ValueError("fresh_usb_pair_required")
            self.last_stamp = pair.color_ms
            if any(abs(item.distance_m - distance) < 0.03 for item in self.checks):
                raise ValueError("usb_distinct_check_distance_required")
            result, points = _board_check(
                self.alignment, pair, self.square_mm, distance
            )
            if any(
                min(
                    np.linalg.norm(points - previous, axis=2).mean(),
                    np.linalg.norm(points - previous[::-1], axis=2).mean(),
                )
                < 16
                for previous in [*self.board.points, *self.check_points]
            ):
                raise ValueError("usb_independent_check_required")
            self.checks.append(result)
            self.check_points.append(points)
            return self.status()

    def save(self, session, folder):
        with self.lock:
            self._active(session)
            if self.saved:
                return self.saved
            if self.alignment is None or len(self.checks) < 3:
                raise ValueError("usb_three_independent_checks_required")
            if (
                max(
                    max(row.rgb_rms_px, row.ir_rms_px, row.epipolar_rms_px)
                    for row in self.checks
                )
                > 1
            ):
                raise ValueError("usb_independent_reprojection_failed")
            if any(
                abs(row.distance_m - row.estimated_distance_m)
                > max(0.03, row.distance_m * 0.05)
                for row in self.checks
            ):
                raise ValueError("usb_independent_distance_failed")
            state = self.status()
            profile = OpticalProfile(
                profile_id=token_hex(16),
                created_ms=_now(),
                square_mm=self.square_mm,
                alignment=self.alignment,
                rgb_size=self.size[0],
                ir_size=self.size[1],
                fit_poses=self.fit_poses,
                rgb_coverage=tuple(state["rgb_coverage"]),
                ir_coverage=tuple(state["ir_coverage"]),
                checks=tuple(self.checks),
            )
            write_profile(folder, profile.profile_id, profile.model_dump_json(indent=2))
            self.saved = profile.profile_id
            return self.saved


def write_profile(folder, key, body):
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / (key + ".json")
    path = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=folder, delete=False
        ) as file:
            path = Path(file.name)
            file.write(body)
            file.flush()
            os.fsync(file.fileno())
        # Atomic publication of an immutable profile.
        target.hardlink_to(path)
    finally:
        if path is not None:
            path.unlink()


def read_optical(folder, key):
    if not re.fullmatch(r"[a-f0-9]{32}", key):
        raise ValueError("invalid_usb_profile_id")
    path = folder / (key + ".json")
    if (folder / (key + ".invalid")).exists():
        raise ValueError("usb_profile_invalidated")
    with path.open("rb") as file:
        raw = file.read(32769)
    if len(raw) > 32768:
        raise ValueError("invalid_usb_profile")
    profile = OpticalProfile.model_validate_json(raw)
    if profile.profile_id != key:
        raise ValueError("invalid_usb_profile")
    _rectify(profile.alignment.rig)
    return profile


class SurveyPoint(Contract):
    world_m: tuple[float, float, float]
    pixel: tuple[float, float]


class StationRequest(Contract):
    profile_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    station_id: Id
    frame_id: Id
    frame_revision: Id
    fit: tuple[SurveyPoint, ...] = Field(min_length=6, max_length=64)
    check: tuple[SurveyPoint, ...] = Field(min_length=3, max_length=64)
    reference_pose: Pose

    @model_validator(mode="after")
    def check_reference(self):
        if (
            self.reference_pose.frame != self.frame_id
            or self.reference_pose.position_m is None
            or self.reference_pose.orientation is None
        ):
            raise ValueError("usb_station_reference_pose_required")
        return self


def _quaternion(rotation):
    axis, _ = cv2.Rodrigues(rotation)
    axis = axis.ravel()
    angle = np.linalg.norm(axis)
    if angle < 1e-10:
        return [0.0, 0.0, 0.0, 1.0]
    return [*(axis / angle * np.sin(angle / 2)).tolist(), float(np.cos(angle / 2))]


def station_candidate(profile: OpticalProfile, request: StationRequest):
    if request.profile_id != profile.profile_id:
        raise ValueError("usb_profile_mismatch")
    camera = profile.alignment.rig.first
    object_points = np.array([point.world_m for point in request.fit], np.float64)
    image_points = np.array([point.pixel for point in request.fit], np.float64)
    check_points = np.array([point.world_m for point in request.check], np.float64)
    check_pixels = np.array([point.pixel for point in request.check], np.float64)
    points = np.concatenate((object_points, check_points))
    pixels = np.concatenate((image_points, check_pixels))
    if (
        np.abs(points).max() > 10000
        or np.any(pixels < 0)
        or np.any(pixels >= np.array(camera.size))
        or np.linalg.svd(object_points - object_points.mean(axis=0), compute_uv=False)[
            -1
        ]
        < 0.001
        or np.any(
            np.linalg.norm(points[:, None] - points[None, :], axis=2)[
                np.triu_indices(len(points), 1)
            ]
            < 0.001
        )
        or np.any(
            np.linalg.norm(pixels[:, None] - pixels[None, :], axis=2)[
                np.triu_indices(len(pixels), 1)
            ]
            < 1
        )
    ):
        raise ValueError("usb_station_survey_geometry")
    ok, rvec, tvec = cv2.solvePnP(
        object_points, image_points, camera.K, camera.D, flags=cv2.SOLVEPNP_ITERATIVE
    )
    if not ok:
        raise ValueError("usb_station_pose_failed")
    rotation = cv2.Rodrigues(rvec)[0]
    if np.any((points @ rotation.T + tvec.ravel())[:, 2] <= 0):
        raise ValueError("usb_station_points_behind_camera")
    projected = cv2.projectPoints(points, rvec, tvec, camera.K, camera.D)[0].reshape(
        -1, 2
    )
    error = np.linalg.norm(projected - pixels, axis=1)
    fit_error, check_error = error[: len(object_points)], error[len(object_points) :]
    position = -(rotation.T @ tvec.ravel())
    quaternion = _quaternion(rotation.T)
    reference = request.reference_pose
    position_error = float(np.linalg.norm(position - reference.position_m))
    cosine = np.clip(
        abs(
            np.dot(quaternion, reference.orientation)
            / np.linalg.norm(reference.orientation)
        ),
        0,
        1,
    )
    angle_error = float(np.degrees(2 * np.arccos(cosine)))
    pose = Pose(
        frame=request.frame_id, position_m=position.tolist(), orientation=quaternion
    )
    fit_rms = float(np.sqrt(np.mean(fit_error**2)))
    check_rms = float(np.sqrt(np.mean(check_error**2)))
    passed = (
        fit_rms <= 1 and check_rms <= 1 and position_error <= 0.10 and angle_error <= 5
    )
    return {
        "schema_version": 1,
        "profile_id": profile.profile_id,
        "profile_sha256": profile.digest,
        "station_id": request.station_id,
        "frame_revision": request.frame_revision,
        "created_ms": _now(),
        "pose": pose.model_dump(),
        "fit_rms_px": fit_rms,
        "check_rms_px": check_rms,
        "check_p95_px": float(np.percentile(check_error, 95)),
        "position_error_m": position_error,
        "angle_error_deg": angle_error,
        "qualification": "candidate" if passed else "rejected",
        "pinhole_fov_degrees": [
            float(
                np.degrees(
                    np.arctan(camera.cx / camera.fx)
                    + np.arctan((camera.width - camera.cx) / camera.fx)
                )
            ),
            float(
                np.degrees(
                    np.arctan(camera.cy / camera.fy)
                    + np.arctan((camera.height - camera.cy) / camera.fy)
                )
            ),
        ],
    }


optical = GuidedOptical()
