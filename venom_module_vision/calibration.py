"""Offline pinhole calibration. Inputs are in OpenCV optical camera coordinates."""

from functools import lru_cache
from typing import Literal

import cv2
import numpy as np
from pydantic import Field, model_validator

from .adapters import Capture
from .frames import check_size
from .sources import Calibration, Contract, Intrinsics, Packet

Vector = tuple[float, float, float]


class Camera(Intrinsics):
    width: int
    height: int
    distortion: tuple[float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0)

    @model_validator(mode="after")
    def check(self):
        check_size(*self.size)
        if self.cx >= self.width or self.cy >= self.height:
            raise ValueError("intrinsics_outside_frame")
        return self

    @property
    def size(self):
        return self.width, self.height

    @property
    def K(self):
        return np.array(
            [[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1]], dtype=float
        )

    @property
    def D(self):
        return np.asarray(self.distortion)


class Rig(Contract):
    """First camera maps to second with X2 = rotation @ X1 + translation_m."""

    kind: Literal["stereo", "rgbd"]
    first: Camera
    second: Camera
    rotation: tuple[Vector, Vector, Vector]
    translation_m: Vector
    rms_px: float | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def check(self):
        R = np.asarray(self.rotation)
        if not np.allclose(R.T @ R, np.eye(3), atol=1e-5) or np.linalg.det(R) < 0:
            raise ValueError("invalid_rotation")
        baseline = np.linalg.norm(self.translation_m)
        if baseline > 5:
            raise ValueError("invalid_baseline")
        if self.kind == "stereo":
            if self.first.size != self.second.size:
                raise ValueError("stereo_size_mismatch")
            x, y, z = self.translation_m
            if -x <= max(abs(y), abs(z)):
                raise ValueError("expected_horizontal_left_right_pair")
        return self

    def packet(
        self,
        capture: Capture,
        first: np.ndarray,
        second: np.ndarray,
        *,
        second_ms: float,
    ) -> Packet:
        rgb = first.shape == (*self.first.size[::-1], 3) and first.dtype == np.uint8
        if not rgb or second.shape[:2] != self.second.size[::-1]:
            raise ValueError("profile_size_or_format_mismatch")
        if self.kind == "stereo":
            if second.shape != first.shape or second.dtype != np.uint8:
                raise ValueError("invalid_right_rgb")
            left_map, right_map, cal = _stereo_maps(self)
            return capture.quest(
                cv2.remap(first, *left_map, cv2.INTER_LINEAR),
                right=cv2.remap(second, *right_map, cv2.INTER_LINEAR),
                timestamps={"right": second_ms},
                calibration=cal,
            )
        if second.ndim != 2 or second.dtype != np.uint16:
            raise ValueError("expected_uint16_millimetres")
        return capture.usb(
            cv2.undistort(first, self.first.K, self.first.D),
            depth_mm=_register(self, second),
            timestamps={"depth": second_ms},
            calibration=Calibration(depth_aligned=True, intrinsics=_lens(self.first.K)),
        )


def _lens(K):
    return Intrinsics(fx=K[0, 0], fy=K[1, 1], cx=K[0, 2], cy=K[1, 2])


@lru_cache(maxsize=1)
def _stereo_maps(rig: Rig):
    a, b = rig.first, rig.second
    r1, r2, p1, p2, *_ = cv2.stereoRectify(
        a.K,
        a.D,
        b.K,
        b.D,
        a.size,
        np.array(rig.rotation),
        np.array(rig.translation_m),
        flags=cv2.CALIB_ZERO_DISPARITY,
        alpha=0,
    )
    if p2[0, 3] >= 0 or p1[0, 2] >= a.width or p1[1, 2] >= a.height:
        raise ValueError("invalid_rectified_projection")
    cal = Calibration(
        intrinsics=_lens(p1), baseline_m=-p2[0, 3] / p1[0, 0], rectified=True
    )
    return (
        cv2.initUndistortRectifyMap(a.K, a.D, r1, p1, a.size, cv2.CV_16SC2),
        cv2.initUndistortRectifyMap(b.K, b.D, r2, p2, b.size, cv2.CV_16SC2),
        cal,
    )


def _register(rig: Rig, mm: np.ndarray):
    """Project depth points into undistorted RGB. Nearest positive z wins."""
    a, b = rig.first, rig.second
    out = np.full((a.height, a.width), 65536, np.uint32)
    R = np.array(rig.rotation)
    # Limit temporary point clouds even for dense 1080p depth.
    for start in range(0, b.height, 64):
        v, u = np.nonzero(mm[start : start + 64])
        if not u.size:
            continue
        v += start
        rays = cv2.undistortPoints(
            np.column_stack((u, v)).astype(float), b.K, b.D
        ).reshape(-1, 2)
        points = np.column_stack((rays, np.ones(len(u)))) * mm[v, u, None]
        rgb = (points - 1000 * np.asarray(rig.translation_m)) @ R
        rgb = rgb[(rgb[:, 2] >= 1) & (rgb[:, 2] <= 65535)]
        uvw = rgb @ a.K.T
        x, y = np.rint(uvw[:, :2] / uvw[:, 2, None]).T
        valid = (x >= 0) & (x < a.width) & (y >= 0) & (y < a.height)
        np.minimum.at(
            out,
            (y[valid].astype(int), x[valid].astype(int)),
            np.rint(rgb[valid, 2]).astype(np.uint32),
        )
    out[out == 65536] = 0
    return out.astype(np.uint16)


def fit(
    kind, pairs, *, grid: tuple[int, int], square_m: float, max_rms_px: float = 1.0
) -> Rig:
    """Fit intrinsics and a rigid transform to paired monochrome checkerboard views."""
    if not (
        3 <= min(grid) <= max(grid) <= 64 and 0 < square_m <= 1 and 0 < max_rms_px <= 10
    ):
        raise ValueError("invalid_board_or_threshold")
    plane = np.zeros((grid[0] * grid[1], 3), np.float32)
    plane[:, :2] = np.mgrid[: grid[0], : grid[1]].T.reshape(-1, 2) * square_m
    left, right = [], []
    size = None
    for a, b in pairs:
        size = size or a.shape[::-1]
        if a.ndim != 2 or a.shape != b.shape or a.shape[::-1] != size:
            raise ValueError("invalid_board_pair")
        check_size(*size)
        for view, corners in ((a, left), (b, right)):
            found, points = cv2.findChessboardCornersSB(view, grid)
            if not found:
                raise ValueError("board_not_found")
            corners.append(points)
    if len(left) < 6:
        raise ValueError("need_six_pairs")
    obj = [plane] * len(left)
    _, k1, d1, *_ = cv2.calibrateCamera(obj, left, size, None, None)
    _, k2, d2, *_ = cv2.calibrateCamera(obj, right, size, None, None)
    rms, k1, d1, k2, d2, R, T, *_ = cv2.stereoCalibrate(
        obj, left, right, k1, d1, k2, d2, size, flags=cv2.CALIB_FIX_INTRINSIC
    )
    if not np.isfinite(rms) or rms > max_rms_px:
        raise ValueError("excessive_reprojection_error")

    def camera(K, D):
        return Camera(
            width=size[0],
            height=size[1],
            **_lens(K).model_dump(),
            distortion=tuple(D.ravel()),
        )

    return Rig(
        kind=kind,
        first=camera(k1, d1),
        second=camera(k2, d2),
        rotation=tuple(map(tuple, R)),
        translation_m=tuple(T.ravel()),
        rms_px=rms,
    )
