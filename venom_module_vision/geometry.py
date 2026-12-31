"""Metric projection in the right-handed OpenCV optical camera convention."""

import json
from hashlib import sha256

import numpy as np

from .sources import Calibration, Intrinsics, Pose

MAX_LOCAL_COORDINATE_M = 10000


def calibration_bytes(calibration: Calibration, width: int, height: int) -> bytes:
    """Bind the attestation to the registered camera intrinsics and image dimensions."""
    document = {
        "calibration": calibration.model_dump(mode="json"),
        "width": width,
        "height": height,
    }
    encoded = json.dumps(
        document, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return encoded.encode("utf-8")


def calibration_digest(calibration: Calibration, width: int, height: int) -> str:
    return sha256(calibration_bytes(calibration, width, height)).hexdigest()


def image_digest(encoded: str) -> str:
    """Bind the exact encoded payload of a Packet image channel."""
    return sha256(encoded.encode("utf-8")).hexdigest()


def project_depth_pixels(
    rows: np.ndarray,
    columns: np.ndarray,
    depth_m: np.ndarray,
    intrinsics: Intrinsics,
) -> np.ndarray:
    """Back-project registered axial Z depth to optical x-right, y-down, z-forward."""
    rows = np.asarray(rows, dtype=np.float64)
    columns = np.asarray(columns, dtype=np.float64)
    depth_m = np.asarray(depth_m, dtype=np.float64)
    if (
        rows.ndim != 1
        or rows.shape != columns.shape
        or rows.shape != depth_m.shape
        or not np.isfinite(rows).all()
        or not np.isfinite(columns).all()
        or not np.isfinite(depth_m).all()
        or np.any(rows < 0)
        or np.any(columns < 0)
        or np.any(depth_m <= 0)
    ):
        raise ValueError("invalid_depth_pixel_geometry")
    with np.errstate(over="ignore", invalid="ignore"):
        points = np.column_stack(
            (
                (columns - intrinsics.cx) * depth_m / intrinsics.fx,
                (rows - intrinsics.cy) * depth_m / intrinsics.fy,
                depth_m,
            )
        )
    if not np.isfinite(points).all():
        raise ValueError("invalid_depth_pixel_geometry")
    return points


def optical_to_local(points: np.ndarray, pose: Pose) -> np.ndarray:
    """Apply active XYZW rotation and camera-origin translation in metres."""
    if pose.orientation is None or pose.position_m is None:
        raise ValueError("metric_6dof_pose_required")
    points = np.asarray(points, dtype=np.float64)
    quaternion = np.asarray(pose.orientation, dtype=np.float64)
    translation = np.asarray(pose.position_m, dtype=np.float64)
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or not np.isfinite(points).all()
        or quaternion.shape != (4,)
        or translation.shape != (3,)
        or not np.isfinite(quaternion).all()
        or not np.isfinite(translation).all()
    ):
        raise ValueError("invalid_optical_transform")
    norm = np.linalg.norm(quaternion)
    if abs(norm - 1) > 1e-3:
        raise ValueError("unit_quaternion_required")
    x, y, z, w = quaternion / norm
    rotation = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    with np.errstate(over="ignore", invalid="ignore"):
        result = points @ rotation.T + translation
    if not np.isfinite(result).all():
        raise ValueError("invalid_optical_transform")
    return result
