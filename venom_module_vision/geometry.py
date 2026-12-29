"""Metric projection in the right-handed OpenCV optical camera convention."""

import json
from hashlib import sha256

import numpy as np

from .sources import Calibration, Intrinsics, Pose


def calibration_digest(calibration: Calibration, width: int, height: int) -> str:
    """Bind the attestation to the registered camera intrinsics and image dimensions."""
    document = {
        "calibration": calibration.model_dump(mode="json"),
        "width": width,
        "height": height,
    }
    encoded = json.dumps(
        document, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return sha256(encoded.encode("utf-8")).hexdigest()


def project_depth_pixels(
    rows: np.ndarray,
    columns: np.ndarray,
    depth_m: np.ndarray,
    intrinsics: Intrinsics,
) -> np.ndarray:
    """Back-project registered axial Z depth to optical x-right, y-down, z-forward."""
    return np.column_stack(
        (
            (columns - intrinsics.cx) * depth_m / intrinsics.fx,
            (rows - intrinsics.cy) * depth_m / intrinsics.fy,
            depth_m,
        )
    )


def optical_to_local(points: np.ndarray, pose: Pose) -> np.ndarray:
    """Apply active XYZW rotation and camera-origin translation in metres."""
    if pose.orientation is None or pose.position_m is None:
        raise ValueError("metric_6dof_pose_required")
    quaternion = np.asarray(pose.orientation, dtype=np.float64)
    x, y, z, w = quaternion / np.linalg.norm(quaternion)
    rotation = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    return points @ rotation.T + np.asarray(pose.position_m, dtype=np.float64)
