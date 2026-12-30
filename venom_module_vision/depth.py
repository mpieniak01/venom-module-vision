"""Depth precedence and metric distance in the central area of each detection."""

from time import perf_counter

import cv2
import numpy as np

from .cuda_stereo import StereoBackend
from .frames import Frame


def stereo(
    frame: Frame, backend: StereoBackend | None = None, diagnostics: dict | None = None
) -> np.ndarray | None:
    c = frame.calibration
    if frame.right is None or not (c.rectified and c.baseline_m and c.intrinsics):
        return None
    left = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2GRAY)
    right = cv2.cvtColor(frame.right, cv2.COLOR_RGB2GRAY)
    start = perf_counter()
    disparity = backend.try_cuda(left, right) if backend is not None else None
    effective = "cuda" if disparity is not None else "cpu"
    if disparity is None:
        disparity = _cpu_disparity(left, right)
    if diagnostics is not None:
        diagnostics.update(
            stereo_backend=effective,
            stereo_backend_requested=backend.settings.backend if backend else "cpu",
            stereo_fallback_reason=backend.failure if backend else None,
            stereo_disparities=(
                backend.settings.range_for(left.shape[1])
                if effective == "cuda"
                else _cpu_range(left.shape[1])
            ),
            stereo_match_ms=round((perf_counter() - start) * 1000, 3),
            stereo_valid_fraction=round(
                float(np.count_nonzero(disparity > 0) / disparity.size), 5
            ),
            stereo_fx_px=float(c.intrinsics.fx),
            stereo_baseline_m=float(c.baseline_m),
        )
    return np.divide(
        c.intrinsics.fx * c.baseline_m,
        disparity,
        out=np.zeros_like(disparity),
        where=disparity > 0,
    )


def _cpu_range(width):
    return max(16, min(192, (width // 64) * 16))


def _cpu_disparity(left, right):
    matcher = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=_cpu_range(left.shape[1]),
        blockSize=7,
        P1=8 * 49,
        P2=32 * 49,
        uniquenessRatio=8,
        disp12MaxDiff=1,
        speckleWindowSize=40,
        speckleRange=2,
    )
    return matcher.compute(left, right).astype(np.float32) / 16


def resolve(
    frame: Frame,
    estimate: np.ndarray | None,
    backend: StereoBackend | None = None,
    diagnostics: dict | None = None,
):
    if frame.depth is not None:
        return "sensor", frame.depth.astype(np.float32) / 1000
    measured = stereo(frame, backend, diagnostics)
    if measured is not None:
        return "stereo", measured
    if estimate is not None:
        return "estimated", estimate
    return "none", None


def distance(depth: np.ndarray, box: list[int]) -> float | None:
    x, y, end_x, end_y = box
    dx, dy = (end_x - x) // 5, (end_y - y) // 5
    roi = depth[y + dy : end_y - dy, x + dx : end_x - dx]
    samples = roi[np.isfinite(roi) & (roi > 0)]
    if samples.size < max(5, roi.size * 0.2):
        return None
    return round(float(np.median(samples)), 3)


def colorize(depth: np.ndarray, metric: bool) -> np.ndarray:
    valid = np.isfinite(depth)
    if metric:
        valid &= depth > 0
    scaled = np.zeros(depth.shape, np.uint8)
    if valid.any():
        values = depth[valid]
        if metric:
            scaled[valid] = np.clip(255 - values * 32, 0, 255).astype(np.uint8)
        else:
            scaled[valid] = cv2.normalize(
                values, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U
            ).ravel()
    rgb = cv2.cvtColor(cv2.applyColorMap(scaled, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
    rgb[~valid] = 0
    return rgb
