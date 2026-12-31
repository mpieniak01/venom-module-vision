"""Reject burst frames inconsistent with manually chosen background anchors.

Coordinates are integer (x, y) in the original RGB image. Always compare to
the first frame, never chain estimates. Agreement is local image evidence,
not a camera calibration, a timestamp check or proof of a motionless scene.
"""

import cv2
import numpy as np


_WINDOW = 21
_BORDER = _WINDOW // 2 + 1
_MAX_SHIFT_PX = 2.0
_MAX_ROUNDTRIP_PX = 0.5
_MAX_ERROR_GRAY = 20.0


def _anchors_error(anchors, width: int, height: int) -> str | None:
    if not isinstance(anchors, list) or len(anchors) < 6:
        return "insufficient_anchors"
    if len(anchors) > 128:
        return "too_many_anchors"
    for point in anchors:
        if not isinstance(point, list) or len(point) != 2:
            return "invalid_anchor"
        x, y = point
        if type(x) is not int or type(y) is not int:
            return "invalid_anchor"
        if not (_BORDER <= x < width - _BORDER and _BORDER <= y < height - _BORDER):
            return "anchor_out_of_bounds"

    points = np.float32(anchors)
    # Near-duplicates, a line of features and a single cluster do not give
    # independent coverage of the view, even with many successful tracks.
    for i, point in enumerate(points):
        if np.any(np.linalg.norm(points[:i] - point, axis=1) < _WINDOW):
            return "anchors_too_close"
    spread = np.ptp(points, axis=0)
    area = cv2.contourArea(cv2.convexHull(points))
    if min(spread / [width, height]) < 0.35 or area < 0.1 * width * height:
        return "poor_distribution"
    return None


def _track(source: np.ndarray, target: np.ndarray, points: np.ndarray):
    # The smaller eigenvalue of each LK gradient matrix must show texture
    # along both axes. Running this backwards checks the target texture too.
    moved, status, error = cv2.calcOpticalFlowPyrLK(
        source,
        target,
        points,
        None,
        winSize=(_WINDOW, _WINDOW),
        maxLevel=2,
        minEigThreshold=0.003,
        criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, 0.001),
    )
    if (
        moved is None
        or status is None
        or error is None
        or moved.shape != points.shape
        or status.size != len(points)
        or error.size != len(points)
        or not np.all(status == 1)
        or not np.isfinite(moved).all()
        or not np.isfinite(error).all()
    ):
        return None
    height, width = target.shape
    if np.any(moved < _BORDER - 1) or np.any(
        moved > [width - _BORDER, height - _BORDER]
    ):
        return None
    return moved, float(error.max())


def check_alignment(
    reference: np.ndarray, current: np.ndarray, anchors: list[list[int]]
) -> dict:
    """Require every supplied anchor to track reliably and stay within 2 px."""
    result = {
        "aligned": False,
        "max_shift_px": None,
        "max_roundtrip_px": None,
        "max_error_gray": None,
        "anchor_count": len(anchors) if isinstance(anchors, list) else 0,
    }
    if (
        not isinstance(reference, np.ndarray)
        or not isinstance(current, np.ndarray)
        or reference.dtype != np.uint8
        or current.dtype != np.uint8
        or reference.shape != current.shape
        or reference.ndim != 3
        or reference.shape[2] != 3
        or not reference.size
    ):
        return {**result, "reason": "invalid_frame"}
    height, width = reference.shape[:2]
    error = _anchors_error(anchors, width, height)
    if error:
        return {**result, "reason": error}

    points = np.float32(anchors).reshape(-1, 1, 2)
    try:
        first = cv2.cvtColor(reference, cv2.COLOR_RGB2GRAY)
        frame = cv2.cvtColor(current, cv2.COLOR_RGB2GRAY)
        forward = _track(first, frame, points)
        backward = _track(frame, first, forward[0]) if forward else None
    except cv2.error:
        return {**result, "reason": "optical_flow_error"}
    if not forward or not backward:
        return {**result, "reason": "weak_or_lost_track"}

    error_gray = max(forward[1], backward[1])
    roundtrip = float(np.linalg.norm(backward[0] - points, axis=2).max())
    result.update(max_roundtrip_px=roundtrip, max_error_gray=error_gray)
    if roundtrip > _MAX_ROUNDTRIP_PX:
        return {**result, "reason": "inconsistent_track"}
    if error_gray > _MAX_ERROR_GRAY:
        return {**result, "reason": "appearance_changed"}
    shift = float(np.linalg.norm(forward[0] - points, axis=2).max())
    aligned = shift <= _MAX_SHIFT_PX
    return {
        **result,
        "aligned": aligned,
        "max_shift_px": shift,
        "reason": "aligned" if aligned else "shift_exceeded",
    }
