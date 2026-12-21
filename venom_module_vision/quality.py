"""Exposure diagnostics and bounded enhancement for RGB object detection."""

import cv2
import numpy as np

# These are image-space heuristics on 8-bit RGB, not measured scene illuminance.
_BLACK = 8
_WHITE = 247
_MIN_SCORE = {"ok": 0.4, "low_light": 0.60, "low_contrast": 0.65}


def _exposure(p05: int, median: int, p95: int) -> str:
    # Ignore isolated bright LEDs and small patches of shadow when judging
    # whether useful scene detail survives clipping.
    if p95 < 16:
        return "too_dark"
    if p05 > 239:
        return "overexposed"
    if p95 - p05 < 16:
        return "low_contrast"
    if median < 55:
        return "low_light"
    return "ok"


def _lift(rgb: np.ndarray, median: int) -> np.ndarray:
    # A monotone shoulder compresses highlights, fixes black and white and
    # limits amplification of sensor noise to 3x even at median zero.
    gain = min(3.0, 72.0 / max(1, median))
    levels = np.arange(256, dtype=np.float32)
    curve = levels * gain / (1.0 + levels * ((gain - 1.0) / 255.0))
    clean = cv2.bilateralFilter(rgb, 3, 10, 1.5)
    return cv2.LUT(clean, np.rint(curve).astype(np.uint8))


def prepare(rgb: np.ndarray) -> tuple[np.ndarray, dict]:
    """Measure the original frame and return an input for detection only."""
    if (
        not isinstance(rgb, np.ndarray)
        or rgb.dtype != np.uint8
        or rgb.ndim != 3
        or rgb.shape[2] != 3
        or not rgb.size
    ):
        raise ValueError("Expected non-empty HWC RGB uint8 frame")
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    cumulative = np.bincount(gray.ravel(), minlength=256).cumsum()
    ranks = np.ceil(gray.size * np.array([0.05, 0.5, 0.95]))
    p05, median, p95 = np.searchsorted(cumulative, ranks).tolist()
    state = _exposure(p05, median, p95)
    enhanced = state == "low_light"
    threshold = _MIN_SCORE.get(state)
    # A dim but well-exposed sensor can retain detail across the entire frame.
    # Allow weaker display candidates only when both clipped tails are small.
    if enhanced and p05 > _BLACK and p95 < _WHITE:
        threshold = 0.5
    diagnostics = {
        "state": state,
        "luma_p05": p05,
        "luma_median": median,
        "luma_p95": p95,
        "black_fraction": round(int(cumulative[_BLACK]) / gray.size, 4),
        "white_fraction": round(1 - int(cumulative[_WHITE - 1]) / gray.size, 4),
        "enhanced": enhanced,
        "limited_view": bool(
            state in ("too_dark", "overexposed")
            or int(cumulative[_WHITE - 1] - cumulative[_BLACK]) * 2 < gray.size
        ),
        "min_score": threshold,
    }
    return (_lift(rgb, median) if enhanced else rgb), diagnostics


def filter_objects(
    objects: list[dict], quality: dict, rgb: np.ndarray | None = None
) -> list[dict]:
    """Reject unsupported detections without modifying the model's scores."""
    threshold = quality["min_score"]
    if threshold is None:
        return []
    candidates = [obj for obj in objects if obj["score"] >= threshold]
    if rgb is None or not candidates or quality["state"] == "ok":
        return candidates

    # Check evidence in each ORIGINAL region, before any exposure correction.
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    kept = []
    for obj in candidates:
        x1, y1, x2, y2 = obj["bbox"]
        roi = gray[y1:y2, x1:x2]
        if roi.size and cv2.countNonZero(cv2.inRange(roi, _BLACK + 1, _WHITE - 1)) >= (
            0.5 * roi.size
        ):
            kept.append(obj)
    return kept
