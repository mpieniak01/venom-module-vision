"""Experimental V05 appearance evidence with crop-local luminance normalization."""

import cv2
import numpy as np

from .handoff_features import (
    MIN_PLAUSIBLE_APPEARANCE,
    Reference,
    _tight_crop,
    candidate_features,
)

MAX_CROP_PIXELS = 1920 * 1080


def _rectangle(bbox):
    try:
        rectangle = tuple(bbox)
    except TypeError as exc:
        raise ValueError("invalid candidate rectangle") from exc
    if len(rectangle) != 4 or any(
        not isinstance(value, (int, np.integer)) or isinstance(value, bool)
        for value in rectangle
    ):
        raise ValueError("invalid candidate rectangle")
    return rectangle


def _validated_crop(rgb, bbox):
    if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8:
        raise ValueError("RGB uint8 image required")
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("RGB uint8 image required")
    crop = _tight_crop(rgb, _rectangle(bbox))
    if crop.shape[0] * crop.shape[1] > MAX_CROP_PIXELS:
        raise ValueError("input_work_limit")
    return crop


def _normalize_luminance(rgb):
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def _full_bbox(crop):
    return 0, 0, crop.shape[1], crop.shape[0]


def enroll_normalized(*, label, rgb, bbox, distinguishing_bbox) -> Reference:
    """Enroll only after applying the fixed CLAHE transform to the object crop."""
    crop = _validated_crop(rgb, bbox)
    distinguishing_bbox = _rectangle(distinguishing_bbox)
    _tight_crop(crop, distinguishing_bbox)
    normalized = _normalize_luminance(crop)
    return Reference.enroll(
        label=label,
        rgb=normalized,
        bbox=_full_bbox(normalized),
        distinguishing_bbox=distinguishing_bbox,
    )


def normalized_candidate_features(rgb, objects, reference: Reference):
    """Rank normalized object crops using the existing V05 evidence thresholds."""
    if len(objects) > 64:
        raise ValueError("too many detector objects")
    rows = []
    for obj in objects:
        if obj["label"] != reference.label:
            continue
        try:
            crop = _normalize_luminance(_validated_crop(rgb, obj.get("bbox")))
            local = {**obj, "bbox": _full_bbox(crop)}
            _, features = candidate_features(crop, [local], reference)
        except (ValueError, cv2.error):
            return None, {}
        if not features:
            return None, {}
        rows.append((obj, features))

    if not rows:
        return None, {}
    rows.sort(
        key=lambda row: (row[1]["appearance_match"], row[1]["distinguishing_match"]),
        reverse=True,
    )
    obj, features = rows[0]
    features["candidate_count"] = float(
        sum(row[1]["appearance_match"] >= MIN_PLAUSIBLE_APPEARANCE for row in rows)
    )
    features["competitor_match"] = max(
        (row[1]["appearance_match"] for row in rows[1:]), default=0.0
    )
    return obj, features
