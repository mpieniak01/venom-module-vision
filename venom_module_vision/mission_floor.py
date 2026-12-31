"""Offline image-space evidence. No ground-plane, clearance or movement claims."""

from typing import Literal

import cv2
import numpy as np

from . import inference, quality
from .sources import Contract

# Exploratory cutoff on the winning class score. No calibrated probabilities.
MIN_SCORE = 0.8
type Segmentation = tuple[np.ndarray, np.ndarray, dict[int, str]]


class FloorAssessment(Contract):
    quality: str
    luma_median: int
    limited_view: bool
    predicted_fraction: float
    candidate_fraction: float
    largest_candidate_fraction: float
    confirmed_free_pixels: Literal[0] = 0


def _evidence(segmentation: Segmentation) -> tuple[np.ndarray, np.ndarray]:
    classes, scores, names = segmentation
    if (
        classes.ndim != 2
        or not classes.size
        or classes.dtype.kind not in "ui"
        or scores.shape != classes.shape
        or scores.dtype.kind != "f"
        or not np.isfinite(scores).all()
        or scores.min() < 0
        or scores.max() > 1
        or any(int(i) not in names for i in np.unique(classes))
    ):
        raise ValueError("invalid_floor_segmentation")
    floor_ids = [i for i, label in names.items() if label.strip() == "floor"]
    if len(floor_ids) != 1:
        raise ValueError("missing_or_ambiguous_floor_class")
    predicted = classes == floor_ids[0]
    strong = predicted & (scores >= MIN_SCORE)
    # Reject isolated detections, class boundaries and the outermost logits.
    interior = cv2.erode(
        strong.astype(np.uint8),
        np.ones((3, 3), np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return predicted.astype(np.uint8), interior


def assess_floor(
    rgb: np.ndarray, segmentation: Segmentation | None = None
) -> FloorAssessment:
    """Compare RGB and aligned winner labels/scores from the same exposure.

    With no supplied logits, use the Vision module's pinned, cached CPU model.
    Fractions refer to the full input image, never square metres. Only the
    exact floor class counts. Clipped pixels and poor exposure veto candidates.
    """
    prepared, diagnostics = quality.prepare(rgb)
    if segmentation is None:
        if not inference._available("segformer"):
            raise ValueError("local_segformer_unavailable")
        segmentation = inference._predict(prepared, "segformer", (512, 512), "cpu")
    predicted, interior = _evidence(segmentation)
    size = rgb.shape[1], rgb.shape[0]
    raw = cv2.resize(predicted, size, interpolation=cv2.INTER_NEAREST)
    visible = cv2.resize(interior, size, interpolation=cv2.INTER_NEAREST)
    limited = diagnostics["limited_view"] or diagnostics["state"] == "low_contrast"
    if limited:
        visible.fill(0)
    else:
        luma = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        visible[(luma <= 8) | (luma >= 247)] = 0
    _, _, stats, _ = cv2.connectedComponentsWithStats(visible, connectivity=4)
    return FloorAssessment(
        quality=diagnostics["state"],
        luma_median=diagnostics["luma_median"],
        limited_view=limited,
        predicted_fraction=float(raw.mean()),
        candidate_fraction=float(visible.mean()),
        largest_candidate_fraction=int(stats[1:, cv2.CC_STAT_AREA].max(initial=0))
        / raw.size,
    )
