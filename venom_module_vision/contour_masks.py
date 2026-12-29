"""Bounded irregular-mask recovery and cross-view silhouette diagnostics (V19)."""

from dataclasses import dataclass, fields, replace
from time import perf_counter
from typing import Literal

import cv2
import numpy as np

from .adaptive_masks import AdaptiveMask, RECOVERABLE_REASONS, estimate_adaptive_mask
from .cross_view_calibration import MIN_NATIVE_SIDE
from .handoff_geometry import MIN_DESCRIBED_SIDE, _crop
from .instance_masks import (
    CHEAP_SIDE,
    MAX_INSTANCE_INPUT_PIXELS,
    MAX_MASK_AREA,
    MIN_MASK_AREA,
    _binary,
    _component,
    _mask_iou,
    _resize_crop,
)

CONTOUR_THRESHOLDS = ((32, 72), (48, 96))
MIN_CONTOUR_AGREEMENT = 0.72
MIN_EDGE_SUPPORT = 0.65
MAX_CONTOURS = 12
CONTOUR_REASONS = RECOVERABLE_REASONS | frozenset({"spatial_region_unavailable"})
SILHOUETTE_SIDE = 96
SILHOUETTE_RADIUS = 36
SILHOUETTE_ANGLES = tuple(range(0, 360, 15))
MIN_SILHOUETTE_AGREEMENT = 0.65


@dataclass(frozen=True)
class ContourMask(AdaptiveMask):
    """Keep the V17 and V18 receipts and expose one separate V19 attempt."""

    contour_attempted: bool = False
    contour_work_pixels: int = 0
    contour_stability: float | None = None


@dataclass(frozen=True)
class MaskStability:
    """Silhouette agreement of two crop-local masks after scale and rotation."""

    status: Literal["consistent", "inconsistent", "unavailable"] = "unavailable"
    score: float | None = None


def _touches_border(mask):
    return bool(
        mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any()
    )


def _edge_map(work, thresholds):
    lab = cv2.cvtColor(work, cv2.COLOR_RGB2LAB)
    blurred = cv2.GaussianBlur(lab, (5, 5), 0)
    edges = np.zeros(work.shape[:2], np.uint8)
    for channel in cv2.split(blurred):
        edges |= cv2.Canny(channel, *thresholds, L2gradient=True)
    return edges


def _interior_contours(closed):
    contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    areas = [cv2.contourArea(contour) for contour in contours]
    height, width = closed.shape
    selected = []
    for contour, area in zip(contours, areas, strict=True):
        if not MIN_MASK_AREA * closed.size <= area <= MAX_MASK_AREA * closed.size:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if x <= 1 or y <= 1 or x + w >= width - 1 or y + h >= height - 1:
            continue
        selected.append((area, contour))
    return sorted(selected, key=lambda item: -item[0])


def _edge_supported(mask, edges, kernel):
    boundary = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, kernel) != 0
    close_to_edge = cv2.dilate(edges, kernel) != 0
    return bool(boundary.any() and close_to_edge[boundary].mean() >= MIN_EDGE_SUPPORT)


def _single_contour(work, thresholds):
    edges = _edge_map(work, thresholds)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    contours = _interior_contours(closed)
    if len(contours) > MAX_CONTOURS:
        return None, "multiple_contour_candidates"
    candidates = []
    for _, contour in contours:
        mask = np.zeros(edges.shape, np.uint8)
        cv2.drawContours(mask, [contour], 0, 1, cv2.FILLED)
        if not _edge_supported(mask, edges, kernel):
            continue
        candidates.append(mask)
    if not candidates:
        return None, "closed_contour_unavailable"
    # Interior texture may create nested contours. Only a region enclosing
    # all other significant contours can represent a unique foreground.
    largest = candidates[0]
    for other in candidates[1:]:
        if np.count_nonzero(largest & other) / np.count_nonzero(other) < 0.9:
            return None, "multiple_contour_candidates"
    component, reason = _component(largest)
    return component, reason if component is None else "single_closed_contour"


def _recover_contour(work):
    first, first_reason = _single_contour(work, CONTOUR_THRESHOLDS[0])
    second, second_reason = _single_contour(work, CONTOUR_THRESHOLDS[1])
    if first_reason.startswith("multiple") or second_reason.startswith("multiple"):
        return None, "multiple_contour_candidates", None
    if first is None or second is None:
        return None, "closed_contour_unavailable", None
    agreement = _mask_iou(first, second)
    if agreement < MIN_CONTOUR_AGREEMENT:
        return None, "contour_threshold_disagreement", agreement
    common, reason = _component(first & second)
    if common is None:
        return None, reason, agreement
    return common, "stable_closed_contour", agreement


def estimate_contour_mask(
    rgb, bbox, cheap_result=None, *, adaptive_result=None
) -> ContourMask:
    """Preserve V18 or attempt one bounded, locally stable irregular contour.

    An optional precomputed baseline must belong to this same image and ROI.
    If supplied, elapsed time excludes its computation. The previous fallback
    and adaptive receipts are preserved, including their attempted work.
    """
    started = perf_counter()
    baseline = (
        estimate_adaptive_mask(rgb, bbox, cheap_result)
        if adaptive_result is None
        else adaptive_result
    )
    result = ContourMask(
        **{field.name: getattr(baseline, field.name) for field in fields(AdaptiveMask)}
    )
    if baseline.status == "unavailable" and baseline.reason in CONTOUR_REASONS:
        try:
            crop = _crop(rgb, bbox, min_side=MIN_NATIVE_SIDE)
            if crop.shape[0] * crop.shape[1] > MAX_INSTANCE_INPUT_PIXELS:
                return replace(result, elapsed_ms=(perf_counter() - started) * 1000)
            work = _resize_crop(crop, CHEAP_SIDE)
            if min(work.shape[:2]) >= MIN_DESCRIBED_SIDE:
                result = replace(
                    result,
                    contour_attempted=True,
                    contour_work_pixels=int(work.shape[0] * work.shape[1]),
                )
                mask, reason, agreement = _recover_contour(work)
                result = replace(result, reason=reason, contour_stability=agreement)
                if mask is None:
                    if (
                        reason.startswith("multiple")
                        or reason == "contour_threshold_disagreement"
                    ):
                        result = replace(result, status="ambiguous")
                else:
                    if mask.shape != crop.shape[:2]:
                        mask = cv2.resize(
                            mask,
                            (crop.shape[1], crop.shape[0]),
                            interpolation=cv2.INTER_NEAREST,
                        )
                    mask.setflags(write=False)
                    result = replace(
                        result, mask=mask, status="estimated", strategy="stable_contour"
                    )
        except (ValueError, TypeError, cv2.error, OverflowError):
            result = replace(result, reason="contour_failed")
    return replace(result, elapsed_ms=(perf_counter() - started) * 1000)


def _silhouette(mask):
    if (
        not isinstance(mask, np.ndarray)
        or mask.ndim != 2
        or min(mask.shape) < MIN_DESCRIBED_SIDE
        or mask.size > MAX_INSTANCE_INPUT_PIXELS
    ):
        return None
    binary = _binary(mask, mask.shape)
    if binary is None or _touches_border(binary):
        return None
    work = binary
    if max(binary.shape) > CHEAP_SIDE:
        height, width = binary.shape
        scale = CHEAP_SIDE / max(height, width)
        work = cv2.resize(
            binary,
            (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_NEAREST,
        )
    if min(work.shape) < MIN_DESCRIBED_SIDE or _touches_border(work):
        return None
    component, _ = _component(work)
    if component is None:
        return None
    # The furthest occupied pixel from the centroid sets a rotation-invariant
    # size. Translation and scale are removed without changing aspect ratio.
    y, x = np.nonzero(component)
    center_x, center_y = float(x.mean()), float(y.mean())
    radius = float(np.hypot(x - center_x, y - center_y).max())
    if radius < 4:
        return None
    scale = SILHOUETTE_RADIUS / radius
    center = (SILHOUETTE_SIDE - 1) / 2
    transform = np.array(
        [[scale, 0, center - scale * center_x], [0, scale, center - scale * center_y]],
        dtype=np.float64,
    )
    return cv2.warpAffine(
        component,
        transform,
        (SILHOUETTE_SIDE, SILHOUETTE_SIDE),
        flags=cv2.INTER_NEAREST,
    )


def _rotated_agreement(first, second):
    center = ((SILHOUETTE_SIDE - 1) / 2,) * 2
    best = 0.0
    for angle in SILHOUETTE_ANGLES:
        rotation = cv2.getRotationMatrix2D(center, angle, 1.0)
        other = cv2.warpAffine(
            second,
            rotation,
            (SILHOUETTE_SIDE, SILHOUETTE_SIDE),
            flags=cv2.INTER_NEAREST,
        )
        best = max(best, _mask_iou(first, other))
    return best


def compare_mask_stability(first_mask, second_mask) -> MaskStability:
    """Diagnose silhouette agreement, without registering physical cameras.

    Both closed single-component silhouettes must be available. Rotation and
    isotropic scale are normalized, but significant viewpoint deformation,
    truncation and occlusion can still make a pair inconsistent or unavailable.
    A consistent pair is not sufficient evidence of object identity.
    """
    first = _silhouette(first_mask)
    second = _silhouette(second_mask)
    if first is None or second is None:
        return MaskStability()
    # Calculate both directions so order does not affect the diagnostic,
    # despite nearest-neighbour rasterization of rotated silhouettes.
    score = max(_rotated_agreement(first, second), _rotated_agreement(second, first))
    return MaskStability(
        "consistent" if score >= MIN_SILHOUETTE_AGREEMENT else "inconsistent", score
    )
