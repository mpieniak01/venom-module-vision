"""Bounded recovery of missing masks against heterogeneous background (V18).

The V17 estimate is the baseline. Only an unavailable, eligible V17 result
can trigger one additional native/downsampled search. Neither stage establishes
physical identity; callers retain the unchanged full contextual veto.
"""

from dataclasses import dataclass, fields, replace
from itertools import combinations
from time import perf_counter

import cv2
import numpy as np

from .budgeted_handoff import BudgetedMask, estimate_budgeted_mask
from .handoff_geometry import MIN_DESCRIBED_SIDE, _crop
from .instance_masks import (
    CHEAP_SIDE,
    MAX_MASK_AREA,
    MIN_MASK_AREA,
    _component,
    _has_disjoint_competitors,
    _line_integral,
    _line_maps,
    _mask_iou,
    _peaks,
    _rectangle_iou,
    _rectangle_supported,
    _resize_crop,
)

ADAPTIVE_PEAKS = 16
MIN_COLOR_RESIDUAL = 14.0
COLOR_RESIDUAL_STEP = 6.0
MIN_AGREEMENT = 0.72
RECOVERABLE_REASONS = frozenset(
    {
        "color_border_heterogeneous",
        "color_region_unavailable",
        "color_region_area_unreliable",
        "color_no_significant_component",
    }
)


@dataclass(frozen=True)
class AdaptiveMask(BudgetedMask):
    """Report the baseline V17 work and the extra V18 work separately."""

    adaptive_attempted: bool = False
    adaptive_work_pixels: int = 0


def _pairs(projection):
    minimum = max(12, (len(projection) + 1) * 0.2)
    peaks = _peaks(projection, ADAPTIVE_PEAKS)
    return np.asarray(
        [(a, b) for a, b in combinations(peaks, 2) if b - a >= minimum],
        dtype=np.intp,
    ).reshape(-1, 2)


def _side_scores(integral, edges, spans):
    """Vectorize the V13/V17 local side score over bounded line pairs."""
    start, end = spans[:, 0] + 1, spans[:, 1] + 1
    length = (end - start)[None, :]
    lines = edges[:, None]
    edge = (integral[end[None, :], lines] - integral[start[None, :], lines]) / length
    surround = np.zeros_like(edge)
    for offset in (-2, -1, 1, 2):
        neighbours = lines + offset
        surround += (
            integral[end[None, :], neighbours] - integral[start[None, :], neighbours]
        ) / length
    surround /= 4
    return np.minimum(edge - surround, edge / np.maximum(1, surround) * 5 - 5)


def _expanded_boundary(work):
    """Search additional peak combinations without changing geometry thresholds."""
    height, width = work.shape[:2]
    vertical, horizontal = _line_maps(work)
    xs = _pairs(vertical.mean(axis=0))
    ys = _pairs(horizontal.mean(axis=1))
    if not len(xs) or not len(ys):
        return None, "no_closed_boundary"

    x_integral, y_integral = _line_integral(vertical), _line_integral(horizontal.T)
    sides = np.stack(
        [
            _side_scores(x_integral, xs[:, 0], ys),
            _side_scores(x_integral, xs[:, 1], ys),
            _side_scores(y_integral, ys[:, 0], xs).T,
            _side_scores(y_integral, ys[:, 1], xs).T,
        ]
    )
    area = np.outer(xs[:, 1] - xs[:, 0], ys[:, 1] - ys[:, 0]) / (width * height)
    minimum = sides.min(axis=0)
    valid = (
        (area >= MIN_MASK_AREA)
        & (area <= MAX_MASK_AREA)
        & (minimum >= 4)
        & (sides.sum(axis=0) >= 32)
    )
    strengths = minimum + np.minimum(sides, 24).sum(axis=0) / 4
    candidates = [
        (
            float(strengths[i, j] * area[i, j] ** 0.5),
            (
                int(xs[i, 0] + 1),
                int(ys[j, 0] + 1),
                int(xs[i, 1] + 1),
                int(ys[j, 1] + 1),
            ),
            float(strengths[i, j]),
        )
        for i, j in np.argwhere(valid)
    ]
    if not candidates:
        return None, "no_closed_boundary"
    candidates.sort(reverse=True)
    score, rectangle, _ = candidates[0]
    if any(
        other >= 0.8 * score and _rectangle_iou(rectangle, box) < 0.55
        for other, box, _ in candidates[1:]
    ):
        return None, "multiple_boundaries"
    x_support = _line_integral(vertical >= 10)
    y_support = _line_integral(horizontal.T >= 10)
    if not _rectangle_supported(rectangle, x_support, y_support):
        return None, "no_closed_boundary"
    if _has_disjoint_competitors(candidates, x_support, y_support):
        return None, "multiple_boundaries"
    left, top, right, bottom = rectangle
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[top:bottom, left:right] = 1
    return mask, "expanded_closed_boundary"


def _smoothed_side(strip, axis):
    """Position-dependent median colour and a local border variability bound."""
    samples = np.median(strip, axis=axis).astype(np.float32)
    center = cv2.medianBlur(samples[:, None, :], 5)[:, 0]
    residual = np.linalg.norm(strip - np.expand_dims(center, axis=axis), axis=2)
    spread = np.quantile(residual, 0.9, axis=axis).astype(np.float32)
    return center, cv2.blur(spread[:, None], (1, 7))[:, 0]


def _spatial_residual(work):
    """Compare each pixel to competing spatial background interpolations.

    Top-to-bottom and left-to-right models allow linear illumination and
    differently coloured sides. A point is novel only relative to both, so
    a heterogeneous background need not be represented by one global colour.
    """
    lab = cv2.cvtColor(work, cv2.COLOR_RGB2LAB).astype(np.float32)
    height, width = lab.shape[:2]
    band = max(2, min(height, width) // 25)
    top, top_spread = _smoothed_side(lab[:band], 0)
    bottom, bottom_spread = _smoothed_side(lab[-band:], 0)
    left, left_spread = _smoothed_side(lab[:, :band], 1)
    right, right_spread = _smoothed_side(lab[:, -band:], 1)
    y = np.linspace(0, 1, height, dtype=np.float32)[:, None]
    x = np.linspace(0, 1, width, dtype=np.float32)[None, :]
    vertical = top[None] * (1 - y[:, :, None]) + bottom[None] * y[:, :, None]
    horizontal = left[:, None] * (1 - x[:, :, None]) + right[:, None] * x[:, :, None]
    residual_v = np.linalg.norm(lab - vertical, axis=2)
    residual_h = np.linalg.norm(lab - horizontal, axis=2)
    variation_v = top_spread[None] * (1 - y) + bottom_spread[None] * y
    variation_h = left_spread[:, None] * (1 - x) + right_spread[:, None] * x
    return np.minimum(residual_v - variation_v, residual_h - variation_h)


def _color_boundary_supported(work, component):
    """Demand an actual distributed colour edge, not just model novelty."""
    vertical, horizontal = _line_maps(work)
    x_border = component[:, 1:] != component[:, :-1]
    y_border = component[1:] != component[:-1]
    edges = np.concatenate((vertical[x_border], horizontal[y_border]))
    interior = np.concatenate((vertical[~x_border], horizontal[~y_border]))
    return bool(
        edges.size
        and interior.size
        and edges.mean() >= max(6, 1.5 * interior.mean())
        and np.mean(edges >= 10) >= 0.4
    )


def _closed_color_component(work, residual, threshold):
    foreground = (residual >= threshold).astype(np.uint8)
    if (
        foreground[0].any()
        or foreground[-1].any()
        or foreground[:, 0].any()
        or foreground[:, -1].any()
    ):
        return None, "spatial_boundary_open"
    component, reason = _component(foreground)
    if component is not None and not _color_boundary_supported(work, component):
        return None, "spatial_boundary_unobservable"
    return component, reason


def _spatial_color(work):
    residual = _spatial_residual(work)
    first, first_reason = _closed_color_component(work, residual, MIN_COLOR_RESIDUAL)
    second, second_reason = _closed_color_component(
        work, residual, MIN_COLOR_RESIDUAL + COLOR_RESIDUAL_STEP
    )
    if first_reason.startswith("multiple") or second_reason.startswith("multiple"):
        return None, "multiple_spatial_components"
    if first is None or second is None:
        return None, "spatial_region_unavailable"
    if _mask_iou(first, second) < MIN_AGREEMENT:
        return None, "spatial_threshold_disagreement"
    intersection, reason = _component(first & second)
    if intersection is None:
        return None, reason
    return intersection, "stable_spatial_color"


def _recover(work):
    mask, reason = _expanded_boundary(work)
    if mask is not None:
        return mask, reason, "expanded_boundary"
    if reason.startswith("multiple"):
        return None, reason, "none"
    mask, reason = _spatial_color(work)
    return mask, reason, "spatial_color" if mask is not None else "none"


def estimate_adaptive_mask(rgb, bbox, cheap_result=None) -> AdaptiveMask:
    """Preserve the V17 result or search one extra bounded work region.

    The new stage excludes invalid inputs and explicit ambiguity, never
    resizes above native resolution and never invokes GrabCut. An accepted
    V17 mask is reused pixel-for-pixel. Inherited fallback fields describe
    V17 only; adaptive fields describe exactly one further V18 attempt.
    """
    started = perf_counter()
    baseline = estimate_budgeted_mask(rgb, bbox, cheap_result)
    result = AdaptiveMask(
        **{field.name: getattr(baseline, field.name) for field in fields(BudgetedMask)}
    )
    if baseline.status == "unavailable" and baseline.reason in RECOVERABLE_REASONS:
        try:
            crop = _crop(rgb, bbox, min_side=MIN_DESCRIBED_SIDE)
            work = _resize_crop(crop, CHEAP_SIDE)
            if min(work.shape[:2]) >= MIN_DESCRIBED_SIDE:
                result = replace(
                    result,
                    adaptive_attempted=True,
                    adaptive_work_pixels=int(work.shape[0] * work.shape[1]),
                )
                mask, reason, strategy = _recover(work)
                if mask is None:
                    ambiguous = (
                        reason.startswith("multiple")
                        or reason == "spatial_threshold_disagreement"
                    )
                    result = replace(
                        result,
                        status="ambiguous" if ambiguous else "unavailable",
                        reason=reason,
                    )
                else:
                    if mask.shape != crop.shape[:2]:
                        mask = cv2.resize(
                            mask,
                            (crop.shape[1], crop.shape[0]),
                            interpolation=cv2.INTER_NEAREST,
                        )
                    mask.setflags(write=False)
                    result = replace(
                        result,
                        mask=mask,
                        status="estimated",
                        reason=reason,
                        strategy=strategy,
                    )
        except (ValueError, TypeError, cv2.error, OverflowError):
            result = replace(result, reason="adaptive_failed")
    return replace(result, elapsed_ms=(perf_counter() - started) * 1000)
