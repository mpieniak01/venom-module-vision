"""Bounded local instance-mask hypotheses for offline perception research.

Boundary and appearance evidence are estimates.  A semantic hint may be used
only as a spatial prior; successful localization does not establish identity.
The only image-valued result is the crop-local mask for in-memory matching.
"""

from dataclasses import dataclass
from itertools import pairwise
from math import ceil
from time import perf_counter
from typing import Literal

import cv2
import numpy as np

from .cross_view_calibration import MIN_NATIVE_SIDE
from .foreground_search import _has_strict_support, _support_distance
from .handoff_geometry import (
    MAX_FEATURES,
    MAX_SIDE,
    MIN_DESCRIBED_SIDE,
    _crop,
)

MAX_INSTANCE_INPUT_PIXELS = 1_000_000
CHEAP_SIDE = 384
REFINEMENT_SIDE = 512
CHEAP_PEAKS = 10
REFINEMENT_PEAKS = 16
MIN_MASK_AREA = 0.08
MAX_MASK_AREA = 0.94
MaskStatus = Literal["estimated", "unavailable", "ambiguous"]
MaskStrategy = Literal["boundary", "semantic_component", "seeded_grabcut", "none"]


@dataclass(frozen=True)
class InstanceMaskResult:
    mask: np.ndarray | None
    status: MaskStatus
    strategy: MaskStrategy
    reason: str
    elapsed_ms: float
    work_pixels: int
    proposals_evaluated: int
    refinement_iterations: int
    area_fraction: float | None


@dataclass(frozen=True)
class FeatureSupport:
    status: str
    retained: int
    true_retained: int
    false_retained: int
    truth_supported: int


def _binary(mask, shape):
    if not isinstance(mask, np.ndarray) or mask.shape != shape:
        return None
    if mask.dtype not in (np.dtype(bool), np.dtype(np.uint8)):
        return None
    if mask.dtype == np.uint8 and not (
        np.all((mask == 0) | (mask == 1)) or np.all((mask == 0) | (mask == 255))
    ):
        return None
    return mask.astype(np.uint8) if mask.dtype == bool else (mask != 0).astype(np.uint8)


def _component(mask):
    """Reject multiple meaningful components, including weakly joined ones."""
    fraction = float(mask.mean())
    if not MIN_MASK_AREA <= fraction <= MAX_MASK_AREA:
        return None, "region_area_unreliable"
    threshold = max(4, ceil(mask.size * 0.025))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    significant = [
        index
        for index in range(1, len(stats))
        if stats[index, cv2.CC_STAT_AREA] >= threshold
    ]
    if len(significant) > 1:
        return None, "multiple_components"
    if not significant:
        return None, "no_significant_component"
    component = (labels == significant[0]).astype(np.uint8)
    if not MIN_MASK_AREA <= float(component.mean()) <= MAX_MASK_AREA:
        return None, "region_area_unreliable"
    # A thin bridge between sizeable objects can make a semantic mask appear
    # connected.  Look for sizeable separated cores, without filling holes.
    radius = max(1, min(mask.shape) // 50)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    core = cv2.erode(component, kernel)
    _, _, cores, _ = cv2.connectedComponentsWithStats(core)
    significant_cores = sum(area >= threshold for area in cores[1:, cv2.CC_STAT_AREA])
    if significant_cores > 1:
        return None, "multiple_component_cores"
    return component, "single_component"


def _resize_crop(crop, maximum):
    height, width = crop.shape[:2]
    scale = min(1.0, maximum / max(height, width))
    if scale < 1:
        return cv2.resize(
            crop,
            (round(width * scale), round(height * scale)),
            interpolation=cv2.INTER_AREA,
        )
    return crop


def _peaks(projection, count):
    """Choose distinct strong line candidates with no central-position prior."""
    size = len(projection)
    margin = max(2, size // 50)
    separation = max(3, size // 35)
    ranked = np.argsort(-projection, kind="stable")
    selected = []
    for index in ranked:
        value = int(index)
        if margin <= value < size - margin and all(
            abs(value - previous) >= separation for previous in selected
        ):
            selected.append(value)
            if len(selected) == count:
                break
    return sorted(selected)


def _line_maps(rgb):
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.int16)
    vertical = np.abs(lab[:, 1:] - lab[:, :-1]).max(axis=2)
    horizontal = np.abs(lab[1:] - lab[:-1]).max(axis=2)
    return vertical, horizontal


def _line_integral(lines):
    return np.pad(np.cumsum(lines, axis=0, dtype=np.int64), ((1, 0), (0, 0)))


def _side_score(integral, line, start, end):
    """Compare the edge to its immediate parallel neighbours."""
    edge = (integral[end, line] - integral[start, line]) / (end - start)
    offsets = (line - 2, line - 1, line + 1, line + 2)
    surround = sum(
        (integral[end, index] - integral[start, index]) / (end - start)
        for index in offsets
    ) / len(offsets)
    # Both absolute contrast and a local discontinuity are required. Texture
    # throughout the crop does not itself constitute an object boundary.
    return float(min(edge - surround, edge / max(1.0, surround) * 5 - 5))


def _distributed_edge(integral, line, start, end):
    # A few isolated corners cannot establish a full side. Demand evidence
    # distributed over at least two of the three segments.
    length = end - start
    if integral[end, line] - integral[start, line] < 0.14 * length:
        return False
    boundaries = (start, start + length // 3, start + 2 * length // 3, end)
    return (
        sum(
            integral[b, line] - integral[a, line] >= 0.05 * (b - a)
            for a, b in pairwise(boundaries)
        )
        >= 2
    )


def _rectangle_iou(a, b):
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[2], b[2]), min(a[3], b[3])
    overlap = max(0, right - left) * max(0, bottom - top)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return overlap / (area_a + area_b - overlap)


def _rectangle_supported(rectangle, x_support, y_support):
    left, top, right, bottom = rectangle
    return (
        _distributed_edge(x_support, left - 1, top, bottom)
        and _distributed_edge(x_support, right - 1, top, bottom)
        and _distributed_edge(y_support, top - 1, left, right)
        and _distributed_edge(y_support, bottom - 1, left, right)
    )


def _has_disjoint_competitors(candidates, x_support, y_support):
    # Compare independently closed regions before applying the area bonus.
    # Otherwise one larger rectangle can conceal two strong adjacent objects.
    regions = []
    strongest = None
    for _, rectangle, strength in sorted(
        candidates, key=lambda candidate: candidate[2], reverse=True
    ):
        if strongest is not None and strength < 0.8 * strongest:
            break
        if _rectangle_supported(rectangle, x_support, y_support):
            if strongest is None:
                strongest = strength
            regions.append(rectangle)
    # Disjoint axis-aligned rectangles must separate along x or y. Extrema
    # suffice to detect a competing pair, without quadratic comparison work.
    if len(regions) < 2:
        return False
    return min(r[2] for r in regions) <= max(r[0] for r in regions) or min(
        r[3] for r in regions
    ) <= max(r[1] for r in regions)


def _boundary_candidates(rgb, count):
    height, width = rgb.shape[:2]
    vertical, horizontal = _line_maps(rgb)
    x_peaks = _peaks(vertical.mean(axis=0), count)
    y_peaks = _peaks(horizontal.mean(axis=1), count)
    x_integral = _line_integral(vertical)
    y_integral = _line_integral(horizontal.T)
    x_support = _line_integral(vertical >= 10)
    y_support = _line_integral(horizontal.T >= 10)
    candidates = []
    attempts = 0
    for i, left_edge in enumerate(x_peaks):
        for right_edge in x_peaks[i + 1 :]:
            left, right = left_edge + 1, right_edge + 1
            if right - left < max(12, width * 0.2):
                continue
            for j, top_edge in enumerate(y_peaks):
                for bottom_edge in y_peaks[j + 1 :]:
                    top, bottom = top_edge + 1, bottom_edge + 1
                    if bottom - top < max(12, height * 0.2):
                        continue
                    area = (right - left) * (bottom - top) / (width * height)
                    if not MIN_MASK_AREA <= area <= MAX_MASK_AREA:
                        continue
                    attempts += 1
                    scores = (
                        _side_score(x_integral, left_edge, top, bottom),
                        _side_score(x_integral, right_edge, top, bottom),
                        _side_score(y_integral, top_edge, left, right),
                        _side_score(y_integral, bottom_edge, left, right),
                    )
                    if min(scores) >= 4 and sum(scores) >= 32:
                        # Longer independently supported boundaries are more
                        # reliable than a small rectangle through a busy texture.
                        strength = (
                            min(scores) + sum(min(score, 24) for score in scores) / 4
                        )
                        candidates.append(
                            (strength * area**0.5, (left, top, right, bottom), strength)
                        )
    if not candidates:
        return None, "no_closed_boundary", attempts
    candidates.sort(reverse=True)
    score, rectangle, _ = candidates[0]
    if any(
        other_score >= 0.8 * score and _rectangle_iou(rectangle, other_rectangle) < 0.55
        for other_score, other_rectangle, _ in candidates[1:]
    ):
        return None, "multiple_boundaries", attempts
    if not _rectangle_supported(rectangle, x_support, y_support):
        return None, "no_closed_boundary", attempts
    if _has_disjoint_competitors(candidates, x_support, y_support):
        return None, "multiple_boundaries", attempts
    left, top, right, bottom = rectangle
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[top:bottom, left:right] = 1
    return mask, "closed_boundary", attempts


def _mask_iou(a, b):
    return float(np.count_nonzero(a & b) / max(1, np.count_nonzero(a | b)))


def _boundary_contrast(crop, mask):
    """Require a visible local border, relative to neighbouring interior edges."""
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY).astype(np.float32)
    dx = np.abs(np.diff(gray, axis=1))
    dy = np.abs(np.diff(gray, axis=0))
    x_border = mask[:, 1:] != mask[:, :-1]
    y_border = mask[1:] != mask[:-1]
    edge = np.concatenate((dx[x_border], dy[y_border]))
    interior = np.concatenate((dx[~x_border], dy[~y_border]))
    return bool(
        edge.size and interior.size and edge.mean() >= max(6, interior.mean() * 1.5)
    )


def _grabcut_trial(crop, margin):
    height, width = crop.shape[:2]
    labels = np.zeros((height, width), dtype=np.uint8)
    background = np.zeros((1, 65), dtype=np.float64)
    foreground = np.zeros((1, 65), dtype=np.float64)
    # OpenCV's RNG is per native thread. Each trial starts from the same
    # fixed seed, so local estimates do not depend on prior trial order.
    cv2.setRNGSeed(13013)
    cv2.grabCut(
        crop,
        labels,
        (margin, margin, width - 2 * margin, height - 2 * margin),
        background,
        foreground,
        2,
        cv2.GC_INIT_WITH_RECT,
    )
    binary = ((labels == cv2.GC_FGD) | (labels == cv2.GC_PR_FGD)).astype(np.uint8)
    return _component(binary)


def _stable_refinement(crop):
    """Two independent initial rectangles must agree and have visible borders."""
    small_side = min(crop.shape[:2])
    first, first_reason = _grabcut_trial(crop, max(2, small_side // 35))
    second, second_reason = _grabcut_trial(crop, max(3, small_side // 12))
    if first_reason.startswith("multiple") or second_reason.startswith("multiple"):
        return None, "multiple_refined_components"
    if first is None or second is None:
        return None, "refinement_unavailable"
    if _mask_iou(first, second) < 0.72:
        return None, "refinement_disagreement"
    if not _boundary_contrast(crop, first) or not _boundary_contrast(crop, second):
        return None, "refinement_border_unobservable"
    return first & second, "stable_refined_region"


def estimate_instance_mask(rgb, bbox, semantic_hint=None, *, refine=False):
    """Estimate a crop-local instance region within fixed work limits.

    Work pixels report the largest processing region (including a native
    semantic hint), proposals count examined rectangles, and refinement
    iterations report the requested GrabCut iteration budget. The cheap path
    accepts geometrically closed image boundaries or a single semantic
    component. The explicitly selected refinement path searches
    additional line hypotheses at native resolution (up to 512px) and, when
    no such evidence is found, compares two bounded GrabCut initializations.
    Ambiguity is never overridden by the expensive path.
    """
    started = perf_counter()
    pixels = attempts = iterations = 0

    def finish(mask, status, strategy, reason, shape=None):
        fraction = None
        if mask is not None:
            if mask.shape != shape:
                mask = cv2.resize(
                    mask, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST
                )
            mask.setflags(write=False)
            fraction = float(mask.mean())
        return InstanceMaskResult(
            mask,
            status,
            strategy,
            reason,
            (perf_counter() - started) * 1000,
            pixels,
            attempts,
            iterations,
            fraction,
        )

    try:
        crop = _crop(rgb, bbox, min_side=MIN_NATIVE_SIDE)
    except (ValueError, TypeError):
        return finish(None, "unavailable", "none", "invalid_crop")
    shape = crop.shape[:2]
    if crop.shape[0] * crop.shape[1] > MAX_INSTANCE_INPUT_PIXELS:
        return finish(None, "unavailable", "none", "input_work_limit")
    try:
        hint = None
        if semantic_hint is not None:
            binary = _binary(semantic_hint, shape)
            if binary is None:
                return finish(None, "unavailable", "none", "invalid_semantic_hint")
            pixels = int(binary.size)
            hint, reason = _component(binary)
            if reason.startswith("multiple"):
                return finish(None, "ambiguous", "none", reason)
            if hint is not None and not refine:
                return finish(hint, "estimated", "semantic_component", reason, shape)
        work = _resize_crop(crop, REFINEMENT_SIDE if refine else CHEAP_SIDE)
        pixels = max(pixels, int(work.shape[0] * work.shape[1]))
        if min(work.shape[:2]) < MIN_DESCRIBED_SIDE:
            return finish(None, "unavailable", "none", "work_shape_unsupported")
        mask, reason, attempts = _boundary_candidates(
            work, REFINEMENT_PEAKS if refine else CHEAP_PEAKS
        )
        if reason == "multiple_boundaries":
            return finish(None, "ambiguous", "none", reason)
        if mask is not None:
            if hint is not None:
                resized = cv2.resize(
                    hint,
                    (work.shape[1], work.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )
                if _mask_iou(resized, mask) < 0.55:
                    return finish(
                        None, "ambiguous", "none", "semantic_boundary_disagreement"
                    )
            return finish(mask, "estimated", "boundary", reason, shape)
        if not refine:
            return finish(None, "unavailable", "none", reason)
        iterations = 4
        mask, reason = _stable_refinement(work)
        if reason.startswith("multiple") or reason == "refinement_disagreement":
            return finish(None, "ambiguous", "none", reason)
        if mask is not None:
            if hint is not None:
                resized = cv2.resize(
                    hint,
                    (work.shape[1], work.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )
                if _mask_iou(resized, mask) < 0.55:
                    return finish(
                        None, "ambiguous", "none", "semantic_refinement_disagreement"
                    )
            return finish(mask, "estimated", "seeded_grabcut", reason, shape)
        if hint is not None:
            return finish(hint, "estimated", "semantic_component", reason, shape)
        return finish(None, "unavailable", "none", reason)
    except cv2.error:
        return finish(None, "unavailable", "none", "segmentation_failed")


def _feature_membership(gray, estimated, truth):
    """Count accepted SIFT support, using I6's native descriptor footprint."""
    sift = cv2.SIFT_create(nfeatures=MAX_FEATURES, contrastThreshold=0.025)
    # Detect once on the unconstrained image so truth and estimate are compared
    # with a common, deterministic feature cohort.
    keypoints = sift.detect(gray)
    if len(keypoints) > MAX_FEATURES:
        return FeatureSupport("feature_work_limit", 0, 0, 0, 0)
    distances = [_support_distance(mask * np.uint8(255)) for mask in (estimated, truth)]
    retained = true_retained = truth_supported = 0
    for point in keypoints:
        predicted, actual = (
            _has_strict_support(distance, point) for distance in distances
        )
        retained += int(predicted)
        true_retained += int(predicted and actual)
        truth_supported += int(actual)
    return FeatureSupport(
        "measured", retained, true_retained, retained - true_retained, truth_supported
    )


def measure_feature_support(rgb, bbox, mask, truth_mask):
    """Synthetic-only aggregate support audit; truth never enters estimation."""
    try:
        crop = _crop(rgb, bbox, min_side=MIN_NATIVE_SIDE)
    except (ValueError, TypeError):
        return FeatureSupport("invalid_crop", 0, 0, 0, 0)
    height, width = crop.shape[:2]
    if height * width > MAX_INSTANCE_INPUT_PIXELS:
        return FeatureSupport("input_work_limit", 0, 0, 0, 0)
    estimate = _binary(mask, (height, width)) if mask is not None else None
    truth = _binary(truth_mask, (height, width))
    if (mask is not None and estimate is None) or truth is None:
        return FeatureSupport("invalid_mask", 0, 0, 0, 0)
    if estimate is None:
        estimate = np.zeros((height, width), dtype=np.uint8)
    try:
        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
        scale = min(1.0, MAX_SIDE / max(width, height))
        if scale < 1:
            size = round(width * scale), round(height * scale)
            if min(size) < MIN_DESCRIBED_SIDE:
                return FeatureSupport("work_shape_unsupported", 0, 0, 0, 0)
            gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
            estimate, truth = (
                (cv2.resize(m * 255, size, interpolation=cv2.INTER_AREA) == 255).astype(
                    np.uint8
                )
                for m in (estimate, truth)
            )
        return _feature_membership(gray, estimate, truth)
    except cv2.error:
        return FeatureSupport("measurement_failed", 0, 0, 0, 0)
