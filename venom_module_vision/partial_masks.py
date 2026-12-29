"""Conservative visible-region recovery and paired foreground evidence (V20)."""

from dataclasses import dataclass, fields, replace
from itertools import combinations
from time import perf_counter
from typing import Literal

import cv2
import numpy as np

from .contour_masks import (
    CONTOUR_REASONS,
    SILHOUETTE_RADIUS,
    SILHOUETTE_SIDE,
    ContourMask,
    _touches_border,
    estimate_contour_mask,
)
from .handoff_geometry import _crop
from .instance_masks import (
    CHEAP_SIDE,
    MAX_INSTANCE_INPUT_PIXELS,
    _binary,
    _component,
    _mask_iou,
    _resize_crop,
)

MIN_PARTIAL_NATIVE_SIDE = 24
MIN_PARTIAL_AGREEMENT = 0.72
MAX_CORNER_DISTANCE = 15.0
MAX_BORDER_SPREAD = 26.0
MIN_RESIDUAL = 18.0
RESIDUAL_STEP = 8.0
MIN_BOUNDARY_SUPPORT = 0.65
MAX_SIDE_CONTACT = 0.85
PARTIAL_REASONS = CONTOUR_REASONS | frozenset(
    {"closed_contour_unavailable", "no_closed_boundary", "invalid_crop"}
)
PAIR_ANGLES = tuple(angle * 7.5 for angle in range(48))
MIN_COMPLETE_SHAPE = 0.65
MIN_PARTIAL_SHAPE = 0.60
MIN_APPEARANCE_AGREEMENT = 0.65
APPEARANCE_CONFLICT = 0.35
COMPLETE_SHAPE_CONFLICT = 0.40


@dataclass(frozen=True)
class PartialMask(ContourMask):
    """Retain the earlier receipts and charge at most one new working ROI."""

    partial_attempted: bool = False
    partial_work_pixels: int = 0
    partial_stability: float | None = None


@dataclass(frozen=True)
class PartialEvidence:
    """Independent shape and foreground appearance evidence; never an ID."""

    status: Literal["consistent", "inconsistent", "unavailable"] = "unavailable"
    shape_score: float | None = None
    appearance_score: float | None = None
    partial: bool = False
    reason: str = "invalid_or_missing_region"


@dataclass(frozen=True)
class _Foreground:
    silhouette: np.ndarray
    partial: bool
    chroma: np.ndarray
    histogram: np.ndarray
    texture: np.ndarray
    informative: bool


def _corner_background(lab):
    """Find three or four homogeneous, agreeing corners without foreground assumptions."""
    height, width = lab.shape[:2]
    band = max(3, min(height, width) // 12)
    patches = [
        lab[:band, :band],
        lab[:band, -band:],
        lab[-band:, :band],
        lab[-band:, -band:],
    ]
    samples = [patch.reshape(-1, 3) for patch in patches]
    centers = [np.median(sample, axis=0) for sample in samples]
    spreads = [
        float(np.quantile(np.linalg.norm(sample - center, axis=1), 0.9))
        for sample, center in zip(samples, centers, strict=True)
    ]
    for count in (4, 3):
        groups = []
        for group in combinations(range(4), count):
            difference = max(
                float(np.linalg.norm(centers[a] - centers[b]))
                for a, b in combinations(group, 2)
            )
            if (
                difference <= MAX_CORNER_DISTANCE
                and max(spreads[i] for i in group) <= 16
            ):
                groups.append((difference, group))
        if groups:
            _, group = min(groups)
            pool = np.concatenate([samples[i] for i in group])
            background = np.median(pool, axis=0)
            variation = float(
                np.quantile(np.linalg.norm(pool - background, axis=1), 0.9)
            )
            return background, max(MIN_RESIDUAL, variation + 10)
    return None


def _pooled_border_background(lab):
    # A textured or mildly heterogeneous border need not have four uniform
    # corners, but at least three whole sides must independently support one
    # robust pooled description. A dominant clipped colour on one side cannot
    # establish the model by itself.
    sides = (lab[0], lab[-1], lab[:, 0], lab[:, -1])
    border = np.concatenate(sides)
    center = np.median(border, axis=0)
    distances = np.linalg.norm(border - center, axis=1)
    spread = float(np.quantile(distances, 0.75))
    if spread > MAX_BORDER_SPREAD:
        return None
    corroborated = sum(
        np.mean(np.linalg.norm(side - center, axis=1) <= max(MIN_RESIDUAL, spread + 4))
        >= 0.5
        for side in sides
    )
    if corroborated < 3:
        return None
    return center, max(MIN_RESIDUAL, spread + 6)


def _permitted_contact(mask):
    sides = [mask[0], mask[-1], mask[:, 0], mask[:, -1]]
    contacts = [float(side.mean()) for side in sides]
    if contacts[0] and contacts[1] or contacts[2] and contacts[3]:
        return False
    return max(contacts) <= MAX_SIDE_CONTACT


def _visible_boundary_supported(lab, mask):
    """Only score actual within-ROI foreground/background transitions."""
    transitions_x = mask[:, 1:] != mask[:, :-1]
    transitions_y = mask[1:] != mask[:-1]
    gradients_x = np.linalg.norm(lab[:, 1:] - lab[:, :-1], axis=2)
    gradients_y = np.linalg.norm(lab[1:] - lab[:-1], axis=2)
    boundary = np.concatenate((gradients_x[transitions_x], gradients_y[transitions_y]))
    return bool(
        boundary.size >= max(12, min(mask.shape) // 2)
        and float(np.mean(boundary >= 10)) >= MIN_BOUNDARY_SUPPORT
        and float(boundary.mean()) >= 14
    )


def _visible_trial(lab, residual, threshold):
    foreground = (residual >= threshold).astype(np.uint8)
    component, reason = _component(foreground)
    if component is None:
        return None, reason
    if not _permitted_contact(component):
        return None, "partial_contact_unreliable"
    if not _visible_boundary_supported(lab, component):
        return None, "partial_boundary_unobservable"
    return component, "visible_component"


def _recover_visible(work):
    lab = cv2.cvtColor(work, cv2.COLOR_RGB2LAB).astype(np.float32)
    background = _corner_background(lab)
    if background is None:
        background = _pooled_border_background(lab)
    if background is None:
        return None, "partial_background_unreliable", None
    center, threshold = background
    residual = np.linalg.norm(lab - center, axis=2)
    # The outer border can be partly foreground, but enough observed samples
    # must corroborate the corner background model.
    border = np.concatenate(
        (residual[0], residual[-1], residual[:, 0], residual[:, -1])
    )
    if np.mean(border < threshold) < 0.45:
        return None, "partial_background_unreliable", None
    first, first_reason = _visible_trial(lab, residual, threshold)
    second, second_reason = _visible_trial(lab, residual, threshold + RESIDUAL_STEP)
    if first_reason.startswith("multiple") or second_reason.startswith("multiple"):
        return None, "multiple_visible_components", None
    if first is None or second is None:
        return None, "partial_region_unavailable", None
    agreement = _mask_iou(first, second)
    if agreement < MIN_PARTIAL_AGREEMENT:
        return None, "partial_threshold_disagreement", agreement
    common, reason = _component(first & second)
    if common is None:
        return None, reason, agreement
    return common, "stable_visible_component", agreement


def _working_size(crop):
    height, width = crop.shape[:2]
    scale = min(1.0, CHEAP_SIDE / max(height, width))
    size = round(width * scale), round(height * scale)
    return size if min(size) >= MIN_PARTIAL_NATIVE_SIDE else None


def _attempt_visible(result, crop):
    if (
        crop.shape[0] * crop.shape[1] > MAX_INSTANCE_INPUT_PIXELS
        or _working_size(crop) is None
    ):
        return result
    work = _resize_crop(crop, CHEAP_SIDE)
    result = replace(
        result,
        partial_attempted=True,
        partial_work_pixels=int(work.shape[0] * work.shape[1]),
    )
    try:
        mask, reason, stability = _recover_visible(work)
        result = replace(result, reason=reason, partial_stability=stability)
        if mask is None:
            ambiguous = (
                reason.startswith("multiple")
                or reason == "partial_threshold_disagreement"
            )
            return replace(result, status="ambiguous" if ambiguous else "unavailable")
        if mask.shape != crop.shape[:2]:
            mask = cv2.resize(
                mask, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_NEAREST
            )
        mask.setflags(write=False)
        return replace(
            result, mask=mask, status="estimated", strategy="stable_visible_region"
        )
    except (ValueError, TypeError, cv2.error, OverflowError):
        return replace(result, reason="partial_failed")


def estimate_partial_mask(
    rgb, bbox, cheap_result=None, *, contour_result=None
) -> PartialMask:
    """Attempt a stable observed region only after a recoverable V19 abstention.

    A precomputed contour result must describe the same input and ROI. Native
    crops are never magnified to manufacture mask evidence. V17–V19 masks,
    ambiguity and work accounting are retained exactly.
    """
    started = perf_counter()
    baseline = (
        estimate_contour_mask(rgb, bbox, cheap_result)
        if contour_result is None
        else contour_result
    )
    result = PartialMask(
        **{field.name: getattr(baseline, field.name) for field in fields(ContourMask)}
    )
    if baseline.status == "unavailable":
        try:
            crop = _crop(rgb, bbox, min_side=MIN_PARTIAL_NATIVE_SIDE)
        except (ValueError, TypeError, cv2.error, OverflowError):
            crop = None
        if crop is not None and getattr(cheap_result, "status", None) != "ambiguous":
            # V17 rejects a valid 24–31px crop before inspecting its pixels.
            native_small = (
                min(crop.shape[:2]) < 32 and baseline.reason == "invalid_input"
            )
            if native_small or baseline.reason in PARTIAL_REASONS:
                result = _attempt_visible(result, crop)
    return replace(result, elapsed_ms=(perf_counter() - started) * 1000)


def _normalize_silhouette(component):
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
    silhouette = cv2.warpAffine(
        component,
        transform,
        (SILHOUETTE_SIDE, SILHOUETTE_SIDE),
        flags=cv2.INTER_NEAREST,
    )
    return silhouette if np.any(silhouette) else None


def _foreground_appearance(rgb, component):
    # Exclude an inner pixel at region and ROI boundaries. This avoids
    # accepting a common background fringe as the object's appearance.
    core = cv2.erode(
        component,
        np.ones((3, 3), np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).astype(bool)
    if int(core.sum()) < max(24, int(component.sum() * 0.25)):
        return None
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    chroma_pixels = lab[core][:, 1:].astype(np.float32)
    chroma = np.median(chroma_pixels, axis=0)
    # Smooth a bounded joint histogram to suppress one-bin quantization
    # discontinuities without mixing luminance into colour evidence.
    histogram = np.histogramdd(chroma_pixels, bins=(8, 8), range=((0, 256), (0, 256)))[
        0
    ]
    histogram = cv2.GaussianBlur(
        histogram, (3, 3), 0.65, borderType=cv2.BORDER_REPLICATE
    )
    histogram = histogram / histogram.sum()
    luminance = lab[:, :, 0].astype(np.float32)
    dx = cv2.Sobel(luminance, cv2.CV_32F, 1, 0, ksize=3, scale=0.25)
    dy = cv2.Sobel(luminance, cv2.CV_32F, 0, 1, ksize=3, scale=0.25)
    gradients = np.hypot(dx, dy)[core]
    quantiles = np.quantile(luminance[core], (0.25, 0.75))
    contrast = float(quantiles[1] - quantiles[0])
    texture = np.array([contrast, *np.quantile(gradients, (0.5, 0.75, 0.9))])
    chroma_span = float(
        np.quantile(np.linalg.norm(chroma_pixels - chroma, axis=1), 0.75)
    )
    informative = bool(
        np.linalg.norm(chroma - 128) >= 10
        or chroma_span >= 8
        or (contrast >= 12 and texture[2] >= 5)
    )
    return chroma, histogram, texture, informative


def _resize_foreground(rgb, binary, size):
    if size == (rgb.shape[1], rgb.shape[0]):
        return rgb, binary
    # Area interpolation of unmasked RGB would introduce background samples
    # into the foreground. Average only observed foreground pixels instead.
    weights = cv2.resize(binary.astype(np.float32), size, interpolation=cv2.INTER_AREA)
    weighted_rgb = cv2.resize(
        rgb.astype(np.float32) * binary[:, :, None],
        size,
        interpolation=cv2.INTER_AREA,
    )
    foreground = np.divide(
        weighted_rgb,
        weights[:, :, None],
        out=np.zeros_like(weighted_rgb),
        where=weights[:, :, None] > 0,
    )
    binary = cv2.resize(binary, size, interpolation=cv2.INTER_NEAREST)
    binary[weights <= 0] = 0
    return np.rint(foreground).clip(0, 255).astype(np.uint8), binary


def _prepare_foreground(rgb, mask):
    if (
        not isinstance(rgb, np.ndarray)
        or rgb.dtype != np.uint8
        or rgb.ndim != 3
        or rgb.shape[2] != 3
        or min(rgb.shape[:2]) < MIN_PARTIAL_NATIVE_SIDE
        or rgb.shape[0] * rgb.shape[1] > MAX_INSTANCE_INPUT_PIXELS
    ):
        return None
    binary = _binary(mask, rgb.shape[:2])
    if binary is None:
        return None
    partial = _touches_border(binary)
    size = _working_size(rgb)
    if size is None:
        return None
    work_rgb, binary = _resize_foreground(rgb, binary, size)
    component, _ = _component(binary)
    if component is None:
        return None
    silhouette = _normalize_silhouette(component)
    appearance = _foreground_appearance(work_rgb, component)
    if silhouette is None or appearance is None:
        return None
    return _Foreground(silhouette, partial, *appearance)


def _shape_agreement(first, second, partial):
    center = ((SILHOUETTE_SIDE - 1) / 2,) * 2
    best = 0.0
    first_area = int(np.count_nonzero(first))
    for angle in PAIR_ANGLES:
        rotation = cv2.getRotationMatrix2D(center, angle, 1.0)
        other = cv2.warpAffine(
            second,
            rotation,
            (SILHOUETTE_SIDE, SILHOUETTE_SIDE),
            flags=cv2.INTER_NEAREST,
        )
        if partial:
            other_area = int(np.count_nonzero(other))
            # Intersection over the geometric mean of occupied areas is less
            # punitive for a missing piece than IoU, without rewarding an
            # arbitrary tiny fully contained mask. Shift by at most 5
            # normalized pixels to allow small centroid changes from clipping.
            denominator = float(np.sqrt(first_area * other_area))
            if denominator == 0:
                continue
            for dy, dx in ((0, 0), (0, -5), (0, 5), (-5, 0), (5, 0)):
                shifted = np.roll(other, (dy, dx), axis=(0, 1))
                overlap = int(np.count_nonzero(first & shifted)) / denominator
                best = max(best, min(1.0, overlap))
        else:
            best = max(best, _mask_iou(first, other))
    return best


def _appearance_agreement(first, second):
    histogram = float(np.sqrt(first.histogram * second.histogram).sum())
    chroma_distance = float(np.linalg.norm(first.chroma - second.chroma))
    colour = (histogram + float(np.exp(-chroma_distance / 30))) / 2
    log_difference = np.abs(np.log1p(first.texture) - np.log1p(second.texture))
    texture = float(np.exp(-log_difference.mean()))
    return min(1.0, 2 * colour * texture / (colour + texture))


def compare_partial_evidence(
    first_rgb, first_mask, second_rgb, second_mask
) -> PartialEvidence:
    """Compare visible silhouettes and eroded foreground colour/texture.

    The pair uses crop-local native RGB and mask arrays for each observation.
    Complete silhouettes keep an IoU comparison; partial silhouettes are
    compared with bounded tolerance to missing area and centroid shifts.
    Appearance conflict or gross complete-shape conflict is contradictory
    evidence. Compatible evidence needs independent informative foreground
    appearance, and must still pass local geometry and the full context veto.
    """
    first = _prepare_foreground(first_rgb, first_mask)
    second = _prepare_foreground(second_rgb, second_mask)
    if first is None or second is None:
        return PartialEvidence()
    partial = first.partial or second.partial
    shape = max(
        _shape_agreement(first.silhouette, second.silhouette, partial),
        _shape_agreement(second.silhouette, first.silhouette, partial),
    )
    appearance = _appearance_agreement(first, second)
    if appearance < APPEARANCE_CONFLICT:
        status, reason = "inconsistent", "appearance_conflict"
    elif not partial and shape < COMPLETE_SHAPE_CONFLICT:
        status, reason = "inconsistent", "shape_conflict"
    elif not (first.informative and second.informative):
        status, reason = "unavailable", "weak_foreground_evidence"
    elif (
        shape >= (MIN_PARTIAL_SHAPE if partial else MIN_COMPLETE_SHAPE)
        and appearance >= MIN_APPEARANCE_AGREEMENT
    ):
        status, reason = "consistent", "compatible_foreground"
    else:
        status, reason = "unavailable", "inconclusive_pair"
    return PartialEvidence(status, shape, appearance, partial, reason)
