"""Bounded spatial foreground comparison for offline cross-view research (V21)."""

from dataclasses import dataclass, replace
from math import exp, sqrt

import cv2
import numpy as np

from .contour_masks import _touches_border
from .instance_masks import MAX_INSTANCE_INPUT_PIXELS, _binary, _component
from .partial_masks import (
    MIN_PARTIAL_NATIVE_SIDE,
    PartialEvidence,
    _resize_foreground,
    _working_size,
)

CANVAS_SIDE = 64
CANVAS_SIGMA = 10.0
ANGLES = tuple(range(0, 360, 10))
MIN_CORE_PIXELS = 24
MIN_COMPLETE_OVERLAP = 0.55
MIN_PARTIAL_OVERLAP = 0.45
MIN_SPATIAL_AGREEMENT = 0.76
MAX_SPATIAL_CONFLICT = 0.57
SHAPE_TOLERANCE = 0.12
AMBIGUOUS_ANGLE_SEPARATION = 60
AMBIGUOUS_SCORE_MARGIN = 0.035
AMBIGUOUS_OVERLAP_MARGIN = 0.05


@dataclass(frozen=True)
class _SpatialForeground:
    mask: np.ndarray
    support: np.ndarray
    features: np.ndarray
    partial: bool
    informative: bool


@dataclass(frozen=True)
class _Alignment:
    overlap: float
    appearance: float | None = None
    angle: int = 0
    ambiguous: bool = False


def _canonical_transform(component):
    """Whiten the visible silhouette covariance, preserving in-plane chirality."""
    y, x = np.nonzero(component)
    coordinates = np.column_stack((x, y)).astype(np.float64)
    center = coordinates.mean(axis=0)
    centered = coordinates - center
    covariance = centered.T @ centered / len(coordinates)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    if eigenvalues[0] < 4 or eigenvalues[1] > 36 * eigenvalues[0]:
        return None
    linear = (eigenvectors * (1 / np.sqrt(eigenvalues))) @ eigenvectors.T
    radius = float(np.linalg.norm(centered @ linear.T, axis=1).max())
    scale = min(CANVAS_SIGMA, (CANVAS_SIDE / 2 - 2) / radius)
    linear *= scale
    origin = np.full(2, (CANVAS_SIDE - 1) / 2) - linear @ center
    return np.column_stack((linear, origin))


def _warp(field, transform, interpolation=cv2.INTER_LINEAR):
    return cv2.warpAffine(
        field, transform, (CANVAS_SIDE, CANVAS_SIDE), flags=interpolation
    )


def _photometric_features(rgb, core):
    """Remove global exposure and channel-gain offsets using foreground alone."""
    values = rgb.astype(np.float32)
    log_rgb = np.log(values + 8)
    luma = np.log(cv2.cvtColor(values, cv2.COLOR_RGB2GRAY) + 8)
    channels = np.stack(
        (
            luma,
            log_rgb[:, :, 0] - log_rgb[:, :, 1],
            log_rgb[:, :, 2] - log_rgb[:, :, 1],
        ),
        axis=2,
    )
    low, middle, high = np.quantile(channels[core], (0.05, 0.50, 0.95), axis=0)
    span = high - low
    # The luminance contrast may differ between cameras. Keep a floor so
    # tiny sensor fluctuations are not magnified into an apparent texture.
    scale = np.array([max(float(span[0]), 0.35), 0.60, 0.60], np.float32)
    features = ((channels - middle.astype(np.float32)) / scale).clip(-2.0, 2.0)
    features[~core] = 0
    informative = bool(span[0] >= 0.20 or max(span[1:]) >= 0.16)
    return features, informative


def _local_detail(features, support):
    """Reject smooth illumination gradients and near-uniform interiors."""
    weights = support.astype(np.float32)
    smooth_weight = cv2.GaussianBlur(weights, (7, 7), 1.6)
    smooth = cv2.GaussianBlur(features * weights[:, :, None], (7, 7), 1.6)
    local = np.divide(
        smooth,
        smooth_weight[:, :, None],
        out=np.zeros_like(smooth),
        where=smooth_weight[:, :, None] > 0,
    )
    residual = np.abs(features - local).mean(axis=2)
    inner = cv2.erode(
        weights,
        np.ones((3, 3), np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).astype(bool)
    return bool(
        inner.sum() >= MIN_CORE_PIXELS and np.quantile(residual[inner], 0.90) >= 0.022
    )


def _prepare(rgb, mask):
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
    size = _working_size(rgb)
    if size is None:
        return None
    # Validate native connectedness before a thin connection or detached
    # component can disappear in bounded downsampling.
    native_component, _ = _component(binary)
    if native_component is None:
        return None
    partial = _touches_border(native_component)
    work_rgb, binary = _resize_foreground(rgb, native_component, size)
    component, _ = _component(binary)
    if component is None:
        return None
    transform = _canonical_transform(component)
    if transform is None:
        return None
    silhouette = _warp(component, transform, cv2.INTER_NEAREST).astype(bool)
    if not silhouette.any():
        return None
    core = cv2.erode(
        component,
        np.ones((3, 3), np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).astype(bool)
    if core.sum() < max(MIN_CORE_PIXELS, int(component.sum() * 0.25)):
        return _SpatialForeground(
            silhouette,
            np.zeros_like(silhouette),
            np.zeros((*silhouette.shape, 3), np.float32),
            partial,
            False,
        )
    features, informative = _photometric_features(work_rgb, core)
    weights = _warp(core.astype(np.float32), transform)
    weighted_features = _warp(features, transform)
    support = (weights >= 0.99) & silhouette
    normalized = np.divide(
        weighted_features,
        weights[:, :, None],
        out=np.zeros_like(weighted_features),
        where=support[:, :, None],
    )
    informative = informative and _local_detail(normalized, support)
    return _SpatialForeground(silhouette, support, normalized, partial, informative)


def _rotated(foreground, angle):
    center = ((CANVAS_SIDE - 1) / 2,) * 2
    rotation = cv2.getRotationMatrix2D(center, angle, 1.0)
    silhouette = _warp(
        foreground.mask.astype(np.uint8), rotation, cv2.INTER_NEAREST
    ).astype(bool)
    weights = _warp(foreground.support.astype(np.float32), rotation)
    features = _warp(foreground.features, rotation)
    support = (weights >= 0.99) & silhouette
    normalized = np.divide(
        features,
        weights[:, :, None],
        out=np.zeros_like(features),
        where=support[:, :, None],
    )
    return silhouette, support, normalized


def _overlap(first, silhouette, support, partial):
    mask_intersection = np.count_nonzero(first.mask & silhouette)
    if partial:
        denominator = sqrt(first.mask.sum() * silhouette.sum())
    else:
        denominator = np.count_nonzero(first.mask | silhouette)
    mask_agreement = mask_intersection / max(1.0, denominator)
    common = first.support & support
    common_count = np.count_nonzero(common)
    core_agreement = common_count / max(1, first.support.sum(), support.sum())
    return float(min(mask_agreement, core_agreement)), common


def _spatial_agreement(first, features, common):
    # Compare overlapping interior at actual mapped locations. A high local
    # residual matters even when most of the silhouette has similar colour.
    delta = np.abs(first.features - features)
    residual = 0.40 * delta[:, :, 0] + 0.30 * delta[:, :, 1] + 0.30 * delta[:, :, 2]
    selected = residual[common]
    weighted = cv2.boxFilter(
        residual * common, -1, (7, 7), normalize=False, borderType=cv2.BORDER_CONSTANT
    )
    counts = cv2.boxFilter(
        common.astype(np.float32),
        -1,
        (7, 7),
        normalize=False,
        borderType=cv2.BORDER_CONSTANT,
    )
    local = weighted[counts >= 24] / counts[counts >= 24]
    tail = (
        float(np.quantile(local, 0.95))
        if local.size
        else float(np.quantile(selected, 0.95))
    )
    error = 0.45 * float(selected.mean()) + 0.55 * tail
    return exp(-1.8 * error)


def _directed_alignment(first, second, partial, minimum):
    best_overlap = 0.0
    evaluated = []
    for angle in ANGLES:
        silhouette, support, features = _rotated(second, angle)
        overlap, common = _overlap(first, silhouette, support, partial)
        best_overlap = max(best_overlap, overlap)
        if overlap >= minimum:
            evaluated.append(
                _Alignment(overlap, _spatial_agreement(first, features, common), angle)
            )
    if not evaluated:
        return _Alignment(best_overlap)
    # A distant orientation may hide a marker mismatch by moving it outside
    # overlap. Permit only alignments near the strongest geometric support.
    admissible = [
        item for item in evaluated if item.overlap >= best_overlap - SHAPE_TOLERANCE
    ]
    best = max(
        admissible,
        key=lambda item: (item.appearance + 0.15 * item.overlap, item.overlap),
    )
    # Repeated textures on symmetric outlines may fit multiple distinct
    # orientations almost equally well. Adjacent steps in the rotation grid
    # are not separate orientation hypotheses.
    ambiguous = any(
        min(abs(item.angle - best.angle), 360 - abs(item.angle - best.angle))
        >= AMBIGUOUS_ANGLE_SEPARATION
        and item.appearance >= best.appearance - AMBIGUOUS_SCORE_MARGIN
        and item.overlap >= best.overlap - AMBIGUOUS_OVERLAP_MARGIN
        for item in admissible
    )
    return replace(best, ambiguous=ambiguous)


def compare_spatial_evidence(
    first_rgb, first_mask, second_rgb, second_mask
) -> PartialEvidence:
    """Compare native visible foreground with bounded affine-normalized evidence.

    The output has the V20 pair receipt contract. This is supplementary
    evidence, never physical identity. Missing or weak details abstain even
    for identical silhouettes, and no inferred invisible pixels contribute.
    """
    first = _prepare(first_rgb, first_mask)
    second = _prepare(second_rgb, second_mask)
    if first is None or second is None:
        return PartialEvidence()
    partial = first.partial or second.partial
    if not (first.informative and second.informative):
        return PartialEvidence(partial=partial, reason="weak_spatial_evidence")
    minimum = MIN_PARTIAL_OVERLAP if partial else MIN_COMPLETE_OVERLAP
    forward = _directed_alignment(first, second, partial, minimum)
    backward = _directed_alignment(second, first, partial, minimum)
    overlap = min(forward.overlap, backward.overlap)
    if forward.appearance is None or backward.appearance is None:
        return PartialEvidence(
            shape_score=overlap, partial=partial, reason="insufficient_spatial_overlap"
        )
    appearance = (forward.appearance + backward.appearance) / 2
    if appearance >= MIN_SPATIAL_AGREEMENT:
        if forward.ambiguous or backward.ambiguous:
            status, reason = "unavailable", "ambiguous_spatial_alignment"
        else:
            status, reason = "consistent", "compatible_spatial_foreground"
    elif not partial and appearance <= MAX_SPATIAL_CONFLICT:
        status, reason = "inconsistent", "spatial_appearance_conflict"
    else:
        status, reason = "unavailable", "inconclusive_spatial_pair"
    return PartialEvidence(status, overlap, appearance, partial, reason)
