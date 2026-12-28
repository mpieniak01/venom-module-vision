"""Experimental I4 full-object region evidence, independent of production V05.

Native support and geometric correspondence measure image observability.
Neither establishes object identity, freshness or camera calibration. The
full pre-loss object crop can contain background or shared product texture;
its geometric support only supplements an offline research comparison.
"""

from dataclasses import dataclass

import numpy as np

from venom_module_vision.handoff_geometry import (
    MAX_INPUT_PIXELS,
    MIN_INLIERS,
    MIN_REFERENCE_COVERAGE,
    GeometryMatch,
    GeometryReference,
    Status,
    _area,
    _crop,
    _Features,
    _inspect_crop,
    _match,
    _select_geometries,
)

# Pre-set exploratory quality gate. Small, interpolated crops can look rich
# to the detector without adding native visual information.
MIN_NATIVE_SIDE = 48


@dataclass(frozen=True)
class RegionSupport:
    """Aggregate quality diagnostics; missing measurements use None."""

    reason: str
    observable: bool = False
    native_width: int | None = None
    native_height: int | None = None
    luminance_std: float | None = None
    edge_density: float | None = None
    keypoints: int | None = None
    distinct_locations: int | None = None
    feature_spread: float | None = None
    described_width: int | None = None
    described_height: int | None = None


def _inspect_region(rgb, bbox) -> tuple[RegionSupport, _Features | None]:
    try:
        # Keep dimensions in the diagnostics even when a valid crop is tiny.
        crop = _crop(rgb, bbox, min_side=1)
    except (ValueError, TypeError):
        return RegionSupport("invalid_candidate"), None
    height, width = crop.shape[:2]
    native = {"native_width": width, "native_height": height}
    if width * height > MAX_INPUT_PIXELS:
        return RegionSupport("input_work_limit", **native), None
    if min(width, height) < MIN_NATIVE_SIDE:
        return RegionSupport("native_region_too_small", **native), None

    description = _inspect_crop(crop, allow_upsampling=False)
    metrics = dict(
        **native,
        luminance_std=description.luminance_std,
        edge_density=description.edge_density,
        keypoints=description.keypoints,
    )
    features = description.features
    if features is None:
        return RegionSupport(description.reason, **metrics), None

    cells = {tuple(cell) for cell in (features.points // 3).astype(int)}
    spread = _area(features.points) / (features.width * features.height)
    metrics.update(
        distinct_locations=len(cells),
        feature_spread=spread,
        described_width=features.width,
        described_height=features.height,
    )
    if len(cells) < MIN_INLIERS:
        return RegionSupport("insufficient_distinct_locations", **metrics), None
    if spread < MIN_REFERENCE_COVERAGE:
        return RegionSupport("insufficient_feature_spread", **metrics), None
    return RegionSupport("observable", observable=True, **metrics), features


@dataclass(frozen=True)
class ObservabilityEnrollment:
    label: str
    reference: GeometryReference | None
    support: RegionSupport


def enroll_observability(*, label, rgb: np.ndarray, bbox) -> ObservabilityEnrollment:
    """Enroll the detector's entire object region exclusively from pre-loss Rider."""
    support, features = _inspect_region(rgb, bbox)
    reference = GeometryReference(label, features) if features is not None else None
    return ObservabilityEnrollment(label, reference, support)


@dataclass(frozen=True)
class ObservabilitySelection:
    status: Status
    reason: str
    candidate: dict | None
    matches: tuple[GeometryMatch, ...]
    supports: tuple[RegionSupport, ...]


def observability_candidates(
    rgb: np.ndarray, objects, enrollment: ObservabilityEnrollment
) -> ObservabilitySelection:
    """Inspect every same-class region and apply I2's conservative ambiguity rules."""
    if len(objects) > 64:
        raise ValueError("too many detector objects")
    candidates = [obj for obj in objects if obj["label"] == enrollment.label]
    supports = []
    matches = []
    for obj in candidates:
        support, features = _inspect_region(rgb, obj.get("bbox"))
        supports.append(support)
        if enrollment.reference is None:
            result = GeometryMatch("abstain", "reference_unavailable")
        elif features is None:
            result = GeometryMatch("abstain", support.reason)
        else:
            result = _match(enrollment.reference.features, features)
        matches.append(result)
    if enrollment.reference is None:
        return ObservabilitySelection(
            "abstain", "reference_unavailable", None, tuple(matches), tuple(supports)
        )
    selection = _select_geometries(candidates, tuple(matches))
    return ObservabilitySelection(
        selection.status,
        selection.reason,
        selection.candidate,
        selection.matches,
        tuple(supports),
    )
