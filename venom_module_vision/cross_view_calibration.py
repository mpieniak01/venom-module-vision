"""Offline cross-view planar diagnostics, independent of identity and actuation.

Coordinates are fractions of the observed image width/height (last pixel = 1).
A homography describes a particular shared planar surface. It cannot qualify
the whole camera rig, establish exposure timing or identify a physical object.
Automatic correspondence proposals never produce a qualified calibration.
"""

from dataclasses import dataclass, replace
from typing import Literal

import cv2
import numpy as np

from .handoff_geometry import (
    _area,
    _correspondences,
    _distinct_locations,
    _inspect_crop,
    _mutual_matches,
    _ratio_matches,
)

MIN_MANUAL_PAIRS = 4
MAX_MANUAL_PAIRS = 128
MIN_AUTO_PAIRS = 8  # per partition
MIN_FIT_AREA = 0.01
MIN_HELDOUT_AREA = 0.005
MIN_DISTINCT_DISTANCE = 0.003
MAX_ERROR = 0.02
MAX_MEDIAN_ERROR = 0.012
MIN_AUTO_INLIER_RATIO = 0.65
MIN_NATIVE_SIDE = 48
MIN_DENOMINATOR = 1e-8
FRAME_EPSILON = 1e-6

Point = tuple[float, float]
Polygon = tuple[Point, ...]
Matrix = tuple[tuple[float, ...], ...]


@dataclass(frozen=True)
class _Diagnostics:
    reason: str = "insufficient_correspondences"
    fit_pairs: int = 0
    heldout_pairs: int = 0
    fit_inliers: int = 0
    heldout_inliers: int = 0
    fit_source_coverage: float = 0.0
    fit_target_coverage: float = 0.0
    heldout_source_coverage: float = 0.0
    heldout_target_coverage: float = 0.0
    fit_median_error: float | None = None
    fit_max_error: float | None = None
    heldout_median_error: float | None = None
    heldout_max_error: float | None = None


@dataclass(frozen=True)
class PlanarCalibration(_Diagnostics):
    qualified: bool = False
    matrix: Matrix | None = None
    source_fit_hull: Polygon = ()
    source_heldout_hull: Polygon = ()
    target_fit_hull: Polygon = ()
    target_heldout_hull: Polygon = ()


@dataclass(frozen=True)
class CrossViewProposal(_Diagnostics):
    status: Literal["proposal_supported", "abstain"] = "abstain"
    first_features: int | None = None
    second_features: int | None = None
    matches: int = 0


def _pairs(value):
    """Validate bounded normalized correspondences before any fit."""
    try:
        if not MIN_MANUAL_PAIRS <= len(value) <= MAX_MANUAL_PAIRS:
            return None
        points = np.asarray(value)
        if points.shape != (len(value), 2, 2) or points.dtype.kind not in "fiu":
            return None
        points = points.astype(float)
    except (TypeError, ValueError, OverflowError):
        return None
    if not np.isfinite(points).all() or np.any((points < 0) | (points > 1)):
        return None
    return points[:, 0], points[:, 1]


def _distinct(points):
    distances = np.linalg.norm(points[:, None] - points[None, :], axis=2)
    upper = np.triu_indices(len(points), 1)
    return bool(np.all(distances[upper] >= MIN_DISTINCT_DISTANCE))


def _hull(points):
    return cv2.convexHull(np.float32(points)).reshape(-1, 2)


def _coverage(first, second):
    return min(_area(first), _area(second)) >= MIN_FIT_AREA


def _project(matrix, points):
    denominator = points @ matrix[2, :2] + matrix[2, 2]
    if np.any(np.abs(denominator) < MIN_DENOMINATOR):
        return None
    projected = (points @ matrix[:2, :2].T + matrix[:2, 2]) / denominator[:, None]
    return projected if np.isfinite(projected).all() else None


def _projection_is_valid(matrix, points):
    hull = _hull(points)
    denominator = hull @ matrix[2, :2] + matrix[2, 2]
    if np.any(denominator * denominator[0] <= 0):
        return False
    projected = _project(matrix, hull)
    if projected is None:
        return False
    # The surface plane can end at the border, but cannot leave either view.
    if np.any((projected < -FRAME_EPSILON) | (projected > 1 + FRAME_EPSILON)):
        return False
    return (
        cv2.isContourConvex(np.float32(projected))
        and cv2.contourArea(np.float32(projected), oriented=True) > 0
    )


def _inverse(matrix):
    if matrix is None or not np.isfinite(matrix).all():
        return None
    try:
        inverse = np.linalg.inv(matrix)
    except np.linalg.LinAlgError:
        return None
    return inverse if np.linalg.cond(matrix) <= 1e4 else None


def _error(matrix, inverse, first, second):
    predicted = _project(matrix, first)
    reconstructed = _project(inverse, second)
    if predicted is None or reconstructed is None:
        return None
    return np.maximum(
        np.linalg.norm(predicted - second, axis=1),
        np.linalg.norm(reconstructed - first, axis=1),
    )


def _geometry_metrics(result, fit, heldout, matrix, keep):
    """Compute independent holdout error without re-fitting to heldout points."""
    first, second = fit
    check_first, check_second = heldout
    inverse = _inverse(matrix)
    if inverse is None:
        return replace(result, reason="invalid_homography"), None, None, None
    fit_error = _error(matrix, inverse, first, second)
    check_error = _error(matrix, inverse, check_first, check_second)
    if fit_error is None or check_error is None:
        return replace(result, reason="invalid_projection"), None, None, None
    fitted = keep & (fit_error <= MAX_ERROR)
    checked = check_error <= MAX_ERROR
    result = replace(
        result,
        fit_inliers=int(fitted.sum()),
        fit_source_coverage=_area(first[fitted]),
        fit_target_coverage=_area(second[fitted]),
        fit_median_error=float(np.median(fit_error)),
        fit_max_error=float(np.max(fit_error)),
        heldout_inliers=int(checked.sum()),
        heldout_source_coverage=_area(check_first[checked]),
        heldout_target_coverage=_area(check_second[checked]),
        heldout_median_error=float(np.median(check_error)),
        heldout_max_error=float(np.max(check_error)),
    )
    return result, inverse, fitted, checked


def _initial_coverage(result, fit, heldout):
    first, second = fit
    check_first, check_second = heldout
    return replace(
        result,
        fit_pairs=len(first),
        heldout_pairs=len(check_first),
        fit_source_coverage=_area(first),
        fit_target_coverage=_area(second),
        heldout_source_coverage=_area(check_first),
        heldout_target_coverage=_area(check_second),
    )


def _support_coverage(result):
    return (
        min(result.fit_source_coverage, result.fit_target_coverage) >= MIN_FIT_AREA
        and min(result.heldout_source_coverage, result.heldout_target_coverage)
        >= MIN_HELDOUT_AREA
    )


def _as_tuple(points):
    return tuple(tuple(map(float, row)) for row in points)


def fit_planar_calibration(fit_pairs, heldout_pairs) -> PlanarCalibration:
    """Fit only manually verified fit points and validate against independent points.

    Each pair has the shape ((source_x, source_y), (target_x, target_y)).
    Caller is responsible for a shared planar surface and independent labels.
    The returned calibration supports interpolation within both observed hulls.
    """
    fit = _pairs(fit_pairs)
    heldout = _pairs(heldout_pairs)
    if fit is None or heldout is None:
        return PlanarCalibration(reason="invalid_correspondences")

    result = _initial_coverage(PlanarCalibration(), fit, heldout)
    first, second = fit
    check_first, check_second = heldout
    if not all(
        _distinct(np.vstack((fitted, checked)))
        for fitted, checked in zip(fit, heldout, strict=True)
    ):
        return replace(result, reason="duplicate_or_overlapping_points")
    if not _support_coverage(result):
        return replace(result, reason="insufficient_spatial_support")

    matrix, _ = cv2.findHomography(first, second, method=0)
    result, inverse, _, _ = _geometry_metrics(
        result, fit, heldout, matrix, np.ones(len(first), dtype=bool)
    )
    if inverse is None:
        return result
    if (
        result.fit_max_error > MAX_ERROR
        or result.heldout_max_error > MAX_ERROR
        or max(result.fit_median_error, result.heldout_median_error) > MAX_MEDIAN_ERROR
    ):
        return replace(result, reason="excessive_reprojection_error")
    if not (
        _projection_is_valid(matrix, np.vstack((first, check_first)))
        and _projection_is_valid(inverse, np.vstack((second, check_second)))
    ):
        return replace(result, reason="invalid_projection")
    return replace(
        result,
        qualified=True,
        reason="validated_manual_planar_surface",
        matrix=_as_tuple(matrix),
        source_fit_hull=_as_tuple(_hull(first)),
        source_heldout_hull=_as_tuple(_hull(check_first)),
        target_fit_hull=_as_tuple(_hull(second)),
        target_heldout_hull=_as_tuple(_hull(check_second)),
    )


def _contains(hull, points):
    polygon = np.asarray(hull, dtype=np.float32)
    return all(
        cv2.pointPolygonTest(polygon, tuple(map(float, point)), True) >= -FRAME_EPSILON
        for point in points
    )


def project_planar_roi(calibration: PlanarCalibration, roi) -> Polygon | None:
    """Project a normalized same-plane rectangle inside the validated support.

    Qualification and hull membership do not prove the surface or target is
    currently visible. Do not extrapolate or use this as identity evidence.
    """
    if not isinstance(calibration, PlanarCalibration):
        return None
    if not calibration.qualified or calibration.matrix is None:
        return None
    try:
        values = np.asarray(roi)
        if values.shape != (4,) or values.dtype.kind not in "fiu":
            return None
        x, y, right, bottom = map(float, values)
    except (ValueError, TypeError, OverflowError):
        return None
    if not (0 <= x < right <= 1 and 0 <= y < bottom <= 1):
        return None
    corners = np.float64([[x, y], [right, y], [right, bottom], [x, bottom]])
    if not all(
        _contains(hull, corners)
        for hull in (calibration.source_fit_hull, calibration.source_heldout_hull)
    ):
        return None
    matrix = np.asarray(calibration.matrix)
    if not _projection_is_valid(matrix, corners):
        return None
    projected = _project(matrix, corners)
    if not all(
        _contains(hull, projected)
        for hull in (calibration.target_fit_hull, calibration.target_heldout_hull)
    ):
        return None
    return _as_tuple(np.clip(projected, 0, 1))


def _describe_view(rgb):
    if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8:
        return None, None, "invalid_image"
    if rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < MIN_NATIVE_SIDE:
        return None, None, "invalid_image"
    description = _inspect_crop(rgb, allow_upsampling=False)
    return description.features, description.keypoints, description.reason


def _normalized_matches(matches, first, second):
    if not matches:
        empty = np.empty((0, 2))
        return empty, empty
    a, b = _correspondences(matches, first, second)
    return (
        a / (first.width - 1, first.height - 1),
        b / (second.width - 1, second.height - 1),
    )


def _competing_mapping(first, second, reverse, matrix, source_hull):
    """Abstain if one-way matches support another occurrence of the fitted plane."""
    matches = [
        cv2.DMatch(match.trainIdx, match.queryIdx, match.distance)
        for match in reverse.values()
    ]
    a, b = _normalized_matches(matches, first, second)
    # A homography is qualified only on the observed plane. Ignore locations
    # outside that support before projection, including its possible horizon.
    inside = [
        index for index, source in enumerate(a) if _contains(source_hull, [source])
    ]
    if len(inside) < MIN_AUTO_PAIRS:
        return False
    matches = [matches[index] for index in inside]
    a, b = a[inside], b[inside]
    projected = _project(matrix, a)
    if projected is None:
        return True
    residual = [
        match
        for match, error in zip(
            matches, np.linalg.norm(projected - b, axis=1), strict=True
        )
        if error > 2 * MAX_ERROR
    ]
    residual = _distinct_locations(residual, first, second)
    if len(residual) < MIN_AUTO_PAIRS:
        return False
    a, b = _normalized_matches(residual, first, second)
    alternative, mask = cv2.findHomography(a, b, cv2.RANSAC, MAX_ERROR, maxIters=1000)
    if alternative is None or mask is None:
        return False
    keep = mask.ravel().astype(bool)
    return int(keep.sum()) >= MIN_AUTO_PAIRS and _coverage(a[keep], b[keep])


def inspect_cross_view(
    first_rgb: np.ndarray, second_rgb: np.ndarray
) -> CrossViewProposal:
    """Measure repeatable whole-view feature proposals, never calibration or identity.

    Mutual ratio matches are location-deduplicated, sorted deterministically
    and partitioned before fitting. Heldout proposals are a disjoint feature
    set from the same images, not independently annotated landmarks.
    """
    return _inspect_described_views(
        _describe_view(first_rgb), _describe_view(second_rgb)
    )


def _inspect_described_views(
    first_description, second_description
) -> CrossViewProposal:
    """Reuse the same V10 decision with locally cached feature descriptions."""
    first, first_count, first_reason = first_description
    second, second_count, second_reason = second_description
    result = CrossViewProposal(first_features=first_count, second_features=second_count)
    if first is None:
        return replace(result, reason=f"first_{first_reason}")
    if second is None:
        return replace(result, reason=f"second_{second_reason}")

    matches, reverse = _mutual_matches(first, second)
    a, b = _normalized_matches(matches, first, second)
    order = np.lexsort((a[:, 1], a[:, 0]))
    fit_indices, heldout_indices = order[::2], order[1::2]
    fit = a[fit_indices], b[fit_indices]
    heldout = a[heldout_indices], b[heldout_indices]
    result = _initial_coverage(replace(result, matches=len(matches)), fit, heldout)
    if min(result.fit_pairs, result.heldout_pairs) < MIN_AUTO_PAIRS:
        return replace(result, reason="insufficient_mutual_matches")
    if not _support_coverage(result):
        return replace(result, reason="insufficient_spatial_support")

    matrix, mask = cv2.findHomography(*fit, cv2.RANSAC, MAX_ERROR, maxIters=2000)
    if matrix is None or mask is None:
        return replace(result, reason="invalid_homography")
    keep = mask.ravel().astype(bool)
    result, inverse, fitted, checked = _geometry_metrics(
        result, fit, heldout, matrix, keep
    )
    if inverse is None:
        return result
    if (
        min(result.fit_inliers, result.heldout_inliers) < MIN_AUTO_PAIRS
        or result.fit_inliers / result.fit_pairs < MIN_AUTO_INLIER_RATIO
        or result.heldout_inliers / result.heldout_pairs < MIN_AUTO_INLIER_RATIO
        or max(result.fit_median_error, result.heldout_median_error) > MAX_MEDIAN_ERROR
    ):
        return replace(result, reason="insufficient_geometric_support")
    if not _support_coverage(result):
        return replace(result, reason="concentrated_geometric_support")
    first_support = np.vstack((fit[0][fitted], heldout[0][checked]))
    second_support = np.vstack((fit[1][fitted], heldout[1][checked]))
    if not (
        _projection_is_valid(matrix, first_support)
        and _projection_is_valid(inverse, second_support)
    ):
        return replace(result, reason="invalid_projection")
    forward = _ratio_matches(first.descriptors, second.descriptors)
    if _competing_mapping(first, second, reverse, matrix, _hull(first_support)) or (
        _competing_mapping(second, first, forward, inverse, _hull(second_support))
    ):
        return replace(result, reason="ambiguous_feature_location")
    return replace(
        result, status="proposal_supported", reason="heldout_features_supported"
    )
