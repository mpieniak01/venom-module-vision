"""Experimental, independent geometric appearance evidence for research handoff.

Scores describe local image support, never identity probabilities. This module
does not feed the V05 decision policy or establish freshness and calibration.
"""

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

MAX_FEATURES = 640
MAX_SIDE = 512
MAX_INPUT_PIXELS = 1920 * 1080
MIN_DESCRIBED_SIDE = 16
RATIO = 0.75
MIN_INLIERS = 10
MIN_INLIER_RATIO = 0.65
MIN_REFERENCE_COVERAGE = 0.18
MIN_PROJECTED_COVERAGE = 0.13
REPROJECTION_PX = 3.0
MAX_MEDIAN_ERROR_PX = 2.0

Status = Literal["matched", "abstain"]


@dataclass(frozen=True)
class _Features:
    points: np.ndarray
    descriptors: np.ndarray
    width: int
    height: int


def _crop(rgb, bbox, *, min_side=24):
    if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8:
        raise ValueError("RGB uint8 image required")
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("RGB uint8 image required")
    if len(bbox) != 4 or any(
        not isinstance(value, (int, np.integer)) or isinstance(value, bool)
        for value in bbox
    ):
        raise ValueError("invalid candidate rectangle")
    x, y, right, bottom = bbox
    h, w = rgb.shape[:2]
    if not (0 <= x < right <= w and 0 <= y < bottom <= h):
        raise ValueError("invalid candidate rectangle")
    if min(right - x, bottom - y) < min_side:
        raise ValueError("candidate too small")
    return rgb[y:bottom, x:right]


def _area(points):
    if len(points) < 3:
        return 0.0
    return float(cv2.contourArea(cv2.convexHull(points.astype(np.float32))))


@dataclass(frozen=True)
class _Description:
    reason: str
    features: _Features | None = None
    luminance_std: float | None = None
    edge_density: float | None = None
    keypoints: int | None = None


def _inspect_crop(rgb, *, allow_upsampling=True):
    height, width = rgb.shape[:2]
    # Check bounds before grayscale conversion and the raw texture gate.
    if width * height > MAX_INPUT_PIXELS:
        return _Description("input_work_limit")
    # Give small, genuinely textured patches enough support for I2's SIFT
    # pyramid. I4 can instead measure support without interpolation.
    upsampling = max(1.0, min(2.0, 64 / min(height, width)))
    scale = min(MAX_SIDE / max(height, width), upsampling if allow_upsampling else 1.0)
    described_size = round(width * scale), round(height * scale)
    if min(described_size) < MIN_DESCRIBED_SIDE:
        return _Description("candidate_shape_unsupported")
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    luminance_std = float(gray.std())
    if allow_upsampling and luminance_std < 12:
        return _Description("weak_texture", luminance_std=luminance_std)
    edge_mean = float(cv2.Canny(gray, 40, 100).mean())
    metrics = {"luminance_std": luminance_std, "edge_density": edge_mean / 255}
    if luminance_std < 12 or edge_mean < 4:
        return _Description("weak_texture", **metrics)
    if scale != 1.0:
        method = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        gray = cv2.resize(gray, described_size, interpolation=method)
    sift = cv2.SIFT_create(nfeatures=MAX_FEATURES, contrastThreshold=0.025)
    keypoints, descriptors = sift.detectAndCompute(gray, None)
    # SIFT can retain ties beyond nfeatures. Refuse them for I4 instead of
    # arbitrarily discarding possible competing occurrences.
    if not allow_upsampling and len(keypoints) > MAX_FEATURES:
        return _Description("feature_work_limit", keypoints=len(keypoints), **metrics)
    if descriptors is None or len(keypoints) < MIN_INLIERS:
        return _Description(
            "insufficient_features", keypoints=len(keypoints), **metrics
        )
    points = np.asarray([keypoint.pt for keypoint in keypoints], dtype=np.float32)
    # SIFT may return several orientations for one location. The matcher
    # separately limits geometric support from such coincident keypoints.
    for array in (points, descriptors):
        array.setflags(write=False)
    features = _Features(points, descriptors, gray.shape[1], gray.shape[0])
    return _Description("described", features, keypoints=len(keypoints), **metrics)


def _describe(rgb):
    description = _inspect_crop(rgb)
    if description.features is None:
        raise ValueError(description.reason)
    return description.features


@dataclass(frozen=True)
class GeometryReference:
    """Pre-loss textured patch, enrolled exclusively from the Rider view."""

    label: str
    features: _Features

    @classmethod
    def enroll(cls, *, label, rgb, bbox, distinguishing_bbox):
        crop = _crop(rgb, bbox)
        patch = _crop(crop, distinguishing_bbox)
        features = _describe(patch)
        area = features.width * features.height
        if _area(features.points) / area < MIN_REFERENCE_COVERAGE:
            raise ValueError("insufficient_reference_coverage")
        return cls(label, features)


@dataclass(frozen=True)
class GeometryMatch:
    status: Status
    reason: str
    tentative_matches: int = 0
    inliers: int = 0
    inlier_ratio: float = 0.0
    reference_coverage: float = 0.0
    candidate_coverage: float = 0.0
    median_error_px: float | None = None
    score: float = 0.0
    projected_coverage: float | None = None
    inverse_median_error_px: float | None = None


def _ratio_matches(first, second):
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    return {
        pair[0].queryIdx: pair[0]
        for pair in matcher.knnMatch(first, second, k=2)
        if len(pair) == 2 and pair[0].distance < RATIO * pair[1].distance
    }


def _distinct_locations(matches, reference, candidate):
    """Count only one match per 3 px cell at either end of the correspondence."""
    used_reference, used_candidate = set(), set()
    distinct = []
    for match in sorted(matches, key=lambda row: row.distance):
        r = tuple((reference.points[match.queryIdx] // 3).astype(int))
        c = tuple((candidate.points[match.trainIdx] // 3).astype(int))
        if r not in used_reference and c not in used_candidate:
            distinct.append(match)
            used_reference.add(r)
            used_candidate.add(c)
    return distinct


def _mutual_matches(reference, candidate):
    forward = _ratio_matches(reference.descriptors, candidate.descriptors)
    reverse = _ratio_matches(candidate.descriptors, reference.descriptors)
    mutual = [
        match
        for match in forward.values()
        if match.trainIdx in reverse
        and reverse[match.trainIdx].trainIdx == match.queryIdx
    ]
    return _distinct_locations(mutual, reference, candidate), reverse


def _projected_patch(matrix, reference, candidate):
    corners = np.float32(
        [
            [0, 0],
            [reference.width - 1, 0],
            [reference.width - 1, reference.height - 1],
            [0, reference.height - 1],
        ]
    )
    # Reject a horizon crossing before division, including a numerically
    # degenerate homogeneous coordinate at any corner.
    denominator = corners @ matrix[2, :2] + matrix[2, 2]
    if np.any(np.abs(denominator) < 1e-8) or np.any(denominator * denominator[0] <= 0):
        return None
    projected = cv2.perspectiveTransform(corners[None, :, :], matrix)[0]
    if not np.isfinite(projected).all() or not cv2.isContourConvex(projected):
        return None
    area = float(cv2.contourArea(projected, oriented=True))
    margin = min(12.0, max(3.0, 0.05 * max(candidate.width, candidate.height)))
    edges = np.linalg.norm(np.roll(projected, -1, axis=0) - projected, axis=1)
    if (
        not 96 <= area <= 1.05 * candidate.width * candidate.height
        or np.any(projected < -margin)
        or np.any(
            projected > (candidate.width - 1 + margin, candidate.height - 1 + margin)
        )
        or edges.min() < 6
        or max(edges[0] / edges[2], edges[2] / edges[0]) > 4
        or max(edges[1] / edges[3], edges[3] / edges[1]) > 4
    ):
        return None
    return projected, area


def _correspondences(matches, reference, candidate):
    first = np.float32([reference.points[match.queryIdx] for match in matches])
    second = np.float32([candidate.points[match.trainIdx] for match in matches])
    return first, second


def _homography(first, second):
    return cv2.findHomography(
        first, second, cv2.RANSAC, REPROJECTION_PX, maxIters=2000, confidence=0.995
    )


def _alternative_location(reference, candidate, reverse, projected):
    """Detect another textured patch occurrence from candidate-to-reference evidence.

    Mutual matching alone could keep only the closer of two visible copies.
    Look for a second coherent group among matches well outside the first
    projection, without extrapolating from a single repeated keypoint.
    """
    residual = [
        cv2.DMatch(match.trainIdx, match.queryIdx, match.distance)
        for match in reverse.values()
        if cv2.pointPolygonTest(
            projected, tuple(map(float, candidate.points[match.queryIdx])), True
        )
        < -REPROJECTION_PX
    ]
    matches = _distinct_locations(residual, reference, candidate)
    if len(matches) < MIN_INLIERS:
        return False
    first, second = _correspondences(matches, reference, candidate)
    matrix, mask = _homography(first, second)
    if matrix is None or mask is None or not np.isfinite(matrix).all():
        return False
    inliers = mask.ravel().astype(bool)
    other = _projected_patch(matrix, reference, candidate)
    return (
        other is not None
        and int(inliers.sum()) >= MIN_INLIERS
        and _area(first[inliers]) / (reference.width * reference.height)
        >= MIN_REFERENCE_COVERAGE
        and _area(second[inliers]) / other[1] >= MIN_PROJECTED_COVERAGE
    )


def _match(reference, candidate):
    matches, reverse = _mutual_matches(reference, candidate)
    count = len(matches)
    if count < MIN_INLIERS:
        return GeometryMatch("abstain", "insufficient_mutual_matches", count)
    first, second = _correspondences(matches, reference, candidate)
    matrix, mask = _homography(first, second)
    if matrix is None or mask is None or not np.isfinite(matrix).all():
        return GeometryMatch("abstain", "unavailable_homography", count)
    keep = mask.ravel().astype(bool)
    inliers = int(keep.sum())
    ratio = inliers / count
    coverage = _area(first[keep]) / (reference.width * reference.height)
    candidate_coverage = _area(second[keep]) / (candidate.width * candidate.height)
    metrics = {
        "tentative_matches": count,
        "inliers": inliers,
        "inlier_ratio": ratio,
        "reference_coverage": coverage,
        "candidate_coverage": candidate_coverage,
    }
    if inliers < MIN_INLIERS or ratio < MIN_INLIER_RATIO:
        return GeometryMatch("abstain", "insufficient_geometric_support", **metrics)
    if coverage < MIN_REFERENCE_COVERAGE:
        return GeometryMatch("abstain", "concentrated_support", **metrics)
    patch = _projected_patch(matrix, reference, candidate)
    if patch is None:
        return GeometryMatch("abstain", "implausible_projection", **metrics)
    projected, area = patch
    projected_coverage = _area(second[keep]) / area
    metrics["projected_coverage"] = projected_coverage
    if projected_coverage < MIN_PROJECTED_COVERAGE:
        return GeometryMatch("abstain", "concentrated_support", **metrics)
    try:
        inverse = np.linalg.inv(matrix)
    except np.linalg.LinAlgError:
        return GeometryMatch("abstain", "implausible_projection", **metrics)
    forward = cv2.perspectiveTransform(first[None, keep, :], matrix)[0]
    backward = cv2.perspectiveTransform(second[None, keep, :], inverse)[0]
    error = float(np.median(np.linalg.norm(forward - second[keep], axis=1)))
    inverse_error = float(np.median(np.linalg.norm(backward - first[keep], axis=1)))
    metrics["median_error_px"] = error if np.isfinite(error) else None
    metrics["inverse_median_error_px"] = (
        inverse_error if np.isfinite(inverse_error) else None
    )
    if (
        not np.isfinite(error)
        or not np.isfinite(inverse_error)
        or max(error, inverse_error) > MAX_MEDIAN_ERROR_PX
    ):
        return GeometryMatch("abstain", "large_reprojection_error", **metrics)

    metrics["score"] = ratio * min(1.0, inliers / 20) * min(1.0, coverage / 0.3)
    if _alternative_location(reference, candidate, reverse, projected):
        return GeometryMatch("abstain", "ambiguous_feature_location", **metrics)
    return GeometryMatch("matched", "geometrically_supported", **metrics)


def match_geometry(
    reference: GeometryReference, rgb: np.ndarray, bbox
) -> GeometryMatch:
    """Compare a candidate crop with the pre-loss reference; no detector changes."""
    try:
        crop = _crop(rgb, bbox)
    except (ValueError, TypeError):
        return GeometryMatch("abstain", "invalid_candidate")
    try:
        candidate = _describe(crop)
    except ValueError as exc:
        return GeometryMatch("abstain", str(exc))
    return _match(reference.features, candidate)


@dataclass(frozen=True)
class GeometrySelection:
    status: Status
    reason: str
    candidate: dict | None
    matches: tuple[GeometryMatch, ...]


def geometry_candidates(
    rgb, objects, reference: GeometryReference
) -> GeometrySelection:
    """Evaluate every target-class detection; uncertain competitors block selection."""
    if len(objects) > 64:
        raise ValueError("too many detector objects")
    candidates = [obj for obj in objects if obj["label"] == reference.label]
    matches = tuple(match_geometry(reference, rgb, obj["bbox"]) for obj in candidates)
    return _select_geometries(candidates, matches)


def _select_geometries(candidates, matches):
    qualified = [
        index for index, result in enumerate(matches) if result.status == "matched"
    ]
    if len(qualified) != 1:
        reason = "ambiguous_candidates" if qualified else "no_supported_candidate"
        return GeometrySelection("abstain", reason, None, matches)
    index = qualified[0]
    if any(
        result.reason != "insufficient_mutual_matches" or result.tentative_matches >= 5
        for offset, result in enumerate(matches)
        if offset != index
    ):
        return GeometrySelection("abstain", "uncertain_competitor", None, matches)
    return GeometrySelection(
        "matched", "unique_geometric_candidate", candidates[index], matches
    )
