"""Diagnostic comparison of two stable surface masks in Xiaomi image pixels."""

from collections.abc import Iterator

import cv2
import numpy as np

from .mission_overlap import PairReview, assess_overlap

CODES = {
    "unknown": 0,
    "excluded": 1,
    "rider_only_rug": 2,
    "rider_only_floor": 3,
    "xiaomi_only_rug": 4,
    "xiaomi_only_floor": 5,
    "both_rug": 6,
    "both_floor": 7,
    "conflict": 8,
}
# Index by [Rider, Xiaomi], each ordered as no evidence, rug, floor, excluded.
_LOOKUP = np.array(
    [[0, 4, 5, 1], [2, 6, 8, 1], [3, 8, 7, 1], [1, 1, 1, 1]], dtype=np.uint8
)


def _labels(masks, excluded):
    if set(masks) != {"rug", "floor"}:
        raise ValueError("invalid_surface_keys")
    for mask in (excluded, *masks.values()):
        if (
            not isinstance(mask, np.ndarray)
            or mask.ndim != 2
            or mask.dtype != np.bool_
            or not mask.size
            or mask.shape != excluded.shape
        ):
            raise ValueError("invalid_surface_mask")
    if np.any(masks["rug"] & masks["floor"]):
        raise ValueError("ambiguous_surface")
    labels = masks["rug"].astype(np.uint8)
    labels[masks["floor"]] = 2
    labels[excluded] = 3
    return labels


def _hull(shape, points):
    # Test pixel centres against each edge. Rounding a floating vertex to
    # draw a polygon could otherwise include pixels outside the evidence.
    polygon = cv2.convexHull(points.astype(np.float32))[:, 0].astype(float)
    y, x = np.ogrid[: shape[0], : shape[1]]
    inside = np.ones(shape, bool)
    for (x0, y0), (x1, y1) in zip(polygon, np.roll(polygon, -1, axis=0)):
        inside &= (x - x0) * (y1 - y0) <= (y - y0) * (x1 - x0)
    return inside


def _sample(labels, hull, xy):
    # At a subpixel projection the entire enclosing cell must be supported.
    # Snap solver noise in exact integer correspondences before rounding.
    xy = xy.round(7)
    lower = np.floor(xy).astype(np.int64)
    upper = np.ceil(xy).astype(np.int64)
    valid = ((lower >= 0) & (upper < labels.shape[::-1])).all(axis=1)
    lower[~valid] = upper[~valid] = 0
    x0, y0 = lower.T
    x1, y1 = upper.T
    valid &= hull[y0, x0] & hull[y0, x1] & hull[y1, x0] & hull[y1, x1]
    samples = np.stack((labels[y0, x0], labels[y0, x1], labels[y1, x0], labels[y1, x1]))
    return valid, samples.min(axis=0), samples.max(axis=0)


def rider_projections(spec: PairReview, pixels: np.ndarray) -> Iterator[np.ndarray]:
    """Project Xiaomi (x, y) points to Rider, full fit then one omission per group.

    Call assess_overlap first and restrict pixels to the Xiaomi landmark hull.
    Groups are omitted in sorted name order. All distances are image pixels.
    """
    points = np.asarray(pixels, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError("invalid_projection_pixels")
    xy = np.column_stack((points, np.ones(len(points))))
    src = np.array([p.xiaomi for p in spec.landmarks])
    dst = np.array([p.rider for p in spec.landmarks])
    groups = np.array([p.group for p in spec.landmarks])
    for group in [None, *sorted(set(groups))]:
        train = groups != group
        matrix, _ = cv2.findHomography(src[train], dst[train], method=0)
        mapped = xy @ matrix.T
        yield mapped[:, :2] / mapped[:, 2:]


def joint_map(
    spec: PairReview,
    rider: dict[str, np.ndarray],
    xiaomi: dict[str, np.ndarray],
    rider_excluded: np.ndarray,
    xiaomi_excluded: np.ndarray,
) -> tuple[dict, np.ndarray]:
    """Compare candidates only. Even exact agreement cannot confirm free space.

    The output covers the Xiaomi image. Outside the shared landmark hull,
    or where the Rider label changes across fits, the result is unknown.
    Any exclusion inside the shared hull takes precedence over disagreement.
    """
    r = _labels(rider, rider_excluded)
    x = _labels(xiaomi, xiaomi_excluded)
    # This checks all full and held-out fits for rank and horizon crossings.
    review = assess_overlap(spec, r.shape[::-1], x.shape[::-1])
    dst = np.array([p.rider for p in spec.landmarks])
    src = np.array([p.xiaomi for p in spec.landmarks])
    rider_hull = _hull(r.shape, dst)
    rows, cols = np.nonzero(_hull(x.shape, src))
    pixels = np.column_stack((cols, rows))
    common = np.ones(len(rows), bool)
    smallest = np.full(len(rows), 3, np.uint8)
    largest = np.zeros(len(rows), np.uint8)
    shift = np.zeros(len(rows))
    for i, mapped in enumerate(rider_projections(spec, pixels)):
        if i == 0:
            baseline = mapped
        else:
            shift = np.maximum(shift, np.linalg.norm(mapped - baseline, axis=1))
        valid, low, high = _sample(r, rider_hull, mapped)
        common &= valid
        smallest = np.minimum(smallest, low)
        largest = np.maximum(largest, high)

    labels = _LOOKUP[largest, x[rows, cols]]
    unstable = common & (smallest != largest) & (labels != CODES["excluded"])
    labels[unstable | ~common] = CODES["unknown"]
    result = np.zeros(x.shape, np.uint8)
    result[rows, cols] = labels
    counts = np.bincount(result.ravel(), minlength=len(CODES))
    report = {
        "diagnostic_only": True,
        "confirmed_free_pixels": 0,
        "within_pixel_tolerance": review["within_pixel_tolerance"],
        "projection_count": review["groups"] + 1,
        "max_shift_rider_px": float(shift[common].max()) if common.any() else None,
        "common_hull_pixels": int(common.sum()),
        "outside_pixels": int(x.size - common.sum()),
        "unstable_pixels": int(unstable.sum()),
        "codes": CODES.copy(),
        "counts": {key: int(counts[code]) for key, code in CODES.items()},
    }
    return report, result
