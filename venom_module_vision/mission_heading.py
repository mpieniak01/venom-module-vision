"""Image-plane direction of Rider's centre column, never a body yaw or pose."""

from math import atan2, degrees

import cv2
import numpy as np

from .mission_overlap import PairReview, assess_overlap


def _edges(points):
    hull = cv2.convexHull(points.astype(np.float32), clockwise=False)[:, 0]
    vertices = np.column_stack((hull, np.ones(len(hull))))
    # Inward-facing half planes in homogeneous pixel coordinates.
    return np.cross(vertices, np.roll(vertices, -1, axis=0))


def _fit(rider, xiaomi, x):
    # assess_overlap already checked rank and a constant denominator sign
    # over the full Rider hull, including any omitted features.
    h, _ = cv2.findHomography(rider, xiaomi, method=0)
    if h[2] @ [*rider[0], 1] < 0:
        h = -h
    # Both the original and the projected segment must stay in the
    # corresponding training hulls. Each constraint is linear in Rider y.
    edges = np.vstack((_edges(rider), _edges(xiaomi) @ h))
    lower, upper = -np.inf, np.inf
    for a, b, c in edges:
        offset = a * x + c
        if b > 0:
            lower = max(lower, -offset / b)
        elif b < 0:
            upper = min(upper, -offset / b)
        elif offset < 0:
            return h, np.inf, -np.inf
    return h, lower, upper


def _project(h, segment):
    points = segment @ h.T
    result = points[:, :2] / points[:, 2, None]
    dx, dy = result[1] - result[0]
    angle = degrees(atan2(dy, dx)) % 360.0
    # Tiny negative angles may round to exactly 360 in floating point.
    return result, 0.0 if angle == 360.0 else angle


def _length(segment):
    return float(np.linalg.norm(segment[1] - segment[0]))


def estimate_heading(
    spec: PairReview, rider_size: tuple[int, int], xiaomi_size: tuple[int, int]
) -> dict:
    """Map bottom-to-top on an upright Rider centre column into Xiaomi.

    Assumes a planar patch and centred principal point. Angles increase
    clockwise from image right (+x), with +y down. The spread is sensitivity
    to omitted features, not an absolute error bound or physical yaw.
    """
    overlap = assess_overlap(spec, rider_size, xiaomi_size)
    reasons = [] if overlap["within_pixel_tolerance"] else ["overlap_rejected"]
    report = {
        "diagnostic_only": True,
        "frame": "xiaomi_image_clockwise_from_right",
        "within_pixel_tolerance": overlap["within_pixel_tolerance"],
        "rejection_reasons": reasons,
        "rider_segment_px": None,
        "xiaomi_segment_px": None,
        "heading_deg": None,
        "held_out_by_group_deg": {},
        "spread_deg": None,
        "max_deviation_deg": None,
        "extrapolated_groups": [],
    }
    rider = np.array([p.rider for p in spec.landmarks])
    xiaomi = np.array([p.xiaomi for p in spec.landmarks])
    groups = np.array([p.group for p in spec.landmarks])
    x = (rider_size[0] - 1) / 2
    h, low, high = _fit(rider, xiaomi, x)
    if high <= low:
        reasons.append("center_column_outside_support")
        return report

    folds = {
        str(g): _fit(rider[groups != g], xiaomi[groups != g], x)
        for g in sorted(set(groups))
    }
    # Use one identical segment for every fit. If their supports do not
    # overlap, retain only a rejected diagnostic over the full fit's support.
    top = max(low, *(lo for _, lo, _ in folds.values()))
    bottom = min(high, *(hi for _, _, hi in folds.values()))
    if bottom <= top:
        top, bottom = low, high
    segment = np.array([[x, bottom, 1], [x, top, 1]])
    mapped, heading = _project(h, segment)
    shortest = min(_length(segment), _length(mapped))
    held = {}
    extrapolated = []
    for group, (matrix, lo, hi) in folds.items():
        if top < lo - 1e-6 or bottom > hi + 1e-6:
            extrapolated.append(group)
        projection, held[group] = _project(matrix, segment)
        shortest = min(shortest, _length(projection))

    if extrapolated:
        reasons.append("extrapolation")
    # Endpoint uncertainty discs of radius tolerance must not overlap.
    if shortest <= 2 * overlap["tolerance_px"]:
        reasons.append("short_segment")
    angles = np.sort([heading, *held.values()])
    # Width of the shortest arc containing all fits, including across 0°.
    spread = 360 - np.diff(angles, append=angles[0] + 360).max()
    report.update(
        rider_segment_px=segment[:, :2].tolist(),
        xiaomi_segment_px=mapped.tolist(),
        heading_deg=heading,
        held_out_by_group_deg=held,
        spread_deg=max(0.0, float(spread)),
        max_deviation_deg=float(np.abs((angles - heading + 180) % 360 - 180).max()),
        extrapolated_groups=extrapolated,
    )
    return report
