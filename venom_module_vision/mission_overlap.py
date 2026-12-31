"""Cross-check planar correspondences in two static views without exporting a warp."""

from typing import Annotated

import cv2
import numpy as np
from pydantic import Field

from .mission_survey import Pixel
from .sources import Contract, Id

Point = Annotated[
    list[Annotated[float, Field(ge=0)]], Field(min_length=2, max_length=2)
]
# Diagnostic tolerance in each destination image, never a clearance in metres.
_TOLERANCE_PX = 2.0


class Reference(Contract):
    reference_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    anchors: list[Pixel] = Field(min_length=6, max_length=64)


class Landmark(Contract):
    group: Id
    rider: Point
    xiaomi: Point


class PairReview(Contract):
    rider: Reference
    xiaomi: Reference
    landmarks: list[Landmark] = Field(min_length=5, max_length=64)


def _points(spec, name, size):
    points = np.array([getattr(p, name) for p in spec.landmarks])
    if (points >= size).any():
        raise ValueError("outside_image")
    if len(np.unique(points, axis=0)) != len(points):
        raise ValueError("duplicate_landmark")
    return points


def _errors(src, dst, train):
    # Reject underdetermined fits, including four points with three on a line.
    xy = np.column_stack((src, np.ones(len(src))))
    pts = xy[train]
    zeros = np.zeros_like(pts)
    u, v = dst[train].T
    design = np.vstack(
        (
            np.hstack((pts, zeros, -pts * u[:, None])),
            np.hstack((zeros, pts, -pts * v[:, None])),
        )
    )
    if np.linalg.matrix_rank(design) < 8:
        raise ValueError("degenerate_landmarks")
    h, _ = cv2.findHomography(src[train], dst[train], method=0)
    if h is None or not np.isfinite(h).all() or np.linalg.matrix_rank(h) < 3:
        raise ValueError("degenerate_homography")
    mapped = xy @ h.T
    z = mapped[:, 2]
    # The denominator is affine. Its sign must be constant over the entire
    # convex hull, including points excluded from this fit.
    if not ((z > 1e-8).all() or (z < -1e-8).all()):
        raise ValueError("horizon_in_patch")
    return np.linalg.norm(mapped[:, :2] / z[:, None] - dst, axis=1)


def _direction(src, dst, groups):
    # Fit independently per destination, so both least-squares objectives and
    # all reported residuals use the pixel units of that destination.
    fit = _errors(src, dst, np.ones(len(src), dtype=bool))
    held = {}
    for group in sorted(set(groups)):
        train = groups != group
        held[str(group)] = float(_errors(src, dst, train)[~train].max())
    return {
        "fit_max_px": float(fit.max()),
        "held_out_max_px": max(held.values()),
        "held_out_by_group_px": held,
        "hull_area_px2": cv2.contourArea(cv2.convexHull(dst.astype(np.float32))),
    }


def assess_overlap(
    spec: PairReview, rider_size: tuple[int, int], xiaomi_size: tuple[int, int]
) -> dict:
    """Hold out entire physical features, including all their corners."""
    groups = np.array([p.group for p in spec.landmarks])
    if len(set(groups)) < 5:
        raise ValueError("insufficient_independent_features")
    rider = _points(spec, "rider", rider_size)
    xiaomi = _points(spec, "xiaomi", xiaomi_size)
    forward = _direction(rider, xiaomi, groups)
    reverse = _direction(xiaomi, rider, groups)
    return {
        "landmarks": len(groups),
        "groups": len(set(groups)),
        "to_xiaomi": forward,
        "to_rider": reverse,
        "tolerance_px": _TOLERANCE_PX,
        "within_pixel_tolerance": all(
            max(d["fit_max_px"], d["held_out_max_px"]) <= _TOLERANCE_PX
            for d in (forward, reverse)
        ),
    }
