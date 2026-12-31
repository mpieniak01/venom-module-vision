"""Audit one static image patch across a burst, with no robot or world coordinates."""

from collections.abc import Iterable
from typing import Annotated

import cv2
import numpy as np
from pydantic import Field

from .mission_alignment import check_alignment
from .mission_surface import surface_masks
from .sources import Contract, Id

Pixel = Annotated[
    list[Annotated[int, Field(ge=0, lt=1920)]], Field(min_length=2, max_length=2)
]
Polygon = Annotated[list[Pixel], Field(min_length=3, max_length=64)]
Segment = Annotated[list[Pixel], Field(min_length=2, max_length=2)]


class Survey(Contract):
    reference_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    anchors: list[Pixel] = Field(min_length=6, max_length=64)
    region: Polygon
    exclude: dict[Id, Polygon] = Field(min_length=1, max_length=64)
    probes: dict[Id, Segment] = Field(min_length=1, max_length=32)


def _inside(points, shape):
    if any(x >= shape[1] or y >= shape[0] for x, y in points):
        raise ValueError("outside_image")


def _polygon(points, shape):
    _inside(points, shape)
    contour = np.array(points, np.int32)
    if not cv2.isContourConvex(contour):
        raise ValueError("expected_convex_polygon")
    return cv2.fillConvexPoly(np.zeros(shape, np.uint8), contour, 1).astype(bool)


def _probes(spec, stable, eligible):
    shape = eligible.shape
    # Pixel-space support only. One class must cover the whole probe.
    result = {}
    distances = {
        label: cv2.distanceTransform(
            (pixels & eligible).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
        )
        for label, pixels in stable.items()
    }
    for name, points in spec.probes.items():
        _inside(points, shape)
        start, end = points
        if start == end:
            raise ValueError("empty_probe")
        line = cv2.line(np.zeros(shape, np.uint8), start, end, 1).astype(bool)
        gap = {
            label: float(distance[line].min()) for label, distance in distances.items()
        }
        result[name] = {
            "outside_or_excluded_px": int((line & ~eligible).sum()),
            "support": next((k for k, v in gap.items() if v > 0), None),
            "min_distance_to_mask_boundary_px": max(gap.values()),
            "missing_px": {k: int((v[line] == 0).sum()) for k, v in distances.items()},
        }
    return result


def survey(spec: Survey, frames: Iterable[np.ndarray]):
    """Intersect per-class evidence across all frames. Reject any failed alignment."""
    stream = iter(frames)
    first = next(stream, None)
    if first is None:
        raise ValueError("insufficient_frames")
    shape = first.shape[:2]
    region = _polygon(spec.region, shape)
    excluded = {name: _polygon(points, shape) for name, points in spec.exclude.items()}
    eligible = region.copy()
    for mask in excluded.values():
        eligible &= ~mask
    stable = surface_masks(first)
    counts = [{k: int(v.sum()) for k, v in stable.items()}]
    alignment = []
    for frame in stream:
        check = check_alignment(first, frame, spec.anchors)
        if not check["aligned"]:
            raise ValueError(f"view_changed:{len(counts) + 1}:{check['reason']}")
        alignment.append(check)
        masks = surface_masks(frame)
        counts.append({k: int(v.sum()) for k, v in masks.items()})
        for key in stable:
            stable[key] &= masks[key]
    if len(counts) < 3:
        raise ValueError("insufficient_frames")
    # Account for the allowed background drift near all mask boundaries.
    kernel = np.ones((5, 5), np.uint8)

    def interior(mask):
        return cv2.erode(
            mask.astype(np.uint8), kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0
        ).astype(bool)

    support = {k: interior(v) for k, v in stable.items()}
    eligible = interior(eligible)
    return {
        "mode": "image_review_only",
        "confirmed_free_pixels": 0,
        "width": shape[1],
        "height": shape[0],
        "frame_pixels": counts,
        "alignment": alignment,
        "intersection_px": {k: int(v.sum()) for k, v in stable.items()},
        "excluded_overlap_px": {
            name: {k: int((v & mask).sum()) for k, v in stable.items()}
            for name, mask in excluded.items()
        },
        "review_px": {k: int((v & eligible).sum()) for k, v in support.items()},
        "probes": _probes(spec, support, eligible),
    }, {k: v & eligible for k, v in support.items()}
