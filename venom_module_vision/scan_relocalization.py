"""Independent replay of Quest's gravity-preserving scene alignment evidence.

This verifies a unique native scene correspondence for directional accounting.
It does not establish a physically measured room reference or optical quality.
"""

from dataclasses import dataclass
from math import atan2, cos, radians, sin

import numpy as np

from .scan_bundle import BundleView
from .scan_sessions import ScanStore
from .spatial_map import MAX_MAP_BYTES, decode_map

MAX_POLYGONS = 48
MAX_ERROR = 0.075
MAX_RMS = 0.04


@dataclass(frozen=True)
class ScenePolygon:
    semantic: str
    anchor: str
    points: np.ndarray


@dataclass(frozen=True)
class SceneFit:
    yaw: float
    translation: np.ndarray
    matched: int
    error: float
    rms: float

    @property
    def rotation(self):
        c, s = cos(self.yaw), sin(self.yaw)
        return np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])


def read_polygons(view: BundleView, store: ScanStore):
    scene = next(item for item in view.artifacts if item.modality == "scene")
    if not scene.verified or scene.size_bytes > MAX_MAP_BYTES:
        raise ValueError("capture_scene_unavailable")
    document = decode_map(
        store.read_bundle_artifact(view.capture_id, scene.artifact_id)
    )
    metadata = view.manifest.metadata
    if (
        document.frame.id != metadata.get("tracking_frame_id")
        or document.frame.axes != ["right", "up", "back"]
        or document.frame.unit != "m"
        or document.frame.handedness != "right"
    ):
        raise ValueError("capture_scene_basis_mismatch")
    reference = metadata.get("scene_reference")
    anchor_ids = (
        reference.get("anchor_by_layer", {}) if isinstance(reference, dict) else {}
    )
    if not isinstance(anchor_ids, dict):
        raise TypeError("capture_scene_anchor_mismatch")
    polygons = []
    for layer in document.layers:
        if layer.kind != "polygon" or layer.semantic not in (
            "floor",
            "ceiling",
            "wall",
            "wall_face",
            "wallface",
            "doorframe",
            "windowframe",
        ):
            continue
        if not 3 <= len(layer.vertices) <= 64:
            continue
        semantic = (
            "wallface" if layer.semantic in ("wall", "wall_face") else layer.semantic
        )
        anchor = anchor_ids.get(layer.layer_id, "")
        if not isinstance(anchor, str):
            raise TypeError("capture_scene_anchor_mismatch")
        points = np.asarray(layer.vertices, dtype=float)
        if not np.all(np.isfinite(points)) or np.max(np.abs(points)) > 10000:
            raise ValueError("capture_scene_vertex_invalid")
        polygons.append(ScenePolygon(semantic, anchor, points))
    if len(polygons) > MAX_POLYGONS:
        raise ValueError("capture_scene_polygon_capacity")
    return polygons


def _floor(polygons):
    floors = [polygon for polygon in polygons if polygon.semantic == "floor"]
    return floors[0].points if len(floors) == 1 else None


def _polygon_error(points, source, target):
    if (
        source.semantic != target.semantic
        or len(source.points) != len(target.points)
        or (source.anchor and target.anchor and source.anchor != target.anchor)
    ):
        return float("inf")
    distances = np.linalg.norm(points[:, None] - target.points[None, :], axis=2)
    return max(
        float(np.max(distances.min(axis=0))), float(np.max(distances.min(axis=1)))
    )


def _check_fit(rotation, translation, source, target):
    unused = list(target)
    errors = []
    for polygon in source:
        points = polygon.points @ rotation.T + translation
        error, index = min(
            (_polygon_error(points, polygon, candidate), i)
            for i, candidate in enumerate(unused)
        )
        if error > MAX_ERROR:
            return None
        errors.append(error)
        unused.pop(index)
    rms = float(np.sqrt(np.mean(np.square(errors))))
    if rms > MAX_RMS:
        return None
    return max(errors), rms


def unique_fit(source, target):
    """Use floor edge candidates and independently compare remaining polygons."""
    if (
        len(source) != len(target)
        or sum(item.semantic == "wallface" for item in source) < 3
    ):
        return None
    floor_a, floor_b = _floor(source), _floor(target)
    if floor_a is None or floor_b is None or len(floor_a) != len(floor_b):
        return None
    n = len(floor_a)
    edges = np.roll(floor_a, -1, axis=0) - floor_a
    lengths = np.linalg.norm(edges, axis=1)
    edge = int(np.argmax(lengths))
    if lengths[edge] < 0.5:
        return None
    original = atan2(edges[edge, 2], edges[edge, 0])
    ordered = np.roll(floor_a, -edge, axis=0)
    fits = []
    for start in range(n):
        for step in (1, -1):
            other = floor_b[(start + np.arange(n) * step) % n]
            direction = other[1] - other[0]
            if abs(np.linalg.norm(direction) - lengths[edge]) > MAX_ERROR:
                continue
            yaw = atan2(direction[2], direction[0]) - original
            c, s = cos(yaw), sin(yaw)
            matrix = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
            translation = (other - ordered @ matrix.T).mean(axis=0)
            errors = _check_fit(matrix, translation, source, target)
            if errors is None:
                continue
            fit = SceneFit(yaw, translation, len(source), *errors)
            matches = [
                i
                for i, existing in enumerate(fits)
                if abs(atan2(sin(existing.yaw - yaw), cos(existing.yaw - yaw)))
                < radians(2)
                and np.linalg.norm(existing.translation - translation) < 0.08
            ]
            if not matches:
                fits.append(fit)
            elif fit.rms < fits[matches[0]].rms:
                fits[matches[0]] = fit
    return fits[0] if len(fits) == 1 else None


def verify_fit(source, target, alignment):
    """Replay the fit rather than trusting a producer's qualified flag."""
    result = unique_fit(source, target)
    if result is None:
        return None
    try:
        yaw = radians(float(alignment["yaw_deg"]))
        translation = np.asarray(alignment["translation_m"], dtype=float)
        if (
            translation.shape != (3,)
            or not np.all(np.isfinite(translation))
            or not np.isfinite(yaw)
        ):
            return None
        error, rms = float(alignment["max_error_m"]), float(alignment["rms_error_m"])
        if (
            not np.isfinite(error)
            or not np.isfinite(rms)
            or error < 0
            or rms < 0
            or abs(atan2(sin(result.yaw - yaw), cos(result.yaw - yaw))) > radians(0.5)
            or np.linalg.norm(result.translation - translation) > 0.02
            or type(alignment["matched_polygons"]) is not int
            or alignment["matched_polygons"] != result.matched
            or abs(error - result.error) > 0.005
            or abs(rms - result.rms) > 0.005
        ):
            return None
    except (ValueError, KeyError, TypeError, OverflowError):
        return None
    return result


def plausible_native(polygons, positions):
    floor = _floor(polygons)
    if floor is None or len(positions) < 5:
        return False
    inside = 0
    for x, y, z in positions:
        if not 0.15 <= y - floor[0, 1] <= 3:
            continue
        crossing = False
        for a, b in zip(floor, np.roll(floor, 1, axis=0), strict=True):
            if (a[2] > z) != (b[2] > z) and x < (b[0] - a[0]) * (z - a[2]) / (
                b[2] - a[2]
            ) + a[0]:
                crossing = not crossing
        inside += int(crossing)
    return inside >= 0.9 * len(positions)
