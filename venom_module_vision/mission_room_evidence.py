"""Read-only, independent previews of operator-bound room observations.

The room label is not an occupancy mask. Neither a shared room identifier nor
a validated source supplies a transform between frames or clearance for a robot.
"""

import base64
import math

import cv2
import numpy as np

from .map_catalog import CatalogError, MapCatalog
from .mission_quest_obstacles import quest_mesh
from .room_map_bindings import BindingSnapshot, RoomMapBinding, RoomRef
from .spatial_map import GridLayer, MapDocument, PointsLayer, PolygonLayer

_MAX_PREVIEWS = 12
_MAX_GRID_CELLS = 32768
_MAX_VERTICES = 256


def _route_cells(doc: MapDocument, layer: GridLayer, mask: np.ndarray) -> int | None:
    # Count sampled cells only. Segments may be discontinuous, and interpolating
    # their endpoints could invent visits to rooms in between.
    routes = [
        item
        for item in doc.layers
        if isinstance(item, PointsLayer)
        and item.kind == "points"
        and item.semantic == "route"
        and item.source_id == layer.source_id
        and item.source_revision == layer.source_revision
    ]
    if len(routes) != 1 or routes[0].status == "invalid":
        return None
    samples = np.asarray(routes[0].vertices)
    x, y, z = samples.T
    if not (
        (x >= 0) & (x < layer.width) & (y >= 0) & (y < layer.height) & (z == 0)
    ).all():
        return None
    columns, rows = x.astype(int), y.astype(int)
    return int(np.unique((rows * layer.width + columns)[mask[rows, columns]]).size)


def _zone_code(layer: GridLayer, zone_id: str | None) -> int:
    rooms = layer.metadata.get("rooms")
    if not isinstance(rooms, list) or not zone_id:
        raise ValueError("unknown_map_zone")
    codes = [
        item.get("grid_id")
        for item in rooms
        if isinstance(item, dict) and item.get("id") == zone_id
    ]
    if len(codes) != 1:
        raise ValueError("unknown_map_zone")
    code = codes[0]
    if (
        type(code) is not int
        or not 3 <= code <= 63
        or sum(isinstance(item, dict) and item.get("grid_id") == code for item in rooms)
        != 1
        or layer.legend.get(str(code)) != f"room:{code}"
    ):
        raise ValueError("invalid_room_code")
    return code


def _h40(doc: MapDocument, layer: GridLayer, zone_id: str | None) -> dict:
    if (
        doc.frame.unit != "cell"
        or doc.frame.axes != ["column", "row", "plane_normal"]
        or layer.origin != [0, 0]
        or layer.step != 1
    ):
        raise ValueError("unsupported_frame")
    code = _zone_code(layer, zone_id)
    if not layer.raw_cells_base64:
        raise ValueError("missing_room_labels")
    raw = base64.b64decode(layer.raw_cells_base64, validate=True)
    mask = np.frombuffer(raw, np.uint8).reshape(layer.height, layer.width) == code
    x, y, w, h = cv2.boundingRect(mask.view(np.uint8))
    if not w:
        raise ValueError("empty_room_zone")
    if w * h > _MAX_GRID_CELLS:
        raise ValueError("preview_too_large")
    crop = mask[y : y + h, x : x + w].astype(np.uint8)
    # Four neighbours only. Touching corners do not connect two regions.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(crop, connectivity=4)
    sizes = stats[1:, cv2.CC_STAT_AREA]
    primary = int(sizes.argmax())
    cells = int(sizes.sum())
    pixels = np.where(labels == primary + 1, b"o", np.where(crop, b"+", b"?"))
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    interior = cv2.erode(crop, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    occupancy = np.asarray(layer.cells, dtype=np.int8).reshape(mask.shape)
    occupied = (occupancy[y : y + h, x : x + w] == 1) & crop.astype(bool)
    return {
        "occupied": [
            row.tobytes().decode("ascii") for row in np.where(occupied, b"#", b"?")
        ],
        "grid": [row.tobytes().decode("ascii") for row in pixels],
        "origin": [x, y],
        "cells": cells,
        "components": count - 1,
        "largest_cells": int(sizes[primary]),
        "boundary_cells": cells - int(interior.sum()),
        "coverage_ratio": cells / (w * h),
        "unknown_cells": int(np.count_nonzero(occupancy[mask] == -1)),
        "route_cells": _route_cells(doc, layer, mask),
    }


def _side(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _intersect(a, b, c, d):
    for axis in (0, 1):
        if max(min(a[axis], b[axis]), min(c[axis], d[axis])) > min(
            max(a[axis], b[axis]), max(c[axis], d[axis])
        ):
            return False
    return _side(a, b, c) * _side(a, b, d) <= 0 and _side(c, d, a) * _side(c, d, b) <= 0


def _quest(doc: MapDocument, layer: PolygonLayer, zone_id: str | None) -> dict:
    if zone_id is not None:
        raise ValueError("unknown_map_zone")
    if (
        doc.frame.unit != "m"
        or doc.frame.axes != ["right", "up", "back"]
        or doc.frame.handedness != "right"
    ):
        raise ValueError("unsupported_frame")
    if len(layer.vertices) > _MAX_VERTICES:
        raise ValueError("preview_too_large")
    if np.ptp([p[1] for p in layer.vertices]) > 0.01:
        raise ValueError("nonplanar_floor")
    points = [[x, z] for x, _, z in layer.vertices]
    if points[0] == points[-1]:
        points.pop()
    edges = list(zip(points, points[1:] + points[:1]))
    for i, (a, b) in enumerate(edges):
        if a == b:
            raise ValueError("invalid_floor_outline")
        for j in range(i + 2, len(edges)):
            if i == 0 and j == len(edges) - 1:
                continue
            if _intersect(a, b, *edges[j]):
                raise ValueError("invalid_floor_outline")
    area = abs(math.fsum(_side(points[0], a, b) for a, b in edges)) / 2
    if area <= 1e-8:
        raise ValueError("invalid_floor_outline")
    return {
        **quest_mesh(doc, layer),
        "outline": points,
        "area_m2": area,
        "perimeter_m": math.fsum(math.dist(a, b) for a, b in edges),
    }


def _preview(doc: MapDocument, binding: RoomMapBinding, result: dict) -> dict:
    result.update(map_status=doc.status, frame_id=doc.frame.id)
    if doc.status == "invalid":
        raise ValueError("invalid_map")
    candidates = [
        layer
        for layer in doc.layers
        if binding.zone_layer_id == layer.layer_id
        or (
            binding.zone_layer_id is None
            and isinstance(layer, PolygonLayer)
            and layer.semantic == "floor"
            and layer.source_id == "quest"
        )
    ]
    if len(candidates) != 1:
        raise ValueError("ambiguous_layer" if candidates else "unknown_map_zone")
    layer = candidates[0]
    result.update(layer_id=layer.layer_id, layer_status=layer.status)
    if layer.status == "invalid":
        raise ValueError("invalid_layer")
    if isinstance(layer, GridLayer) and layer.metadata.get("adapter") == "xiaomi.h40":
        result["kind"] = "h40"
        return _h40(doc, layer, binding.zone_id)
    if (
        isinstance(layer, PolygonLayer)
        and layer.semantic == "floor"
        and layer.source_id == "quest"
    ):
        result["kind"] = "quest"
        return _quest(doc, layer, binding.zone_id)
    raise ValueError("unsupported_layer")


def _source(
    maps: MapCatalog, snapshot: BindingSnapshot, binding: RoomMapBinding
) -> dict:
    ref = binding.map
    result = {
        **ref.model_dump(),
        "zone_layer_id": binding.zone_layer_id,
        "zone_id": binding.zone_id,
        "trusted": False,
        "status": "rejected",
        "kind": "unknown",
        "map_status": None,
        "layer_status": None,
        "frame_id": None,
        "layer_id": None,
    }
    # Include assignments to other rooms when checking for ambiguous ownership.
    zones = [
        (b.zone_layer_id, b.zone_id)
        for b in snapshot.bindings
        if b.map.map_id == ref.map_id and b.map.revision == ref.revision
    ]
    if len(set(zones)) != len(zones) or (len(zones) > 1 and (None, None) in zones):
        return {**result, "reason": "ambiguous_map_binding"}
    try:
        # MapCatalog.get validates the stored digest and layer references.
        record = maps.get(ref.map_id, ref.revision)
    except (CatalogError, OSError):
        return {**result, "reason": "map_unavailable"}
    if record.reference() != ref:
        return {**result, "reason": "invalid_map_reference"}
    try:
        details = _preview(record.document, binding, result)
    except ValueError as exc:
        return {**result, "reason": str(exc)}
    pending = "pending" in (result["map_status"], result["layer_status"])
    return {
        **result,
        **details,
        "status": "preview",
        "reason": "pending_map" if pending else "independent_frame",
    }


def room_evidence(maps: MapCatalog, snapshot: BindingSnapshot, room: RoomRef) -> dict:
    """Preview only the explicitly bound revisions, never the active map."""
    selected = [binding for binding in snapshot.bindings if binding.room == room]
    return {
        "room": room.model_dump(),
        "binding_revision": snapshot.revision,
        "fusion_allowed": False,
        "traversability_confirmed": False,
        "truncated": len(selected) > _MAX_PREVIEWS,
        "sources": [_source(maps, snapshot, b) for b in selected[:_MAX_PREVIEWS]],
    }
