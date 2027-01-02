"""Conservative horizontal occupancy in an exact, qualified shared frame."""

from base64 import b64encode
from dataclasses import dataclass

import cv2
import numpy as np

from .mission_quest_obstacles import quest_obstacles
from .mission_room_evidence import _quest
from .room_context import RoomContext, RoomSource
from .spatial_map import GridLayer

MAX_SIDE = 256
MIN_CELL_M = 0.05


@dataclass
class Evidence:
    cells: np.ndarray
    origin: np.ndarray
    step: float
    layer_ids: list[str]
    rotation: np.ndarray
    translation: np.ndarray
    minimum: np.ndarray
    maximum: np.ndarray
    error: float

    def bounds(self):
        corners = np.array(
            [
                [x, y]
                for x in (self.minimum[0], self.maximum[0])
                for y in (self.minimum[1], self.maximum[1])
            ]
        )
        transformed = corners @ self.rotation.T + self.translation
        return transformed.min(axis=0), transformed.max(axis=0)


def _dimensions(low, high):
    extent = high - low
    step = max(MIN_CELL_M, float(extent.max()) / MAX_SIDE)
    dimensions = np.clip(np.ceil(extent / step - 1e-10), 1, MAX_SIDE).astype(int)
    return step, int(dimensions[0]), int(dimensions[1])


def _native_grid(source, layer):
    if isinstance(layer, GridLayer):
        return (
            np.asarray(layer.cells, dtype=np.int8).reshape(layer.height, layer.width),
            np.asarray(layer.origin) - layer.step / 2,
            layer.step,
            [layer.layer_id],
        )
    # Mesh intersections supply occupied evidence only. A floor polygon alone
    # does not verify clearance. Clip the provisional mesh band to this room.
    meshes = source.validated_meshes(layer)
    doc = source.record.document.model_copy(update={"layers": [layer, *meshes]})
    raw = _quest(doc, layer, None)
    if not raw.get("_mesh"):
        return None
    polygon = np.asarray(raw["outline"], np.float32)
    low, high = polygon.min(axis=0), polygon.max(axis=0)
    step, width, height = _dimensions(low, high)
    mask = quest_obstacles(raw, low + step / 2, step, width, height)
    for row, col in zip(*np.nonzero(mask), strict=True):
        point = low + (np.array([col, row]) + 0.5) * step
        if cv2.pointPolygonTest(
            polygon, tuple(map(float, point)), True
        ) < -step / np.sqrt(2):
            mask[row, col] = False
    # Native Quest right/up/back -> horizontal right/forward.
    cells = np.where(mask[::-1], 1, -1).astype(np.int8)
    origin = np.array([low[0], -(low[1] + height * step)])
    layer_ids = [layer.layer_id, *(mesh.layer_id for mesh in meshes)]
    return cells, origin, step, layer_ids


def _evidence(context: RoomContext, source: RoomSource):
    member = source.member
    rotation, translation, error = np.eye(2), np.zeros(2), 0.0
    qualification = None
    if member and member.status == "registered":
        item = context.registrations.get(member.registration_id)
        if (
            item is None
            or item.sha256 != member.registration_sha256
            or item.record.status != "registered"
        ):
            return []
        result = item.record.result
        qualification = item.record.submission.qualification
        if (
            qualification is None
            or result.method != "se2"
            or result.rotation is None
            or result.translation_m is None
        ):
            return []
        rotation, translation = (
            np.asarray(result.rotation),
            np.asarray(result.translation_m),
        )
        error = qualification.error_bound_m
    outputs = []
    for layer in source.eligible_layers():
        try:
            native = _native_grid(source, layer)
        except ValueError:
            continue
        if native is None:
            continue
        cells, origin, step, layer_ids = native
        minimum = origin
        maximum = origin + np.asarray(cells.shape[::-1]) * step
        if qualification:
            minimum = np.maximum(minimum, qualification.minimum_xy_m)
            maximum = np.minimum(maximum, qualification.maximum_xy_m)
        if np.any(minimum >= maximum) or not np.any(cells >= 0):
            continue
        outputs.append(
            Evidence(
                cells,
                origin,
                step,
                layer_ids,
                rotation,
                translation,
                minimum,
                maximum,
                error,
            )
        )
    return outputs


def _sum_rect(mask, lo, hi):
    integral = np.pad(
        mask.cumsum(axis=0, dtype=np.int32).cumsum(axis=1, dtype=np.int32),
        ((1, 0), (1, 0)),
    )
    x0, y0 = lo.T
    x1, y1 = hi.T
    return integral[y1, x1] - integral[y0, x1] - integral[y1, x0] + integral[y0, x0]


def _sample(item, centers, step):
    # Inverse transform the full output-cell envelope, inflated by the measured
    # registration error. Free requires full coverage by exclusively free cells.
    # An AABB overestimates rotated overlap, which can only reduce clearance.
    native = (centers - item.translation) @ item.rotation
    half = step / 2 * np.abs(item.rotation).sum(axis=0) + item.error
    low, high = native - half, native + half
    inside = ((low >= item.minimum - 1e-10) & (high <= item.maximum + 1e-10)).all(
        axis=1
    )
    # Occupied evidence must survive partially covered output cells, too.
    # Otherwise a second source could label a boundary obstacle free.
    low = np.maximum(low, item.minimum)
    high = np.minimum(high, item.maximum)
    overlaps = (high > low).all(axis=1)
    dimensions = np.asarray(item.cells.shape[::-1])
    lo = np.clip(
        np.floor((low - item.origin) / item.step + 1e-10), 0, dimensions
    ).astype(int)
    hi = np.clip(
        np.ceil((high - item.origin) / item.step - 1e-10), 0, dimensions
    ).astype(int)
    count = (hi - lo).prod(axis=1)
    occupied = overlaps & (_sum_rect(item.cells == 1, lo, hi) > 0)
    free = inside & (count > 0) & (_sum_rect(item.cells == 0, lo, hi) == count)
    return free, occupied


def build_room_occupancy(context: RoomContext) -> dict:
    payload = context.payload
    response = {
        "context_revision": payload["context_revision"],
        "shared_space_ref": payload["shared_space_ref"],
        "status": payload["shared_space_status"],
        "grid": None,
        "sources": [],
        "reason": None,
    }
    if payload["readiness"].get("basis") == "room_model_estimate":
        model = payload["reference_layout"]["robot_model"]
        response["grid"] = model["planning_grid"]
        response["sources"] = [
            {"reference": model[key], "status": "included"} for key in ("target", "h40")
        ] + [{"reference": model["group_model"]["map_ref"], "status": "included"}]
        return response
    evidence = []
    for source in context.sources:
        layers = _evidence(context, source)
        status = (
            "included"
            if layers
            else (
                "no_evidence"
                if source.registration_status in {"reference", "registered"}
                else "excluded"
            )
        )
        reason = {
            "included": "qualified_geometry",
            "no_evidence": "supported_occupancy_missing",
            "excluded": "source_registration_unqualified",
        }[status]
        response["sources"].append(
            {
                "reference": source.record.reference().model_dump(mode="json"),
                "registration_status": source.registration_status,
                "status": status,
                "reason": reason,
                "layer_ids": sorted(
                    {layer_id for item in layers for layer_id in item.layer_ids}
                ),
                "registration_id": source.member.registration_id
                if source.member
                else None,
                "zone_layer_id": source.binding.zone_layer_id
                if source.binding
                else None,
                "zone_id": source.binding.zone_id if source.binding else None,
            }
        )
        if layers:
            evidence.append((len(response["sources"]) - 1, layers))
    if not evidence:
        response["reason"] = "qualified_occupancy_missing"
        if context.selected_space:
            response["status"] = "unavailable"
        return response
    bounds = [item.bounds() for _, layers in evidence for item in layers]
    origin = np.min([low for low, _ in bounds], axis=0)
    step, width, height = _dimensions(
        origin, np.max([high for _, high in bounds], axis=0)
    )
    rows, cols = np.indices((height, width))
    centers = origin + (np.column_stack((cols.ravel(), rows.ravel())) + 0.5) * step
    free_count = np.zeros(len(centers), np.int32)
    occupied_count = np.zeros(len(centers), np.int32)
    for source_index, layers in evidence:
        free = np.zeros(len(centers), bool)
        occupied = np.zeros(len(centers), bool)
        for item in layers:
            empty, blocked = _sample(item, centers, step)
            free |= empty
            occupied |= blocked
        free_count += free
        occupied_count += occupied
        # Row-major bit masks are bounded and permit checking the exact source
        # (or room zone) contributing to any cell without another catalogue read.
        response["sources"][source_index]["free_mask_base64"] = b64encode(
            np.packbits(free, bitorder="little").tobytes()
        ).decode("ascii")
        response["sources"][source_index]["occupied_mask_base64"] = b64encode(
            np.packbits(occupied, bitorder="little").tobytes()
        ).decode("ascii")
    cells = np.where(
        occupied_count, np.where(free_count, 2, 1), np.where(free_count, 0, -1)
    )
    response["grid"] = {
        "origin_xy_m": origin.tolist(),
        "cell_m": step,
        "width": width,
        "height": height,
        "cells": cells.tolist(),
        "legend": {"-1": "unknown", "0": "free", "1": "occupied", "2": "conflict"},
        "evidence_free": free_count.tolist(),
        "evidence_occupied": occupied_count.tolist(),
    }
    if np.any(cells == 2):
        response["status"] = "conflict"
        response["reason"] = "source_occupancy_disagreement"
    return response
