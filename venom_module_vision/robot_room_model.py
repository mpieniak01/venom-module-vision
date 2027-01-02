"""Derive compact obstacle evidence and an offline planning map from saved geometry."""

import json
from hashlib import sha256
from math import atan2, cos, floor, pi, sin, sqrt
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np

from .mission_quest_obstacles import _BAND, quest_obstacles
from .spatial_map import MAX_MAP_BYTES

CELL_M = 0.05
MAX_ROBOT_MODEL_BYTES = 2 * MAX_MAP_BYTES


def _polygon_mask(points, centers, margin=0.0):
    polygon = np.asarray(points, dtype=np.float32)
    return np.array(
        [
            cv2.pointPolygonTest(polygon, tuple(point), True) >= margin
            for point in centers
        ]
    )


def _planning_grid(grid, landmarks, furniture):
    """Estimate traversability from the room and preserve uncertain depth evidence."""
    width, height, step = grid["width"], grid["height"], grid["cell_m"]
    rows, cols = np.indices((height, width))
    centers = (
        np.asarray(grid["origin_xy_m"])
        + (np.column_stack((cols.ravel(), rows.ravel())) + 0.5) * step
    )
    half_diagonal = step / sqrt(2)
    floor = _polygon_mask(landmarks["floor"], centers, half_diagonal)
    occupied = np.zeros(len(centers), dtype=bool)
    for item in landmarks["furniture"] + furniture:
        occupied |= _polygon_mask(item["points"], centers, -half_diagonal)
    h40 = np.zeros(len(centers), dtype=bool)
    # H40 contours describe the same room label, including holes.
    for contour in landmarks["h40_contours"]:
        h40 ^= _polygon_mask(contour, centers)
    rug = _polygon_mask(landmarks["rug_visible_area"], centers)
    evidence = np.asarray(
        [list(row) for row in grid["evidence"]], dtype=np.uint8
    ).ravel()
    occupied |= (evidence & 3) != 0
    # Diagnostic-only hits are retained as uncertainty unless corroborated by
    # the H40 room contour or the photographed rug. This is an offline estimate.
    free = floor & ~occupied & ((evidence == 0) | h40 | rug)
    cells = np.where(occupied, 1, np.where(free, 0, -1))
    return {
        **{key: grid[key] for key in ("origin_xy_m", "cell_m", "width", "height")},
        "cells": cells.tolist(),
        "legend": {
            "-1": "unknown",
            "0": "estimated_free",
            "1": "occupied",
            "2": "conflict",
        },
        "estimated_free_cells": int(free.sum()),
        "occupied_cells": int(occupied.sum()),
        "unknown_cells": int((cells == -1).sum()),
    }


def _floor(document):
    floors = [layer for layer in document["layers"] if layer.get("semantic") == "floor"]
    if len(floors) != 1:
        raise ValueError("ambiguous_floor")
    return min(point[1] for point in floors[0]["vertices"])


def _raster(document, layer, rotation, translation, origin, width, height):
    """Use each scan's own floor height and the shared horizontal frame."""
    vertices = np.asarray(layer["vertices"], dtype=float)
    faces = np.asarray(layer["triangles"], dtype=int)
    vertices[:, 1] -= _floor(document)
    vertices = vertices @ rotation.T + translation
    heights = vertices[faces, 1]
    eligible = (heights.min(axis=1) <= _BAND[1]) & (heights.max(axis=1) >= _BAND[0])
    candidates = faces[eligible]
    mask = np.zeros((height, width), dtype=bool)
    # Bound temporary intersection work even for overlapping depth observations.
    for start in range(0, len(candidates), 1024):
        mesh = {
            "_mesh": {
                "floor_y": 0.0,
                "surfaces": [(vertices, candidates[start : start + 1024])],
            }
        }
        mask |= quest_obstacles(mesh, origin, CELL_M, width, height)
    return mask[::-1], {
        "layer_id": layer["layer_id"],
        "triangles": len(faces),
        "band_candidates": len(candidates),
        "occupied_cells": int(mask.sum()),
    }


def derive_robot_model(layout, supplement, target, group):
    """Keep possible obstacles, unknown clearance, landmarks and provenance."""
    start, end = layout["cabinet_front"]
    angle = atan2(start[0] - end[0], end[1] - start[1])
    angle -= floor(angle / pi + 0.5) * pi
    c, s = cos(angle), sin(angle)
    horizontal = np.array([[c, s], [-s, c]])
    yaw = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])

    def align(points):
        return (np.asarray(points) @ horizontal.T).tolist()

    points = np.asarray(align(layout["floor"] + supplement["floor"]), dtype=float)
    low = np.floor(points.min(axis=0) / CELL_M) * CELL_M
    high = np.ceil(points.max(axis=0) / CELL_M) * CELL_M
    width, height = np.rint((high - low) / CELL_M).astype(int)
    if not (0 < width <= 256 and 0 < height <= 256):
        raise ValueError("room_grid_too_large")
    # Native mesh horizontal coordinates are right/back, output right/forward.
    origin = [low[0] + CELL_M / 2, -high[1] + CELL_M / 2]
    rotation = np.asarray(supplement["transform"]["rotation"], dtype=float)
    translation = np.asarray(supplement["transform"]["translation_m"], dtype=float)
    translation[1] = 0.0
    evidence = np.zeros((height, width), dtype=np.uint8)
    sources = []
    surfaces = []
    for document, transform, offset, bit in (
        (target, yaw, np.zeros(3), 1),
        (group, yaw @ rotation, yaw @ translation, 2),
    ):
        for layer in document["layers"]:
            if layer["kind"] == "polygon" and layer["status"] != "invalid":
                vertices = np.asarray(layer["vertices"], dtype=float)
                vertices[:, 1] -= _floor(document)
                vertices = vertices @ transform.T + offset
                surfaces.append(
                    {
                        "layer_id": layer["layer_id"],
                        "source": "native_quest" if bit == 1 else "group_scene",
                        "semantic": layer.get("semantic"),
                        "vertices_right_up_back_m": vertices.tolist(),
                    }
                )
            if layer["kind"] != "mesh" or layer["status"] == "invalid":
                continue
            flag = 4 if layer.get("semantic") == "diagnostic_sensor_depth" else bit
            mask, stats = _raster(
                document, layer, transform, offset, origin, width, height
            )
            evidence[mask] |= flag
            sources.append(
                {
                    **stats,
                    "evidence_bit": flag,
                    "map_id": document["map_id"],
                    "revision": document["revision"],
                }
            )
    model = {
        "schema_version": 2,
        "status": "estimated",
        "navigation_qualified": False,
        "room": layout["room"],
        "target": layout["quest"],
        "h40": layout["h40"],
        "group_model": supplement["group_model"],
        "target_to_grid_rotation": horizontal.tolist(),
        "registration_fit": supplement["fit"],
        "grid": {
            "origin_xy_m": low.tolist(),
            "cell_m": CELL_M,
            "width": int(width),
            "height": int(height),
            "band_m": list(_BAND),
            "evidence": ["".join(str(int(cell)) for cell in row) for row in evidence],
            "legend": {
                "0": "unknown",
                "1": "native_quest",
                "2": "group_scene",
                "4": "diagnostic_depth",
            },
            "occupied_candidate_cells": int(np.count_nonzero(evidence)),
            "unknown_cells": int(np.count_nonzero(evidence == 0)),
        },
        "sources": sources,
        "architectural_surfaces": surfaces,
        "landmarks": {
            "floor": align(layout["floor"]),
            "rug_visible_area": align(layout["rug_visible_area"]),
            "cabinet_front": align(layout["cabinet_front"]),
            "furniture": [
                {**item, "points": align(item["points"])}
                for item in layout["furniture"]
            ],
            **{
                key: [align(points) for points in layout[key]]
                for key in ("h40_contours", "rug_edges", "rug_pattern")
            },
            "rider_reference": align(
                [layout["rider"]["position"], layout["rider"]["heading_point"]]
            ),
        },
        "supplemental_furniture": [
            {**item, "points": align(item["points"])}
            for item in supplement["furniture"]
        ],
        "limitations": [
            "estimated_registration",
            "no_verified_free_cells",
            "diagnostic_depth_overlaps",
            "robot_specific_clearance_not_qualified",
        ],
    }
    model["planning_grid"] = _planning_grid(
        model["grid"], model["landmarks"], model["supplemental_furniture"]
    )
    # G is the shared staging point declared by the operator. Its coordinates
    # and heading are taken from the saved rug/cabinet reference, not live pose.
    position, heading = model["landmarks"]["rider_reference"]
    model["fixed_start"] = {
        "point_id": "G",
        "position_xy_m": position,
        "heading_point_xy_m": heading,
    }
    return model


def build_saved_model(state: Path):
    layout_bytes = (state / "room-reference-layout.json").read_bytes()
    supplement_bytes = (state / "room-quest-supplement.json").read_bytes()
    layout = json.loads(layout_bytes)
    supplement = json.loads(supplement_bytes)
    group = supplement["group_model"]
    folder = (
        state
        / "capture-reconstructions"
        / "operations"
        / supplement["operation_id"]
        / group["group_id"]
        / group["result_id"]
    )
    original = (
        state
        / "spatial-maps"
        / "versions"
        / layout["quest"]["map_id"]
        / (layout["quest"]["revision"] + ".json")
    )
    target = json.loads(original.read_bytes())
    if (
        target["sha256"] != layout["quest"]["sha256"]
        or layout["quest"] != supplement["target"]
    ):
        raise ValueError("reference_map_changed")
    group_bytes = (folder / "map").read_bytes()
    if sha256(group_bytes).hexdigest() != group["map_ref"]["sha256"]:
        raise ValueError("group_map_changed")
    model = derive_robot_model(
        layout, supplement, target["document"], json.loads(group_bytes)
    )
    model["layout_sha256"] = sha256(layout_bytes).hexdigest()
    model["supplement_sha256"] = sha256(supplement_bytes).hexdigest()
    return model


def store_robot_model(state: Path, model: dict) -> Path:
    """Save a versioned derived artifact without replacing any scan or GLB."""
    payload = json.dumps(
        model, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    if len(payload) > MAX_ROBOT_MODEL_BYTES:
        raise ValueError("robot_room_model_too_large")
    folder = state / "robot-room-models" / model["group_model"]["result_id"]
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / (sha256(payload).hexdigest() + ".json")
    with NamedTemporaryFile(dir=folder, delete=False) as stream:
        stream.write(payload)
        temporary = Path(stream.name)
    temporary.replace(target)
    # A lightweight 3D interchange view uses polygon surfaces from the newest
    # scene, while the independent grid retains potential small obstacles.
    lines = ["# Estimated room geometry; metres, right/up/back"]
    index = 1
    for surface in model["architectural_surfaces"]:
        if surface["source"] != "group_scene":
            continue
        points = surface["vertices_right_up_back_m"]
        lines.append(f"g {surface['layer_id']}")
        lines.extend(f"v {x:.7f} {y:.7f} {z:.7f}" for x, y, z in points)
        lines.append(
            "f " + " ".join(str(vertex) for vertex in range(index, index + len(points)))
        )
        index += len(points)
    with NamedTemporaryFile(
        dir=folder, delete=False, mode="w", encoding="utf-8"
    ) as stream:
        stream.write("\n".join(lines) + "\n")
        temporary = Path(stream.name)
    temporary.replace(target.with_suffix(".obj"))
    return target


def read_robot_model(state: Path, group: dict) -> dict | None:
    """Only expose an artifact matching the current saved room and reconstruction."""
    # Imported here because the layout reader also consumes this module.
    from .room_reference_layout import QuestGroupModel

    reference = QuestGroupModel.model_validate(group)
    folder = state / "robot-room-models" / reference.result_id
    layout_hash = sha256(
        (state / "room-reference-layout.json").read_bytes()
    ).hexdigest()
    supplement_hash = sha256(
        (state / "room-quest-supplement.json").read_bytes()
    ).hexdigest()
    for path in sorted(
        folder.glob("*.json"), key=lambda item: item.stat().st_mtime_ns, reverse=True
    ):
        with path.open("rb") as stream:
            payload = stream.read(MAX_ROBOT_MODEL_BYTES + 1)
        if (
            len(payload) > MAX_ROBOT_MODEL_BYTES
            or sha256(payload).hexdigest() != path.stem
        ):
            continue
        try:
            model = json.loads(payload)
            saved_reference = QuestGroupModel.model_validate(model["group_model"])
        except (ValueError, KeyError, TypeError):
            continue
        if (
            saved_reference == reference
            and model.get("layout_sha256") == layout_hash
            and model.get("supplement_sha256") == supplement_hash
            and model.get("navigation_qualified") is False
        ):
            return model
    return None
