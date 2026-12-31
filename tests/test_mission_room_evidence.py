"""Small synthetic maps, including unknown occupancy and conflicting bindings."""

import base64
import json

import pytest

from venom_module_vision import map_catalog
from venom_module_vision.map_catalog import MapCatalog, MapRecord
from venom_module_vision.mission_room_evidence import room_evidence
from venom_module_vision.room_map_bindings import (
    BindingSnapshot,
    RoomMapBinding,
    RoomRef,
)
from venom_module_vision.spatial_map import MapDocument

ROOM = RoomRef(building_id="home", level_id="one", room_id="living")
OTHER = ROOM.model_copy(update={"level_id": "two"})
GRID = {"zone_layer_id": "grid", "zone_id": "L"}


@pytest.fixture
def catalog(tmp_path, monkeypatch):
    # Exercise MapCatalog.get including its integrity checks, without persisting maps.
    maps = MapCatalog(tmp_path)
    data = {}

    def read(path, size):
        if path not in data:
            raise map_catalog.CatalogError("map_not_found")
        return data[path]

    monkeypatch.setattr(map_catalog, "_read", read)

    def register(document, room=ROOM, corrupt=False, **zone):
        doc = MapDocument.model_validate(document)
        record = MapRecord(document=doc, sha256="0" * 64 if corrupt else doc.digest())
        data[tmp_path / "versions" / doc.map_id / f"{doc.revision}.json"] = (
            record.model_dump_json().encode()
        )
        return RoomMapBinding(room=room, map=record.reference(), **zone)

    return maps, register


def _document(source, frame, layers):
    return {
        "schema_version": 1,
        "map_id": source,
        "revision": "r1",
        "created_ms": 0,
        "frame": {"id": "local", **frame},
        "sources": [{"source_id": source, "revision": "r1"}],
        "layers": [
            dict(layer, frame_id="local", source_id=source, source_revision="r1")
            for layer in layers
        ],
    }


def _quest():
    return _document(
        "quest",
        {"unit": "m", "handedness": "right", "axes": ["right", "up", "back"]},
        [
            {
                "kind": "polygon",
                "layer_id": "floor",
                "semantic": "floor",
                "vertices": [
                    [0, 1, 0],
                    [2, 1, 0],
                    [2, 1, 1],
                    [1, 1, 1],
                    [1, 1, 2],
                    [0, 1, 2],
                    [0, 1, 0],
                ],
            }
        ],
    )


def _h40(rows=("000000", "044400", "044400", "044400", "000040")):
    raw = bytes(int(x) for row in rows for x in row)
    return _document(
        "h40",
        {
            "unit": "cell",
            "handedness": "unknown",
            "axes": ["column", "row", "plane_normal"],
        },
        [
            {
                "kind": "grid",
                "layer_id": "grid",
                "origin": [0, 0],
                "step": 1,
                "width": len(rows[0]),
                "height": len(rows),
                "cells": [-1] * len(raw),
                "raw_cells_base64": base64.b64encode(raw).decode(),
                "legend": {"0": "unknown", "4": "room:4"},
                "metadata": {
                    "adapter": "xiaomi.h40",
                    "rooms": [{"id": "L", "grid_id": 4}],
                },
            },
            {
                "kind": "points",
                "layer_id": "trace",
                "semantic": "route",
                "vertices": [[1.2, 1.3, 0], [1.9, 1.2, 0], [4.3, 4.4, 0], [0, 0, 0]],
            },
        ],
    )


def _sources(maps, *bindings):
    snapshot = BindingSnapshot(revision=7, bindings=list(bindings))
    result = room_evidence(maps, snapshot, ROOM)
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert result["binding_revision"] == 7 and result["room"] == ROOM.model_dump()
    assert not result["traversability_confirmed"] and not result["fusion_allowed"]
    assert all(not source["trusted"] for source in result["sources"])
    return result["sources"]


def test_independent_previews_for_exact_bindings(catalog):
    maps, register = catalog
    vacuum = register(_h40(), **GRID)
    floor = register(_quest())
    other = register(dict(_quest(), revision="r2"), room=OTHER)
    grid, quest = _sources(maps, vacuum, floor, other)
    for result, binding in zip((grid, quest), (vacuum, floor)):
        assert result["status"] == "preview"
        assert result["reason"] == "pending_map"
        assert result["map_status"] == result["layer_status"] == "pending"
        assert result["sha256"] == binding.map.sha256
        assert result["revision"] == "r1"
    assert grid["kind"] == "h40"
    assert grid["origin"] == [1, 1]
    assert grid["grid"] == ["ooo?", "ooo?", "ooo?", "???+"]
    assert grid["cells"] == grid["unknown_cells"] == 10
    assert grid["components"] == 2 and grid["largest_cells"] == 9
    assert grid["boundary_cells"] == 9
    assert grid["route_cells"] == 2
    assert grid["coverage_ratio"] == 10 / 16
    assert quest["kind"] == "quest"
    assert quest["outline"] == [[0, 0], [2, 0], [2, 1], [1, 1], [1, 2], [0, 2]]
    assert quest["area_m2"] == 3 and quest["perimeter_m"] == 8
    assert _sources(maps, other) == []


def test_even_validated_floor_is_independent(catalog):
    maps, register = catalog
    doc = _quest()
    doc["status"] = doc["layers"][0]["status"] = "validated"
    (preview,) = _sources(maps, register(doc, zone_layer_id="floor"))
    assert preview["reason"] == "independent_frame"


def test_reject_ambiguous_revision_even_across_rooms(catalog):
    maps, register = catalog
    binding = register(_h40(), **GRID)
    for zone in (GRID, {}):
        (result,) = _sources(maps, binding, register(_h40(), room=OTHER, **zone))
        assert result["reason"] == "ambiguous_map_binding"
        assert "grid" not in result


def test_missing_revision_corrupted_document_or_changed_digest(catalog):
    maps, register = catalog
    binding = register(_quest())
    for change, reason in [
        ({"sha256": "0" * 64}, "invalid_map_reference"),
        ({"revision": "gone"}, "map_unavailable"),
    ]:
        (result,) = _sources(
            maps,
            binding.model_copy(update={"map": binding.map.model_copy(update=change)}),
        )
        assert result["reason"] == reason and "outline" not in result
    corrupt, valid = _sources(
        maps, register(_quest(), corrupt=True), register(_h40(), **GRID)
    )
    assert corrupt["reason"] == "map_unavailable"
    assert valid["kind"] == "h40" and valid["status"] == "preview"


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"status": "invalid"}, "invalid_layer"),
        ({"origin": None}, "unsupported_frame"),
        ({"raw_cells_base64": None}, "missing_room_labels"),
        ({"legend": {"4": "unknown"}}, "invalid_room_code"),
        ({"metadata": {"adapter": "xiaomi.h40"}}, "unknown_map_zone"),
        (
            {
                "metadata": {
                    "adapter": "xiaomi.h40",
                    "rooms": [{"id": "L", "grid_id": 4}, {"id": "X", "grid_id": 4}],
                }
            },
            "invalid_room_code",
        ),
        (
            {
                "metadata": {
                    "adapter": "xiaomi.h40",
                    "rooms": [{"id": "L", "grid_id": 4}, {"id": "L", "grid_id": 5}],
                }
            },
            "unknown_map_zone",
        ),
        ({"metadata": {"adapter": "other"}}, "unsupported_layer"),
    ],
)
def test_bad_zone_evidence(catalog, changes, reason):
    maps, register = catalog
    doc = _h40()
    doc["layers"][0].update(changes)
    (result,) = _sources(maps, register(doc, **GRID))
    assert result["status"] == "rejected" and result["reason"] == reason
    assert "grid" not in result


def test_empty_room_and_limits(catalog):
    maps, register = catalog
    for rows, reason in [
        (("00",), "empty_room_zone"),
        (("4" * 256,) * 129, "preview_too_large"),
    ]:
        (result,) = _sources(maps, register(_h40(rows), **GRID))
        assert result["reason"] == reason
    bindings = [register(dict(_quest(), revision=f"v{i}")) for i in range(13)]
    result = room_evidence(maps, BindingSnapshot(bindings=bindings), ROOM)
    assert result["truncated"] and len(result["sources"]) == 12


@pytest.mark.parametrize(
    ("vertices", "count"), [([[0, 0, 0]], 0), ([[-0.1, 1, 0]], None), (None, None)]
)
def test_outside_samples_not_confused_with_unusable_route(catalog, vertices, count):
    maps, register = catalog
    doc = _h40()
    if vertices:
        doc["layers"][1]["vertices"] = vertices
    else:
        doc["layers"].pop()
    (preview,) = _sources(maps, register(doc, **GRID))
    assert preview["route_cells"] == count


@pytest.mark.parametrize(
    ("vertices", "reason"),
    [
        ([[0, 0, 0], [3, 0, 3], [2, 0, 0], [0, 0, 2]], "invalid_floor_outline"),
        ([[0, 0, 0], [0, 0.001, 0], [1, 0, 0], [1, 0, 1]], "invalid_floor_outline"),
        ([[0, 0, 0], [1, 0, 1], [2, 0, 2]], "invalid_floor_outline"),
        ([[0, 0, 0], [1, 0, 0], [2, 1, 1]], "nonplanar_floor"),
        ([[0, 0, 0], [1, 0, 0], [2, 0, 1]] * 86, "preview_too_large"),
    ],
)
def test_invalid_floor(catalog, vertices, reason):
    maps, register = catalog
    doc = _quest()
    doc["layers"][0]["vertices"] = vertices
    (result,) = _sources(maps, register(doc))
    assert result["reason"] == reason and "outline" not in result


def test_no_guessing_floor_or_frame(catalog):
    maps, register = catalog
    doc = _quest()
    extra = dict(doc["layers"][0], layer_id="also-floor")
    doc["layers"].append(extra)
    (result,) = _sources(maps, register(doc))
    assert result["reason"] == "ambiguous_layer"
    (result,) = _sources(maps, register(doc, zone_layer_id="also-floor"))
    assert result["layer_id"] == "also-floor" and result["status"] == "preview"
    (result,) = _sources(maps, register(doc, zone_layer_id="floor", zone_id="L"))
    assert result["reason"] == "unknown_map_zone"
    doc["frame"]["unit"] = "unknown"
    (result,) = _sources(maps, register(doc, zone_layer_id="floor"))
    assert result["reason"] == "unsupported_frame"
    (result,) = _sources(
        maps, register(dict(doc, status="invalid"), zone_layer_id="floor")
    )
    assert result["reason"] == "invalid_map"


def test_occupied_cells_preserve_label_and_hide_other_zones(catalog):
    maps, register = catalog
    doc = _h40()
    cells = doc["layers"][0]["cells"]
    cells[7], cells[8], cells[10], cells[-2] = 1, 0, 1, 1
    (grid,) = _sources(maps, register(doc, **GRID))
    assert grid["occupied"] == ["#???", "????", "????", "???#"]
    assert grid["unknown_cells"] == 7
    assert grid["cells"] == 10
