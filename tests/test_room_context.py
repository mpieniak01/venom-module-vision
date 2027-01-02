"""Exact room assignments, conservative occupancy and read-only API fixtures."""

from base64 import b64decode, b64encode

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from test_shared_space import CELL_AXES, GROUND_AXES, put, space_request, submission

from venom_module_vision.api import rooms
from venom_module_vision.locations import Locations
from venom_module_vision.map_catalog import MapCatalog
from venom_module_vision.object_catalog import ObjectCatalog
from venom_module_vision.object_contracts import CreateObject, PatchObject
from venom_module_vision.robot_room_model import _planning_grid
from venom_module_vision.room_calibration import RoomCalibrationStore
from venom_module_vision.room_context import (
    RoomSource,
    build_room_context,
    resolve_room,
)
from venom_module_vision.room_map_bindings import (
    BindingSnapshot,
    RoomMapBinding,
    RoomRef,
)
from venom_module_vision.room_occupancy import _native_grid, build_room_occupancy
from venom_module_vision.shared_space import SharedSpaceCatalog
from venom_module_vision.spatial_map import MapDocument

ROOM = RoomRef(building_id="house", level_id="ground", room_id="salon")
OTHER = ROOM.model_copy(update={"room_id": "hall"})
DIRECTORY = Locations.model_validate(
    {
        "buildings": [
            {
                "id": "house",
                "name": "House",
                "levels": [
                    {
                        "id": "ground",
                        "name": "Ground",
                        "rooms": [
                            {"id": "salon", "name": "Salon"},
                            {"id": "hall", "name": "Hall"},
                        ],
                    }
                ],
            }
        ]
    }
)


def grid(maps, name, origin, cells):
    return maps.import_map(
        MapDocument.model_validate(
            {
                "schema_version": 1,
                "map_id": name,
                "revision": "r1",
                "created_ms": 1000,
                "status": "validated",
                "building": "house",
                "level": "ground",
                "room": "salon",
                "frame": {
                    "id": name,
                    "unit": "m",
                    "handedness": "right",
                    "axes": GROUND_AXES,
                },
                "sources": [{"source_id": name, "revision": "s1"}],
                "layers": [
                    {
                        "kind": "grid",
                        "layer_id": "g",
                        "source_id": name,
                        "source_revision": "s1",
                        "frame_id": name,
                        "status": "validated",
                        "origin": origin,
                        "step": 0.5,
                        "width": 4,
                        "height": 4,
                        "cells": cells,
                    }
                ],
            }
        )
    )


@pytest.fixture
def workspace(tmp_path):
    maps = MapCatalog(tmp_path)
    target = grid(maps, "target", [4.25, 1.25], [0] * 16)
    source = grid(maps, "camera", [-0.75, -0.75], [1] * 8 + [-1] * 8)
    h40 = put(maps, "h40", CELL_AXES, unit="cell")
    shared = SharedSpaceCatalog(maps)
    metric = shared.store_registration(
        submission(source.reference(), target.reference())
    )
    diagnostic = shared.store_registration(
        submission(h40, target.reference(), unit="cell")
    )
    shared.store_space(
        space_request(
            target.reference(), metric.registration_id, diagnostic.registration_id
        )
    )
    bindings = BindingSnapshot(
        revision=1, bindings=[RoomMapBinding(map=h40, room=ROOM)]
    )
    return maps, shared, bindings, target, source


def context(workspace, *, profiles=(), bindings=None, semantic_objects=None):
    maps, shared, original, _, _ = workspace
    return build_room_context(
        maps,
        DIRECTORY,
        original if bindings is None else bindings,
        shared.spaces(),
        shared.registrations(),
        list(profiles),
        ROOM,
        semantic_objects,
    )


def test_saved_model_supplies_planning_grid_and_fixed_start(
    workspace, monkeypatch, tmp_path
):
    maps, _, bindings, target, source = workspace
    square = [[0, 0], [1, 0], [1, 1], [0, 1]]
    grid = _planning_grid(
        {
            "origin_xy_m": [0, 0],
            "cell_m": 0.2,
            "width": 5,
            "height": 5,
            "evidence": ["00000", "04400", "01000", "00000", "00000"],
        },
        {
            "floor": square,
            "furniture": [],
            "h40_contours": [],
            "rug_visible_area": [[0.2, 0.2], [0.4, 0.2], [0.4, 0.4], [0.2, 0.4]],
        },
        [],
    )
    cells = np.asarray(grid["cells"]).reshape(5, 5)
    assert cells[1, 1] == 0  # depth-only hit on photographed rug
    assert cells[1, 2] == -1  # depth-only hit without support
    assert cells[2, 1] == 1  # geometric obstacle
    assert cells[2, 2] == 0  # estimated interior clearance
    assert cells[0, 0] == -1  # room boundary
    start = {
        "point_id": "G",
        "position_xy_m": [0.5, 0.5],
        "heading_point_xy_m": [0.8, 0.5],
    }
    saved = {
        "robot_model": {
            "planning_grid": grid,
            "fixed_start": start,
            "target": target.reference().model_dump(),
            "h40": bindings.bindings[0].map.model_dump(),
            "group_model": {"map_ref": source.reference().model_dump()},
        }
    }
    monkeypatch.setattr(
        "venom_module_vision.room_context.read_reference_layout", lambda *args: saved
    )
    result = build_room_context(
        maps,
        DIRECTORY,
        bindings,
        [],
        [],
        [],
        ROOM,
        reference_layout_path=tmp_path / "layout.json",
    )
    assert result.payload["readiness"]["offline_planning"]
    assert result.payload["readiness"]["reasons"] == []
    assert all(
        robot["pose"] == start and robot["pose_status"] == "fixed_start"
        for robot in result.payload["robots"]
    )
    occupancy = build_room_occupancy(result)
    assert occupancy["status"] == "estimated"
    assert occupancy["grid"] == grid
    assert occupancy["context_revision"] == result.payload["context_revision"]
    assert not result.payload["readiness"]["robot_navigation"]


def test_qualified_sources_fuse_and_preserve_unqualified_h40(workspace):
    result = context(workspace)
    assert result.payload["shared_space_status"] == "partial"
    assert result.payload["coordinate_frame"]["axes"] == ["right", "forward"]
    assert result.payload["readiness"] == {
        "shared_geometry": True,
        "occupancy": True,
        "robot_navigation": False,
        "reasons": ["robot_pose_unknown"],
    }
    assert all(robot["pose"] is None for robot in result.payload["robots"])
    occupancy = build_room_occupancy(result)
    assert occupancy["status"] == "conflict"
    assert {s["reference"]["map_id"]: s["status"] for s in occupancy["sources"]} == {
        "target": "included",
        "camera": "included",
        "h40": "excluded",
    }
    grid = occupancy["grid"]
    cells = np.asarray(grid["cells"])
    assert (cells == 2).any()
    assert (cells == 0).any()
    assert len(cells) == grid["width"] * grid["height"]
    assert grid["width"] <= 256 and grid["height"] <= 256
    assert cells.size == len(grid["evidence_free"]) == len(grid["evidence_occupied"])
    masks = [
        np.unpackbits(
            np.frombuffer(b64decode(item["occupied_mask_base64"]), np.uint8),
            bitorder="little",
        )[: cells.size]
        for item in occupancy["sources"]
        if item["status"] == "included"
    ]
    np.testing.assert_array_equal(np.sum(masks, axis=0), grid["evidence_occupied"])


def test_context_revision_and_exact_resolution(workspace):
    _, _, original, target, _ = workspace
    before = context(workspace)
    assert before.payload == context(workspace).payload
    assert resolve_room(target, DIRECTORY, original)["room"] == ROOM
    moved = BindingSnapshot(
        revision=2, bindings=[RoomMapBinding(map=target.reference(), room=OTHER)]
    )
    assert resolve_room(target, DIRECTORY, moved)["room"] == OTHER
    after = context(workspace, bindings=moved)
    assert before.payload["context_revision"] != after.payload["context_revision"]
    assert after.payload["readiness"]["shared_geometry"]
    assert all(
        item["reference"]["map_id"] != "target" for item in after.payload["source_refs"]
    )
    assert 0 not in build_room_occupancy(after)["grid"]["cells"]
    profile = {
        "id": "cal",
        "revision": 1,
        "room": ROOM.model_dump(),
        "status": "verified",
    }
    changed = context(workspace, profiles=[profile])
    assert changed.payload["context_revision"] != before.payload["context_revision"]
    assert changed.payload["camera_profiles"][0]["id"] == "cal"


def test_competing_shared_spaces_are_not_combined(workspace):
    _, shared, _, target, _ = workspace
    shared.store_space(
        space_request(target.reference()).model_copy(update={"space_id": "other"})
    )
    result = context(workspace)
    assert result.payload["shared_space_status"] == "conflict"
    assert len(result.payload["shared_space_candidates"]) == 2
    assert build_room_occupancy(result)["grid"] is None


def test_scoped_semantic_revisions_invalidate_context(workspace, tmp_path):
    maps, _, _, _, _ = workspace
    objects = ObjectCatalog(tmp_path / "objects.sqlite3", maps)
    empty = objects.room_refs(*ROOM.key())
    assert not (tmp_path / "objects.sqlite3").exists()
    before = context(workspace, semantic_objects=empty)
    objects.create(
        CreateObject(
            category_id="chair",
            display_name="Hall chair",
            idempotency_key="hall",
            **OTHER.model_dump(),
        )
    )
    assert objects.room_refs(*ROOM.key()) == empty
    created = objects.create(
        CreateObject(
            category_id="chair",
            display_name="Salon chair",
            idempotency_key="salon",
            **ROOM.model_dump(),
        )
    )
    semantic = objects.room_refs(*ROOM.key())
    after = context(workspace, semantic_objects=semantic)
    assert after.payload["context_revision"] != before.payload["context_revision"]
    assert after.payload["semantic_objects"]["count"] == 1
    assert (
        after.payload["semantic_objects"]["objects"][0]["display_name"] == "Salon chair"
    )
    objects.patch(
        created.object_id,
        PatchObject(
            display_name="Chair renamed",
            expected_revision=created.revision,
            idempotency_key="rename",
        ),
    )
    assert objects.room_refs(*ROOM.key())["revision"] != semantic["revision"]


def quest_document():
    return MapDocument.model_validate(
        {
            "schema_version": 1,
            "map_id": "quest",
            "revision": "r1",
            "created_ms": 1000,
            "building": "house",
            "level": "ground",
            "room": "salon",
            "status": "validated",
            "frame": {
                "id": "quest",
                "unit": "m",
                "handedness": "right",
                "axes": ["right", "up", "back"],
            },
            "sources": [{"source_id": "quest", "revision": "s1"}],
            "layers": [
                {
                    "kind": "polygon",
                    "layer_id": "floor",
                    "source_id": "quest",
                    "source_revision": "s1",
                    "frame_id": "quest",
                    "status": "validated",
                    "semantic": "floor",
                    "vertices": [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]],
                },
                {
                    "kind": "mesh",
                    "layer_id": "mesh",
                    "source_id": "quest",
                    "source_revision": "s1",
                    "frame_id": "quest",
                    "status": "validated",
                    "vertices": [[0.3, 0.1, 0.2], [0.3, 0.3, 0.2], [0.3, 0.1, 0.6]],
                    "triangles": [[0, 1, 2]],
                },
                {
                    "kind": "polygon",
                    "layer_id": "zone2",
                    "source_id": "quest",
                    "source_revision": "s1",
                    "frame_id": "quest",
                    "status": "validated",
                    "vertices": [[0, 0, 0], [1, 0, 0], [1, 0, 1]],
                },
            ],
        }
    )


def test_quest_mesh_is_occupied_evidence_without_invented_free_space(tmp_path):
    maps = MapCatalog(tmp_path)
    target = maps.import_map(quest_document())
    shared = SharedSpaceCatalog(maps)
    shared.store_space(space_request(target.reference()))
    result = build_room_context(
        maps, DIRECTORY, BindingSnapshot(), shared.spaces(), [], [], ROOM
    )
    occupancy = build_room_occupancy(result)
    assert occupancy["status"] == "qualified"
    assert set(occupancy["grid"]["cells"]) == {-1, 1}
    assert occupancy["grid"]["origin_xy_m"] == [0, -1]
    assert occupancy["sources"][0]["layer_ids"] == ["floor", "mesh"]
    bindings = BindingSnapshot(
        bindings=[
            RoomMapBinding(map=target.reference(), room=ROOM, zone_layer_id=zone)
            for zone in ("floor", "zone2")
        ]
    )
    grouped = build_room_context(
        maps, DIRECTORY, bindings, shared.spaces(), [], [], ROOM
    )
    refs = grouped.payload["source_refs"]
    assert len(refs) == 1 and len(refs[0]["bindings"]) == 2
    assert refs[0]["binding"] is None and refs[0]["preferred"]
    assert resolve_room(target, DIRECTORY, bindings)["room"] == ROOM


def test_quest_occupancy_filters_mesh_status_and_provenance(tmp_path):
    maps = MapCatalog(tmp_path)
    doc = quest_document()
    target = maps.import_map(doc)
    shared = SharedSpaceCatalog(maps)
    shared.store_space(space_request(target.reference()))
    result = build_room_context(
        maps, DIRECTORY, BindingSnapshot(), shared.spaces(), [], [], ROOM
    )
    baseline = result.sources[0]
    native = _native_grid(baseline, baseline.eligible_layers()[0])
    mixed = doc.model_dump(mode="json")
    mixed.update(map_id="mixed", status="pending")
    mixed["sources"].append({"source_id": "quest", "revision": "s2"})
    for layer_id, status, revision in (
        ("pending-mesh", "pending", "s1"),
        ("invalid-mesh", "invalid", "s1"),
        ("different-revision", "validated", "s2"),
    ):
        mixed["layers"].append(
            {
                **mixed["layers"][1],
                "layer_id": layer_id,
                "status": status,
                "source_revision": revision,
                "vertices": [[0.8, 0.1, 0.2], [0.8, 0.3, 0.2], [0.8, 0.1, 0.6]],
            }
        )
    record = maps.import_map(MapDocument.model_validate(mixed))
    # Synthetic membership isolates the occupancy defense even if an upstream
    # qualification policy changes to permit partially validated documents.
    source = RoomSource(
        record,
        None,
        baseline.member.model_copy(update={"reference": record.reference()}),
    )
    assert [layer.layer_id for layer in source.eligible_layers()] == ["floor"]
    filtered = _native_grid(source, source.eligible_layers()[0])
    np.testing.assert_array_equal(filtered[0], native[0])
    assert filtered[3] == ["floor", "mesh"]


def test_labelled_h40_zone_does_not_qualify_the_whole_metric_grid(tmp_path):
    maps = MapCatalog(tmp_path)
    baseline = grid(maps, "base", [0.25, 0.25], [0] * 16)
    labelled = baseline.document.model_dump(mode="json")
    labelled.update(map_id="h40-metric")
    labelled["layers"][0].update(
        metadata={"adapter": "xiaomi.h40", "rooms": [{"id": "zone1", "grid_id": 3}]},
        raw_cells_base64=b64encode(bytes([3] * 8 + [4] * 8)).decode(),
        legend={"3": "room:3", "4": "room:4"},
    )
    target = maps.import_map(MapDocument.model_validate(labelled))
    shared = SharedSpaceCatalog(maps)
    shared.store_space(space_request(target.reference()))
    binding = RoomMapBinding(
        map=target.reference(), room=ROOM, zone_layer_id="g", zone_id="zone1"
    )
    # The unbound baseline is in another room so there is no secondary evidence.
    bindings = BindingSnapshot(
        bindings=[binding, RoomMapBinding(map=baseline.reference(), room=OTHER)]
    )
    result = build_room_context(
        maps, DIRECTORY, bindings, shared.spaces(), [], [], ROOM
    )
    assert result.payload["readiness"]["shared_geometry"]
    assert not result.payload["readiness"]["occupancy"]
    occupancy = build_room_occupancy(result)
    assert occupancy["grid"] is None
    assert occupancy["sources"][0]["status"] == "no_evidence"
    assert occupancy["sources"][0]["layer_ids"] == []


def test_stale_context_is_409_and_stable_etag(monkeypatch, workspace, tmp_path):
    monkeypatch.setattr(
        rooms,
        "_operator_view",
        lambda request, response: response.headers.update(
            {"Cache-Control": "no-store"}
        ),
    )
    catalogue, _, bindings, target, _ = workspace
    location_path, binding_path = (
        tmp_path / "locations.json",
        tmp_path / "bindings.json",
    )
    location_path.write_text(DIRECTORY.model_dump_json())
    binding_path.write_text(bindings.model_dump_json())
    monkeypatch.setattr(rooms.maps, "_catalog", lambda: catalogue)
    monkeypatch.setattr(rooms.locations, "_path", lambda: location_path)
    monkeypatch.setattr(rooms.room_map_bindings, "_path", lambda: binding_path)
    monkeypatch.setattr(
        rooms.room_calibration,
        "_store",
        lambda: RoomCalibrationStore(tmp_path / "calibration"),
    )
    monkeypatch.setattr(
        rooms.objects,
        "_object_catalog",
        lambda: ObjectCatalog(tmp_path / "objects.sqlite3", catalogue),
    )
    app = FastAPI()
    app.include_router(rooms.router)
    client = TestClient(app)
    params = ROOM.model_dump()
    response = client.get("/rooms/context", params=params)
    assert response.status_code == 200
    revision = response.json()["context_revision"]
    assert response.headers["etag"] == f'"{revision}"'
    assert response.headers["Cache-Control"] == "no-store"
    assert (
        client.get(
            "/rooms/occupancy", params={**params, "context_revision": "0" * 64}
        ).status_code
        == 409
    )
    current = client.get(
        "/rooms/occupancy", params={**params, "context_revision": revision}
    )
    assert current.status_code == 200
    assert current.json()["context_revision"] == revision
    resolved = client.get(
        "/rooms/resolve",
        params={"map_id": target.document.map_id, "revision": target.document.revision},
    )
    assert resolved.json() == {"room": params, "ambiguous": False}
    assert (
        client.get(
            "/rooms/context", params={**params, "room_id": "missing"}
        ).status_code
        == 404
    )
