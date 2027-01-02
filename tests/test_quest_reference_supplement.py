"""Estimated Quest overlays require exact archived captures and group artifacts."""

import json
from types import SimpleNamespace

import pytest

from venom_module_vision import room_reference_layout as layouts
from venom_module_vision.map_catalog import MapRef
from venom_module_vision.room_map_bindings import RoomRef


@pytest.fixture
def overlay(tmp_path, monkeypatch):
    room = RoomRef(building_id="home", level_id="floor", room_id="salon")
    map_ref = MapRef(map_id="quest", revision="r1", sha256="a" * 64)
    source = MapRef(map_id="capture-map", revision="r1", sha256="b" * 64)
    root = "capture-" + "1" * 32
    latest = "capture-" + "2" * 32
    capture = {
        "manifest_sha256": "c" * 64,
        "map": source.model_dump(),
        "scene_sha256": "d" * 64,
    }
    payload = {
        "schema_version": 1,
        "room": room.model_dump(),
        "target": map_ref.model_dump(),
        "operation_id": "operation",
        "root": dict(capture_id=root, **capture),
        "latest": dict(capture_id=latest, **capture),
        "status": "estimated",
        "transform": {
            "rotation": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            "translation_m": [0, 0, 0],
        },
        "floor": [[0, 0], [1, 0], [1, 1]],
        "furniture": [],
        "fit": {
            "floor_rmse_m": 0.12,
            "floor_max_m": 0.21,
            "orthogonal_floor_rmse_m": 0.13,
            "door_check_max_m": 0.1,
            "window_check_max_m": 0.11,
            "ceiling_check_max_m": 0.2,
            "continuation_rmse_m": 0.001,
            "continuation_max_m": 0.002,
            "continuation_polygon_count": 11,
        },
        "group_model": {
            "group_id": "e" * 64,
            "result_id": "f" * 64,
            "group_sha256": "0" * 64,
            "map_ref": source.model_dump(),
            "glb_sha256": "1" * 64,
            "colored_vertices": 10,
            "texture": {
                "area_fraction": 0.5,
                "textured_area_m2": 10.0,
                "total_area_m2": 20.0,
                "depth_supported_triangles": 5,
                "depth_supported_area_m2": 8.0,
                "scene_visibility_only_triangles": 2,
                "scene_visibility_only_area_m2": 2.0,
            },
        },
    }
    receipt = SimpleNamespace(
        session_id="attempt",
        manifest_sha256="c" * 64,
        map=source,
        artifacts=[SimpleNamespace(modality="scene", verified=True, sha256="d" * 64)],
    )
    operation = SimpleNamespace(
        parent_session_id=None,
        **room.model_dump(),
        attempts=[SimpleNamespace(session_id="attempt")],
    )
    monkeypatch.setattr(
        layouts,
        "ScanStore",
        lambda _: SimpleNamespace(
            get=lambda _: operation, read_bundle=lambda _: receipt
        ),
    )
    path = tmp_path / "room-quest-supplement.json"
    layout = SimpleNamespace(room=room, quest=map_ref)
    path.write_text(json.dumps(payload))
    return path, layout, payload, receipt


def test_supplement_keeps_geometry_when_group_artifact_is_missing(overlay):
    path, layout, payload, _ = overlay
    result = layouts.read_quest_supplement(path, layout)
    assert result["status"] == "estimated"
    assert result["group_model"] is None
    group = payload["group_model"]
    folder = (
        path.parent
        / "capture-reconstructions/operations/operation"
        / group["group_id"]
        / group["result_id"]
    )
    folder.mkdir(parents=True)
    (folder / "glb").write_bytes(b"glTF")
    summary = dict(
        **{
            key: group[key]
            for key in ("group_id", "result_id", "group_sha256", "map_ref")
        },
        operation_id="operation",
        anchor_capture_id=payload["root"]["capture_id"],
        frame={"id": "local-" + "1" * 32},
        accepted_captures=[{"capture_id": payload["latest"]["capture_id"]}],
        counts={"colored_vertices": 10},
        scene={"texture": group["texture"].copy()},
        artifacts=[{"kind": "glb", "sha256": group["glb_sha256"], "size_bytes": 4}],
    )
    (folder / "summary.json").write_text(json.dumps(summary))
    assert layouts.read_quest_supplement(path, layout)["group_model"] == group
    summary["scene"]["texture"]["area_fraction"] = 0.75
    (folder / "summary.json").write_text(json.dumps(summary))
    assert layouts.read_quest_supplement(path, layout)["group_model"] is None
    summary["scene"]["texture"]["area_fraction"] = 0.5
    summary["artifacts"][0]["sha256"] = "2" * 64
    (folder / "summary.json").write_text(json.dumps(summary))
    assert layouts.read_quest_supplement(path, layout)["group_model"] is None


def test_supplement_rejects_mismatched_receipt_or_nonrigid_transform(overlay):
    path, layout, payload, receipt = overlay
    receipt.manifest_sha256 = "f" * 64
    assert layouts.read_quest_supplement(path, layout) is None
    receipt.manifest_sha256 = "c" * 64
    payload["transform"]["rotation"][0][0] = 2
    path.write_text(json.dumps(payload))
    assert layouts.read_quest_supplement(path, layout) is None
