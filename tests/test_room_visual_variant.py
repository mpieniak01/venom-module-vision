"""Archive variants cannot change the room model or robot planning evidence."""

import json
from hashlib import sha256
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from venom_module_vision import room_visual_variant as variants
from venom_module_vision.api import room_visual_variant as api
from venom_module_vision.api.rooms import router
from venom_module_vision.room_reference_layout import QuestSupplement

ROOT = "capture-" + "1" * 32
LATEST = "capture-" + "2" * 32
GROUP = "3" * 64
GROUP_SHA = "4" * 64


def digest(body):
    return sha256(body).hexdigest()


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    room = {"building_id": "home", "level_id": "one", "room_id": "salon"}
    source = {"map_id": "quest", "revision": "r1", "sha256": "a" * 64}
    root = {
        "capture_id": ROOT,
        "manifest_sha256": "b" * 64,
        "map": source,
        "scene_sha256": "c" * 64,
    }
    latest = {**root, "capture_id": LATEST, "manifest_sha256": "d" * 64}
    map_data = b"immutable map"
    map_ref = {"map_id": "map", "revision": "r1", "sha256": digest(map_data)}
    texture = {"area_fraction": 0.5, "textured_area_m2": 1.0, "total_area_m2": 2.0}
    base_id = "5" * 64
    variant_id = "6" * 64

    def write_result(result_id, glb):
        identity = {
            "operation_id": "operation",
            "group_id": GROUP,
            "result_id": result_id,
            "group_sha256": GROUP_SHA,
            "map_ref": map_ref,
            "glb_sha256": digest(glb),
        }
        directory = (
            tmp_path
            / "capture-reconstructions/operations/operation"
            / GROUP
            / result_id
        )
        directory.mkdir(parents=True)
        for kind, body in (("map", map_data), ("glb", glb)):
            (directory / kind).write_bytes(body)
        summary = {
            **identity,
            "scene_map_ref": source,
            "anchor_capture_id": ROOT,
            "room": {"building": "home", "level": "one", "room": "salon"},
            "frame": {"id": ROOT.replace("capture-", "local-"), "basis": "tracked"},
            "status": "pending",
            "glb_content": "native_scene_texture",
            "captures": {"accepted": 2},
            "accepted_captures": [
                {
                    "capture_id": ref["capture_id"],
                    "manifest_sha256": ref["manifest_sha256"],
                    "contribution": "scene_reference_only"
                    if ref is root
                    else "registered_depth_and_rgb",
                }
                for ref in (root, latest)
            ],
            "artifacts": [
                {"kind": kind, "sha256": digest(body), "size_bytes": len(body)}
                for kind, body in (("map", map_data), ("glb", glb))
            ],
            "scene": {"texture": texture},
            "counts": {"colored_vertices": 7},
        }
        (directory / "summary.json").write_text(json.dumps(summary))
        return identity, directory, summary

    base_identity, base_directory, _ = write_result(base_id, b"glTF base")
    selection, directory, summary = write_result(variant_id, b"glTF version")
    supplement = QuestSupplement.model_validate(
        {
            "schema_version": 1,
            "room": room,
            "target": source,
            "operation_id": "operation",
            "root": root,
            "latest": latest,
            "status": "estimated",
            "transform": {
                "rotation": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                "translation_m": [0.0, 0.0, 0.0],
            },
            "fit": {
                **{
                    key: 0.1
                    for key in (
                        "floor_rmse_m",
                        "floor_max_m",
                        "orthogonal_floor_rmse_m",
                        "door_check_max_m",
                        "window_check_max_m",
                        "ceiling_check_max_m",
                        "continuation_rmse_m",
                        "continuation_max_m",
                    )
                },
                "continuation_polygon_count": 5,
            },
            "floor": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]],
            "furniture": [],
            "group_model": {
                **{
                    key: value
                    for key, value in base_identity.items()
                    if key != "operation_id"
                },
                "texture": texture,
                "colored_vertices": 7,
            },
        }
    )
    base_path = tmp_path / "room-quest-supplement.json"
    robot_path = tmp_path / "robot-model.json"
    base_path.write_text(supplement.model_dump_json())
    robot_path.write_bytes(b"robot evidence")
    owners = [
        SimpleNamespace(session_id=session_id, parent_session_id=parent, **room)
        for session_id, parent in (("operation", None), ("child", "operation"))
    ]
    attempts = [
        SimpleNamespace(
            session_id=owner.session_id,
            capture_id=ref["capture_id"],
            manifest_sha256=ref["manifest_sha256"],
            transfer_status="committed",
        )
        for owner, ref in zip(owners, (root, latest))
    ]
    operation = SimpleNamespace(
        parent_session_id=None,
        scan_profile="quest_comprehensive",
        attempts=attempts,
        **room,
    )
    receipts = {
        row.capture_id: SimpleNamespace(
            session_id=row.session_id,
            manifest_sha256=row.manifest_sha256,
            status="committed",
            artifacts=[SimpleNamespace(verified=True)],
        )
        for row in attempts
    }
    monkeypatch.setattr(
        variants,
        "ScanStore",
        lambda _: SimpleNamespace(
            get=lambda _: operation,
            list=lambda: owners,
            read_bundle=receipts.__getitem__,
        ),
    )
    monkeypatch.setattr(api.locations, "_path", lambda: tmp_path / "locations.json")
    monkeypatch.setattr(
        api,
        "_supplement",
        lambda value: supplement if value == supplement.room else None,
    )
    monkeypatch.setattr(
        api,
        "_operator_view",
        lambda _, response: response.headers.update({"Cache-Control": "no-store"}),
    )
    monkeypatch.setattr(api, "_allow_mutation", lambda _: None)
    app = FastAPI()
    app.include_router(router)
    return SimpleNamespace(
        client=TestClient(app),
        state=tmp_path,
        room=room,
        supplement=supplement,
        selection=selection,
        directory=directory,
        summary=summary,
        owners=owners,
        receipts=receipts,
        base_path=base_path,
        robot_path=robot_path,
        base_directory=base_directory,
        route="/rooms/visual-variant",
    )


def test_selection_persists_and_resets_without_replacing_models(workspace):
    w = workspace
    base_bytes = w.base_path.read_bytes()
    base_result_bytes = (w.base_directory / "summary.json").read_bytes()
    assert w.client.get(w.route, params=w.room).json()["status"] == "baseline"
    response = w.client.put(w.route, params=w.room, json={"selection": w.selection})
    assert response.status_code == 200
    assert response.json()["status"] == "selected"
    assert response.headers["cache-control"] == "no-store"
    assert response.json()["model"]["result_id"] == w.selection["result_id"]
    assert w.client.get(w.route, params=w.room).json() == response.json()
    other_room = {**w.room, "room_id": "kitchen"}
    assert w.client.get(w.route, params=other_room).json()["status"] == "baseline"
    response = w.client.put(w.route, params=w.room, json={"selection": None})
    assert response.json() == {
        "schema_version": 1,
        "status": "baseline",
        "selection": None,
        "model": None,
    }
    assert w.client.get(w.route, params=w.room).json() == response.json()
    assert w.base_path.read_bytes() == base_bytes
    assert (w.base_directory / "summary.json").read_bytes() == base_result_bytes
    assert w.robot_path.read_bytes() == b"robot evidence"


@pytest.mark.parametrize(
    "change",
    [
        "map_ref",
        "group_sha256",
        "glb_sha256",
        "room",
        "anchor",
        "accepted",
        "digest",
        "scope",
        "missing",
        "corrupt",
        "summary",
    ],
)
def test_changed_provenance_never_replaces_selection(workspace, change):
    w = workspace
    response = w.client.put(w.route, params=w.room, json={"selection": w.selection})
    assert response.status_code == 200
    selection = dict(w.selection)
    if change == "map_ref":
        selection["map_ref"] = {**selection["map_ref"], "sha256": "0" * 64}
    elif change in {"group_sha256", "glb_sha256"}:
        selection[change] = "0" * 64
    elif change == "room":
        w.summary["room"]["room"] = "elsewhere"
    elif change == "anchor":
        w.summary["anchor_capture_id"] = LATEST
    elif change == "accepted":
        w.summary["accepted_captures"][1]["manifest_sha256"] = "0" * 64
    elif change == "digest":
        w.receipts[LATEST].manifest_sha256 = "0" * 64
    elif change == "scope":
        w.owners[1].room_id = "elsewhere"
    elif change == "missing":
        (w.directory / "glb").unlink()
    elif change == "corrupt":
        (w.directory / "glb").write_bytes(b"X" * len(b"glTF version"))
    else:
        w.summary["counts"]["colored_vertices"] = 8
    if change in {"room", "anchor", "accepted", "summary"}:
        (w.directory / "summary.json").write_text(json.dumps(w.summary))
    current = w.client.get(w.route, params=w.room).json()
    assert current["selection"] == w.selection
    if change in {"map_ref", "group_sha256", "glb_sha256"}:
        assert current["status"] == "selected"
    else:
        assert current["status"] == "unavailable"
        assert current["model"] is None
    if change != "summary":
        assert (
            w.client.put(
                w.route, params=w.room, json={"selection": selection}
            ).status_code
            == 409
        )
        assert w.client.get(w.route, params=w.room).json() == current


def test_visual_variant_operator_and_input_policy(workspace, monkeypatch):
    w = workspace
    assert (
        w.client.put(
            w.route, params=w.room, json={"selection": {"operation_id": "../other"}}
        ).status_code
        == 422
    )
    assert (
        w.client.put(
            w.route,
            params=w.room,
            content=b"{}",
            headers={"Content-Type": "text/plain"},
        ).status_code
        == 415
    )

    def denied(_):
        raise PermissionError()

    monkeypatch.setattr(api, "_allow_mutation", denied)
    assert (
        w.client.put(
            w.route, params=w.room, json={"selection": w.selection}
        ).status_code
        == 403
    )
    assert w.client.get(w.route, params=w.room).json()["status"] == "baseline"

    def forbidden(*_):
        raise HTTPException(403)

    monkeypatch.setattr(api, "_operator_view", forbidden)
    assert w.client.get(w.route, params=w.room).status_code == 403
    assert (
        w.client.put(
            w.route, params=w.room, json={"selection": w.selection}
        ).status_code
        == 403
    )
