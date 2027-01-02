import json
from hashlib import sha256

from fastapi import FastAPI
from fastapi.testclient import TestClient
from test_capture_reconstruction import CAPTURE, dataset

from venom_module_vision.api import reconstruction as api
from venom_module_vision.scan_sessions import CreateScan, ScanStore


def test_reconstruction_history_exact_room_scope_and_archives(tmp_path, monkeypatch):
    manifest, bodies = dataset(["tracked"])
    store = ScanStore(tmp_path / "scans.sqlite3")
    for session_id, room_id in (("operation", "salon"), ("other", "kitchen")):
        store.create(
            CreateScan(
                session_id=session_id,
                label=room_id,
                sources=["quest"],
                scan_profile="quest_comprehensive",
                building_id="home",
                level_id="first",
                room_id=room_id,
            )
        )
    token = store.issue_token("operation", "quest").token
    raw_manifest = manifest.model_dump_json().encode()
    store.begin_bundle("operation", raw_manifest, token)
    for ident, data in bodies.items():
        store.upload_bundle_chunk(
            "operation", CAPTURE, ident, 0, sha256(data).hexdigest(), data, token
        )
    store.commit_bundle("operation", CAPTURE, token)
    root = tmp_path / "reconstructions"
    monkeypatch.setattr(api, "_root", lambda: root)
    monkeypatch.setattr(api, "_store", lambda: store)
    monkeypatch.setattr(api, "_allow_mutation", lambda action: None)
    monkeypatch.setattr(api, "_operator_only", lambda request, response: None)
    app = FastAPI()
    app.include_router(api.router)
    client = TestClient(app)
    path = "/reconstruction/captures/" + CAPTURE
    one = client.post(path + "/build", json={"voxel_m": 0.01}).json()
    two = client.post(path + "/build", json={"voxel_m": 0.02}).json()
    assert one["result_id"] != two["result_id"]
    before = set(root.rglob("*"))
    history = "/reconstruction/history"
    assert client.get(history).status_code == 422
    query = "?building_id=home&level_id=first&room_id=salon"
    response = client.get(history + query)
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["total"] == 2 and data["damaged"] == 0
    assert {r["result_id"] for r in data["results"]} == {
        one["result_id"],
        two["result_id"],
    }
    assert len(data["sessions"]) == len(data["attempts"]) == 1
    assert data["attempts"][0]["manifest_sha256"] == sha256(raw_manifest).hexdigest()
    assert all(
        r["capture_sha256"] == sha256(raw_manifest).hexdigest() for r in data["results"]
    )
    assert all(
        any(a["kind"] == "glb" and a["available"] for a in r["artifacts"])
        for r in data["results"]
    )
    assert str(tmp_path) not in response.text
    assert set(root.rglob("*")) == before
    assert len(client.get(history + query + "&limit=1").json()["results"]) == 1
    assert len(client.get(history + "?scope=all").json()["sessions"]) == 2
    assert (
        client.get(history + query.replace("salon", "kitchen")).json()["results"] == []
    )
    (root / CAPTURE / one["result_id"] / "glb").unlink()
    data = client.get(history + query).json()
    result = next(r for r in data["results"] if r["result_id"] == one["result_id"])
    assert not next(a for a in result["artifacts"] if a["kind"] == "glb")["available"]

    # A group archived under the operation must refer to exact committed input.
    group = "a" * 64
    exact = "b" * 64
    wrong = "c" * 64
    for result_id, digest in (
        (exact, sha256(raw_manifest).hexdigest()),
        (wrong, "d" * 64),
    ):
        result_dir = root / "operations" / "operation" / group / result_id
        result_dir.mkdir(parents=True)
        summary = {
            "result_id": result_id,
            "group_id": group,
            "operation_id": "operation",
            "status": "pending",
            "accepted_captures": [{"capture_id": CAPTURE, "manifest_sha256": digest}],
            "artifacts": [],
            "scene": {"texture": {"area_fraction": 0.6}},
        }
        (result_dir / "summary.json").write_text(json.dumps(summary))
    data = client.get(history + query).json()
    assert data["total"] == 4 and data["damaged"] == 1
    group_result = next(r for r in data["results"] if r["result_id"] == exact)
    assert group_result["texture"] == {"area_fraction": 0.6}
    assert group_result["operation_id"] == "operation"
    assert not any(r["result_id"] == wrong for r in data["results"])
