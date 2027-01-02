import json
import sqlite3
import struct
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from PIL import Image
from test_reconstruction import document, setup

from venom_module_vision.api import routes, scans
from venom_module_vision.map_catalog import MapCatalog
from venom_module_vision.scan_sessions import CreateScan, ScanError, ScanStore
from venom_module_vision.scan_transport import (
    MAX_CHUNK_BYTES,
    TOKEN_TTL_MS,
    TRANSFER_TTL_MS,
    ScanProgress,
    TransferCommit,
)
from venom_module_vision.spatial_map import MapDocument


def neutral(source="h40", *, qualified=False):
    sensor = "h40-123" if source == "h40" else "quest"
    layer = {
        "layer_id": "surface",
        "source_id": sensor,
        "source_revision": "s1",
        "frame_id": "room",
    }
    if source == "h40":
        layer.update(
            kind="grid",
            width=2,
            height=2,
            origin=[0, 0],
            step=1,
            cells=[-1, 0, 1, -1],
        )
    else:
        layer.update(kind="polygon", vertices=[[0, 0, 0], [1, 0, 0], [1, 1, 0]])
    if qualified:
        layer["status"] = "validated"
    return {
        "schema_version": 1,
        "map_id": f"{source}-home",
        "revision": "r3",
        "previous_revision": "r2",
        "created_ms": 1000,
        "status": "validated" if qualified else "pending",
        "frame": {
            "id": "room",
            "unit": "m" if qualified or source == "quest" else "cell",
            "handedness": "right" if qualified or source == "quest" else "unknown",
            "axes": ["right", "forward", "up"],
        },
        "sources": [{"source_id": sensor, "revision": "s1"}],
        "layers": [layer],
    }


def raw_map(source="h40", **kwargs):
    return json.dumps(neutral(source, **kwargs)).encode()


def request(*sources, session_id="run_1"):
    return CreateScan(session_id=session_id, label="Room", sources=list(sources))


def comprehensive_request(session_id="scan_full"):
    return CreateScan(
        session_id=session_id,
        label="Room",
        sources=["quest"],
        scan_profile="quest_comprehensive",
        building_id="home",
        level_id="first",
        room_id="salon",
    )


def capture_payload():
    scene = neutral("quest")
    scene["frame"]["axes"] = ["right", "up", "back"]
    scene["layers"][0]["status"] = "pending"
    payloads = {
        "scene": json.dumps(scene).encode(),
        "trajectory": b'{"tracked":true}\n',
        "rgb": b"a" * MAX_CHUNK_BYTES + b"b",
    }
    manifest = {
        "schema_version": 2,
        "capture_id": "capture-" + "a" * 32,
        "source": "quest-native",
        "started_at": "2027-01-02T00:00:00Z",
        "finished_at": "2027-01-02T00:01:00Z",
        "artifacts": [
            {
                "artifact_id": key,
                "modality": key,
                "path": f"data/{key}.bin",
                "media_type": "application/json"
                if key == "scene"
                else "application/octet-stream",
                "size_bytes": len(raw),
                "sha256": sha256(raw).hexdigest(),
            }
            for key, raw in payloads.items()
        ],
        "statuses": {"depth": "unavailable"},
    }
    return manifest, payloads


def test_capture_bundle_resumable_immutable_verified_and_room_bound(tmp_path):
    path = tmp_path / "scans.sqlite3"
    catalog = MapCatalog(tmp_path / "maps")
    store = ScanStore(path)
    store.create(comprehensive_request())
    store.create(comprehensive_request("other"))
    manifest, payloads = capture_payload()
    raw = json.dumps(manifest).encode()
    capture = manifest["capture_id"]
    token = store.issue_token("scan_full", "quest").token
    begin = store.begin_bundle("scan_full", raw, token)
    assert begin.status == "uploading"
    assert begin.manifest_sha256 == sha256(raw).hexdigest()
    with pytest.raises(ScanError, match="scan_transfer_denied"):
        store.bundle_view("scan_full", capture, "invalid")
    with pytest.raises(ScanError, match="scan_transfer_conflict"):
        store.begin_bundle("other", raw, None)
    with pytest.raises(ScanError, match="scan_transfer_conflict"):
        store.begin_bundle("scan_full", raw + b" ", token)
    with pytest.raises(ScanError, match="scan_not_ready"):
        store.commit_bundle("scan_full", capture, token)
    with pytest.raises(ScanError, match="scan_not_ready"):
        store.finish("scan_full", catalog)
    with pytest.raises(ScanError, match="scan_transfer_conflict"):
        store.upload_map("scan_full", "quest", payloads["scene"])

    def upload(store, artifact, seq, data):
        return store.upload_bundle_chunk(
            "scan_full", capture, artifact, seq, sha256(data).hexdigest(), data, token
        )

    first = payloads["rgb"][:MAX_CHUNK_BYTES]
    with pytest.raises(ScanError, match="scan_transfer_conflict"):
        upload(store, "rgb", 1, b"b")
    uploaded = upload(store, "rgb", 0, first)
    store = ScanStore(path)
    assert store.begin_bundle("scan_full", raw, token) == uploaded
    assert upload(store, "rgb", 0, first) == uploaded
    with pytest.raises(ScanError, match="scan_transfer_conflict"):
        upload(store, "rgb", 0, b"c" * MAX_CHUNK_BYTES)
    assert (
        store.get("scan_full").sources[0].bundle.artifacts[2].received_bytes
        == MAX_CHUNK_BYTES
    )
    upload(store, "rgb", 1, b"b")
    upload(store, "scene", 0, payloads["scene"])
    upload(store, "trajectory", 0, payloads["trajectory"])
    committed = store.commit_bundle("scan_full", capture, token)
    assert committed.status == "committed" and all(
        a.verified for a in committed.artifacts
    )
    assert store.read_bundle(capture) == committed
    assert store.read_bundle_artifact(capture, "rgb") == payloads["rgb"]
    assert store.commit_bundle("scan_full", capture, token) == committed
    assert not catalog.summaries()
    finished = store.finish("scan_full", catalog)
    assert finished.status == "finished"
    assert store.get("scan_full").sources[0].bundle.status == "committed"
    record = catalog.get(committed.map.map_id, committed.map.revision)
    assert record.document.room == "salon" and record.document.status == "pending"
    assert record.document.metadata["scan_capture"]["capture_id"] == capture
    assert store.read_bundle_artifact(capture, "rgb") == payloads["rgb"]


def test_committed_child_attempts_release_active_transfer_capacity(
    tmp_path, monkeypatch
):
    monkeypatch.setattr("venom_module_vision.scan_sessions.MAX_OPEN_SESSIONS", 2)
    store = ScanStore(tmp_path / "scans.sqlite3")
    catalog = MapCatalog(tmp_path / "maps")
    root_id = "scan_full"
    store.create(comprehensive_request(root_id))
    captures = []

    for index in range(10):
        manifest, payloads = capture_payload()
        # A small verified artefact is sufficient for the capacity regression.
        payloads["rgb"] = b"rgb"
        manifest["artifacts"][-1]["size_bytes"] = len(payloads["rgb"])
        manifest["artifacts"][-1]["sha256"] = sha256(payloads["rgb"]).hexdigest()
        capture = "capture-" + f"{index:032x}"
        manifest["capture_id"] = capture
        raw = json.dumps(manifest).encode()
        attempt = store.begin_attempt(root_id, raw)
        if index:
            # One root plus one unfinished child still fills the active quota.
            other_manifest = {**manifest, "capture_id": "capture-" + "f" * 32}
            with pytest.raises(ScanError, match="scan_capacity"):
                store.begin_attempt(root_id, json.dumps(other_manifest).encode())
            with pytest.raises(ScanError, match="scan_capacity"):
                store.create(comprehensive_request("other"))
        for key, data in payloads.items():
            store.upload_bundle_chunk(
                attempt.session_id,
                capture,
                key,
                0,
                sha256(data).hexdigest(),
                data,
                None,
            )
        receipt = store.commit_bundle(attempt.session_id, capture, None)
        assert receipt.status == "committed"
        assert store.begin_attempt(root_id, raw) == receipt
        captures.append((capture, receipt, raw))

    attempts = store.attempts(root_id)
    assert len(attempts) == 10
    assert all(item.status == "open" for item in attempts)
    assert all(item.transfer_status == "committed" for item in attempts)
    assert not catalog.summaries()
    assert store.create(comprehensive_request("other")).status == "open"
    capture, receipt, raw = captures[1]
    assert store.read_bundle_artifact(capture, "rgb") == b"rgb"
    finished = store.finish(receipt.session_id, catalog)
    assert finished.status == "finished"
    assert (
        catalog.get(receipt.map.map_id, receipt.map.revision).reference() == receipt.map
    )
    retry = store.begin_attempt(root_id, raw)
    assert retry.session_id == receipt.session_id and retry.status == "committed"
    assert store.get(root_id).status == "open"


def test_capture_bundle_rejects_bad_paths_and_whole_file_hash(tmp_path):
    store = ScanStore(tmp_path / "scans.sqlite3")
    store.create(comprehensive_request())
    manifest, payloads = capture_payload()
    manifest["artifacts"][0]["path"] = "../scene.json"
    with pytest.raises(ValueError):
        store.begin_bundle("scan_full", json.dumps(manifest).encode(), None)
    manifest, payloads = capture_payload()
    manifest["artifacts"][1]["sha256"] = "f" * 64
    capture = manifest["capture_id"]
    store.begin_bundle("scan_full", json.dumps(manifest).encode(), None)
    for key, raw in payloads.items():
        for seq, start in enumerate(range(0, len(raw), MAX_CHUNK_BYTES)):
            chunk = raw[start : start + MAX_CHUNK_BYTES]
            store.upload_bundle_chunk(
                "scan_full", capture, key, seq, sha256(chunk).hexdigest(), chunk, None
            )
    with pytest.raises(ScanError, match="scan_hash_mismatch"):
        store.commit_bundle("scan_full", capture, None)
    store.cancel("scan_full")
    with pytest.raises(ScanError, match="scan_bundle_not_found"):
        store.read_bundle(capture)
    store.create(comprehensive_request("new"))
    with pytest.raises(ScanError, match="scan_transfer_conflict"):
        store.begin_bundle("new", json.dumps(manifest).encode(), None)


def reconstruction(capture=None):
    records = [setup().model_dump(mode="json"), capture or document()]
    return ("\n".join(json.dumps(record) for record in records) + "\n").encode()


def test_session_persists_pending_maps_without_activation(tmp_path):
    path = tmp_path / "scans.sqlite3"
    catalog = MapCatalog(tmp_path / "maps")
    store = ScanStore(path)
    assert store.list() == []
    assert not path.exists()
    created = store.create(request("h40", "quest"))
    assert store.create(request("h40", "quest")) == created
    with pytest.raises(ScanError, match="scan_conflict"):
        store.create(request("quest"))
    with pytest.raises(ScanError, match="scan_not_ready"):
        store.finish("run_1", catalog)

    store = ScanStore(path)
    assert store.get("run_1") == created
    unavailable = store.capture("run_1", "quest")
    assert unavailable.sources[1].status == "unavailable"
    assert unavailable.sources[1].error == "manual_upload_required"

    first = store.upload_map("run_1", "h40", raw_map(qualified=True))
    assert first.sources[0].status == "ready"
    assert first.sources[0].map.map_id == "scan-run_1-h40"
    assert first.sources[0].input_map.revision == "r3"
    assert store.upload_map("run_1", "h40", raw_map(qualified=True)) == first
    with pytest.raises(ScanError, match="scan_not_ready"):
        store.finish("run_1", catalog)
    ready = store.upload_map("run_1", "quest", raw_map("quest"))
    assert all(item.status == "ready" for item in ready.sources)
    assert not catalog.summaries()
    assert catalog.active() is None

    finished = store.finish("run_1", catalog)
    assert finished.status == "finished"
    assert all(item.status == "published" for item in finished.sources)
    assert store.finish("run_1", catalog) == finished
    assert ScanStore(path).list() == [finished]
    assert len(catalog.summaries()) == 2
    for item in finished.sources:
        record = catalog.get(item.map.map_id, item.map.revision)
        assert record.reference() == item.map
        assert record.document.status == "pending"
        assert record.document.previous_revision is None
        assert record.document.metadata["scan_session"]["input_map"] == (
            item.input_map.model_dump(mode="json")
        )
    assert catalog.active() is None
    with pytest.raises(ScanError, match="scan_not_open"):
        store.cancel("run_1")


def test_failed_retry_and_cancel(tmp_path):
    store = ScanStore(tmp_path / "scans.sqlite3")
    catalog = MapCatalog(tmp_path / "maps")
    store.create(request("h40"))
    with pytest.raises(ScanError, match="source_not_selected"):
        store.upload_map("run_1", "quest", raw_map("quest"))
    with pytest.raises(ScanError, match="invalid_scan_map"):
        store.upload_map("run_1", "h40", raw_map("quest"))
    assert store.get("run_1").sources[0].status == "failed"
    ready = store.upload_map("run_1", "h40", raw_map())
    with pytest.raises(ScanError, match="invalid_scan_map"):
        store.upload_map("run_1", "h40", b"{bad")
    current = store.get("run_1").sources[0]
    assert current.status == "ready"
    assert current.error == "invalid_scan_map"
    assert current.map == ready.sources[0].map
    assert store.upload_map("run_1", "h40", raw_map()).sources[0].error is None
    cancelled = store.cancel("run_1")
    assert cancelled.status == "cancelled"
    assert cancelled.sources[0].map is None
    assert store.cancel("run_1") == cancelled
    with pytest.raises(ScanError, match="scan_not_open"):
        store.upload_map("run_1", "h40", raw_map())
    assert catalog.summaries() == []


def test_reconstruction_uses_qualified_m06_evidence(tmp_path):
    store = ScanStore(tmp_path / "scans.sqlite3")
    catalog = MapCatalog(tmp_path / "maps")
    store.create(request("usb"))
    capture = document()
    wrong = deepcopy(capture)
    wrong["evidence"]["depth_sha256"] = "0" * 64
    with pytest.raises(ScanError, match="invalid_reconstruction"):
        store.upload_reconstruction("run_1", BytesIO(reconstruction(wrong)))
    assert store.get("run_1").sources[0].status == "failed"
    raw = reconstruction(capture)
    ready = store.upload_reconstruction("run_1", BytesIO(raw))
    source = ready.sources[0]
    assert source.status == "ready"
    assert source.sample_count == 1
    assert source.point_count == 1
    assert source.input_sha256 == sha256(raw).hexdigest()
    assert store.upload_reconstruction("run_1", BytesIO(raw)) == ready
    assert store.finish("run_1", catalog).status == "finished"
    record = catalog.get(source.map.map_id, source.map.revision)
    assert record.document.frame.unit == "m"
    assert record.document.status == "pending"
    assert record.document.layers[0].kind == "pointcloud"
    assert (
        record.document.metadata["scan_session"]["input_sha256"] == source.input_sha256
    )


def test_interrupted_finish_is_idempotent(tmp_path, monkeypatch):
    store = ScanStore(tmp_path / "scans.sqlite3")
    catalog = MapCatalog(tmp_path / "maps")
    store.create(request("h40", "quest"))
    store.upload_map("run_1", "h40", raw_map())
    store.upload_map("run_1", "quest", raw_map("quest"))
    publish = catalog.import_map

    def interrupt_after_publication(document):
        result = publish(document)
        if document.map_id.endswith("-quest"):
            raise OSError("disk interruption after publishing")
        return result

    monkeypatch.setattr(catalog, "import_map", interrupt_after_publication)
    with pytest.raises(ScanError, match="scan_storage_unavailable"):
        store.finish("run_1", catalog)
    interrupted = store.get("run_1")
    assert interrupted.status == "finalizing"
    assert [item.status for item in interrupted.sources] == ["published", "ready"]
    assert interrupted.sources[1].error == "scan_storage_unavailable"
    assert len(catalog.summaries()) == 2
    with pytest.raises(ScanError, match="scan_not_open"):
        store.cancel("run_1")
    with pytest.raises(ScanError, match="scan_not_open"):
        store.upload_map("run_1", "quest", raw_map("quest"))
    monkeypatch.setattr(catalog, "import_map", publish)
    reopened = ScanStore(store.path)
    finished = reopened.finish("run_1", catalog)
    assert finished.status == "finished"
    assert all(item.status == "published" for item in finished.sources)
    assert all(item.error is None for item in finished.sources)
    assert len(catalog.summaries()) == 2


def test_catalogue_conflict_does_not_freeze_open_session(tmp_path):
    store = ScanStore(tmp_path / "scans.sqlite3")
    catalog = MapCatalog(tmp_path / "maps")
    store.create(request("h40"))
    store.upload_map("run_1", "h40", raw_map())
    conflicting = neutral()
    conflicting.update(map_id="scan-run_1-h40", revision="r1", previous_revision=None)
    catalog.import_map(MapDocument.model_validate(conflicting))
    with pytest.raises(ScanError, match="map_revision_conflict"):
        store.finish("run_1", catalog)
    assert store.get("run_1").status == "open"
    assert store.cancel("run_1").status == "cancelled"


def test_concurrent_finish(tmp_path):
    store = ScanStore(tmp_path / "scans.sqlite3")
    catalog = MapCatalog(tmp_path / "maps")
    store.create(request("h40"))
    store.upload_map("run_1", "h40", raw_map())
    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = list(
            pool.map(lambda _: store.finish("run_1", catalog), range(2))
        )
    assert first == second
    assert first.status == "finished"
    assert len(catalog.summaries()) == 1


@pytest.fixture
def client(tmp_path, monkeypatch):
    operations = []
    transport = SimpleNamespace(
        is_localhost_request=lambda request: request.client.host == "127.0.0.1",
        is_same_origin_request=lambda request: (
            request.headers.get("origin") == "http://localhost"
        ),
        require_operator_request=lambda request: None,
    )
    policy = SimpleNamespace(
        resolve_module_state_path=lambda **kwargs: tmp_path / kwargs["file_name"],
        ensure_module_mutation_allowed=lambda **kwargs: operations.append(kwargs),
    )
    monkeypatch.setitem(sys.modules, "venom_core.api.transport_access", transport)
    monkeypatch.setitem(sys.modules, "venom_core.core.module_data_policy", policy)
    app = FastAPI()
    app.include_router(routes.router)
    with TestClient(
        app, base_url="http://localhost", client=("127.0.0.1", 5001)
    ) as api:
        yield api, policy, operations


BASE = "/api/vision/v1/scans"


def test_capture_bundle_api_and_operator_only_artifact_stream(client):
    api, _, _ = client
    manifest, payloads = capture_payload()
    capture = manifest["capture_id"]
    assert (
        api.post(BASE, json=comprehensive_request().model_dump(mode="json")).status_code
        == 200
    )
    url = BASE + "/scan_full"
    token = api.post(url + "/transfer-token", json={"source": "quest"}).json()["token"]
    auth = {"authorization": "Bearer " + token}
    response = api.post(url + "/bundle/manifest", json=manifest, headers=auth)
    assert response.status_code == 200, response.text
    rgb_url = url + "/bundle/artifacts/rgb"
    assert api.get(rgb_url).status_code == 409
    assert api.get(rgb_url, headers=auth).status_code == 403
    for key, raw in payloads.items():
        for seq, start in enumerate(range(0, len(raw), MAX_CHUNK_BYTES)):
            chunk = raw[start : start + MAX_CHUNK_BYTES]
            query = {"capture_id": capture, "artifact_id": key, "seq": seq}
            response = api.post(
                url + "/bundle/chunks",
                params=query,
                content=chunk,
                headers={
                    **auth,
                    "content-type": "application/octet-stream",
                    "x-chunk-sha256": sha256(chunk).hexdigest(),
                },
            )
            assert response.status_code == 200, response.text
    response = api.post(
        url + "/bundle/commit", params={"capture_id": capture}, headers=auth
    )
    assert response.status_code == 200, response.text
    summary = api.get(url).json()["sources"][0]["bundle"]
    assert summary["statuses"] == {"depth": "unavailable"}
    assert "manifest" not in summary
    response = api.get(rgb_url)
    assert response.status_code == 200 and response.content == payloads["rgb"]
    assert response.headers["cache-control"] == "no-store"
    assert int(response.headers["content-length"]) == len(payloads["rgb"])
    assert api.get(rgb_url, headers=auth).status_code == 403
    assert (
        api.get(rgb_url, params={"capture_id": "capture-" + "b" * 32}).status_code
        == 409
    )


def test_operation_admits_independent_capture_attempts(client):
    api, _, _ = client
    assert (
        api.post(BASE, json=comprehensive_request().model_dump(mode="json")).status_code
        == 200
    )
    assert (
        api.post(
            BASE, json=comprehensive_request("other").model_dump(mode="json")
        ).status_code
        == 200
    )
    root = BASE + "/scan_full"
    waiting = api.get(root + "/attempts").json()
    assert waiting["operation_id"] == "scan_full"
    assert waiting["attempts"][0]["transfer_status"] == "waiting"

    ids = []
    maps = []
    manifests = []
    for index in range(2):
        manifest, payloads = capture_payload()
        capture = "capture-" + str(index + 1) * 32
        manifest["capture_id"] = capture
        manifest["tracking_epoch"] = index + 10
        manifest["metadata"] = {"coverage": {"head_pitch_max_deg": index + 1}}
        raw = json.dumps(manifest).encode()
        manifests.append(raw)
        response = api.post(
            root + "/attempts/manifest",
            content=raw,
            headers={"content-type": "application/json"},
        )
        assert response.status_code == 200, response.text
        target_id = response.json()["session_id"]
        ids.append(target_id)
        target = BASE + "/" + target_id
        for key, data in payloads.items():
            for seq, start in enumerate(range(0, len(data), MAX_CHUNK_BYTES)):
                chunk = data[start : start + MAX_CHUNK_BYTES]
                response = api.post(
                    target + "/bundle/chunks",
                    params={"capture_id": capture, "artifact_id": key, "seq": seq},
                    content=chunk,
                    headers={
                        "x-chunk-sha256": sha256(chunk).hexdigest(),
                        "content-type": "application/octet-stream",
                    },
                )
                assert response.status_code == 200, response.text
        response = api.post(target + "/bundle/commit", params={"capture_id": capture})
        assert response.status_code == 200, response.text
        maps.append(response.json()["map"]["map_id"])
        retry = api.post(
            root + "/attempts/manifest",
            content=raw,
            headers={"content-type": "application/json"},
        )
        assert retry.json()["session_id"] == target_id
        assert retry.json()["status"] == "committed"
    assert ids[0] == "scan_full" and ids[0] != ids[1]
    assert maps[0] != maps[1]
    child = api.get(BASE + "/" + ids[1]).json()
    assert child["parent_session_id"] == "scan_full"
    assert child["room_id"] == "salon"
    attempts = api.get(root).json()["attempts"]
    assert child["attempts"] == attempts
    assert api.get(root + "/attempts").json()["attempts"] == attempts
    assert [item["tracking_epoch"] for item in attempts] == [10, 11]
    assert [item["coverage"]["head_pitch_max_deg"] for item in attempts] == [1, 2]
    for item in attempts:
        assert item["transfer_status"] == "committed"
        assert item["completeness"]["status"] == "partial"
        assert item["completeness"]["depth"] == "missing"
        assert item["modality_counts"]["scene"] == {"total": 1, "verified": 1}
        assert item["artifacts_total"] == item["artifacts_verified"] == 3
    assert (
        api.post(
            root + "/attempts/manifest",
            content=manifests[1] + b" ",
            headers={"content-type": "application/json"},
        ).status_code
        == 409
    )
    assert (
        api.post(
            BASE + "/other/attempts/manifest",
            content=manifests[1],
            headers={"content-type": "application/json"},
        ).status_code
        == 409
    )
    token = api.post(root + "/transfer-token", json={"source": "quest"}).json()["token"]
    assert (
        api.get(
            root + "/attempts", headers={"authorization": "Bearer " + token}
        ).status_code
        == 403
    )
    assert (
        api.post(
            root + "/attempts/manifest",
            content=manifests[1],
            headers={
                "authorization": "Bearer " + token,
                "content-type": "application/json",
            },
        ).status_code
        == 403
    )
    assert api.post(root + "/finish").status_code == 200
    retry = api.post(
        root + "/attempts/manifest",
        content=manifests[1],
        headers={"content-type": "application/json"},
    )
    assert retry.json()["session_id"] == ids[1]
    manifest, _ = capture_payload()
    assert api.post(root + "/attempts/manifest", json=manifest).status_code == 409


def test_depth_preview_uses_verified_observation_dimensions(client):
    api, _, _ = client
    manifest, payloads = capture_payload()
    payloads["depth"] = struct.pack("<4f", 0.3, 3.0, float("nan"), 0.0)
    payloads["observations"] = (
        json.dumps(
            {
                "depth": {
                    "artifact_id": "depth",
                    "width": 2,
                    "height": 2,
                    "valid": True,
                    "encoding": "float32-le-meters",
                }
            }
        ).encode()
        + b"\n"
    )
    for key in ("depth", "observations"):
        raw = payloads[key]
        manifest["artifacts"].append(
            {
                "artifact_id": key,
                "modality": key,
                "path": key + ".bin",
                "media_type": "application/octet-stream",
                "size_bytes": len(raw),
                "sha256": sha256(raw).hexdigest(),
            }
        )
    assert (
        api.post(BASE, json=comprehensive_request().model_dump(mode="json")).status_code
        == 200
    )
    url = BASE + "/scan_full/bundle"
    assert api.post(url + "/manifest", json=manifest).status_code == 200
    for key, raw in payloads.items():
        for seq, start in enumerate(range(0, len(raw), MAX_CHUNK_BYTES)):
            chunk = raw[start : start + MAX_CHUNK_BYTES]
            assert (
                api.post(
                    url + "/chunks",
                    params={
                        "capture_id": manifest["capture_id"],
                        "artifact_id": key,
                        "seq": seq,
                    },
                    content=chunk,
                    headers={
                        "content-type": "application/octet-stream",
                        "x-chunk-sha256": sha256(chunk).hexdigest(),
                    },
                ).status_code
                == 200
            )
    assert (
        api.post(
            url + "/commit", params={"capture_id": manifest["capture_id"]}
        ).status_code
        == 200
    )
    response = api.get(url + "/artifacts/depth/preview")
    assert (
        response.status_code == 200 and response.headers["content-type"] == "image/png"
    )
    image = Image.open(BytesIO(response.content))
    assert image.size == (2, 2)
    assert image.getpixel((0, 0))[0] > image.getpixel((1, 0))[0]
    assert image.getpixel((0, 1))[3] == image.getpixel((1, 1))[3] == 0


def test_scan_api(client):
    api, _, operations = client
    assert api.get(BASE).json() == {"sessions": []}
    assert (
        api.post(BASE, json={"label": "Room", "sources": ["h40", "h40"]}).status_code
        == 422
    )
    created = api.post(
        BASE, json={"session_id": "scan1", "label": "Room", "sources": ["h40"]}
    )
    assert created.status_code == 200
    assert created.headers["cache-control"] == "no-store"
    url = BASE + "/scan1"
    assert api.get(url).json() == created.json()
    assert (
        api.post(url + "/capture", json={"source": "h40"}).json()["sources"][0][
            "status"
        ]
        == "unavailable"
    )
    assert api.post(url + "/finish").status_code == 409
    ready = api.post(url + "/map?source=h40", json=neutral())
    assert ready.status_code == 200
    assert ready.json()["sources"][0]["status"] == "ready"
    assert api.post(url + "/finish").json()["status"] == "finished"
    assert api.post(url + "/cancel").status_code == 409
    assert api.get(BASE + "/missing").status_code == 404
    assert any(item["operation_name"] == "finish_scan" for item in operations)


def test_api_auth_permissions_and_limits(client, monkeypatch):
    api, policy, _ = client
    assert api.get(BASE, headers={"origin": "http://external"}).status_code == 403
    assert (
        api.post(
            BASE, content="bad", headers={"sec-fetch-site": "cross-site"}
        ).status_code
        == 403
    )
    assert api.post(BASE, content="{}").status_code == 415
    assert (
        api.post(
            BASE,
            json={"session_id": "run_1", "label": "Room", "sources": ["usb", "h40"]},
        ).status_code
        == 200
    )
    url = BASE + "/run_1"
    assert api.post(url + "/map?source=usb", json=neutral()).status_code == 422
    assert (
        api.post(
            url + "/reconstruction",
            content=b"{}",
            headers={"content-type": "application/json"},
        ).status_code
        == 415
    )
    with monkeypatch.context() as context:
        context.setattr(scans, "MAX_MAP_BYTES", 10)
        assert api.post(url + "/map?source=h40", json=neutral()).status_code == 413
        context.setattr(scans, "MAX_RECONSTRUCTION_BYTES", 10)
        assert (
            api.post(
                url + "/reconstruction",
                content=reconstruction(),
                headers={"content-type": "application/x-ndjson"},
            ).status_code
            == 413
        )
    good = api.post(
        url + "/reconstruction",
        content=reconstruction(),
        headers={"content-type": "application/x-ndjson"},
    )
    assert good.status_code == 200

    def deny(**kwargs):
        raise PermissionError("secret_policy")

    monkeypatch.setattr(policy, "ensure_module_mutation_allowed", deny)
    denied = api.post(url + "/cancel")
    assert denied.status_code == 403
    assert "secret_policy" not in denied.text
    transport = sys.modules["venom_core.api.transport_access"]

    def refuse(_request):
        raise HTTPException(403, "secret_policy")

    monkeypatch.setattr(transport, "require_operator_request", refuse)
    denied = api.get(url)
    assert denied.status_code == 403
    assert "secret_policy" not in denied.text


def test_cancel_after_concurrent_catalogue_conflict(tmp_path, monkeypatch):
    monkeypatch.setattr("venom_module_vision.scan_sessions.MAX_OPEN_SESSIONS", 1)
    store = ScanStore(tmp_path / "scans.sqlite3")
    catalog = MapCatalog(tmp_path / "maps")
    store.create(request("h40", "quest"))
    store.upload_map("run_1", "h40", raw_map())
    store.upload_map("run_1", "quest", raw_map("quest"))
    publish = catalog.import_map
    conflicting = neutral("quest")
    conflicting.update(map_id="scan-run_1-quest", revision="r1", previous_revision=None)
    other_document = MapDocument.model_validate(conflicting)

    def publish_with_race(document):
        result = publish(document)
        if document.map_id.endswith("-h40"):
            publish(other_document)
        return result

    monkeypatch.setattr(catalog, "import_map", publish_with_race)
    with pytest.raises(ScanError, match="map_revision_conflict"):
        store.finish("run_1", catalog)
    blocked = store.get("run_1")
    assert blocked.status == "finalizing"
    assert [item.status for item in blocked.sources] == ["published", "ready"]
    assert blocked.sources[1].error == "map_revision_conflict"
    with pytest.raises(ScanError, match="scan_capacity"):
        store.create(request("quest", session_id="next"))
    cancelled = store.cancel("run_1")
    assert cancelled.status == "cancelled"
    assert cancelled.sources[0].map == blocked.sources[0].map
    assert cancelled.sources[1].map is None
    assert catalog.get("scan-run_1-h40", "r1").reference() == cancelled.sources[0].map
    assert catalog.get("scan-run_1-quest", "r1").document == other_document
    assert store.cancel("run_1") == cancelled
    with pytest.raises(ScanError, match="scan_not_open"):
        store.finish("run_1", catalog)
    assert store.create(request("quest", session_id="next")).status == "open"


def hash_bytes(raw):
    return sha256(raw).hexdigest()


def test_legacy_record_migrates_on_write(tmp_path):
    path = tmp_path / "scans.db"
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute(
            "CREATE TABLE sessions (id TEXT PRIMARY KEY, record TEXT NOT NULL)"
        )
        connection.execute(
            "CREATE TABLE artifacts (session_id TEXT NOT NULL, source TEXT NOT NULL, "
            "document BLOB NOT NULL, PRIMARY KEY(session_id, source))"
        )
        connection.execute(
            "INSERT INTO sessions VALUES (?, ?)",
            (
                "run_1",
                json.dumps(
                    {
                        "schema_version": 1,
                        "session_id": "run_1",
                        "label": "Room",
                        "status": "open",
                        "created_ms": 1,
                        "updated_ms": 1,
                        "sources": [
                            {
                                "source": "quest",
                                "input_kind": "map",
                                "status": "waiting",
                            }
                        ],
                    }
                ),
            ),
        )
    store = ScanStore(path)
    scan = store.get("run_1")
    assert scan.sources[0].contribution == "geometry"
    assert "chunk_transfer" in scan.sources[0].capabilities
    assert store.create(request("quest")) == scan
    with pytest.raises(ScanError, match="scan_transfer_denied"):
        store.transfer_view("run_1", "quest", "invalid")
    token = store.issue_token("run_1", "quest")
    assert store.transfer_view("run_1", "quest", token.token).transfer.next_seq == 0


def test_chunk_transfer_webxr_restart_retry_preview(client):
    api, _, _ = client
    created = api.post(
        BASE,
        json={
            "session_id": "quest_xr",
            "label": "Room",
            "sources": ["quest", "h40"],
            "building_id": "home",
            "level_id": "ground",
        },
    )
    assert created.status_code == 200
    url = BASE + "/quest_xr"
    scoped = api.post(url + "/transfer-token", json={"source": "quest"}).json()
    token = {"Authorization": "Bearer " + scoped["token"]}
    assert api.get(url, headers=token).status_code == 403
    assert api.post(url + "/finish", headers=token).status_code == 403
    assert api.get(url + "/preview?source=quest", headers=token).status_code == 403
    assert api.get(url + "/transfer?source=h40", headers=token).status_code == 403
    assert (
        api.get(BASE + "/other/transfer?source=quest", headers=token).status_code == 403
    )
    assert (
        api.get(
            url + "/transfer?source=quest",
            headers={**token, "origin": "http://untrusted"},
        ).status_code
        == 403
    )
    assert api.get(url + "/preview?source=quest").status_code == 404
    progress = {
        "seq": 0,
        "status": "capturing",
        "detected_ms": 21,
        "monotonic_ms": 10,
        "frame_id": "head",
        "accepted_count": 1,
        "pose": {
            "kind": "headset",
            "tracking": "tracked",
            "position_m": [0, 1, 0],
            "orientation": [0, 0, 0, 1],
        },
    }
    progress_url = url + "/progress?source=quest"
    first = api.post(progress_url, json=progress, headers=token)
    assert first.status_code == 200
    assert first.json()["progress"]["received_ms"] > 0
    assert api.post(progress_url, json=progress, headers=token).json() == first.json()
    assert (
        api.post(
            progress_url, json={**progress, "status": "paused"}, headers=token
        ).status_code
        == 409
    )
    assert (
        api.post(progress_url, json={**progress, "seq": 2}, headers=token).status_code
        == 409
    )
    raw = (Path(__file__).parent / "fixtures" / "quest_webxr_scan_v1.json").read_bytes()
    chunks = [raw[:250], raw[250:]]

    def upload(seq, data, digest=None):
        return api.post(
            url + f"/chunks?source=quest&seq={seq}",
            content=data,
            headers={
                **token,
                "Content-Type": "application/octet-stream",
                "X-Chunk-SHA256": digest or hash_bytes(data),
            },
        )

    assert upload(1, chunks[1]).status_code == 409
    assert upload(0, chunks[0], "0" * 64).status_code == 422
    staged = upload(0, chunks[0])
    assert staged.status_code == 200
    assert staged.json()["transfer"]["next_seq"] == 1
    assert upload(0, chunks[0]).json() == staged.json()
    assert upload(0, b"conflict").status_code == 409
    assert (
        api.get(url + "/transfer?source=quest", headers=token).json() == staged.json()
    )
    commit_url = url + "/commit?source=quest"
    commit = {"chunk_count": 2, "format": "map", "sha256": hash_bytes(raw)}
    assert api.post(commit_url, json=commit, headers=token).status_code == 409
    assert upload(1, chunks[1]).status_code == 200
    assert (
        api.post(
            commit_url, json={**commit, "sha256": "0" * 64}, headers=token
        ).status_code
        == 422
    )
    success = api.post(commit_url, json=commit, headers=token)
    assert success.status_code == 200, success.text
    result = success.json()
    assert result["transfer"]["committed_sha256"] == hash_bytes(raw)
    assert api.post(commit_url, json=commit, headers=token).json() == result
    assert upload(0, chunks[0]).json() == result
    assert (
        api.post(
            commit_url, json={**commit, "chunk_count": 1}, headers=token
        ).status_code
        == 409
    )
    preview = api.get(url + "/preview?source=quest").json()
    assert preview["sha256"] == result["map"]["sha256"]
    assert preview["document"]["map_id"] == result["map"]["map_id"]
    assert preview["document"]["building"] == "home"
    assert preview["document"]["level"] == "ground"
    assert preview["document"]["sources"][0]["captured_ms"] is None
    assert preview["document"]["status"] == "pending"
    assert api.post(url + "/finish").status_code == 409
    assert api.post(url + "/map?source=h40", json=neutral()).status_code == 200
    finished = api.post(url + "/finish")
    assert finished.status_code == 200
    assert finished.json()["status"] == "finished"
    assert api.get(url + "/preview?source=quest").status_code == 404
    assert (
        api.post(commit_url, json=commit, headers=token).json()["session_status"]
        == "finished"
    )


def test_observation_only_requires_manifest_and_never_catalogues(tmp_path):
    store = ScanStore(tmp_path / "scans.db")
    catalogue = MapCatalog(tmp_path / "maps")
    scan = store.create(
        CreateScan(
            session_id="run_1",
            label="Room",
            sources=["usb"],
            contributions={"usb": "observation"},
            scan_kind="observation",
        )
    )
    assert scan.sources[0].input_kind == "evidence"
    with pytest.raises(ScanError, match="scan_not_ready"):
        store.finish("run_1", catalogue)
    with pytest.raises(ScanError, match="scan_contribution_mismatch"):
        store.upload_reconstruction("run_1", BytesIO(reconstruction()))
    token = store.issue_token("run_1", "usb").token
    raw = json.dumps(
        {
            "schema_version": 1,
            "observations": [
                {
                    "seq": 0,
                    "kind": "ir",
                    "artifact_sha256": "a" * 64,
                    "monotonic_ms": 12,
                    "capture_session_id": "survey",
                    "capture_sequence": 1,
                }
            ],
        }
    ).encode()
    store.upload_chunk("run_1", "usb", 0, hash_bytes(raw), raw, token)
    with pytest.raises(ScanError, match="scan_contribution_mismatch"):
        store.commit_transfer(
            "run_1",
            "usb",
            TransferCommit(
                chunk_count=1,
                sha256=hash_bytes(raw),
                format="map",
            ),
            token,
        )
    ready = store.commit_transfer(
        "run_1",
        "usb",
        TransferCommit(
            chunk_count=1,
            sha256=hash_bytes(raw),
            format="evidence",
        ),
        token,
    )
    assert ready.map is None
    assert ready.evidence.observations[0].kind == "ir"
    assert ready.evidence.sha256 == hash_bytes(raw)
    assert ready.status == "ready"
    finished = ScanStore(store.path).finish("run_1", catalogue)
    assert finished.sources[0].evidence == ready.evidence
    assert finished.sources[0].status == "published"
    assert finished.status == "finished"
    assert catalogue.summaries() == []


def test_transfer_expiry_rotation_reset_and_cancel(tmp_path, monkeypatch):
    clock = 100
    monkeypatch.setattr("venom_module_vision.scan_sessions._now", lambda: clock)
    store = ScanStore(tmp_path / "scans.db")
    store.create(request("quest"))
    old = store.issue_token("run_1", "quest")
    raw = raw_map("quest")
    store.upload_chunk("run_1", "quest", 0, hash_bytes(raw), raw, old.token)
    clock += TOKEN_TTL_MS
    with pytest.raises(ScanError, match="scan_transfer_denied"):
        store.transfer_view("run_1", "quest", old.token)
    token = store.issue_token("run_1", "quest")
    assert store.transfer_view("run_1", "quest", token.token).transfer.next_seq == 1
    clock += TRANSFER_TTL_MS
    assert store.transfer_view("run_1", "quest", None).transfer.next_seq == 0
    token = store.issue_token("run_1", "quest")
    assert store.get("run_1").sources[0].error == "scan_transfer_expired"
    store.upload_chunk("run_1", "quest", 0, hash_bytes(raw), raw, token.token)
    reset = store.issue_token("run_1", "quest", reset=True)
    with pytest.raises(ScanError, match="scan_transfer_denied"):
        store.transfer_view("run_1", "quest", token.token)
    assert store.transfer_view("run_1", "quest", reset.token).transfer.next_seq == 0
    store.upload_chunk("run_1", "quest", 0, hash_bytes(raw), raw, reset.token)
    assert store.cancel("run_1").status == "cancelled"
    with pytest.raises(ScanError, match="scan_transfer_denied"):
        store.transfer_view("run_1", "quest", reset.token)
    with closing(sqlite3.connect(store.path)) as connection:
        assert (
            connection.execute("SELECT COUNT(*) FROM transfer_chunks").fetchone()[0]
            == 0
        )
        assert (
            connection.execute("SELECT COUNT(*) FROM transfer_tokens").fetchone()[0]
            == 0
        )


def test_transfer_concurrent_chunk_and_commit_and_manual_fallback(tmp_path):
    store = ScanStore(tmp_path / "scans.db")
    store.create(request("quest"))
    raw = raw_map("quest")
    token = store.issue_token("run_1", "quest").token
    with ThreadPoolExecutor(max_workers=2) as pool:
        chunks = list(
            pool.map(
                lambda _: ScanStore(store.path).upload_chunk(
                    "run_1",
                    "quest",
                    0,
                    hash_bytes(raw),
                    raw,
                    token,
                ),
                range(2),
            )
        )
        commit = TransferCommit(chunk_count=1, sha256=hash_bytes(raw), format="map")
        committed = list(
            pool.map(
                lambda _: ScanStore(store.path).commit_transfer(
                    "run_1", "quest", commit, token
                ),
                range(2),
            )
        )
    assert chunks[0] == chunks[1]
    assert committed[0] == committed[1]
    with closing(sqlite3.connect(store.path)) as connection:
        row = connection.execute("SELECT data,digest FROM transfer_chunks").fetchone()
        assert row == (None, hash_bytes(raw))
        assert token not in (
            connection.execute("SELECT digest FROM transfer_tokens").fetchone()[0],
        )
    direct = store.upload_map("run_1", "quest", raw_map("quest"))
    assert direct.sources[0].transfer.next_seq == 0
    with pytest.raises(ScanError, match="scan_transfer_denied"):
        store.commit_transfer("run_1", "quest", commit, token)


def test_transfer_invalid_documents_and_limits(tmp_path, monkeypatch):
    store = ScanStore(tmp_path / "scans.db")
    store.create(
        CreateScan(
            session_id="run_1",
            label="Room",
            sources=["quest"],
            level_id="ground",
        )
    )
    with pytest.raises(ScanError, match="scan_payload_too_large"):
        store.upload_chunk(
            "run_1", "quest", 0, "0" * 64, b"a" * (MAX_CHUNK_BYTES + 1), None
        )
    with pytest.raises(ScanError, match="invalid_scan"):
        store.upload_chunk("run_1", "quest", 0, hash_bytes(b""), b"", None)
    with monkeypatch.context() as context:
        context.setattr("venom_module_vision.scan_sessions.MAX_MAP_BYTES", 1)
        with pytest.raises(ScanError, match="scan_payload_too_large"):
            store.upload_chunk("run_1", "quest", 0, hash_bytes(b"aa"), b"aa", None)
    raw = json.dumps({**neutral("quest"), "level": "elsewhere"}).encode()
    store.upload_chunk("run_1", "quest", 0, hash_bytes(raw), raw, None)
    with pytest.raises(ScanError, match="invalid_scan_map"):
        store.commit_transfer(
            "run_1",
            "quest",
            TransferCommit(
                chunk_count=1,
                format="map",
                sha256=hash_bytes(raw),
            ),
            None,
        )
    assert store.get("run_1").sources[0].map is None
    assert store.cancel("run_1").status == "cancelled"
    store.create(
        CreateScan(
            session_id="obs",
            label="Room",
            sources=["usb"],
            contributions={"usb": "observation"},
        )
    )
    raw = b'{"observations":[]}'
    store.upload_chunk("obs", "usb", 0, hash_bytes(raw), raw, None)
    with pytest.raises(ScanError, match="invalid_scan_evidence"):
        store.commit_transfer(
            "obs",
            "usb",
            TransferCommit(
                chunk_count=1,
                format="evidence",
                sha256=hash_bytes(raw),
            ),
            None,
        )


def test_usb_quality_only_is_not_image_observation(tmp_path):
    store = ScanStore(tmp_path / "scans.db")
    store.create(
        CreateScan(
            session_id="obs",
            label="Room",
            sources=["usb"],
            contributions={"usb": "observation"},
        )
    )
    raw = json.dumps(
        {
            "observations": [
                {
                    "seq": 0,
                    "kind": "quality",
                    "artifact_sha256": "a" * 64,
                    "monotonic_ms": 1,
                }
            ]
        }
    ).encode()
    store.upload_chunk("obs", "usb", 0, hash_bytes(raw), raw, None)
    with pytest.raises(ScanError, match="invalid_scan_evidence"):
        store.commit_transfer(
            "obs",
            "usb",
            TransferCommit(
                chunk_count=1,
                format="evidence",
                sha256=hash_bytes(raw),
            ),
            None,
        )


@pytest.mark.parametrize(
    ("pose", "timed", "reason"),
    [
        ({"kind": "headset", "tracking": "tracked"}, True, "incomplete_tracked_pose"),
        (
            {"kind": "headset", "tracking": "lost", "position_m": [0, 0, 0]},
            True,
            "untracked_pose_coordinates",
        ),
        (
            {
                "kind": "headset",
                "tracking": "tracked",
                "position_m": [0, 0, 0],
                "orientation": [1, 1, 1, 1],
            },
            True,
            "unit_quaternion_required",
        ),
        (
            {
                "kind": "headset",
                "tracking": "tracked",
                "position_m": [0, 0, 0],
                "orientation": [0, 0, 0, 1],
            },
            False,
            "pose_frame_and_time_required",
        ),
    ],
)
def test_invalid_progress_pose(pose, timed, reason):
    metadata = {"frame_id": "room", "monotonic_ms": 1} if timed else {}
    with pytest.raises(ValueError, match=reason):
        ScanProgress.model_validate(
            {"seq": 0, "status": "capturing", "pose": pose, **metadata}
        )


def test_invalid_transfer_token_cannot_reserve_upload(client, monkeypatch):
    api, _, _ = client
    assert (
        api.post(
            BASE, json={"session_id": "auth", "label": "Room", "sources": ["quest"]}
        ).status_code
        == 200
    )
    url = BASE + "/auth"

    def forbidden_reservation():
        pytest.fail("invalid token reserved an upload slot")

    monkeypatch.setattr(scans, "_reserve_upload", forbidden_reservation)
    headers = {"Authorization": "Bearer smx2_" + "x" * 43}
    raw = b"abc"
    assert (
        api.post(
            url + "/chunks?source=quest&seq=0",
            content=raw,
            headers={
                **headers,
                "Content-Type": "application/octet-stream",
                "X-Chunk-SHA256": hash_bytes(raw),
            },
        ).status_code
        == 403
    )
    assert (
        api.post(url + "/commit?source=quest", json={}, headers=headers).status_code
        == 403
    )


def test_preview_uses_consistent_sqlite_snapshot(tmp_path, monkeypatch):
    store = ScanStore(tmp_path / "scans.sqlite")
    store.create(request("quest"))
    old = store.upload_map("run_1", "quest", raw_map("quest")).sources[0].map
    with closing(sqlite3.connect(store.path)) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
    original_read = store._read

    def read_then_replace(connection, session_id):
        scan = original_read(connection, session_id)
        monkeypatch.undo()
        replacement = neutral("quest")
        replacement["layers"][0]["vertices"][1] = [2, 0, 0]
        store.upload_map(session_id, "quest", json.dumps(replacement).encode())
        return scan

    monkeypatch.setattr(store, "_read", read_then_replace)
    assert store.preview("run_1", "quest").digest() == old.sha256
    assert store.preview("run_1", "quest").digest() != old.sha256


def test_upload_requires_exact_media_and_scoped_auth(client, monkeypatch):
    api, _, _ = client
    api.post(
        BASE, json={"session_id": "run_1", "label": "Room", "sources": ["quest", "usb"]}
    )
    url = BASE + "/run_1"
    assert api.post(url + "/transfer-token", json={"source": "usb"}).status_code == 409
    assert api.get(url + "/transfer?source=no").status_code == 422
    assert (
        api.get(
            url + "/transfer?source=quest",
            headers={"Authorization": "Bearer malformed"},
        ).status_code
        == 403
    )
    raw = b"abc"
    headers = {
        "Content-Type": "application/octet-stream",
        "X-Chunk-SHA256": hash_bytes(raw),
    }
    chu = url + "/chunks?source=quest&seq=0"
    assert api.post(chu, content=raw).status_code == 422
    assert (
        api.post(
            chu, content=raw, headers={**headers, "Content-Type": "application/json"}
        ).status_code
        == 415
    )
    monkeypatch.setattr(scans, "MAX_CHUNK_BYTES", 1)
    assert api.post(chu, content=raw, headers=headers).status_code == 413


def test_room_selection_persists_to_published_map(tmp_path):
    store = ScanStore(tmp_path / "scans.sqlite3")
    catalog = MapCatalog(tmp_path / "maps")
    selection = CreateScan(
        session_id="room_scan",
        label="Salon",
        sources=["quest"],
        building_id="home",
        level_id="ground",
        room_id="salon",
    )
    assert store.create(selection).room_id == "salon"
    with pytest.raises(ScanError, match="scan_conflict"):
        store.create(selection.model_copy(update={"room_id": "bedroom"}))
    store.upload_map("room_scan", "quest", raw_map("quest"))
    finished = store.finish("room_scan", catalog)
    ref = finished.sources[0].map
    record = catalog.get(ref.map_id, ref.revision)
    assert (record.document.building, record.document.level, record.document.room) == (
        "home",
        "ground",
        "salon",
    )


def test_quest_pairing_operator_approves_without_exposing_scan_token(
    client, monkeypatch
):
    from venom_module_vision import quest_pairing

    api, _, _ = client
    pairing = quest_pairing.QuestPairing()
    monkeypatch.setattr(scans, "_QUEST_PAIRING", pairing)
    now = [1000]
    monkeypatch.setattr(quest_pairing, "now_ms", lambda: now[0])
    path = BASE + "/quest-pairing"

    claim = "a" * 64
    pending = api.post(path + "/request", json={"claim": claim, "device": "native"})
    assert pending.status_code == 200 and pending.headers["cache-control"] == "no-store"
    identifier = pending.json()["request_id"]
    assert (
        api.post(path + "/request", json={"claim": claim, "device": "native"}).json()
        == pending.json()
    )
    poll = {"request_id": identifier, "claim": claim}
    assert api.post(path + "/poll", json=poll).json() == {"status": "waiting"}
    assert api.post(path + "/poll", json=poll | {"claim": "b" * 64}).status_code == 403
    listed = api.get(path + "/requests").json()["requests"]
    assert listed == [
        {
            "request_id": identifier,
            "device": "native",
            "created_ms": 1000,
            "expires_ms": 1000 + quest_pairing.REQUEST_TTL_MS,
        }
    ]
    assert api.post(BASE, json=request("quest").model_dump(mode="json")).is_success
    approval = {"request_id": identifier, "session_id": "run_1"}
    assert api.post(path + "/approve", json=approval).json() == {"status": "approved"}
    assert api.post(path + "/approve", json=approval).json() == {"status": "approved"}
    paired = api.post(path + "/poll", json=poll).json()
    assert paired["session_id"] == "run_1" and paired["token"].startswith("smx2_")
    assert api.get(path + "/requests").json() == {"requests": []}
    transfer = api.get(
        BASE + "/run_1/transfer?source=quest",
        headers={"Authorization": "Bearer " + paired["token"]},
    )
    assert transfer.is_success
    second = api.post(
        path + "/request", json={"claim": "b" * 64, "device": "web"}
    ).json()
    assert (
        api.post(
            path + "/approve", json=approval | {"request_id": second["request_id"]}
        ).status_code
        == 409
    )
    now[0] += quest_pairing.REQUEST_TTL_MS
    assert api.post(path + "/poll", json=poll).status_code == 403
    assert api.get(path + "/requests").json() == {"requests": []}


def test_quest_pairing_requires_operator_to_approve(client, monkeypatch):
    api, _policy, _ = client
    from venom_module_vision.quest_pairing import QuestPairing

    monkeypatch.setattr(scans, "_QUEST_PAIRING", QuestPairing())
    path = BASE + "/quest-pairing"
    claim = "a" * 64
    assert (
        api.post(
            path + "/request",
            json={"claim": claim, "device": "web"},
            headers={"Origin": "https://other.invalid"},
        ).status_code
        == 403
    )
    created = api.post(path + "/request", json={"claim": claim, "device": "web"}).json()
    transport = sys.modules["venom_core.api.transport_access"]

    def deny(_request):
        raise HTTPException(403, "operator required")

    monkeypatch.setattr(transport, "require_operator_request", deny)
    assert api.get(path + "/requests").status_code == 403
    assert (
        api.post(
            path + "/approve",
            json={"request_id": created["request_id"], "session_id": "run_1"},
        ).status_code
        == 403
    )
    assert api.post(
        path + "/poll", json={"request_id": created["request_id"], "claim": claim}
    ).json() == {"status": "waiting"}


def test_quest_pairing_limits_pending_requests_and_operator_dismisses(
    client, monkeypatch
):
    from venom_module_vision.quest_pairing import PairRequest, QuestPairing

    api, _, _ = client
    pairing = QuestPairing()
    monkeypatch.setattr(scans, "_QUEST_PAIRING", pairing)
    path = BASE + "/quest-pairing"
    first = api.post(
        path + "/request", json={"claim": "a" * 64, "device": "native"}
    ).json()
    assert api.post(
        path + "/request", json={"claim": "b" * 64, "device": "web"}
    ).is_success
    assert (
        api.post(
            path + "/request", json={"claim": "c" * 64, "device": "web"}
        ).status_code
        == 409
    )
    peer = pairing.request(PairRequest(claim="d" * 64, device="native"), "192.168.1.40")
    assert len(api.get(path + "/requests").json()["requests"]) == 3
    assert api.post(
        path + "/dismiss", json={"request_id": first["request_id"]}
    ).json() == {"status": "dismissed"}
    assert (
        api.post(
            path + "/poll", json={"request_id": first["request_id"], "claim": "a" * 64}
        ).status_code
        == 403
    )
    assert api.post(
        path + "/request", json={"claim": "c" * 64, "device": "web"}
    ).is_success
    assert any(item["request_id"] == peer["request_id"] for item in pairing.list())


def test_quest_pairing_resets_stale_progress_and_rejects_rotated_token(
    client, monkeypatch
):
    from venom_module_vision.quest_pairing import QuestPairing

    api, _, _ = client
    monkeypatch.setattr(scans, "_QUEST_PAIRING", QuestPairing())
    path = BASE + "/quest-pairing"
    url = BASE + "/run_1"
    assert api.post(BASE, json=request("quest").model_dump(mode="json")).is_success
    old = api.post(url + "/transfer-token", json={"source": "quest"}).json()["token"]
    progress = {"seq": 0, "status": "paused"}
    assert api.post(
        url + "/progress?source=quest",
        json=progress,
        headers={"Authorization": "Bearer " + old},
    ).is_success
    first = api.post(
        path + "/request", json={"claim": "a" * 64, "device": "web"}
    ).json()
    approval = {"request_id": first["request_id"], "session_id": "run_1"}
    assert api.post(path + "/approve", json=approval).is_success
    poll = {"request_id": first["request_id"], "claim": "a" * 64}
    issued = api.post(path + "/poll", json=poll).json()["token"]
    auth = {"Authorization": "Bearer " + issued}
    assert (
        api.get(url + "/transfer?source=quest", headers=auth).json()["progress"] is None
    )
    assert api.post(
        url + "/progress?source=quest", json={"seq": 0, "status": "ready"}, headers=auth
    ).is_success
    assert api.post(url + "/transfer-token", json={"source": "quest"}).is_success
    assert api.post(path + "/approve", json=approval).status_code == 403
    assert api.post(path + "/poll", json=poll).status_code == 403
    second = api.post(
        path + "/request", json={"claim": "b" * 64, "device": "native"}
    ).json()
    assert api.post(
        path + "/approve", json=approval | {"request_id": second["request_id"]}
    ).is_success
    assert (
        api.post(
            path + "/dismiss", json={"request_id": second["request_id"]}
        ).status_code
        == 409
    )


def test_attempt_type_annotations_use_builtin_list():
    from typing import get_type_hints

    from venom_module_vision.scan_sessions import ScanAttemptSummary

    for method in (ScanStore.attempts, ScanStore._attempts_locked):
        assert get_type_hints(method)["return"] == list[ScanAttemptSummary]


def test_operation_attempt_capacity_preserves_committed_coverage(tmp_path, monkeypatch):
    monkeypatch.setattr("venom_module_vision.scan_sessions.MAX_OPERATION_CAPTURES", 2)
    store = ScanStore(tmp_path / "scans.sqlite3")
    store.create(comprehensive_request())
    manifest, payloads = capture_payload()
    payloads["rgb"] = b"rgb"
    manifest["artifacts"][-1].update(size_bytes=3, sha256=sha256(b"rgb").hexdigest())
    root = "scan_full"
    first = json.dumps(manifest).encode()
    attempt = store.begin_attempt(root, first)
    for key, data in payloads.items():
        store.upload_bundle_chunk(
            attempt.session_id,
            attempt.capture_id,
            key,
            0,
            sha256(data).hexdigest(),
            data,
            None,
        )
    committed = store.commit_bundle(attempt.session_id, attempt.capture_id, None)
    second = json.dumps({**manifest, "capture_id": "capture-" + "b" * 32}).encode()
    pending = store.begin_attempt(root, second)
    third = json.dumps({**manifest, "capture_id": "capture-" + "c" * 32}).encode()
    with pytest.raises(ScanError, match="scan_capacity"):
        store.begin_attempt(root, third)
    assert len(store.attempts(root)) == 2
    assert store.begin_attempt(root, first) == committed
    assert store.begin_attempt(root, second) == pending
    store.cancel(pending.session_id)
    assert store.begin_attempt(root, third).status == "uploading"
    from venom_module_vision.scan_coverage import operation_coverage

    assert len(operation_coverage(store, root, [])["groups"]) == 1
