import json
import sys
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from test_reconstruction import document, setup

from venom_module_vision.api import routes, scans
from venom_module_vision.map_catalog import MapCatalog
from venom_module_vision.scan_sessions import CreateScan, ScanError, ScanStore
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
