"""Operator boundary for read-only map maintenance."""

import sys
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from test_map_maintenance import Scene

from venom_module_vision.api import maps, routes
from venom_module_vision.map_catalog import MapCatalog

URL = "/api/vision/v1/perception/map-maintenance"
BODY = {
    "baseline": {"map_id": "home", "revision": "r1", "sha256": "a" * 64},
    "candidate": {"map_id": "home", "revision": "r2", "sha256": "b" * 64},
    "layer_id": "g",
    "observations": [],
    "regression_controls": [],
}


@pytest.fixture
def client(monkeypatch, tmp_path):
    transport = SimpleNamespace(
        is_localhost_request=lambda request: request.client.host == "127.0.0.1",
        is_same_origin_request=lambda request: (
            request.headers.get("origin") == "http://localhost"
        ),
        require_operator_request=lambda request: None,
    )
    monkeypatch.setitem(sys.modules, "venom_core.api.transport_access", transport)
    catalog = MapCatalog(tmp_path / "spatial-maps")
    monkeypatch.setattr(maps, "_catalog", lambda: catalog)
    app = FastAPI()
    app.include_router(routes.router)
    return TestClient(app, base_url="http://localhost", client=("127.0.0.1", 50000))


def test_missing_map_is_diagnostic_and_does_not_create_state(client, tmp_path):
    response = client.post(URL, json=BODY)
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    assert response.json()["status"] == "blocked"
    assert list(tmp_path.iterdir()) == []


def test_map_maintenance_boundary(client, tmp_path):
    assert (
        client.post(
            URL, json=BODY, headers={"sec-fetch-site": "cross-site"}
        ).status_code
        == 403
    )
    transfer = {"Authorization": "Bearer smx2_" + "a" * 43}
    assert client.post(URL, json=BODY, headers=transfer).status_code == 403
    assert client.post(URL, content="x").status_code == 415
    invalid = client.post(URL, json={**BODY, "state_path": "private"})
    assert invalid.status_code == 422 and "private" not in invalid.text
    assert client.post(URL, json={"data": "x" * 131072}).status_code == 413
    assert list(tmp_path.iterdir()) == []


def test_synthetic_candidate_matches_without_effects(client, monkeypatch, tmp_path):
    scene = Scene(tmp_path)
    request = scene.request()
    scene.transforms.root.rename(tmp_path / "mobile-transforms")
    monkeypatch.setattr(maps, "_catalog", lambda: scene.maps)
    before = {path: path.read_bytes() for path in tmp_path.rglob("*.json")}
    response = client.post(URL, json=request.model_dump(mode="json"))
    assert (
        response.status_code == 200 and response.headers["cache-control"] == "no-store"
    )
    result = response.json()
    assert result["status"] == "diagnostic_consistent"
    assert result["mode"] == "dry_run" and result["effects"] == "none"
    assert result["changed_cell_count"] == result["proposed_change_count"] == 1
    assert result["control_count"] == 2
    assert result["declared_matches_proposal"]
    assert not result["qualified_geometry"] and not result["map_update_allowed"]
    assert not result["world_pose_available"] and not result["fusion_allowed"]
    assert before == {path: path.read_bytes() for path in tmp_path.rglob("*.json")}
