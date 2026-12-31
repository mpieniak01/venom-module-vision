import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from venom_module_vision.api import locations, maps, missions, room_map_bindings, routes
from venom_module_vision.map_catalog import MapCatalog

ROOM = dict(building_id="home", level_id="level", room_id="lounge")
URL = "/api/vision/v1/missions/room-evidence"


@pytest.fixture
def client(tmp_path, monkeypatch):
    address = tmp_path / "addresses.json"
    room = dict(id="lounge", name="Room")
    level = dict(id="level", name="I", rooms=[room])
    address.write_text(
        json.dumps(dict(buildings=[dict(id="home", name="Home", levels=[level])]))
    )
    monkeypatch.setattr(maps, "_require_access", lambda request: None)
    monkeypatch.setattr(maps, "_catalog", lambda: MapCatalog(tmp_path / "maps"))
    monkeypatch.setattr(locations, "_path", lambda: address)
    monkeypatch.setattr(room_map_bindings, "_path", lambda: tmp_path / "bindings.json")
    app = FastAPI()
    app.include_router(routes.router)
    return TestClient(app, base_url="http://localhost")


def test_room_is_read_only(client):
    response = client.post(URL, json=ROOM)
    assert response.status_code == 200
    assert "no-store" in response.headers["cache-control"]
    result = response.json()
    assert (
        result["sources"] == []
        and not result["fusion_allowed"]
        and not result["traversability_confirmed"]
    )
    assert not room_map_bindings._path().exists()


def test_room_requires_operator_and_existing_selection(client):
    token = "Bearer smx2_" + "a" * 43
    assert (
        client.post(URL, json=ROOM, headers={"Authorization": token}).status_code == 403
    )
    assert client.post(URL, json={**ROOM, "bindings": []}).status_code == 422
    assert client.post(URL, json={**ROOM, "room_id": "other"}).status_code == 404
    room_map_bindings._path().write_text("private")
    response = client.post(URL, json=ROOM)
    assert response.status_code == 503 and "private" not in response.text


def test_reject_concurrent_reassignment(client, monkeypatch):
    def reassign(*_):
        room_map_bindings._path().write_text('{"revision":1}')
        return {}

    monkeypatch.setattr(missions, "room_evidence", reassign)
    assert client.post(URL, json=ROOM).status_code == 409


def test_corridor_pins_source_and_hides_mesh(client, monkeypatch):
    url = URL.replace("evidence", "corridors")
    ref = dict(map_id="floor", revision="r1", sha256="d" * 64)
    query = dict(room=ROOM, binding_revision=0, source_index=0, map=ref)

    def evidence(*_):
        source = dict(
            **ref,
            status="preview",
            kind="quest",
            map_status="pending",
            layer_status="pending",
            outline=[[0, 0], [2, 0], [2, 2], [0, 2]],
            mesh_band_m=[0.02, 0.40],
            _mesh=dict(
                floor_y=0,
                surfaces=[([[1, 0, 0], [1, 0.3, 1], [1, 0.1, 2]], [[0, 1, 2]])],
            ),
        )
        return dict(binding_revision=0, sources=[source])

    monkeypatch.setattr(missions, "room_evidence", evidence)
    assert "_mesh" not in client.post(URL, json=ROOM).text
    response = client.post(url, json={**query, "start": [0.5, 0.5], "goal": [1.5, 1.5]})
    assert (
        response.status_code == 200 and "no-store" in response.headers["cache-control"]
    )
    result = response.json()
    assert "_mesh" not in response.text and result["mesh_band_m"] == [0.02, 0.4]
    assert not result["traversability_confirmed"] and not result["fusion_allowed"]
    assert {p["robot"] for p in result["profiles"]} == {"rider-pi", "loona"}
    assert all(p["status"] == "blocked" for p in result["profiles"])
    for changed in [
        dict(binding_revision=1),
        dict(source_index=1),
        dict(map={**ref, "sha256": "0" * 64}),
    ]:
        assert client.post(url, json={**query, **changed}).status_code == 409
    for invalid in [
        dict(start=[0, 0]),
        dict(h40_cell_m=0.05),
        dict(h40_cell_m=False),
        dict(grid=[]),
        dict(goal=[True, 0]),
    ]:
        assert client.post(url, json={**query, **invalid}).status_code == 422
    token = "Bearer smx2_" + "a" * 43
    assert (
        client.post(url, json=query, headers={"Authorization": token}).status_code
        == 403
    )
