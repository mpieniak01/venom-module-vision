"""One operator view for the map editor, camera and the host assistant."""

import sqlite3
import sys
from contextlib import closing
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from test_object_catalog import create, point, put
from test_object_observations import frame, packet

from venom_module_vision.api import locations, maps, objects, observations
from venom_module_vision.conversation import create_provider
from venom_module_vision.locations import Locations
from venom_module_vision.map_catalog import MapCatalog
from venom_module_vision.object_catalog import ObjectCatalog, ObjectError
from venom_module_vision.object_contracts import PatchObject
from venom_module_vision.object_observations import (
    ManualLink,
    ObservationBuffer,
    ObservationStore,
)
from venom_module_vision.room_memory import read_memory


@pytest.fixture
def memory(tmp_path, monkeypatch):
    catalog = ObjectCatalog(tmp_path / "objects.sqlite3", MapCatalog(tmp_path / "maps"))
    store = ObservationStore(tmp_path / "observations.sqlite3")
    directory = tmp_path / "locations.json"
    room = {"id": "living", "name": "Salon"}
    level = {"id": "ground", "name": "I", "rooms": [room]}
    settings = Locations(buildings=[{"id": "house", "name": "Dom", "levels": [level]}])
    directory.write_text(settings.model_dump_json())
    clock = [0.0]
    buffer = ObservationBuffer(clock=lambda: clock[0])
    monkeypatch.setattr(objects, "_object_catalog", lambda: catalog)
    monkeypatch.setattr(locations, "_path", lambda: directory)
    monkeypatch.setattr(observations, "_store", lambda: store)
    monkeypatch.setattr(observations, "buffer", buffer)
    return SimpleNamespace(
        catalog=catalog, store=store, clock=clock, buffer=buffer, directory=directory
    )


def confirm(memory, item, seq=1):
    sample = packet(seq)
    result = frame(sample, "new_track")
    memory.buffer.receive(sample, result, "epoch", lambda: memory.catalog)
    request = ManualLink(
        frame_ref=result["frame_ref"], object_id=item.object_id, track_id=1
    )
    return memory.buffer.link(request, memory.store, memory.catalog)


def test_read_only_room_resolution_and_duplicates(memory):
    assert read_memory(room="Salon") == []
    assert not memory.catalog.path.exists()
    a = create(memory.catalog, room_id="living", aliases=["Fotel gościnny"])
    b = create(memory.catalog, "b")
    assert len(read_memory(name="chair")) == 2
    assert read_memory(name="air") == []
    assert read_memory(name="FOTEL") == read_memory(room="salon")
    (row,) = read_memory(object_id=a.object_id)
    assert row["assigned_room"] == "Salon" and row["status"] == "catalog_only"
    assert row["last_seen_at"] is None and not memory.store.path.exists()
    assert read_memory(object_id=b.object_id)[0]["assigned_room"] is None
    with pytest.raises(LookupError):
        read_memory(room="Kuchnia")
    memory.catalog.patch(
        b.object_id,
        PatchObject(idempotency_key="archive", expected_revision=1, state="archived"),
    )
    assert read_memory(object_id=b.object_id) == []
    assert len(read_memory(name="chair")) == 1


def test_revoke_reassociate_expire_and_change_scope(memory):
    item = create(memory.catalog, room_id="living")
    first = confirm(memory, item)
    (row,) = read_memory()
    assert row["status"] == "recent" and row["source_id"] == "quest"
    assert row["source_name"] == "Meta Quest 3"
    assert row["last_seen_at"] == first["created_ms"]
    assert row["last_seen_room"] is row["current_room"] is None
    assert "evidence" not in row and "device_id" not in row
    memory.clock[0] = 2.01
    assert read_memory()[0]["status"] == "confirmed"
    second = confirm(memory, item, 2)
    assert read_memory()[0]["observation_id"] == second["observation_id"]
    memory.buffer.revoke(second["observation_id"], second["decision_id"], memory.store)
    assert read_memory()[0]["observation_id"] == first["observation_id"]
    memory.catalog.patch(
        item.object_id,
        PatchObject(idempotency_key="moved", expected_revision=1, room_id="other"),
    )
    (row,) = read_memory()
    assert row["status"] == "conflict" and row["assigned_room"] is None
    memory.buffer.revoke(first["observation_id"], first["decision_id"], memory.store)
    other = create(memory.catalog, "b")
    memory.store.associate(
        memory.store.read_evidence(first["observation_id"]), other.object_id, 1
    )
    assert read_memory(object_id=item.object_id)[0]["status"] == "catalog_only"
    assert read_memory(object_id=other.object_id)[0]["status"] == "confirmed"


def test_map_and_revision_must_match_for_recent_trace(memory, monkeypatch):
    record = put(memory.catalog.maps)
    item = create(memory.catalog, initial_placement=point(record))
    confirm(memory, item)
    assert read_memory()[0]["status"] == "confirmed"
    monkeypatch.setattr(memory.catalog.maps, "active", lambda: record)
    assert read_memory()[0]["status"] == "recent"
    memory.catalog.patch(
        item.object_id,
        PatchObject(idempotency_key="rename", expected_revision=1, display_name="New"),
    )
    (row,) = read_memory()
    assert row["status"] == "confirmed" and row["name"] == "New"


def test_operator_endpoint_and_provider_share_snapshot(memory, monkeypatch):
    item = create(memory.catalog, room_id="living")
    app = FastAPI()
    app.include_router(objects.router)
    monkeypatch.setattr(maps, "_require_access", lambda *_: None)
    monkeypatch.setitem(
        sys.modules,
        "venom_core.services.vision_conversation",
        SimpleNamespace(VisionConversationProvider=lambda reader: reader),
    )
    provider = create_provider(app)
    url = f"/objects/{item.object_id}/memory"
    with TestClient(app) as client:
        response = client.get(url)
        assert (
            response.status_code == 200
            and "no-store" in response.headers["cache-control"]
        )
        assert response.json() == provider(name="chair")[0]
        assert client.get(url + "?room=abc").status_code == 422
        assert (
            client.get(
                url, headers={"Authorization": "Bearer smx2_" + "a" * 43}
            ).status_code
            == 403
        )
        assert client.get("/objects/" + ("a" * 32) + "/memory").status_code == 404
        memory.directory.write_text("{")
        assert client.get(url).status_code == 503


def test_evidence_integrity(memory):
    confirm(memory, create(memory.catalog))
    with closing(sqlite3.connect(memory.store.path)) as db, db:
        db.execute("UPDATE observation SET evidence='{}'")
    with pytest.raises(sqlite3.DatabaseError):
        read_memory()
    with pytest.raises(ObjectError):
        read_memory(object_id="invalid")


def test_ambiguous_room_and_paginated_results(memory, monkeypatch):
    settings = Locations.model_validate_json(memory.directory.read_text()).model_dump()
    building = settings["buildings"][0]
    settings["buildings"].append({**building, "id": "second"})
    memory.directory.write_text(Locations.model_validate(settings).model_dump_json())
    create(memory.catalog, room_id="living")
    assert read_memory()[0]["assigned_room"] is None
    with pytest.raises(LookupError):
        read_memory(room="Salon")
    create(
        memory.catalog,
        "scoped",
        room_id="living",
        building_id="house",
        level_id="ground",
    )
    original = memory.catalog.list

    def small_page(**filters):
        return original(**{**filters, "limit": 1})

    monkeypatch.setattr(memory.catalog, "list", small_page)
    rows = read_memory(name="chair")
    assert len(rows) == 2 and sum(row["assigned_room"] == "Salon" for row in rows) == 1
    monkeypatch.setattr(
        memory.catalog, "list", lambda **_: {"objects": [], "next_cursor": "more"}
    )
    with pytest.raises(ObjectError, match="object_search_too_large"):
        read_memory(name="chair")
