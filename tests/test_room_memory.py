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
    monkeypatch.setattr(
        observations.room_map_bindings, "_path", lambda: tmp_path / "bindings.json"
    )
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
    assert row["observation_history_status"] == "unavailable"
    assert row["confirmation_id"] is row["confirmation_catalog_revision"] is None
    assert row["confirmation_trace_recent"] is None
    assert row["room_candidates"] == [] and row["room_clock_count"] == 0
    assert row["room_capture_latest_in_clock"] is None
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
    assert row["observation_history_status"] == "available"
    assert row["source_name"] == "Meta Quest 3"
    assert row["last_seen_at"] == first["created_ms"]
    assert row["confirmation_id"] == first["decision_id"]
    assert row["confirmation_catalog_revision"] == 1
    assert row["confirmation_trace_recent"] is True
    assert row["last_seen_room"] is row["current_room"] is None
    assert "evidence" not in row and "device_id" not in row
    memory.clock[0] = 2.01
    assert read_memory()[0]["status"] == "confirmed"
    assert read_memory()[0]["confirmation_trace_recent"] is False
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
        SimpleNamespace(
            VisionConversationProvider=lambda reader, **kwargs: reader,
            MAX_CHAT_MEMORY_ROWS=8,
        ),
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


def test_legacy_host_provider_preserves_object_reader(monkeypatch, memory):
    class LegacyProvider:
        def __init__(self, read_memory):
            self.reader = read_memory

    monkeypatch.setitem(
        sys.modules,
        "venom_core.services.vision_conversation",
        SimpleNamespace(VisionConversationProvider=LegacyProvider),
    )
    item = create(memory.catalog)
    provider = create_provider(None)
    assert provider.reader(object_id=item.object_id)[0]["object_id"] == item.object_id


def test_history_disappears_after_reader_creation(memory):
    from venom_module_vision.room_memory import ObservationReader

    item = create(memory.catalog)
    confirm(memory, item)
    issues = []
    reader = ObservationReader(memory.store, issues)
    assert reader.available
    memory.store.path.unlink()
    assert reader.last_confirmed([item.object_id]) == {}
    assert not reader.available
    assert issues == ["observation_store_unavailable"]


def test_host_chat_without_catalog_does_not_create_storage(memory):
    import asyncio

    host = pytest.importorskip("venom_core.services.conversation_providers")
    turn = host.create_conversation_context(
        "chat", conversation_id="missing-catalog", operator_access=True, direct=True
    )
    provider = create_provider(None)
    reply = asyncio.run(provider.handle("Gdzie jest laptop?", turn))
    assert "Brak dostępnych zapisów katalogu przedmiotów" in reply
    assert "potwierdzonej obserwacji ani pozycji" in reply
    assert not memory.catalog.path.exists() and not memory.store.path.exists()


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
    recent_reads = []

    def recent_decisions():
        recent_reads.append(True)
        return set()

    monkeypatch.setattr(memory.buffer, "recent_decisions", recent_decisions)
    rows = read_memory(name="chair")
    assert len(rows) == 2 and sum(row["assigned_room"] == "Salon" for row in rows) == 1
    assert recent_reads == [True]
    monkeypatch.setattr(
        memory.catalog, "list", lambda **_: {"objects": [], "next_cursor": "more"}
    )
    with pytest.raises(ObjectError, match="object_search_too_large"):
        read_memory(name="chair")


def _room_refs(memory):
    data = Locations.model_validate_json(memory.directory.read_text()).model_dump()
    data["buildings"][0]["levels"][0]["rooms"].append(
        {"id": "bed", "name": "Sypialnia"}
    )
    memory.directory.write_text(Locations.model_validate(data).model_dump_json())
    return {
        label: {"building_id": "house", "level_id": "ground", "room_id": label}
        for label in ("living", "bed")
    }


def _located(memory, item, seq, room, source="quest"):
    sample = packet(seq).model_copy(update={"source_id": source, "device_id": source})
    result = frame(sample, "new_track")
    memory.buffer.receive(sample, result, "epoch", lambda: memory.catalog)
    request = ManualLink(
        frame_ref=result["frame_ref"],
        object_id=item.object_id,
        track_id=1,
        observed_room=room,
    )
    return request


def test_explicit_room_confirmation_and_device_clocks(memory):
    rooms = _room_refs(memory)
    item = create(memory.catalog, room_id="living")
    a = _located(memory, item, 1, rooms["living"])
    first = memory.buffer.link(a, memory.store, memory.catalog)
    assert first["observed_room"] == rooms["living"]
    row = read_memory()[0]
    assert row["basis"] == "operator_observation"
    assert row["capture_clock"] == "session_relative"
    assert row["captured_ms"] == 100
    assert row["observed_at"] is None
    assert row["confirmed_at"] == row["last_seen_at"] == first["created_ms"]
    assert row["last_seen_room"] == "Salon"
    assert row["room_capture_latest_in_clock"] is True
    assert row["room_clock_count"] == 1
    assert row["room_candidates"] == [{**rooms["living"], "name": "Salon"}]
    assert row["confirmation_id"] == first["decision_id"]
    assert row["current_room"] is None and not row["live_observation"]
    assert not row["room_conflict"]

    # Different device clocks cannot order evidence about different rooms.
    b = _located(memory, item, 1, rooms["bed"], source="usb")
    second = memory.buffer.link(b, memory.store, memory.catalog)
    row = read_memory()[0]
    assert row["status"] == "conflict" and row["room_conflict"]
    assert row["last_seen_room"] == "Sypialnia"
    assert row["room_capture_latest_in_clock"] is True
    assert row["room_clock_count"] == 2
    assert row["room_candidates"] == [
        {**rooms["bed"], "name": "Sypialnia"},
        {**rooms["living"], "name": "Salon"},
    ]
    assert read_memory(room="Salon") == read_memory(room="Sypialnia") == [row]
    assert memory.store.history(item.object_id, 50)[0]["observed_room"] == rooms["bed"]

    with pytest.raises(ValueError, match="observation_room_conflict"):
        memory.buffer.link(
            b.model_copy(update={"observed_room": a.observed_room}),
            memory.store,
            memory.catalog,
        )
    memory.buffer.revoke(second["observation_id"], second["decision_id"], memory.store)
    row = read_memory()[0]
    assert row["last_seen_room"] == "Salon" and not row["room_conflict"]

    # Same source, contiguous clock: a newer frame can locate an object elsewhere.
    c = _located(memory, item, 2, rooms["bed"])
    third = memory.buffer.link(c, memory.store, memory.catalog)
    row = read_memory()[0]
    assert row["last_seen_room"] == "Sypialnia" and not row["room_conflict"]
    assert row["assigned_room"] == "Salon"
    assert row["observation_id"] == third["observation_id"]
    memory.clock[0] = 100
    memory.buffer = ObservationBuffer()
    reopened = read_memory()[0]
    assert reopened["last_seen_room"] == "Sypialnia"
    assert reopened["confirmation_id"] == third["decision_id"]
    assert reopened["confirmation_trace_recent"] is False
    assert reopened["room_clock_count"] == 1
    assert reopened["room_candidates"] == [{**rooms["bed"], "name": "Sypialnia"}]


def test_independent_clocks_agree_and_roomless_confirmation_preserves_history(memory):
    rooms = _room_refs(memory)
    item = create(memory.catalog)
    memory.buffer.link(
        _located(memory, item, 1, rooms["living"]), memory.store, memory.catalog
    )
    memory.buffer.link(
        _located(memory, item, 1, rooms["living"], source="usb"),
        memory.store,
        memory.catalog,
    )
    row = read_memory()[0]
    assert row["room_clock_count"] == 2 and not row["room_conflict"]
    assert row["room_candidates"] == [{**rooms["living"], "name": "Salon"}]

    roomless = confirm(memory, item, 2)
    row = read_memory()[0]
    assert row["confirmation_id"] == roomless["decision_id"]
    assert row["room_clock_count"] == 2 and row["room_capture_latest_in_clock"] is None
    assert row["room_candidates"] == [{**rooms["living"], "name": "Salon"}]
    assert row["last_seen_room"] is row["current_room"] is None
    assert not row["live_observation"]


def test_reorder_same_clock_and_conservative_location(memory):
    rooms = _room_refs(memory)
    item = create(memory.catalog)
    earlier = _located(memory, item, 1, rooms["living"])
    later = _located(memory, item, 2, rooms["bed"])
    # The operator may confirm an older preview after a newer one. Keep both
    # decisions and never assert a fresh location from confirmation time.
    memory.buffer.link(later, memory.store, memory.catalog)
    late_confirmation = memory.buffer.link(earlier, memory.store, memory.catalog)
    row = read_memory()[0]
    assert row["room_conflict"] and row["captured_ms"] == 100
    assert row["room_capture_latest_in_clock"] is False
    assert row["room_clock_count"] == 1
    assert row["confirmation_id"] == late_confirmation["decision_id"]
    assert row["observed_at"] is None and row["current_room"] is None
    memory.buffer.revoke(
        late_confirmation["observation_id"],
        late_confirmation["decision_id"],
        memory.store,
    )
    assert read_memory()[0]["last_seen_room"] == "Sypialnia"
    assert not read_memory()[0]["room_conflict"]
    assert read_memory()[0]["room_capture_latest_in_clock"] is True


def test_room_observation_endpoint_validation_and_legacy_storage(memory, monkeypatch):
    rooms = _room_refs(memory)
    item = create(memory.catalog)
    legacy = confirm(memory, item)
    # Simulate the deployed database before I02; read requires no schema migration.
    with closing(sqlite3.connect(memory.store.path)) as db, db:
        db.execute("DROP TABLE decision_room")
    row = read_memory()[0]
    assert row["memory_version"] == 2 and row["last_seen_room"] is None
    assert row["confirmed_at"] == legacy["created_ms"]
    assert row["confirmation_id"] == legacy["decision_id"]
    assert row["room_clock_count"] == 0 and row["room_candidates"] == []
    assert row["room_capture_latest_in_clock"] is None
    with closing(sqlite3.connect(memory.store.path)) as db:
        assert (
            db.execute(
                "SELECT COUNT(*) FROM sqlite_master WHERE name='decision_room'"
            ).fetchone()[0]
            == 0
        )

    app = FastAPI()
    app.include_router(observations.router)
    monkeypatch.setattr(maps, "_require_access", lambda *_: None)
    monkeypatch.setattr(observations, "_allow_mutation", lambda *_: None)
    request = _located(memory, item, 2, rooms["living"])
    body = request.model_dump(mode="json")
    with TestClient(app) as client:
        wrong = {**body, "observed_room": {**rooms["living"], "room_id": "missing"}}
        assert client.post("/observations/manual-link", json=wrong).status_code == 422
        response = client.post("/observations/manual-link", json=body)
        assert (
            response.status_code == 200
            and response.json()["observed_room"] == rooms["living"]
        )
        memory.directory.write_text("{")
        assert client.post("/observations/manual-link", json=body).status_code == 503
    assert len(memory.store.history(item.object_id, 50)) == 2


def test_conflicting_room_confirmations_same_frame_visible_in_both_rooms(memory):
    rooms = _room_refs(memory)
    item = create(memory.catalog)
    tracked = _located(memory, item, 1, rooms["living"])
    memory.buffer.link(tracked, memory.store, memory.catalog)
    manual = ManualLink(
        frame_ref=tracked.frame_ref,
        object_id=item.object_id,
        bbox=[0, 0, 1, 1],
        observed_room=rooms["bed"],
    )
    second = memory.buffer.link(manual, memory.store, memory.catalog)
    row = read_memory()[0]
    assert row["room_conflict"] and row["status"] == "conflict"
    assert row["room_clock_count"] == 1
    assert row["room_capture_latest_in_clock"] is True
    assert len(row["room_candidates"]) == 2
    assert read_memory(room="Salon") == read_memory(room="Sypialnia") == [row]
    memory.buffer.revoke(second["observation_id"], second["decision_id"], memory.store)
    assert read_memory(room="Sypialnia") == []
    assert read_memory(room="Salon")[0]["last_seen_room"] == "Salon"


def test_first_manual_room_confirmation_pins_seed_directory(memory):
    memory.directory.unlink()
    put(memory.catalog.maps)
    item = create(memory.catalog)
    room = {"building_id": "house", "level_id": "ground", "room_id": "living"}
    request = _located(memory, item, 1, room)
    decision = observations._link(request)
    assert decision["observed_room"] == room
    saved = Locations.model_validate_json(memory.directory.read_text())
    assert read_memory()[0]["last_seen_room"] == "living"
    put(memory.catalog.maps, revision="r2", room="bed")
    assert locations.read_locations(memory.directory, memory.catalog.maps) == saved
    assert read_memory()[0]["last_seen_room"] == "living"


def test_room_context_is_pinned_to_decision_and_scoped_by_id(memory, monkeypatch):
    from venom_module_vision.room_map_bindings import BindingSnapshot, RoomMapBinding

    rooms = _room_refs(memory)
    item = create(memory.catalog)
    path = observations.room_map_bindings._path()
    first = put(memory.catalog.maps).reference()
    other = put(memory.catalog.maps, revision="r2").reference()

    def save(revision, selected):
        snapshot = BindingSnapshot(
            revision=revision,
            bindings=[
                RoomMapBinding(room=rooms["living"], map=selected),
                RoomMapBinding(
                    room=rooms["bed"], map=other if selected == first else first
                ),
            ],
        )
        path.write_text(snapshot.model_dump_json())

    save(1, first)
    request = _located(memory, item, 1, rooms["living"])
    decision = observations._link(request)

    def context():
        return observations._history(item.object_id, 10)[0]["room_context"]

    app = FastAPI()
    app.include_router(observations.router)
    monkeypatch.setattr(maps, "_require_access", lambda *_: None)
    with TestClient(app) as client:
        response = client.get("/observations", params={"object_id": item.object_id})
        assert response.status_code == 200
        original = response.json()["observations"][0]["room_context"]
    assert original == context()
    assert original["name"] == "Salon"
    (binding,) = original["snapshot"]["bindings"]
    assert binding["binding_state"] == "unchanged"
    assert binding["map"] == first.model_dump()
    save(2, other)
    assert observations._link(request) == decision
    memory.directory.write_text(memory.directory.read_text().replace("Salon", "Pokój"))
    old = context()
    assert old["name"] == "Salon" and old["snapshot"]["revision"] == 1
    assert old["snapshot"]["bindings"][0]["binding_state"] == "historical"
    assert read_memory()[0]["last_seen_room"] == "Pokój"
    path.write_text("{")
    assert context()["snapshot"]["bindings"][0]["binding_state"] == "unknown"
    memory.buffer.revoke(
        decision["observation_id"], decision["decision_id"], memory.store
    )
    observations._link(_located(memory, item, 2, rooms["living"]))
    assert "room_context" not in observations._history(item.object_id, 10)[0]


@pytest.mark.parametrize("captured_ms", [100.0, 100.125])
def test_host_chat_follows_real_confirmations_and_reopen(
    memory, monkeypatch, captured_ms
):
    import asyncio

    host = pytest.importorskip("venom_core.services.conversation_providers")
    from venom_module_vision.object_contracts import CreateObject

    rooms = _room_refs(memory)
    item = memory.catalog.create(
        CreateObject(
            category_id="computer",
            display_name="Laptop",
            idempotency_key="demo",
            room_id="living",
        )
    )

    def ask():
        turn = host.create_conversation_context(
            "chat", conversation_id="local", operator_access=True, direct=True
        )
        return asyncio.run(create_provider(None).handle("Gdzie jest laptop?", turn))

    assert "Historia obserwacji jest niedostępna" in ask()
    sample = packet(1).model_copy(update={"captured_ms": captured_ms})
    result = frame(sample, "new_track")
    memory.buffer.receive(sample, result, "epoch", lambda: memory.catalog)
    link = ManualLink(
        frame_ref=result["frame_ref"],
        object_id=item.object_id,
        track_id=1,
        observed_room=rooms["living"],
    )
    first = observations._link(link)
    assert read_memory()[0]["captured_ms"] == captured_ms
    confirmed = ask()
    assert "(Salon)" in confirmed and "Czas ujęcia nie jest potwierdzony" in confirmed
    second = observations._link(_located(memory, item, 2, rooms["bed"], "usb"))
    assert "sprzeczne" in ask()
    memory.buffer.revoke(second["observation_id"], second["decision_id"], memory.store)
    assert ask() == confirmed
    store = ObservationStore(memory.store.path)
    monkeypatch.setattr(observations, "_store", lambda: store)
    monkeypatch.setattr(observations, "buffer", ObservationBuffer())
    assert ask() == confirmed
    observations.buffer.revoke(first["observation_id"], first["decision_id"], store)
    assert "Brak potwierdzonej" in ask()


def test_foreign_binding_rolls_back_confirmation(memory):
    from venom_module_vision.object_observations import ObservationError, RoomContext
    from venom_module_vision.room_map_bindings import BindingSnapshot, RoomMapBinding

    rooms = _room_refs(memory)
    item = create(memory.catalog)
    wrong = RoomMapBinding(room=rooms["bed"], map=put(memory.catalog.maps).reference())
    context = RoomContext(name="Salon", snapshot=BindingSnapshot(bindings=[wrong]))
    request = _located(memory, item, 1, rooms["living"])
    with pytest.raises(ObservationError, match="observation_room_conflict"):
        memory.buffer.link(request, memory.store, memory.catalog, context=context)
    assert observations._history(item.object_id, 10) == []
    assert observations._link(request)["association_status"] == "confirmed"


def test_chat_history_failure_and_result_bound(memory, monkeypatch):
    from venom_module_vision.conversation import _read_chat_memory
    from venom_module_vision.room_memory import RoomMemory

    host = pytest.importorskip("venom_core.services.vision_conversation")
    item = create(memory.catalog)
    confirm(memory, item)
    with closing(sqlite3.connect(memory.store.path)) as db, db:
        db.execute("UPDATE observation SET evidence='{}'")
    assert (
        _read_chat_memory(object_id=item.object_id)[0]["observation_history_status"]
        == "unavailable"
    )
    with pytest.raises(sqlite3.DatabaseError):
        read_memory(object_id=item.object_id)
    for i in range(host.MAX_CHAT_MEMORY_ROWS + 3):
        create(memory.catalog, f"extra-{i}")
    calls = []
    describe = RoomMemory._describe

    def counted(self, item, decision, recent):
        calls.append(item.object_id)
        return describe(self, item, decision, recent)

    monkeypatch.setattr(RoomMemory, "_describe", counted)
    assert len(_read_chat_memory(name="chair")) == host.MAX_CHAT_MEMORY_ROWS + 1
    assert len(calls) == host.MAX_CHAT_MEMORY_ROWS + 1
