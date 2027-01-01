import sqlite3
from contextlib import closing

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from test_object_catalog import create, point, put
from test_room_calibration import _add, _start
from test_room_memory import confirm
from test_room_memory import memory as _memory

from venom_module_vision import world_context
from venom_module_vision.api import maps, missions, room_map_bindings, routes
from venom_module_vision.object_contracts import PatchObject
from venom_module_vision.room_calibration import RoomCalibrationStore
from venom_module_vision.room_map_bindings import (
    BindingSnapshot,
    RoomMapBinding,
    RoomRef,
)
from venom_module_vision.world_context import read_world_context

URL = "/api/vision/v1/perception/world-context"
ROOM = RoomRef(building_id="house", level_id="ground", room_id="living")
memory = _memory


@pytest.fixture
def api(memory, monkeypatch, tmp_path):
    store = RoomCalibrationStore(tmp_path / "calibration")
    bindings = tmp_path / "bindings.json"
    monkeypatch.setattr(missions, "_calibration_store", lambda: store)
    monkeypatch.setattr(room_map_bindings, "_path", lambda: bindings)
    monkeypatch.setattr(maps, "_require_access", lambda _: None)
    app = FastAPI()
    app.include_router(routes.router)
    return TestClient(app, base_url="http://localhost"), store, bindings


def test_missing_state_and_catalog_only_are_read_only(api, memory):
    client, store, bindings = api
    response = client.get(URL)
    assert (
        response.status_code == 200 and response.headers["cache-control"] == "no-store"
    )
    data = response.json()
    assert data["basis"] == "stored_evidence" and data["status"] == "partial"
    assert {
        "object_catalog_missing",
        "observation_store_missing",
        "calibration_profiles_missing",
        "map_catalog_missing",
        "room_map_bindings_missing",
    } <= set(data["issues"])
    assert not data["objects"] and not data["world_fusion_available"]
    assert all(not source["world_pose_available"] for source in data["sources"])
    assert not memory.catalog.path.exists() and not memory.store.path.exists()
    assert not store.path.exists() and not bindings.exists()
    item = create(memory.catalog, room_id="living")
    before = memory.catalog.path.read_bytes()
    data = client.get(URL).json()
    (row,) = data["objects"]
    assert row["object_id"] == item.object_id and row["assigned_room"] == "Salon"
    assert (
        row["status"] == "catalog_only"
        and row["observation_evidence_status"] == "unavailable"
    )
    assert not memory.store.path.exists() and memory.catalog.path.read_bytes() == before


def test_exact_map_binding_and_unresolved_placement_preserve_revisions(api, memory):
    client, _, path = api
    record = put(memory.catalog.maps)
    item = create(memory.catalog, room_id="living", initial_placement=point(record))
    binding = RoomMapBinding(map=record.reference(), room=ROOM, zone_layer_id="chair")
    path.write_text(BindingSnapshot(revision=1, bindings=[binding]).model_dump_json())
    data = client.get(URL).json()
    assert data["bindings_revision"] == 1
    assert data["maps"][0]["sha256"] == record.sha256
    assert (
        data["bindings"][0]["status"] == "exact" and not data["bindings"][0]["active"]
    )
    row = data["objects"][0]
    assert row["placement"] == item.current_placement.model_dump(mode="json")
    assert not row["placement_active_map"]
    wrong = binding.model_copy(
        update={"map": binding.map.model_copy(update={"sha256": "a" * 64})}
    )
    path.write_text(BindingSnapshot(revision=2, bindings=[wrong]).model_dump_json())
    assert client.get(URL).json()["bindings"][0]["status"] == "mismatch"
    memory.catalog.maps._version(
        record.document.map_id, record.document.revision
    ).unlink()
    data = client.get(URL).json()
    assert data["bindings"][0]["status"] == "missing"
    row = data["objects"][0]
    assert row["placement_status"] == "map_unavailable" and row["placement"] is None
    assert row["placement_map"] == record.reference().model_dump(mode="json")


def test_observation_history_and_disagreeing_object_revision(api, memory):
    client, _, _ = api
    item = create(memory.catalog, room_id="living")
    first = confirm(memory, item)
    memory.catalog.patch(
        item.object_id,
        PatchObject(idempotency_key="move", expected_revision=1, room_id="other"),
    )
    row = client.get(URL).json()["objects"][0]
    assert row["status"] == "conflict" and row["revision"] == 2
    assert row["confirmation_catalog_revision"] == 1
    assert row["confirmation_id"] == first["decision_id"]
    assert row["capture_clock"] == "session_relative" and row["observed_at"] is None
    assert row["current_room"] is None and not row["live_observation"]
    assert row["observation_evidence"]["frame_ref"]["source_id"] == "quest"
    assert row["observation_evidence_status"] == "stored"
    with closing(sqlite3.connect(memory.store.path)) as db, db:
        db.execute("UPDATE observation SET evidence='{}'")
    data = client.get(URL).json()
    assert "observation_store_unavailable" in data["issues"]
    assert data["objects"][0]["observation_evidence_status"] == "unavailable"


def test_local_calibration_digest_projection_and_limit(api, memory):
    client, store, _ = api
    session = _start(store)
    capture, _ = _add(store, session, 1, "fit")
    _add(store, session, 2, "check", shift=10)
    store.solve(session, validate=True)
    profile = store.get_profile(store.commit(session)["profile_id"])
    create(memory.catalog)
    create(memory.catalog, "second")
    data = client.get(URL).json()
    row = next(item for item in data["calibrations"] if item["capture_id"] == capture)
    assert row["profile_id"] == profile["id"] and row["revision"] == profile["revision"]
    assert row["projection_status"] == "local"
    assert row["points"][0]["plane_xy_m"] == pytest.approx([0.5, 0.375])
    assert row["coordinate_frame"].endswith("-floor")
    assert not row["fusion_allowed"] and not row["map_position_available"]
    assert row["position_error_bound_m"] is None
    assert client.get(URL + "?limit=1").json()["truncated"] == [
        "calibrations",
        "objects",
    ]
    store._image_path(row["image_sha256"]).write_bytes(b"corrupt")
    data = client.get(URL).json()
    bad = next(item for item in data["calibrations"] if item["capture_id"] == capture)
    assert bad["projection_status"] == "unavailable" and bad["points"] == []
    assert "calibration_projection_unavailable" in data["issues"]


def test_operator_access_and_query_contract(api, memory):
    client, _, _ = api
    create(memory.catalog, room_id="living")
    assert read_world_context(room="salon")["objects"]
    assert client.get(URL + "?room=unknown").status_code == 404
    assert client.get(URL + "?limit=0").status_code == 422
    assert client.get(URL + "?limit=1&limit=2").status_code == 422
    assert client.get(URL + "?name=").status_code == 422
    assert client.get(URL + "?object_id=invalid").status_code == 422
    assert client.get(URL + "?private_path=secret").status_code == 422
    assert (
        client.get(
            URL, headers={"Authorization": "Bearer smx2_" + "a" * 43}
        ).status_code
        == 403
    )


def test_corrupt_storage_is_partial_and_does_not_create_lock(api, memory):
    client, store, bindings = api
    valid = put(memory.catalog.maps)
    memory.catalog.maps._active_path().write_text("{}")
    memory.catalog.maps._version(
        valid.document.map_id, valid.document.revision
    ).write_text("{}")
    bindings.write_text("{}broken")
    memory.directory.write_text("{")
    store.path.mkdir()
    (store.path / "state.json").write_text("{}")
    memory.store.path.touch()
    memory.catalog.path.touch()
    data = client.get(URL).json()
    assert {
        "active_map_unavailable",
        "map_catalog_unavailable",
        "location_catalog_unavailable",
        "room_map_bindings_unavailable",
        "calibration_profiles_unavailable",
        "object_or_observation_catalog_unavailable",
        "observation_store_unavailable",
    } <= set(data["issues"])
    assert data["status"] == "partial" and not (store.path / "state.lock").exists()
    (store.path / "state.lock").touch()
    assert "calibration_profiles_unavailable" in client.get(URL).json()["issues"]
    memory.directory.unlink()
    assert "location_catalog_missing" in client.get(URL).json()["issues"]


def test_active_map_and_historical_binding_remain_separate(api, memory, monkeypatch):
    client, _, path = api
    old = put(memory.catalog.maps)
    new = memory.catalog.maps.import_map(
        old.document.model_copy(
            update={
                "revision": "r2",
                "status": "validated",
                "previous_revision": "r1",
                "layers": [
                    layer.model_copy(update={"status": "validated"})
                    for layer in old.document.layers
                ],
            }
        )
    )
    memory.catalog.maps.activate(new.document.map_id, new.document.revision)
    bindings = [
        RoomMapBinding(map=record.reference(), room=ROOM) for record in (old, new)
    ]
    path.write_text(BindingSnapshot(revision=1, bindings=bindings).model_dump_json())
    create(memory.catalog, initial_placement=point(old))
    data = client.get(URL).json()
    assert data["active_map"] == new.reference().model_dump(mode="json")
    assert [(row["status"], row["active"]) for row in data["bindings"]] == [
        ("exact", False),
        ("exact", True),
    ]
    assert data["objects"][0]["placement_status"] == "pending"
    assert not data["objects"][0]["placement_active_map"]
    assert client.get(URL + "?limit=1").json()["truncated"] == ["maps", "bindings"]
    bindings[0] = bindings[0].model_copy(update={"zone_layer_id": "unknown"})
    path.write_text(BindingSnapshot(revision=2, bindings=bindings).model_dump_json())
    assert client.get(URL).json()["bindings"][0]["status"] == "mismatch"
    item = memory.catalog.list()["objects"][0]
    wrong = item.current_placement.model_copy(update={"frame_id": "wrong"})
    monkeypatch.setattr(
        memory.catalog,
        "list",
        lambda **_: {
            "objects": [item.model_copy(update={"current_placement": wrong})],
            "next_cursor": None,
        },
    )
    row = client.get(URL).json()["objects"][0]
    assert row["placement"] is None and row["placement_status"] == "map_mismatch"


def test_busy_and_read_evidence_race_are_explicit(api, memory, monkeypatch):
    client, _, _ = api
    confirm(memory, create(memory.catalog))
    monkeypatch.setattr(memory.store, "read_review_record", lambda _: None)
    row = client.get(URL).json()["objects"][0]
    assert row["observation_evidence_status"] == "unavailable"
    assert row["confirmation_id"] is not None
    assert row["status"] == "conflict"
    monkeypatch.setattr(
        memory.store,
        "read_review_record",
        lambda _: ({"frame_ref": {"source_id": "unsupported"}}, None),
    )
    assert "observation_evidence_unavailable" in client.get(URL).json()["issues"]
    with pytest.raises(ValueError):
        read_world_context(limit=101)
    with world_context._capacity, world_context._capacity:
        assert client.get(URL).status_code == 429


def test_world_and_direct_provider_reopen_rename_revoke_and_lost_history(
    api, memory, monkeypatch, tmp_path
):
    import asyncio

    from test_room_memory import _located, _room_refs

    from venom_module_vision.api import objects, observations
    from venom_module_vision.conversation import create_provider
    from venom_module_vision.object_catalog import ObjectCatalog
    from venom_module_vision.object_observations import (
        ObservationBuffer,
        ObservationStore,
    )
    from venom_module_vision.room_memory import read_memory

    host = pytest.importorskip("venom_core.services.conversation_providers")
    client, _, _ = api
    record = put(memory.catalog.maps)
    item = create(memory.catalog, room_id="living", initial_placement=point(record))
    room_refs = _room_refs(memory)
    first = memory.buffer.link(
        _located(memory, item, 1, room_refs["living"]), memory.store, memory.catalog
    )
    turn = host.create_conversation_context(
        "chat", conversation_id="oc18-fixture", operator_access=True, direct=True
    )
    provider = create_provider(None)
    question = "Vision, gdzie jest chair?"

    def reply(text=question):
        return asyncio.run(provider.handle(text, turn))

    def world():
        snapshot = client.get(URL).json()
        (row,) = snapshot["objects"]
        assert (
            row["observation_history_status"]
            == read_memory(object_id=item.object_id)[0]["observation_history_status"]
        )
        assert row["current_room"] is None and not row["live_observation"]
        return row

    assert world()["confirmation_id"] == first["decision_id"]
    assert "Ostatnie potwierdzenie" in reply()
    assert "Czas ujęcia nie jest potwierdzony" in reply()
    assert "Obecne miejsce nie jest potwierdzone" in reply()
    assert "Teraz" not in reply()
    assert "wspólnej pozycji" in reply("Vision, mapy")

    # Simulate both persisted stores being reopened and no camera session surviving.
    catalog = ObjectCatalog(memory.catalog.path, memory.catalog.maps)
    store = ObservationStore(memory.store.path)
    monkeypatch.setattr(objects, "_object_catalog", lambda: catalog)
    monkeypatch.setattr(observations, "_store", lambda: store)
    monkeypatch.setattr(observations, "buffer", ObservationBuffer())
    provider = create_provider(None)
    row = world()
    assert (
        row["confirmation_id"] == first["decision_id"]
        and not row["confirmation_trace_recent"]
    )
    assert "Meta Quest 3" in reply()
    assert "O który" in asyncio.run(
        create_provider(None).handle("Kiedy go widziałeś?", turn)
    )

    catalog.patch(
        item.object_id,
        PatchObject(
            idempotency_key="oc18-rename",
            expected_revision=1,
            display_name="Chair renewed",
        ),
    )
    assert world()["name"] == "Chair renewed"
    assert "Chair renewed" in reply()
    assert world()["confirmation_catalog_revision"] == 1
    store.revoke(first["observation_id"], first["decision_id"])
    assert world()["confirmation_id"] is None
    assert "Brak potwierdzonej obserwacji" in reply()
    assert "Ostatnie potwierdzenie" not in reply()

    # Source hardware remains unavailable; missing storage is not a negative observation.
    missing = ObservationStore(tmp_path / "absent-history.sqlite3")
    monkeypatch.setattr(observations, "_store", lambda: missing)
    assert world()["observation_history_status"] == "unavailable"
    assert "Historia obserwacji jest niedostępna" in reply()
    assert "Przypisane miejsce" in reply()
    assert not missing.path.exists()
    denied = host.create_conversation_context(
        "chat", conversation_id="oc18-fixture", operator_access=False, direct=True
    )
    result = asyncio.run(provider.handle(question, denied))
    assert "zaufanego" in result and "Chair renewed" not in result


def test_world_revocation_between_history_and_evidence_reads(api, memory, monkeypatch):
    client, _, _ = api
    item = create(memory.catalog)
    first = confirm(memory, item)
    read_record = memory.store.read_review_record

    def revoked_before_read(observation_id):
        memory.store.revoke(observation_id, first["decision_id"])
        return read_record(observation_id)

    monkeypatch.setattr(memory.store, "read_review_record", revoked_before_read)
    data = client.get(URL).json()
    row = data["objects"][0]
    assert row["status"] == "conflict"
    assert row["observation_evidence"] is None
    assert row["observation_evidence_status"] == "unavailable"
    assert "observation_evidence_unavailable" in data["issues"]
    assert client.get(URL).json()["objects"][0]["status"] == "catalog_only"
