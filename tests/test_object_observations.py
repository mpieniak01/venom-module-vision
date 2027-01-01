import sqlite3
from contextlib import closing
from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from venom_module_vision.api import observations, routes
from venom_module_vision.frames import encoded
from venom_module_vision.object_observations import (
    FrameRef,
    ManualLink,
    ObservationBuffer,
    ObservationError,
    ObservationStore,
)
from venom_module_vision.sources import Packet

RGB = encoded(np.zeros((180, 320, 3), dtype=np.uint8), jpeg=True)
OBJ = "c" * 32


class Catalog:
    def __init__(self):
        self.record = SimpleNamespace(
            object_id=OBJ,
            revision=1,
            state="active",
            category_id="chair",
            display_name="Chair A",
        )

    def get(self, object_id):
        assert object_id == OBJ
        return self.record

    def get_many(self, ids):
        return [self.get(item) for item in ids]


def packet(sequence, **changes):
    return Packet(
        source_id="quest",
        device_id="headset-a",
        session_id="session",
        sequence=sequence,
        captured_ms=sequence * 100,
        profile="segformer",
        rgb=RGB,
        **changes,
    )


def frame(sample, reason="tracker_match", status="observed"):
    detection = {
        "track_id": 1,
        "label": "chair",
        "score": 0.9,
        "bbox": [20, 20, 80, 90],
    }
    state = {
        **detection,
        "status": status,
        "reason": reason,
        "instance_id": "w1:1",
        "last_sequence": sample.sequence,
        "last_seen_ms": sample.captured_ms,
    }
    return {
        "width": 320,
        "height": 180,
        "objects": [detection],
        "images": {"rgb": "data:image/jpeg;base64," + RGB},
        "diagnostics": {"object_states": [state]},
    }


def link(result, **changes):
    return ManualLink(
        frame_ref=FrameRef.model_validate(result["frame_ref"]), object_id=OBJ, **changes
    )


def test_exact_frame_continuity_rename_revoke(tmp_path):
    clock = [0.0]
    buffer = ObservationBuffer(clock=lambda: clock[0])
    store = ObservationStore(tmp_path / "observations.sqlite3")
    catalog = Catalog()

    def receive(sequence, reason="tracker_match", status="observed", **updates):
        sample = packet(sequence).model_copy(update=updates)
        result = frame(sample, reason, status)
        buffer.receive(sample, result, "epoch", lambda: catalog)
        return result

    first = receive(1, "new_track")
    assert first["objects"][0]["category_id"] == "chair"
    assert first["objects"][0]["association_status"] == "unknown"
    ref = first["frame_ref"]
    import base64

    assert ref["sha256"] == sha256(base64.b64decode(RGB)).hexdigest()
    bad = link(first, track_id=1).model_copy(
        update={"frame_ref": FrameRef.model_validate({**ref, "sha256": "0" * 64})}
    )
    with pytest.raises(ObservationError, match="observation_frame_unavailable"):
        buffer.link(bad, store, catalog)
    decision = buffer.link(link(first, track_id=1), store, catalog)
    assert buffer.link(link(first, track_id=1), store, catalog) == decision
    second = receive(2)
    assert second["objects"][0]["object_display_name"] == "Chair A"
    assert second["objects"][0]["label"] == "chair"
    assert second["objects"][0]["score"] == 0.9
    catalog.record.revision = 2
    catalog.record.display_name = "Chair B"
    assert receive(3)["objects"][0]["object_display_name"] == "Chair B"
    assert (
        receive(1, "new_track", device_id="foreign")["objects"][0]["association_status"]
        == "unknown"
    )
    assert (
        receive(1, "new_track", session_id="other")["objects"][0]["association_status"]
        == "unknown"
    )
    assert receive(5)["objects"][0]["association_status"] == "unknown"
    assert (
        receive(6, status="uncertain")["objects"][0]["association_status"] == "unknown"
    )
    assert (
        receive(7, reason="tracker_recovered")["objects"][0]["association_status"]
        == "unknown"
    )
    revoked = buffer.revoke(decision["observation_id"], decision["decision_id"], store)
    assert revoked["association_status"] == "revoked"
    history = store.history(OBJ, 50)
    assert [row["association_status"] for row in history] == ["revoked", "confirmed"]
    assert [row["is_current"] for row in history] == [True, False]
    assert history[1]["evidence"]["frame_ref"] == ref
    assert RGB not in str(history)
    clock[0] = 100
    with pytest.raises(ObservationError, match="observation_frame_unavailable"):
        buffer.link(link(first, track_id=1), store, catalog)


def test_history_reassignment_and_evidence_integrity(tmp_path):
    store = ObservationStore(tmp_path / "observations.sqlite3")
    buffer = ObservationBuffer()
    catalog = Catalog()
    sample = packet(1)
    result = frame(sample)
    buffer.receive(sample, result, "epoch", lambda: catalog)
    decision = buffer.link(link(result, track_id=1), store, catalog)
    evidence = store.history(OBJ, 50)[0]["evidence"]
    store.revoke(decision["observation_id"], decision["decision_id"])
    other_id = "b" * 32
    reassigned = store.associate(evidence, other_id, 1)
    before = store.path.read_bytes()
    modified = store.path.stat().st_mtime_ns

    history = store.history(OBJ, 50)
    assert [row["association_status"] for row in history] == ["revoked", "confirmed"]
    assert [row["is_current"] for row in history] == [False, False]
    assert all(row["object_id"] == OBJ for row in history)
    other_history = store.history(other_id, 50)
    assert other_history[0]["is_current"] is True
    assert other_history[0]["decision_id"] == reassigned["decision_id"]
    assert store.last_confirmed([OBJ]) == {}
    assert (
        store.last_confirmed([other_id])[other_id]["decision_id"]
        == reassigned["decision_id"]
    )
    assert store.path.read_bytes() == before
    assert store.path.stat().st_mtime_ns == modified

    for corrupted in ("{}", "invalid-json"):
        with closing(sqlite3.connect(store.path)) as db, db:
            db.execute("UPDATE observation SET evidence=?", (corrupted,))
        with pytest.raises(sqlite3.DatabaseError, match="corrupt observation"):
            store.history(OBJ, 50)


def test_history_empty_and_legacy_store_do_not_write(tmp_path):
    store = ObservationStore(tmp_path / "private" / "observations.sqlite3")
    assert store.history(OBJ, 50) == []
    assert not store.path.parent.exists()

    buffer = ObservationBuffer()
    catalog = Catalog()
    sample = packet(1)
    result = frame(sample)
    buffer.receive(sample, result, "epoch", lambda: catalog)
    decision = buffer.link(link(result, track_id=1), store, catalog)
    expected = store.history(OBJ, 50)
    assert expected[0]["decision_id"] == decision["decision_id"]
    assert expected[0]["observed_room"] is None

    with closing(sqlite3.connect(store.path)) as db, db:
        db.execute("DROP TABLE decision_context")
        db.execute("DROP TABLE decision_room")
    before = store.path.read_bytes()
    modified = store.path.stat().st_mtime_ns
    assert ObservationStore(store.path).history(OBJ, 50) == expected
    assert store.path.read_bytes() == before
    assert store.path.stat().st_mtime_ns == modified


def test_history_empty_database_and_incomplete_schema(tmp_path):
    store = ObservationStore(tmp_path / "observations.sqlite3")
    store.path.touch()
    modified = store.path.stat().st_mtime_ns
    assert store.history(OBJ, 50) == []
    assert store.last_confirmed([OBJ]) == {}
    assert store.read_evidence("a" * 64) is None
    assert store.path.stat().st_size == 0
    assert store.path.stat().st_mtime_ns == modified

    with closing(sqlite3.connect(store.path)) as db, db:
        db.execute("CREATE TABLE observation (observation_id TEXT PRIMARY KEY)")
    before = store.path.read_bytes()
    with pytest.raises(sqlite3.DatabaseError, match="incomplete observation store"):
        store.history(OBJ, 50)
    with pytest.raises(sqlite3.DatabaseError, match="incomplete observation store"):
        store.last_confirmed([OBJ])
    with pytest.raises(sqlite3.DatabaseError, match="incomplete observation store"):
        store.read_evidence("a" * 64)
    assert store.path.read_bytes() == before


def test_manual_bbox_is_exact_only_and_invalid_bbox_rejected(tmp_path):
    buffer = ObservationBuffer()
    store = ObservationStore(tmp_path / "observations.sqlite3")
    catalog = Catalog()
    sample = packet(1)
    result = frame(sample)
    buffer.receive(sample, result, "epoch", lambda: catalog)
    with pytest.raises(ObservationError, match="observation_bbox_invalid"):
        buffer.link(link(result, bbox=[1, 1, 321, 100]), store, catalog)
    decision = buffer.link(link(result, bbox=[1, 1, 100, 100]), store, catalog)
    assert decision["association_status"] == "confirmed"
    sample = packet(2)
    next_frame = frame(sample)
    buffer.receive(sample, next_frame, "epoch", lambda: catalog)
    assert next_frame["objects"][0]["association_status"] == "unknown"


def test_replay_and_rider_missing_native_identity_have_no_ref():
    buffer = ObservationBuffer()
    catalog = Catalog()
    for changes in (
        {"device_id": None},
        {"source_id": "recording"},
        {"source_id": "rider"},
    ):
        sample = packet(1).model_copy(update=changes)
        result = frame(sample)
        buffer.receive(sample, result, "epoch", lambda: catalog)
        assert "frame_ref" not in result


def test_busy_catalog_does_not_hold_observation_lock(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    buffer = ObservationBuffer()
    store = ObservationStore(tmp_path / "observations.sqlite3")
    catalog = Catalog()
    sample = packet(1)
    result = frame(sample)
    buffer.receive(sample, result, "epoch", lambda: catalog)
    buffer.link(link(result, track_id=1), store, catalog)

    def can_enter():
        acquired = buffer._lock.acquire(blocking=False)
        if acquired:
            buffer._lock.release()
        return acquired

    original = catalog.get_many

    def read(ids):
        with ThreadPoolExecutor(max_workers=1) as executor:
            assert executor.submit(can_enter).result()
        return original(ids)

    catalog.get_many = read
    sample = packet(2)
    result = frame(sample)
    buffer.receive(sample, result, "epoch", lambda: catalog)
    assert result["objects"][0]["association_status"] == "confirmed"


def test_api_operator_capability_and_exact_manual_link(tmp_path, monkeypatch):
    catalog = Catalog()
    store = ObservationStore(tmp_path / "observations.sqlite3")
    monkeypatch.setattr(observations, "_catalog", lambda: catalog)
    monkeypatch.setattr(observations, "_store", lambda: store)
    monkeypatch.setattr(observations, "buffer", ObservationBuffer())
    monkeypatch.setattr(routes, "_operator_view", lambda *_: None)
    monkeypatch.setattr(observations, "_operator_view", lambda *_: None)
    monkeypatch.setattr(observations, "_allow_mutation", lambda *_: None)
    monkeypatch.setattr(
        routes, "pipeline", routes.Pipeline(device="cpu", object_memory=True)
    )
    monkeypatch.setattr(
        routes, "profiles", routes.LiveProfiles(tmp_path / "profiles.json")
    )
    app = FastAPI()
    app.include_router(routes.router)
    with TestClient(app) as client:
        body = packet(1).model_dump(mode="json", exclude_none=True)
        body["profile"] = "hog"
        live = client.post("/api/vision/v1/live", json=body)
        assert live.status_code == 200, live.text
        assert live.json()["observation_capability"] == 1
        ref = live.json()["frame_ref"]
        endpoint = "/api/vision/v1/observations/manual-link"
        decision = client.post(
            endpoint,
            json={"frame_ref": ref, "bbox": [1, 1, 100, 100], "object_id": OBJ},
        )
        assert decision.status_code == 200, decision.text
        assert decision.json()["association_status"] == "confirmed"
        invalid = client.post(
            endpoint,
            json={
                "frame_ref": {**ref, "device_id": "foreign"},
                "bbox": [1, 1, 100, 100],
                "object_id": OBJ,
            },
        )
        assert invalid.status_code == 409

        def mutation_denied(*_):
            raise PermissionError("disabled")

        monkeypatch.setattr(observations, "_allow_mutation", mutation_denied)
        denied = client.post(
            endpoint,
            json={"frame_ref": ref, "bbox": [1, 1, 100, 100], "object_id": OBJ},
        )
        assert denied.status_code == 403
        entry = decision.json()
        denied = client.post(
            f"/api/vision/v1/observations/{entry['observation_id']}/revoke",
            json={"decision_id": entry["decision_id"]},
        )
        assert denied.status_code == 403
        assert len(store.history(OBJ, 50)) == 1
        replay = client.post("/api/vision/v1/analyze", json=body)
        assert replay.status_code == 200
        assert "frame_ref" not in replay.json()
        assert "observation_capability" not in replay.json()

        def deny(*_):
            raise HTTPException(403)

        monkeypatch.setattr(observations, "_operator_view", deny)
        assert (
            client.get(
                "/api/vision/v1/observations", params={"object_id": OBJ}
            ).status_code
            == 403
        )
