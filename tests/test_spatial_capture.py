"""DEV fixtures. No camera, current map, or physical object labels required."""

import json
import sqlite3
from hashlib import sha256

import pytest
from test_object_observations import Catalog, frame, link, packet
from test_shared_space import GROUND_AXES, put, space_request
from test_spatial_observation import fixture
from test_voyager_geometry import setup_export

from venom_module_vision.api import observations
from venom_module_vision.geometry import image_digest
from venom_module_vision.map_catalog import MapCatalog
from venom_module_vision.object_observations import ObservationBuffer, ObservationStore
from venom_module_vision.room_map_bindings import BindingSnapshot
from venom_module_vision.shared_space import SharedSpaceCatalog
from venom_module_vision.spatial_capture import CaptureEvidence
from venom_module_vision.spatial_map import canonical_json
from venom_module_vision.spatial_observation import Observation, observe
from venom_module_vision.voyager_geometry import export


def test_history_preserves_preview_and_revoke_without_map(tmp_path, monkeypatch):
    store = ObservationStore(tmp_path / "observations.db")
    monkeypatch.setattr(observations, "_store", lambda: store)
    buffer = ObservationBuffer()
    sample = packet(1)
    result = frame(sample)
    buffer.receive(sample, result, "epoch", Catalog)
    decision = buffer.link(link(result, track_id=1), store, Catalog())
    store.revoke(decision["observation_id"], decision["decision_id"])
    rows = observations._history(decision["object_id"], 2)
    assert [r["world_event"]["association_status"] for r in rows] == [
        "revoked",
        "confirmed",
    ]
    for row in rows:
        event = row["world_event"]
        assert event["geometry"]["status"] == event["binding_state"] == "unknown"
        assert event["observation_sha256"] == decision["observation_id"]
        assert event["observed_room"] is event["binding_revision"] is None
        capture = event["capture"]
        assert capture["device_id"] == sample.device_id
        assert capture["images"][0]["sha256"] == result["frame_ref"]["sha256"]
        assert capture["digest_basis"] == "preview_bytes"
        assert event["epoch"] == "epoch"
    rows[0]["evidence"]["profile"] = "modified"
    with pytest.raises(sqlite3.DatabaseError, match="corrupt"):
        observations._world_event(rows[0], None)


def test_legacy_and_invalid_frames(tmp_path, monkeypatch):
    store = ObservationStore(tmp_path / "observations.db")
    monkeypatch.setattr(observations, "_store", lambda: store)
    store.associate({}, "a", 1)
    assert observations._history("a", 1)[0]["world_event"]["capture"] is None
    store.associate({"frame_ref": {}}, "b", 1)
    with pytest.raises(sqlite3.DatabaseError, match="frame"):
        observations._history("b", 1)
    row = observations._history("a", 1)[0]
    row["room_context"] = {"snapshot": {"revision": 1, "bindings": []}}
    with pytest.raises(sqlite3.DatabaseError, match="room"):
        observations._world_event(row, None)


def test_rollback_of_room_revision_never_promotes_geometry(tmp_path, monkeypatch):
    store = ObservationStore(tmp_path / "observations.db")
    monkeypatch.setattr(observations, "_store", lambda: store)
    store.associate({}, "a", 1)
    row = observations._history("a", 1)[0]
    row["observed_room"] = {"building_id": "b", "level_id": "l", "room_id": "r"}
    row["room_context"] = {"snapshot": {"revision": 3, "bindings": []}}
    event = observations._world_event(row, BindingSnapshot(revision=2))
    assert event["binding_state"] == "conflict"
    assert event["binding_revision"] == 3
    assert event["geometry"]["status"] == "unknown"


def test_capture_lineage_and_legacy_digest(tmp_path):
    maps = MapCatalog(tmp_path)
    ref = put(maps, "usb", GROUND_AXES)
    spaces = SharedSpaceCatalog(maps)
    space = spaces.store_space(space_request(ref))
    p, mask, binding, doc, ev = fixture(document=maps.get("usb", ref.revision).document)
    p = p.model_copy(update={"device_id": "sensor1", "transport_epoch": "t"})
    ev = ev.model_copy(
        update={
            "origin": "measured",
            "pose": ev.pose.model_copy(update={"frame": "usb"}),
        }
    )
    obs = observe(p, mask, binding, doc, ev).observation
    assert obs.capture.device_id == "sensor1"
    assert obs.capture.transport_epoch == "t"
    assert obs.capture.digest("depth") == image_digest(p.depth)
    assert obs.capture.digest("ir") is None
    report = spaces.project_observation(obs, "floor", "r1", space.sha256)
    assert report.status == "qualified"
    assert report.capture == obs.capture and report.observation_sha256 == obs.digest()
    assert (report.building_id, report.level_id) == ("house", "ground")
    assert report.source_frame_id == "usb"
    stale = obs.model_copy(update={"pose_ms": 1200})
    conflict = spaces.project_observation(stale, "floor", "r1", space.sha256)
    assert conflict.status == "unknown" and conflict.minimum_xy_m is None
    assert conflict.capture == obs.capture
    data = obs.model_dump(mode="json", exclude={"capture"})
    old = Observation.model_validate_json(json.dumps(data))
    assert old.digest() == sha256(canonical_json(data)).hexdigest()
    assert old.digest() != obs.digest()


def test_mixed_capture_or_channel_rejected():
    obs = observe(*fixture()).observation
    data = obs.model_dump(mode="json")
    data["capture"]["sequence"] += 1
    with pytest.raises(ValueError, match="capture_mismatch"):
        Observation.model_validate_json(json.dumps(data))
    data["capture"]["images"].append(data["capture"]["images"][0])
    with pytest.raises(ValueError, match="inconsistent_capture"):
        CaptureEvidence.model_validate_json(json.dumps(data["capture"]))


def test_export_preserves_original_lineage(tmp_path):
    request, catalog = setup_export(tmp_path)
    output = tmp_path / "export"
    export(request, catalog, output)
    data = json.loads((output / "provenance.json").read_bytes())
    obs = request.sample.observation
    assert data["observation_sha256"] == obs.digest()
    assert data["capture"] == obs.capture.model_dump(mode="json")
