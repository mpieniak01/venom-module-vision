"""Deterministic replay uses the same qualified synthetic sensor packets as M06."""

import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from test_reconstruction import document, sample, setup

from venom_module_vision.active_replay import (
    ActiveReplay,
    ObjectROI,
    main,
    read_replay,
)
from venom_module_vision.reconstruction import Sample, result_digest
from venom_module_vision.spatial_map import decode_map


def frame_record(*args, **kwargs):
    return sample(*args, **kwargs).model_dump_json().encode()


def sparse_surface():
    depth = np.zeros((64, 64), dtype=np.uint16)
    depth[32, 32] = 2025
    depth[32, 40] = 2025
    depth[32, 48] = 8000  # Range outlier, excluded from both layers.
    return depth


def journal(config, *records):
    return BytesIO(b"\n".join([config.model_dump_json().encode(), *records]))


def test_replay_resume_retry_and_separate_uncertain_observations():
    config = setup()
    depth = sparse_surface()
    first = frame_record(depth=depth)
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[32, 22] = 255
    shifted = np.zeros_like(depth)
    shifted[32, 22] = 2025
    shifted[32, 39] = 1000  # Moved surface, still uncertain.
    second = frame_record(2, position=(0.2275, 0.025, 0), mask=mask, depth=shifted)
    lost = frame_record(3, tracking="lost", depth=depth)
    wrong = frame_record(4, frame_revision="v2", depth=depth)
    conflict = frame_record(1, depth=depth, position=(1, 0, 0))
    roi = ObjectROI(
        frame_id="room",
        frame_revision="v1",
        minimum_m=[0.0, 0.0, 2.0],
        maximum_m=[0.09, 0.09, 2.1],
    )
    records = [first, second, lost, first, wrong, conflict, b"{}"]
    full = read_replay(journal(config, *records), roi)
    resumed = read_replay(journal(config, first, second), roi)
    receipts = resumed.ingest_batch(records[2:])
    receipts[0]["reason"] = "modified-by-caller"
    output = full.result()
    assert output == resumed.result()
    assert result_digest(output) == result_digest(resumed.result())
    assert output["status"] == "pending"
    assert output["coverage"] == "observed_points_only"
    assert output["roi"]["unobserved_volume"] == "unknown"
    assert output["roi"]["observed_voxels"] == {"static-depth": 1, "uncertain-depth": 0}
    assert [r["status"] for r in output["receipts"]] == [
        "accepted",
        "accepted",
        "rejected",
        "retry",
        "rejected",
        "rejected",
        "rejected",
    ]
    assert [r.get("reason") for r in output["receipts"]] == [
        None,
        None,
        "qualified_6dof_pose_required",
        None,
        "local_frame_mismatch",
        "capture_identity_conflict",
        "invalid_sample",
    ]
    assert output["receipts"][3]["original_record_index"] == 0
    assert output["receipts"][0]["record_sha256"] == sha256(first).hexdigest()
    static = output["reconstruction"]["voxels"]
    assert len(static) == 1 and static[0]["samples"] == 2
    np.testing.assert_allclose(static[0]["point_m"], [0.025, 0.025, 2.025])
    assert len(output["uncertain_voxels"]) == 2
    mapped = full.map_document(map_id="room-map", revision="scan", created_ms=3)
    decoded = decode_map(mapped.encoded())
    assert decoded.status == "pending"
    assert [layer.layer_id for layer in decoded.layers] == ["static-depth"]
    assert decoded.metadata["active_replay_sha256"] == result_digest(output)


@pytest.mark.parametrize(
    ("updates", "reason"),
    [
        ({"depth_kind": "estimated"}, "measured_sensor_depth_required"),
        ({"depth_kind": "stereo"}, "measured_sensor_depth_required"),
        ({"calibration_status": "pending"}, "qualified_calibration_required"),
        ({"calibration_sha256": "0" * 64}, "calibration_identity_mismatch"),
        ({"pose_ms": 1200}, "pose_time_mismatch"),
    ],
)
def test_unqualified_samples_stay_in_receipts_only(updates, reason):
    replay = ActiveReplay(setup())
    record = frame_record(depth=sparse_surface(), **updates)
    receipts = replay.ingest_batch([record, record])
    assert receipts[0]["reason"] == reason
    assert receipts[1]["status"] == "retry"
    assert receipts[1]["original_status"] == "rejected"
    assert not replay.result()["reconstruction"]["voxels"]
    assert not replay.result()["uncertain_voxels"]
    with pytest.raises(ValueError, match="no_reconstruction_points"):
        replay.map_document(map_id="one", revision="v1", created_ms=0)


def test_native_quest_capability_prevents_fake_sensor_depth():
    data = document(depth=sparse_surface())
    data["packet"]["source_id"] = data["evidence"]["source_id"] = "quest"
    record = Sample.model_validate(data).model_dump_json().encode()
    replay = ActiveReplay(setup())
    assert replay.ingest_batch([record])[0]["reason"] == "stream_not_supported"
    assert not replay.result()["reconstruction"]["voxels"]


def test_capacity_is_atomic_across_layers():
    depth = sparse_surface()
    initial = frame_record(depth=depth)
    far = frame_record(2, position=(1, 0, 0), depth=depth)
    replay = ActiveReplay(setup(max_voxels=1, max_frames=2))
    replay.ingest_batch([initial])
    before = replay.result()
    assert (
        replay.ingest_batch([far])[0]["reason"] == "uncertain_voxel_capacity_exceeded"
    )
    assert replay.result()["reconstruction"] == before["reconstruction"]
    assert replay.result()["uncertain_voxels"] == before["uncertain_voxels"]
    only_static = depth.copy()
    only_static[32, 40] = 0
    assert (
        replay.ingest_batch([frame_record(3, position=(1, 0, 0), depth=only_static)])[
            0
        ]["reason"]
        == "voxel_capacity_exceeded"
    )
    replay.ingest_batch([frame_record(4, depth=depth)])
    assert replay.ingest_batch([frame_record(5, depth=depth)])[0]["reason"] == (
        "frame_capacity_exceeded"
    )


def test_limits_reject_entire_batch_before_processing(monkeypatch):
    replay = ActiveReplay(setup())
    record = frame_record(depth=sparse_surface())
    with pytest.raises(ValueError, match="invalid_batch_size"):
        replay.ingest_batch([record] * 9)
    monkeypatch.setattr("venom_module_vision.active_replay.MAX_RECORD_BYTES", 1)
    with pytest.raises(ValueError, match="replay_record_too_large"):
        replay.ingest_batch([record])
    monkeypatch.setattr(
        "venom_module_vision.active_replay.MAX_RECORD_BYTES", len(record)
    )
    monkeypatch.setattr("venom_module_vision.active_replay.MAX_JOURNAL_BYTES", 2)
    with pytest.raises(ValueError, match="replay_journal_too_large"):
        replay.ingest_batch([record])
    monkeypatch.setattr(
        "venom_module_vision.active_replay.MAX_JOURNAL_BYTES", len(record) * 2
    )
    monkeypatch.setattr("venom_module_vision.active_replay.MAX_RECORDS", 1)
    with pytest.raises(ValueError, match="replay_record_capacity_exceeded"):
        replay.ingest_batch([record, record])
    assert not replay.receipts and replay.received_bytes == 0
    replay.ingest_batch([record])
    assert replay.received_bytes == len(record)


def test_roi_frame_and_bounds():
    with pytest.raises(ValueError, match="invalid_roi_bounds"):
        ObjectROI(
            frame_id="room",
            frame_revision="v1",
            minimum_m=[0, 0, 0],
            maximum_m=[0, 1, 1],
        )
    roi = ObjectROI(
        frame_id="room", frame_revision="v2", minimum_m=[0, 0, 0], maximum_m=[1, 1, 1]
    )
    with pytest.raises(ValueError, match="roi_frame_mismatch"):
        ActiveReplay(setup(), roi)


def test_cli_and_stream_bounds(monkeypatch, capsys):
    def stdin(stream):
        monkeypatch.setattr(
            "venom_module_vision.active_replay.sys.stdin",
            SimpleNamespace(buffer=stream),
        )

    record = frame_record(depth=sparse_surface())
    stdin(journal(setup(), record))
    assert main([]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "pending"
    stdin(journal(setup(), record))
    assert main(["--map-id", "room-map", "--revision", "r1", "--created-ms", "1"]) == 0
    assert decode_map(capsys.readouterr().out.encode()).status == "pending"
    stdin(journal(setup(), record))
    with pytest.raises(SystemExit) as exc:
        main(["--map-id", "room-map"])
    assert exc.value.code == 2
    stdin(BytesIO(b""))
    assert main([]) == 2
    monkeypatch.setattr(
        "venom_module_vision.active_replay.MAX_RECORD_BYTES", len(record) - 1
    )
    with pytest.raises(ValueError, match="replay_record_too_large"):
        read_replay(journal(setup(), record))


@pytest.mark.parametrize("delimiter", [b"\n", b"\r\n"])
def test_full_size_replay_record_matches_batch_receipt(monkeypatch, delimiter):
    config = setup()
    record = frame_record(depth=sparse_surface())
    monkeypatch.setattr(
        "venom_module_vision.active_replay.MAX_RECORD_BYTES", len(record)
    )
    direct = ActiveReplay(config)
    direct.ingest_batch([record])
    raw = config.model_dump_json().encode() + delimiter + record + delimiter
    assert read_replay(BytesIO(raw)).result() == direct.result()

    # With no line ending, terminal CR is part of the original JSON bytes.
    monkeypatch.setattr(
        "venom_module_vision.active_replay.MAX_RECORD_BYTES", len(record) + 1
    )
    direct = ActiveReplay(config)
    direct.ingest_batch([record + b"\r"])
    raw = config.model_dump_json().encode() + delimiter + record + b"\r"
    assert read_replay(BytesIO(raw)).result() == direct.result()


def test_web_fixture_matches_the_actual_replay_export():
    roi = ObjectROI(
        frame_id="room",
        frame_revision="v1",
        minimum_m=[0.0, 0.0, 2.0],
        maximum_m=[0.09, 0.09, 2.1],
    )
    fixtures = Path(__file__).parent / "fixtures"
    with (fixtures / "active_replay_samples.jsonl").open("rb") as stream:
        result = read_replay(stream, roi).result()
    assert result == json.loads((fixtures / "active_replay_preview.json").read_text())
