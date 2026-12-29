"""Synthetic metric + rejection checks for the offline RGB-D pipeline."""

import json
from base64 import b64decode
from hashlib import sha256
from io import BytesIO
from types import SimpleNamespace

import numpy as np
import pytest

from venom_module_vision.frames import encoded
from venom_module_vision.geometry import image_digest
from venom_module_vision.reconstruction import (
    Reconstruction,
    Sample,
    Setup,
    calibration_digest,
    export_map,
    main,
    project_sample,
    reconstruct,
    result_digest,
)
from venom_module_vision.sources import Calibration, Intrinsics, Pose


def setup(**kwargs):
    return Setup(frame_id="room", frame_revision="v1", stride_px=1, **kwargs)


def document(
    sequence=1,
    position=(0.025, 0.025, 0),
    pixel=(32, 32),
    rotation=(0, 0, 0, 1),
    depth=None,
    mask=None,
    **overrides,
):
    lens = Intrinsics(fx=100, fy=100, cx=32, cy=32)
    calibration = Calibration(intrinsics=lens, depth_aligned=True)
    if depth is None:
        depth = np.full((64, 64), 2025, dtype=np.uint16)
    if mask is None:
        mask = np.zeros((64, 64), dtype=np.uint8)
        mask[pixel] = 255
    rgb = np.zeros((64, 64, 3), dtype=np.uint8)
    pose = Pose(frame="room", position_m=list(position), orientation=list(rotation))
    captured_ms = 1000 + sequence * 100
    rgb_payload = encoded(rgb)
    depth_payload = encoded(depth)
    mask_payload = encoded(mask)
    return {
        "packet": {
            "source_id": "rgbd",
            "session_id": "survey",
            "sequence": sequence,
            "captured_ms": captured_ms,
            "rgb": rgb_payload,
            "depth": depth_payload,
            "calibration": calibration.model_dump(mode="json"),
            "timestamps": {"depth": captured_ms - 1},
        },
        "evidence": {
            "source_id": "rgbd",
            "session_id": "survey",
            "sequence": sequence,
            "captured_ms": captured_ms,
            "rgb_sha256": image_digest(rgb_payload),
            "depth_sha256": image_digest(depth_payload),
            "static_mask_sha256": sha256(b64decode(mask_payload)).hexdigest(),
            "pose_ms": captured_ms + 1,
            "pose": pose.model_dump(mode="json"),
            "frame_revision": "v1",
            "tracking": "fixed",
            "pose_status": "validated",
            "calibration_status": "validated",
            "calibration_sha256": calibration_digest(calibration, 64, 64),
            "convention": "optical_to_local_xyzw",
            "camera_model": "undistorted_pinhole_axial_z",
            "depth_kind": "sensor",
            **overrides,
        },
        "static_mask": mask_payload,
    }


def sample(*args, **kwargs):
    return Sample.model_validate(document(*args, **kwargs))


def test_two_stations_observe_same_world_point_and_merge():
    cloud = Reconstruction(setup())
    cloud.add(sample())
    cloud.add(sample(2, position=(0.2275, 0.025, 0), pixel=(32, 22)))
    output = cloud.result()
    assert output["status"] == "pending"
    assert output["frame"]["unit"] == "m"
    assert len(output["voxels"]) == 1
    assert output["voxels"][0]["samples"] == 2
    np.testing.assert_allclose(output["voxels"][0]["point_m"], [0.025, 0.025, 2.025])
    assert [entry["tracking"] for entry in output["observations"]] == ["fixed", "fixed"]


def test_voxel_centroid_weighted_by_actual_sample_count():
    cloud = Reconstruction(setup(voxel_m=0.1))
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[32, 32:34] = 255
    cloud.add(sample(mask=mask))
    cloud.add(sample(2, position=(0.04, 0.025, 0)))
    voxel = cloud.result()["voxels"][0]
    assert voxel["samples"] == 3
    np.testing.assert_allclose(
        voxel["point_m"], [(0.025 + 0.04525 + 0.04) / 3, 0.025, 2.025]
    )


def test_depth_and_static_mask_filter_unknown_dynamic_and_saturated_points():
    depth = np.full((64, 64), 1000, dtype=np.uint16)
    depth[32, 30:35] = [0, 65535, 1000, 9000, 100]
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[32, 30:35] = 255
    points, count = project_sample(sample(depth=depth, mask=mask), setup())
    assert count == len(points) == 1
    np.testing.assert_allclose(points, [[0.025, 0.025, 1]])
    mask.fill(0)
    cloud = Reconstruction(setup())
    cloud.add(sample(depth=depth, mask=mask))
    assert cloud.result()["voxels"] == []
    assert cloud.result()["observations"][0]["merged_samples"] == 0


@pytest.mark.parametrize(
    ("updates", "reason"),
    [
        ({"depth_kind": "estimated"}, "measured_sensor_depth_required"),
        ({"depth_kind": "stereo"}, "measured_sensor_depth_required"),
        ({"session_id": "other"}, "capture_identity_mismatch"),
        ({"pose_ms": 1200}, "pose_time_mismatch"),
        ({"pose_ms": 1135}, "pose_time_mismatch"),  # includes the older depth time
        ({"pose_status": "pending"}, "qualified_6dof_pose_required"),
        ({"tracking": "lost"}, "qualified_6dof_pose_required"),
        ({"pose": {"frame": "room"}}, "qualified_6dof_pose_required"),
        (
            {"pose": {"frame": "room", "orientation": [0, 0, 0, 1]}},
            "qualified_6dof_pose_required",
        ),
        ({"frame_revision": "v2"}, "local_frame_mismatch"),
        ({"calibration_status": "invalid"}, "qualified_calibration_required"),
        ({"calibration_sha256": "0" * 64}, "calibration_identity_mismatch"),
    ],
)
def test_unqualified_evidence_cannot_enter_cloud(updates, reason):
    cloud = Reconstruction(setup())
    with pytest.raises(ValueError, match=reason):
        cloud.add(sample(**updates))
    assert cloud.result()["voxels"] == []
    assert cloud.result()["observations"] == []


def test_packet_retains_native_body_limit(monkeypatch):
    monkeypatch.setattr("venom_module_vision.reconstruction.MAX_BODY", 32)
    with pytest.raises(ValueError, match="packet_body_too_large"):
        project_sample(sample(), setup())


def test_requires_native_sensor_and_calibration():
    missing = document()
    missing["packet"] = {
        "source_id": "rgbd",
        "session_id": "survey",
        "sequence": 1,
        "captured_ms": 1100,
    }
    with pytest.raises(ValueError, match="measured_sensor_depth_required"):
        project_sample(Sample.model_validate(missing), setup())
    missing = document()
    missing["packet"]["calibration"]["intrinsics"] = None
    with pytest.raises(ValueError, match="qualified_calibration_required"):
        project_sample(Sample.model_validate(missing), setup())


def test_packet_pose_must_match_external_attestation():
    data = document()
    data["packet"]["source_id"] = data["evidence"]["source_id"] = "recording"
    data["packet"]["pose"] = data["evidence"]["pose"].copy()
    data["packet"]["timestamps"]["pose"] = data["evidence"]["pose_ms"]
    project_sample(Sample.model_validate(data), setup())
    data["packet"]["pose"]["position_m"] = [1, 2, 3]
    with pytest.raises(ValueError, match="packet_pose_mismatch"):
        project_sample(Sample.model_validate(data), setup())


@pytest.mark.parametrize(
    "mask",
    [
        encoded(np.ones((64, 64), dtype=np.uint8)),
        encoded(np.zeros((65, 64), dtype=np.uint8)),
        encoded(np.zeros((64, 64), dtype=np.uint16)),
        encoded(np.zeros((64, 64), dtype=np.uint8), jpeg=True),
    ],
)
def test_mask_is_aligned_binary_png(mask):
    data = document()
    data["static_mask"] = mask
    with pytest.raises(ValueError, match="invalid_static_mask"):
        project_sample(Sample.model_validate(data), setup())


def test_bounded_sampling_and_atomic_capacity_rejection():
    cloud = Reconstruction(setup(max_samples_per_frame=3, max_voxels=1, max_frames=2))
    cloud.add(sample())
    original = cloud.result()
    with pytest.raises(ValueError, match="duplicate_capture"):
        cloud.add(sample())
    with pytest.raises(ValueError, match="voxel_capacity_exceeded"):
        cloud.add(sample(2, position=(1, 1, 1)))
    assert cloud.result() == original
    cloud.add(sample(2))
    with pytest.raises(ValueError, match="frame_capacity_exceeded"):
        cloud.add(sample(3))
    mask = np.full((64, 64), 255, dtype=np.uint8)
    points, count = project_sample(sample(mask=mask), setup(max_samples_per_frame=3))
    assert count == 4096
    assert len(points) == 3
    np.testing.assert_allclose(
        points, project_sample(sample(mask=mask), setup(max_samples_per_frame=3))[0]
    )
    with pytest.raises(ValueError, match="local_coordinate_out_of_bounds"):
        project_sample(sample(position=(20000, 0, 0)), setup())
    with pytest.raises(ValueError, match="invalid_depth_range"):
        Reconstruction(setup(min_depth_m=1, max_depth_m=0.5))


def test_cli_valid_and_invalid_streams(monkeypatch, capsys):
    payload = "\n".join(
        [setup().model_dump_json(), sample().model_dump_json()]
    ).encode()
    assert reconstruct(BytesIO(payload))["voxels"][0]["samples"] == 1
    monkeypatch.setattr(
        "venom_module_vision.reconstruction.sys.stdin",
        SimpleNamespace(buffer=BytesIO(payload)),
    )
    assert main([]) == 0
    assert json.loads(capsys.readouterr().out)["schema_version"] == 1
    monkeypatch.setattr(
        "venom_module_vision.reconstruction.sys.stdin",
        SimpleNamespace(buffer=BytesIO(b"{}")),
    )
    assert main([]) == 2
    error = capsys.readouterr()
    assert error.err == "reconstruction_failed\n"
    assert error.out == ""
    with pytest.raises(ValueError, match="no_reconstruction_observations"):
        reconstruct(BytesIO(setup().model_dump_json().encode()))
    with pytest.raises(ValueError, match="invalid_reconstruction_setup"):
        reconstruct(BytesIO())
    monkeypatch.setattr("venom_module_vision.reconstruction.MAX_RECORD_BYTES", 512)
    with pytest.raises(ValueError, match="reconstruction_record_too_large"):
        reconstruct(BytesIO(payload))
    with pytest.raises(ValueError, match="invalid_reconstruction_setup"):
        reconstruct(BytesIO(b"a" * 513))


def test_neutral_map_export_retains_frame_points_and_full_source_digest():
    cloud = Reconstruction(setup())
    cloud.add(sample())
    cloud.add(sample(2, position=(0.2275, 0.025, 0), pixel=(32, 22)))
    # All source evidence remains in the raw reconstruction, whose full digest
    # directly identifies the derived map source revision.
    source = cloud.result()
    digest = sha256(
        json.dumps(
            source,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()
    document = export_map(cloud, map_id="room.map", revision="r1", created_ms=123)
    assert document["schema_version"] == 1
    assert (document["map_id"], document["revision"], document["created_ms"]) == (
        "room.map",
        "r1",
        123,
    )
    assert document["status"] == "pending"
    assert document["frame"] == {
        "id": "room",
        "unit": "m",
        "handedness": "right",
        "axes": ["x", "y", "z"],
        "metadata": {"frame_revision": "v1"},
    }
    (source_record,) = document["sources"]
    (layer,) = document["layers"]
    assert layer["kind"] == "pointcloud"
    assert layer["status"] == "pending"
    assert layer["source_id"] == source_record["source_id"]
    assert (
        layer["source_revision"]
        == source_record["revision"]
        == source_record["sha256"]
        == digest
    )
    assert layer["frame_id"] == "room"
    np.testing.assert_allclose(layer["vertices"], [[0.025, 0.025, 2.025]])
    assert source_record["metadata"]["source_sessions"] == [
        {"source_id": "rgbd", "session_id": "survey"}
    ]
    assert source_record["metadata"]["observation_count"] == 2
    assert source_record["metadata"]["merged_samples"] == 2
    assert "observations" not in source_record["metadata"]
    assert "voxels" not in source_record["metadata"]
    # Re-export timestamps must not change source attestation.
    newer = export_map(cloud, map_id="room.map", revision="r1", created_ms=124)
    assert newer["sources"] == document["sources"]
    cloud.add(sample(3))
    assert result_digest(cloud.result()) != digest


def test_neutral_export_rejects_empty_invalid_identity_and_oversize(monkeypatch):
    cloud = Reconstruction(setup())
    cloud.add(sample(mask=np.zeros((64, 64), dtype=np.uint8)))
    with pytest.raises(ValueError, match="no_reconstruction_points"):
        export_map(cloud, map_id="room", revision="r1", created_ms=0)
    cloud.add(sample(2))
    with pytest.raises(ValueError):
        export_map(cloud, map_id="../room", revision="r1", created_ms=0)
    with pytest.raises(ValueError):
        export_map(cloud, map_id="room", revision="r1", created_ms=-1)
    monkeypatch.setattr("venom_module_vision.reconstruction.MAX_NEUTRAL_MAP_BYTES", 1)
    with pytest.raises(ValueError, match="neutral_map_too_large"):
        export_map(cloud, map_id="room", revision="r1", created_ms=0)
    monkeypatch.setattr("venom_module_vision.reconstruction.MAX_RESULT_BYTES", 1)
    with pytest.raises(ValueError, match="reconstruction_result_too_large"):
        export_map(cloud, map_id="room", revision="r1", created_ms=0)


def test_cli_neutral_export_requires_all_identity_fields(monkeypatch, capsys):
    payload = "\n".join(
        [setup().model_dump_json(), sample().model_dump_json()]
    ).encode()
    monkeypatch.setattr(
        "venom_module_vision.reconstruction.sys.stdin",
        SimpleNamespace(buffer=BytesIO(payload)),
    )
    with pytest.raises(SystemExit) as exc:
        main(["--map-id", "room"])
    assert exc.value.code == 2
    assert "required together" in capsys.readouterr().err
    assert main(["--map-id", "room", "--revision", "r1", "--created-ms", "0"]) == 0
    document = json.loads(capsys.readouterr().out)
    assert document["map_id"] == "room"
    assert document["created_ms"] == 0
    assert document["layers"][0]["kind"] == "pointcloud"


def test_capture_and_static_mask_content_must_match_attestation():
    data = document()
    for channel, changed in (
        ("rgb", encoded(np.ones((64, 64, 3), dtype=np.uint8))),
        ("depth", encoded(np.ones((64, 64), dtype=np.uint16))),
    ):
        original = data["packet"][channel]
        data["packet"][channel] = changed
        with pytest.raises(ValueError, match="capture_digest_mismatch"):
            project_sample(Sample.model_validate(data), setup())
        data["packet"][channel] = original
    data["static_mask"] = encoded(np.full((64, 64), 255, dtype=np.uint8))
    with pytest.raises(ValueError, match="static_mask_digest_mismatch"):
        project_sample(Sample.model_validate(data), setup())


def test_mobile_capture_requires_packet_pose():
    data = document()
    data["packet"]["source_id"] = data["evidence"]["source_id"] = "recording"
    with pytest.raises(ValueError, match="packet_pose_required"):
        project_sample(Sample.model_validate(data), setup())


def test_result_does_not_expose_mutable_reconstruction_evidence():
    cloud = Reconstruction(setup())
    cloud.add(sample())
    digest = result_digest(cloud.result())
    exported = cloud.result()
    exported["observations"][0]["pose"]["position_m"][0] = 50
    exported["observations"][0]["depth_sha256"] = "0" * 64
    assert result_digest(cloud.result()) == digest
