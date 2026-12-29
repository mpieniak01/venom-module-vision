from copy import deepcopy
from math import sqrt

import numpy as np
import pytest
from pydantic import ValidationError

from venom_module_vision.frames import encoded
from venom_module_vision.geometry import calibration_digest, image_digest
from venom_module_vision.sources import Calibration, Intrinsics, Packet, Pose
from venom_module_vision.spatial_map import MapDocument
from venom_module_vision.spatial_observation import (
    MaskEvidence,
    ProjectionEvidence,
    RelationRequest,
    SampleReference,
    mask_digest,
    observe,
)


def map_data():
    base = {
        "source_id": "fixture",
        "source_revision": "s1",
        "frame_id": "room",
        "status": "validated",
    }
    return {
        "schema_version": 1,
        "map_id": "home",
        "revision": "r1",
        "created_ms": 1000,
        "status": "validated",
        "frame": {
            "id": "room",
            "unit": "m",
            "handedness": "right",
            "axes": ["right", "forward", "up"],
        },
        "sources": [{"source_id": "fixture", "revision": "s1"}],
        "layers": [
            {
                **base,
                "kind": "mesh",
                "layer_id": "box",
                "semantic": "container_volume",
                "vertices": [
                    [-0.5, -0.5, 0.5],
                    [0.5, -0.5, 0.5],
                    [0.5, 0.5, 0.5],
                    [-0.5, 0.5, 0.5],
                    [-0.5, -0.5, 1.5],
                    [0.5, -0.5, 1.5],
                    [0.5, 0.5, 1.5],
                    [-0.5, 0.5, 1.5],
                ],
                "triangles": [
                    [0, 1, 2],
                    [0, 2, 3],
                    [4, 5, 6],
                    [4, 6, 7],
                    [0, 1, 5],
                    [0, 5, 4],
                    [1, 2, 6],
                    [1, 6, 5],
                    [2, 3, 7],
                    [2, 7, 6],
                    [3, 0, 4],
                    [3, 4, 7],
                ],
            },
            {
                **base,
                "kind": "polygon",
                "layer_id": "shelf",
                "semantic": "support_surface",
                "vertices": [
                    [-0.5, -0.5, 1],
                    [0.5, -0.5, 1],
                    [0.5, 0.5, 1],
                    [-0.5, 0.5, 1],
                ],
            },
            {
                **base,
                "kind": "pointcloud",
                "layer_id": "unclassified",
                "vertices": [[0, 0, 1]],
            },
        ],
    }


def fixture(depth=None, mask=None, source="rgbd", pose=None, document=None):
    if mask is None:
        mask = np.zeros((64, 64), bool)
        mask[28:36, 28:36] = True
    if depth is None:
        depth = np.full((64, 64), 1000, np.uint16)
    document = document or MapDocument.model_validate(map_data())
    pose = pose or Pose(frame="room", orientation=[0, 0, 0, 1], position_m=[0, 0, 0])
    calibration = Calibration(
        intrinsics=Intrinsics(fx=150, fy=150, cx=32, cy=32), depth_aligned=True
    )
    times = {"depth": 1010}
    if source == "recording":
        times["pose"] = 1005
    packet = Packet(
        source_id=source,
        session_id="session1",
        sequence=7,
        captured_ms=1000,
        profile="offline_fixture",
        rgb=encoded(np.zeros((64, 64, 3), np.uint8)),
        depth=encoded(depth),
        calibration=calibration,
        pose=pose if source == "recording" else None,
        timestamps=times,
    )
    binding = MaskEvidence(
        status="validated",
        sample=SampleReference.from_packet(packet),
        mask_sha256=mask_digest(mask),
    )
    evidence = ProjectionEvidence(
        status="validated",
        origin="fixture",
        depth_kind="sensor",
        camera_model="undistorted_pinhole_axial_z",
        convention="optical_to_local_xyzw",
        depth_sha256=image_digest(packet.depth),
        source_id=source,
        session_id=packet.session_id,
        map_id=document.map_id,
        map_revision=document.revision,
        map_sha256=document.digest(),
        calibration_id="cal1",
        calibration_sha256=calibration_digest(calibration, 64, 64),
        width_px=64,
        height_px=64,
        valid_from_ms=900,
        valid_until_ms=1100,
        pose=pose,
        pose_ms=1005,
        translation_error_m=0.001,
        rotation_error_rad=0.001,
        ray_error_per_m=0.001,
        depth_error_m=0.001,
        min_depth_m=0.2,
        max_depth_m=4,
        max_roi_depth_span_m=0.3,
    )
    return packet, mask, binding, document, evidence


def request(relation, layer, tolerance=0.03):
    return RelationRequest(
        layer_id=layer, relation=relation, tolerance_m=tolerance, geometry_error_m=0.001
    )


def test_registered_depth_visible_region_and_relations():
    packet, mask, binding, document, evidence = fixture()
    relations = (
        request("inside", "box"),
        request("on", "shelf"),
        request("near", "shelf"),
        request("near", "missing"),
        request("near", "unclassified"),
    )
    result = observe(packet, mask, binding, document, evidence, relations)
    observed = result.observation
    assert observed.status == "qualified"
    assert observed.origin == "fixture"
    assert observed.map_sha256 == document.digest()
    assert observed.depth_ms == 1010
    assert observed.pose_ms == 1005
    assert observed.calibration_id == "cal1"
    assert observed.valid_depth_pixels == observed.foreground_pixels == 64
    assert observed.region.minimum_m == pytest.approx([-4 / 150, -4 / 150, 1])
    assert observed.region.maximum_m == pytest.approx([3 / 150, 3 / 150, 1])
    assert observed.region.median_m == pytest.approx([-0.5 / 150, -0.5 / 150, 1])
    assert observed.region.position_error_bound_m > 0.003
    assert result.points_m.shape == (64, 3)
    assert not result.points_m.flags.writeable
    assert [item.status for item in observed.relations] == [
        "supported",
        "supported",
        "supported",
        "unknown",
        "unknown",
    ]
    assert observed.relations[3].reason == "geometry_not_qualified"


def test_replay_pose_uses_shared_xyzw_camera_transform():
    pose = Pose(
        frame="room", orientation=[0, 0, sqrt(0.5), sqrt(0.5)], position_m=[1, 2, 3]
    )
    result = observe(*fixture(source="recording", pose=pose))
    assert result.observation.region.median_m == pytest.approx(
        [1 + 0.5 / 150, 2 - 0.5 / 150, 4]
    )
    assert result.points_m[0] == pytest.approx([1 + 4 / 150, 2 - 4 / 150, 4])


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("status", "pending", "projection_not_validated"),
        ("depth_kind", "estimated", "sensor_depth_required"),
        ("camera_model", "unknown", "unqualified_camera_model"),
        ("convention", "unknown", "unqualified_camera_model"),
        ("depth_sha256", "0" * 64, "depth_binding_mismatch"),
        ("map_revision", "r2", "map_binding_mismatch"),
        ("map_sha256", "0" * 64, "map_binding_mismatch"),
        ("session_id", "session2", "source_binding_mismatch"),
        ("calibration_sha256", "0" * 64, "calibration_binding_mismatch"),
        ("pose_ms", 1100, "pose_timestamp_mismatch"),
        ("width_px", 128, "calibration_binding_mismatch"),
        ("valid_until_ms", 1008, "calibration_out_of_interval"),
        ("pose", Pose(frame="room"), "metric_pose_required"),
    ],
)
def test_bad_projection_evidence(field, value, reason):
    packet, mask, binding, document, evidence = fixture()
    result = observe(
        packet,
        mask,
        binding,
        document,
        evidence.model_copy(update={field: value}),
        (request("inside", "box"),),
    )
    assert result.observation.status == "unknown"
    assert result.observation.reason == reason
    assert result.observation.region is None
    assert result.observation.relations[0].reason == reason
    assert result.points_m is None


def test_rejects_pending_map_or_left_handed_map():
    for status, handedness in (("pending", "right"), ("validated", "left")):
        data = map_data()
        data["status"] = status
        data["frame"]["handedness"] = handedness
        doc = MapDocument.model_validate(data)
        assert observe(*fixture(document=doc)).observation.reason == "map_not_qualified"


def test_sensor_sample_only_and_mobile_pose_required():
    packet, mask, binding, document, evidence = fixture()
    synthetic = Packet(
        source_id="rgbd", session_id="session1", sequence=7, captured_ms=1000
    )
    assert (
        observe(synthetic, mask, binding, document, evidence).observation.reason
        == "sensor_depth_required"
    )
    packet = packet.model_copy(update={"depth": "AAAA"})
    evidence = evidence.model_copy(update={"depth_sha256": image_digest("AAAA")})
    assert (
        observe(packet, mask, binding, document, evidence).observation.reason
        == "invalid_frame"
    )
    replay, mask, binding, document, evidence = fixture(source="recording")
    missing = replay.model_copy(update={"pose": None, "timestamps": {"depth": 1010}})
    assert (
        observe(missing, mask, binding, document, evidence).observation.reason
        == "packet_pose_required"
    )
    mismatch = evidence.model_copy(update={"pose_ms": 1006})
    assert (
        observe(replay, mask, binding, document, mismatch).observation.reason
        == "packet_pose_mismatch"
    )


def test_source_and_mask_binding():
    packet, mask, binding, document, evidence = fixture()
    for source in ("usb", "notregistered"):
        changed_packet = packet.model_copy(update={"source_id": source})
        changed_evidence = evidence.model_copy(update={"source_id": source})
        assert (
            observe(
                changed_packet, mask, binding, document, changed_evidence
            ).observation.reason
            == "unsupported_source"
        )
    for different in (
        binding.model_copy(update={"status": "pending"}),
        binding.model_copy(
            update={"sample": binding.sample.model_copy(update={"sequence": 8})}
        ),
        binding.model_copy(update={"mask_sha256": "0" * 64}),
    ):
        assert (
            observe(packet, mask, different, document, evidence).observation.reason
            == "mask_not_bound_to_sample"
        )
    for wrong in (mask[1:], mask.astype(float), mask.astype(np.uint8) * 42):
        assert (
            observe(packet, wrong, binding, document, evidence).observation.reason
            == "invalid_mask"
        )
    assert (
        observe(
            packet, mask.astype(np.uint8) * 255, binding, document, evidence
        ).observation.status
        == "qualified"
    )


def test_insufficient_mask_and_depth_and_discontinuous_depth():
    mask = np.zeros((64, 64), bool)
    mask[0:3, 0:3] = 1
    assert observe(*fixture(mask=mask)).observation.reason == "insufficient_foreground"
    mask[:] = 0
    mask[4:5, :] = 1
    assert observe(*fixture(mask=mask)).observation.reason == "insufficient_valid_depth"
    depth = np.full((64, 64), 1000, np.uint16)
    depth[28:32, 28:36] = 0
    result = observe(*fixture(depth=depth)).observation
    assert result.reason == "insufficient_valid_depth"
    assert result.valid_depth_pixels == 32
    depth[28:32, 28:36] = 2000
    assert observe(*fixture(depth=depth)).observation.reason == "inconsistent_roi_depth"
    depth[28:32, 28:36] = 1000
    depth[28, 28] = 0
    result = observe(*fixture(depth=depth)).observation
    assert result.status == "qualified"
    assert result.valid_depth_pixels == 63


def test_uncertainty_and_inconsistent_geometry_lead_to_abstention():
    packet, mask, binding, document, evidence = fixture()
    requests = (
        request("inside", "box"),
        request("on", "shelf"),
        request("near", "shelf"),
    )
    high_error = evidence.model_copy(update={"translation_error_m": 1.0})
    result = observe(packet, mask, binding, document, high_error, requests)
    assert all(item.status == "unknown" for item in result.observation.relations)
    tiny_tolerance = (request("near", "shelf", tolerance=0.001),)
    result = observe(packet, mask, binding, document, evidence, tiny_tolerance)
    assert result.observation.relations[0].status == "unknown"
    depth = np.full((64, 64), 1300, np.uint16)
    assert (
        observe(*fixture(depth=depth), relations=(request("on", "shelf"),))
        .observation.relations[0]
        .status
        == "unknown"
    )


@pytest.mark.parametrize(
    "change",
    ["crossing", "missing_face", "incorrect_semantic", "non_horizontal", "axes"],
)
def test_explicit_closed_volume_and_rectangular_support_only(change):
    data = deepcopy(map_data())
    if change == "crossing":
        v = data["layers"][1]["vertices"]
        v[1], v[2] = v[2], v[1]
    elif change == "missing_face":
        data["layers"][0]["triangles"].pop()
    elif change == "incorrect_semantic":
        data["layers"][0]["semantic"] = "object"
    elif change == "non_horizontal":
        data["layers"][1]["vertices"][0][2] = 0.9
    else:
        data["frame"]["axes"] = ["x", "y", "z"]
    document = MapDocument.model_validate(data)
    relation = (
        request("inside", "box")
        if change in ("missing_face", "incorrect_semantic")
        else request("on", "shelf")
    )
    result = observe(*fixture(document=document), relations=(relation,))
    assert result.observation.relations[0].status == "unknown"


def test_invalid_evidence_intervals_and_conventions():
    evidence = fixture()[-1].model_dump()
    for update in ({"valid_until_ms": 0}, {"max_depth_m": 0.1}, {"depth_error_m": 0}):
        with pytest.raises(ValidationError):
            ProjectionEvidence.model_validate({**evidence, **update})


def test_projected_geometry_outside_contract_is_unknown():
    pose = Pose(frame="room", orientation=[0, 0, 0, 1], position_m=[1e12, 0, 0])
    result = observe(*fixture(pose=pose))
    assert result.observation.reason == "invalid_projected_geometry"
    assert result.observation.region is None
    assert result.points_m is None


def test_mask_digest_is_representation_independent():
    _, mask, _, _, _ = fixture()
    assert mask_digest(mask) == mask_digest(mask.astype(np.uint8))
    assert mask_digest(mask) == mask_digest(mask.astype(np.uint8) * 255)
    with pytest.raises(ValueError, match="invalid_mask"):
        mask_digest(mask.astype(np.uint8) * 42)
    with pytest.raises(TypeError, match="invalid_mask"):
        mask_digest([])


def test_calibration_hash_binds_dimensions_and_reconstruction_compatible():
    packet, mask, binding, document, evidence = fixture()
    assert evidence.calibration_sha256 == calibration_digest(packet.calibration, 64, 64)
    different_dimensions = evidence.model_copy(
        update={
            "width_px": 128,
            "calibration_sha256": calibration_digest(packet.calibration, 128, 64),
        }
    )
    result = observe(packet, mask, binding, document, different_dimensions)
    assert result.observation.reason == "calibration_dimensions_mismatch"
    assert result.observation.region is None


def test_saturated_sensor_depth_not_evidence_even_at_upper_limit():
    depth = np.full((64, 64), 65535, dtype=np.uint16)
    packet, mask, binding, document, evidence = fixture(depth=depth)
    evidence = evidence.model_copy(update={"max_depth_m": 65.535})
    result = observe(packet, mask, binding, document, evidence)
    assert result.observation.reason == "insufficient_valid_depth"
    assert result.observation.valid_depth_pixels == 0


def test_pose_must_be_synchronized_with_all_packet_channels():
    packet, mask, binding, document, evidence = fixture()
    packet = Packet.model_validate(
        {
            **packet.model_dump(),
            "ir": encoded(np.zeros((64, 64), dtype=np.uint8)),
            "timestamps": {"depth": 1010, "ir": 975},
        }
    )
    evidence = evidence.model_copy(update={"pose_ms": 1015})
    result = observe(packet, mask, binding, document, evidence)
    assert result.observation.reason == "pose_timestamp_mismatch"


def test_replaced_depth_and_native_packet_limit(monkeypatch):
    packet, mask, binding, document, evidence = fixture()
    changed = packet.model_copy(
        update={"depth": encoded(np.full((64, 64), 2000, np.uint16))}
    )
    assert (
        observe(changed, mask, binding, document, evidence).observation.reason
        == "depth_binding_mismatch"
    )
    monkeypatch.setattr("venom_module_vision.spatial_observation.MAX_BODY", 32)
    assert (
        observe(packet, mask, binding, document, evidence).observation.reason
        == "packet_body_too_large"
    )
