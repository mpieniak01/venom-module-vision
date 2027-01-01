"""Synthetic controls and fail-closed read-only catalogue fixtures."""

import json
from hashlib import sha256

import pytest
from test_object_catalog import put

from venom_module_vision.map_catalog import MapCatalog
from venom_module_vision.mobile_replay import (
    MobileReplayRequest,
    replay_mobile,
)
from venom_module_vision.mobile_transforms import (
    MobileControl,
    MobileTransformRequest,
    TransformCatalog,
    TransformHead,
    make_transform_record,
)
from venom_module_vision.room_calibration import RoomCalibrationStore
from venom_module_vision.spatial_map import MapDocument


def activate_map(maps):
    pending = put(maps)
    data = pending.document.model_dump(mode="json")
    data.update(revision="r2", previous_revision="r1", status="validated")
    for layer in data["layers"]:
        layer["status"] = "validated"
    record = maps.import_map(MapDocument.model_validate(data))
    return maps.activate(record.document.map_id, record.document.revision)


def controls(points, prefix):
    return tuple(
        MobileControl(
            point_id=f"{prefix}{index}",
            source_xy=(x, y),
            target_xy=(3 - y, 4 + x),
            evidence_sha256=sha256(f"{prefix}{index}".encode()).hexdigest(),
        )
        for index, (x, y) in enumerate(points)
    )


def request_for(map_ref, **changes):
    return MobileTransformRequest(
        **{
            "transform_id": "rider-registration",
            "revision": "v1",
            "source_id": "rider",
            "session_sha256": "a" * 64,
            "source_frame_id": "rider-local",
            "source_basis_sha256": "b" * 64,
            "target_map": map_ref,
            "target_frame_id": "local",
            "capture_clock_id": "rider-clock",
            "valid_from_ms": 100,
            "valid_until_ms": 900,
            "basis": "synthetic",
            "qualification_sha256": "c" * 64,
            "fit": controls(((0, 0), (0, 2), (2, 0), (2, 2)), "fit"),
            "check": controls(((0.5, 0.5), (1.5, 0.5), (0.5, 1.5)), "check"),
            "max_fit_error_m": 0.02,
            "max_check_error_m": 0.03,
            **changes,
        }
    )


def write_record(catalog, record, *, status="active"):
    reference = record.reference()
    version = (
        catalog.root
        / "versions"
        / reference.transform_id
        / f"{reference.revision}.json"
    )
    version.parent.mkdir(parents=True, exist_ok=True)
    version.write_bytes(record.encoded())
    head = catalog.root / "heads" / f"{reference.transform_id}.json"
    head.parent.mkdir(parents=True, exist_ok=True)
    head.write_text(TransformHead(reference=reference, status=status).model_dump_json())
    return version, head


def assess(catalog, record, **changes):
    return catalog.assess(
        record.reference(),
        **{
            "map_ref": record.request.target_map,
            "source_id": "rider",
            "session_sha256": "a" * 64,
            "capture_clock_id": "rider-clock",
            "captured_ms": 500,
            "uncertainty_ms": 20,
            **changes,
        },
    )


@pytest.fixture
def catalogue(tmp_path):
    maps = MapCatalog(tmp_path / "maps")
    target = activate_map(maps)
    catalog = TransformCatalog(tmp_path / "mobile-transforms", maps)
    return catalog, target.reference()


def test_synthetic_transform_scope_revocation_and_versioning(catalogue):
    catalog, map_ref = catalogue
    record = make_transform_record(request_for(map_ref), catalog.maps)
    assert assess(catalog, record).status == "missing"
    assert not catalog.root.exists()
    version, head = write_record(catalog, record)
    snapshot = version.read_bytes(), head.read_bytes()
    result = assess(catalog, record)
    assert result.status == "synthetic" and result.record == record
    assert record.registration.rotation[0] == pytest.approx((0, -1))
    assert record.registration.rotation[1] == pytest.approx((1, 0))
    assert record.registration.translation_m == pytest.approx((3, 4))
    assert record.registration.scale == 1
    assert record.registration.check.max_m < 1e-8
    for changes, status in (
        ({"source_id": "loona"}, "mismatch"),
        ({"session_sha256": "d" * 64}, "mismatch"),
        ({"session_sha256": None}, "pending"),
        ({"capture_clock_id": "other"}, "mismatch"),
        ({"capture_clock_id": None}, "pending"),
        ({"uncertainty_ms": None}, "pending"),
        ({"uncertainty_ms": -1}, "expired"),
        ({"captured_ms": 899, "uncertainty_ms": 2}, "expired"),
        ({"captured_ms": 101, "uncertainty_ms": 2}, "expired"),
        ({"captured_ms": float("nan")}, "expired"),
        ({"map_ref": map_ref.model_copy(update={"sha256": "e" * 64})}, "mismatch"),
    ):
        result = assess(catalog, record, **changes)
        assert result.status == status and result.record is None
    assert (version.read_bytes(), head.read_bytes()) == snapshot
    record2 = make_transform_record(
        request_for(map_ref, revision="v2", previous=record.reference()), catalog.maps
    )
    write_record(catalog, record2)
    assert assess(catalog, record).status == "stale"
    assert assess(catalog, record2).status == "synthetic"
    write_record(catalog, record2, status="invalidated")
    assert assess(catalog, record2).status == "invalidated"


def test_independent_controls_and_qualification(catalogue):
    catalog, map_ref = catalogue
    request = request_for(map_ref)
    with pytest.raises(ValueError, match="independent_control_evidence_required"):
        request_for(
            map_ref,
            check=(
                request.check[0].model_copy(
                    update={"evidence_sha256": request.fit[0].evidence_sha256}
                ),
                *request.check[1:],
            ),
        )
    with pytest.raises(ValueError, match="repeated_or_nonindependent_controls"):
        make_transform_record(
            request_for(
                map_ref,
                check=(
                    request.check[0].model_copy(
                        update={"source_xy": request.fit[0].source_xy}
                    ),
                    *request.check[1:],
                ),
            ),
            catalog.maps,
        )
    for changes in ({"source_basis_sha256": None}, {"qualification_sha256": None}):
        pending = make_transform_record(request_for(map_ref, **changes), catalog.maps)
        write_record(catalog, pending)
        assert assess(catalog, pending).status == "pending"
    bad_check = tuple(
        control.model_copy(
            update={"target_xy": (control.target_xy[0] + 1, control.target_xy[1])}
        )
        for control in request.check
    )
    invalid = make_transform_record(request_for(map_ref, check=bad_check), catalog.maps)
    write_record(catalog, invalid)
    assert assess(catalog, invalid).status == "invalidated"
    assert invalid.registration.reason == "residual_threshold_exceeded"


def test_invalid_scope_and_map_are_rejected(catalogue):
    catalog, map_ref = catalogue
    original = make_transform_record(request_for(map_ref), catalog.maps)
    for changes, reason in (
        ({"valid_from_ms": 900}, "invalid_transform_validity_window"),
        ({"source_frame_id": "local"}, "distinct_transform_frames_required"),
        ({"previous": original.reference()}, "invalid_previous_transform_reference"),
    ):
        with pytest.raises(ValueError, match=reason):
            request_for(map_ref, **changes)
    with pytest.raises(ValueError, match="transform_map_reference_mismatch"):
        make_transform_record(
            request_for(map_ref, target_frame_id="other"), catalog.maps
        )
    pending = catalog.maps.get(map_ref.map_id, "r1")
    with pytest.raises(ValueError, match="transform_metric_target_required"):
        make_transform_record(request_for(pending.reference()), catalog.maps)


def test_invalid_head_and_missing_previous_revision(catalogue):
    catalog, map_ref = catalogue
    original = make_transform_record(request_for(map_ref), catalog.maps)
    version, head = write_record(catalog, original)
    mismatched = original.reference().model_copy(update={"sha256": "0" * 64})
    head.write_text(
        TransformHead(reference=mismatched, status="active").model_dump_json()
    )
    assert assess(catalog, original).reason == "transform_head_mismatch"
    wrong_id = original.reference().model_copy(update={"transform_id": "other"})
    head.write_text(
        TransformHead(reference=wrong_id, status="active").model_dump_json()
    )
    assert assess(catalog, original).reason == "transform_head_unavailable"
    head.write_bytes(b"x" * 4097)
    assert assess(catalog, original).reason == "transform_head_unavailable"
    changed = make_transform_record(
        request_for(map_ref, revision="v2", previous=mismatched), catalog.maps
    )
    write_record(catalog, changed)
    assert assess(catalog, changed).reason == "previous_transform_mismatch"
    version.unlink()
    assert assess(catalog, changed).reason == "previous_transform_missing"


def test_escaped_storage_and_corrupt_map(catalogue, tmp_path):
    catalog, map_ref = catalogue
    original = make_transform_record(request_for(map_ref), catalog.maps)
    version, _ = write_record(catalog, original)
    outside = tmp_path / "outside.json"
    version.rename(outside)
    version.symlink_to(outside)
    assert assess(catalog, original).status == "unavailable"
    version.unlink()
    write_record(catalog, original)
    catalog.maps._active_path().write_text("{}")
    assert assess(catalog, original).reason == "transform_revalidation_failed"


def test_record_forgery_and_stale_map_remain_unavailable(catalogue):
    catalog, map_ref = catalogue
    original = make_transform_record(request_for(map_ref), catalog.maps)
    version, head = write_record(catalog, original)
    envelope = json.loads(version.read_bytes())
    envelope["record"]["registration"]["translation_m"] = [9, 9]
    version.write_text(json.dumps(envelope))
    assert assess(catalog, original).status == "unavailable"
    # Even a recomputed envelope digest cannot hide an inconsistent SE2 result.
    forged = original.model_copy(
        update={
            "registration": original.registration.model_copy(
                update={"translation_m": (9.0, 9.0)}
            )
        }
    )
    write_record(catalog, forged)
    assert assess(catalog, forged).reason == "transform_registration_mismatch"
    assert assess(catalog, original).status == "mismatch"
    write_record(catalog, original)
    head.unlink()
    assert assess(catalog, original).status == "pending"
    write_record(catalog, original)
    catalog.maps._active_path().unlink()
    assert assess(catalog, original).status == "stale"


def test_offline_measured_format_cannot_authorize_submitted_pose(catalogue, tmp_path):
    catalog, map_ref = catalogue
    # Exercise the measured record format with a temporary trusted-store
    # fixture only. These generated controls are not measurements.
    record = make_transform_record(request_for(map_ref, basis="measured"), catalog.maps)
    write_record(catalog, record)
    assert assess(catalog, record).status == "qualified"
    payload = {
        "observations": [
            {
                "source_id": "rider",
                "evidence_sha256": "d" * 64,
                "record_ref": "fixture:1",
                "transport_session_sha256": "a" * 64,
                "capture_clock_id": "rider-clock",
                "captured_ms": 500,
                "uncertainty_ms": 20,
                "timestamp_basis": "capture",
                "candidate": {
                    "map": map_ref.model_dump(),
                    "transform": record.reference().model_dump(),
                    "method": "visual",
                    "position_m": [1, 2, 0],
                    "position_error_bound_m": 0.01,
                    "control_sha256": "e" * 64,
                },
            }
        ],
        "as_of": {"clock_id": "rider-clock", "now_ms": 550},
    }
    result = replay_mobile(
        MobileReplayRequest.model_validate_json(json.dumps(payload)),
        catalog.maps,
        RoomCalibrationStore(tmp_path / "calibration"),
        catalog,
    )
    assert not result.fusion_allowed and not result.world_pose_available
    review = result.rows[0].relocalization
    assert review.status == "rejected" and review.transform_status == "qualified"
    assert "independent_control_digest_mismatch" in review.reasons
    assert "independent_mobile_transform_review_only" in review.reasons
