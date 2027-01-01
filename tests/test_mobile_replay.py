"""Offline mobile telemetry, exact local planes and relocalization rejection."""

from copy import deepcopy

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from test_object_catalog import put
from test_room_calibration import _add, _start

from venom_module_vision.api import maps, missions, routes
from venom_module_vision.map_catalog import MapCatalog
from venom_module_vision.room_calibration import RoomCalibrationStore
from venom_module_vision.spatial_map import MapDocument

URL = "/api/vision/v1/perception/mobile-replay"
CLOCK = {"clock_id": "host-session", "now_ms": 1000, "max_age_ms": 250}


def row(**changes):
    return {
        "source_id": "rider",
        "evidence_sha256": "a" * 64,
        "record_ref": "archive/row:1",
        **changes,
    }


@pytest.fixture
def api(tmp_path, monkeypatch):
    catalog = MapCatalog(tmp_path / "maps")
    store = RoomCalibrationStore(tmp_path / "calibration")
    monkeypatch.setattr(maps, "_catalog", lambda: catalog)
    monkeypatch.setattr(missions, "_calibration_store", lambda: store)
    monkeypatch.setattr(maps, "_require_access", lambda _: None)
    app = FastAPI()
    app.include_router(routes.router)
    client = TestClient(app, base_url="http://localhost")
    return client, catalog, store


def replay(api, *observations, as_of=CLOCK):
    client, _, _ = api
    response = client.post(URL, json={"observations": observations, "as_of": as_of})
    assert (
        response.status_code == 200 and response.headers["cache-control"] == "no-store"
    )
    result = response.json()
    assert result["effects"] == "none" and result["evidence_basis"] == "submitted"
    assert not result["world_pose_available"] and not result["fusion_allowed"]
    assert all(
        not entry["world_pose_available"] and not entry["fusion_allowed"]
        for entry in result["rows"]
    )
    return result["rows"]


def test_missing_capture_receipt_and_source_observation_are_independent(api):
    _, catalog, store = api
    records = [
        row(
            source_id="loona",
            received_utc="2026-01-01T14:00:00Z",
            drive_state="idle",
            publication_age_ms=100,
            publication_clock_id="host-session",
            published_ms=850,
            received_ms=900,
            receipt_clock_id="host-session",
            telemetry_available=False,
            odometry_available=False,
            zone_hint="living",
        ),
        row(
            record_ref="row:2",
            evidence_kind="imu",
            source_observed_ms=950,
            source_observed_clock_id="device-session",
            received_ms=980,
            receipt_clock_id="host-session",
            telemetry_available=True,
            local_pose={"coordinate_frame": "device-local", "x_m": 0.1, "y_m": 0.2},
        ),
    ]
    first, second = replay(api, *records)
    assert first["capture_time"]["status"] == "missing_timestamp"
    assert first["receipt_time"] == {
        "status": "within_replay_window",
        "nominal_age_ms": 100.0,
    }
    assert first["submitted"]["received_utc"] == records[0]["received_utc"]
    assert first["submitted"]["publication_age_ms"] == 100
    assert first["zone_status"] == "hint" and first["odometry_status"] == "missing"
    assert first["telemetry_status"] == "missing"
    assert second["capture_time"]["status"] == "missing_timestamp"
    assert second["source_observed_time"]["status"] == "clock_mismatch"
    assert second["receipt_time"]["nominal_age_ms"] == 20.0
    assert second["telemetry_status"] == "reported"
    assert second["local_pose_status"] == "hypothesis"
    assert first["local_pose_status"] == second["zone_status"] == "unknown"
    assert first["local_projection"] is None
    assert first["relocalization"]["status"] == "not_requested"
    assert not catalog.root.exists() and not store.path.exists()
    assert replay(api, *records) == [first, second]


@pytest.mark.parametrize(
    "updates,as_of,status,age",
    [
        ({"timestamp_basis": "presentation"}, CLOCK, "timestamp_not_exposure", None),
        ({"timestamp_basis": "unknown"}, CLOCK, "timestamp_not_exposure", None),
        ({}, None, "evaluation_clock_missing", None),
        ({"capture_clock_id": "foreign"}, CLOCK, "clock_mismatch", None),
        ({"uncertainty_ms": None}, CLOCK, "uncertainty_unknown", 100),
        ({"captured_ms": 950, "uncertainty_ms": 51}, CLOCK, "future_or_uncertain", 50),
        ({"captured_ms": 800, "uncertainty_ms": 51}, CLOCK, "stale_or_uncertain", 200),
        ({}, CLOCK, "within_replay_window", 100),
    ],
)
def test_capture_time_has_own_clock_and_uncertainty(api, updates, as_of, status, age):
    observation = row(
        **{
            "capture_clock_id": "host-session",
            "captured_ms": 900,
            "timestamp_basis": "capture",
            "uncertainty_ms": 20,
            **updates,
        }
    )
    (result,) = replay(api, observation, as_of=as_of)
    assert result["capture_time"] == {"status": status, "nominal_age_ms": age}


def test_receipt_sequence_reports_loss_only_within_one_scoped_stream(api):
    observations = []
    for sequence, receipt, available, clock in (
        (1, 100, True, "host-session"),
        (2, 200, False, "host-session"),
        (3, 150, True, "host-session"),
        (4, 210, True, "foreign"),
        (5, 250, True, "host-session"),
        (6, 300, True, "host-session"),
        (7, 350, None, "host-session"),
        (8, 400, True, "host-session"),
    ):
        observations.append(
            row(
                record_ref=f"row:{sequence}",
                received_ms=receipt,
                receipt_clock_id=clock,
                telemetry_available=available,
            )
        )
    assert [entry["telemetry_transition"] for entry in replay(api, *observations)] == [
        "unknown",
        "lost",
        "unknown",
        "unknown",
        "resumed",
        "unchanged",
        "unknown",
        "unknown",
    ]


def candidate(reference, frame_id="local", **changes):
    return {
        "map": reference.model_dump(),
        "transform": {
            "transform_id": "rider-mount",
            "revision": "r1",
            "sha256": "b" * 64,
            "source_frame_id": "device-local",
            "target_frame_id": frame_id,
        },
        "method": "visual",
        "position_m": [1, 2, 0],
        "position_error_bound_m": 0.03,
        "control_sha256": "c" * 64,
        **changes,
    }


def test_relocalization_cannot_be_authorized_by_submitted_digest_or_active_map(api):
    _, catalog, _ = api
    record = put(catalog)
    request = row(
        candidate=candidate(record.reference()),
        timestamp_basis="capture",
        capture_clock_id="host-session",
        captured_ms=900,
        uncertainty_ms=20,
        odometry_available=True,
    )
    (result,) = replay(api, request)
    assert result["relocalization"]["map_status"] == "pending"
    missing = deepcopy(request)
    missing["candidate"]["map"]["revision"] = "r2"
    assert replay(api, missing)[0]["relocalization"]["map_status"] == "missing"
    mismatch = deepcopy(request)
    mismatch["candidate"]["map"]["sha256"] = "1" * 64
    assert replay(api, mismatch)[0]["relocalization"]["map_status"] == "mismatch"

    document = record.document.model_dump(mode="json")
    document.update(revision="r2", previous_revision="r1", status="validated")
    for layer in document["layers"]:
        layer["status"] = "validated"
    validated = catalog.import_map(MapDocument.model_validate(document))
    request["candidate"] = candidate(validated.reference())
    assert replay(api, request)[0]["relocalization"]["map_status"] == "inactive"
    catalog.activate(validated.document.map_id, validated.document.revision)
    registered = replay(api, request)[0]["relocalization"]
    assert registered == {
        "status": "rejected",
        "map_status": "active_metric",
        "reasons": ["independent_mobile_transform_unavailable"],
        "transform_status": "missing",
        "transform_reason": "transform_revision_missing",
    }
    snapshot = catalog._active_path().read_bytes()
    (result,) = replay(
        api,
        row(
            local_pose={"coordinate_frame": "wrong", "x_m": 0, "y_m": 0},
            candidate=candidate(
                validated.reference(),
                method="hybrid",
                position_error_bound_m=None,
                control_sha256=None,
            ),
        ),
    )
    assert set(result["relocalization"]["reasons"]) == {
        "independent_mobile_transform_unavailable",
        "capture_missing_timestamp",
        "odometry_unavailable",
        "source_frame_mismatch",
        "independent_controls_missing",
        "position_error_bound_missing",
    }
    assert catalog._active_path().read_bytes() == snapshot
    (result,) = replay(api, row(candidate=candidate(validated.reference(), "wrong")))
    assert result["relocalization"]["map_status"] == "mismatch"

    document.update(revision="r3", previous_revision="r2", status="invalid")
    invalid = catalog.import_map(MapDocument.model_validate(document))
    assert (
        replay(api, row(candidate=candidate(invalid.reference())))[0]["relocalization"][
            "map_status"
        ]
        == "invalid"
    )
    document.update(revision="r4", previous_revision="r3", status="validated")
    document["frame"]["handedness"] = "left"
    nonmetric = catalog.import_map(MapDocument.model_validate(document))
    assert (
        replay(api, row(candidate=candidate(nonmetric.reference())))[0][
            "relocalization"
        ]["map_status"]
        == "nonmetric"
    )
    catalog._version(validated.document.map_id, validated.document.revision).write_text(
        "{}"
    )
    assert replay(api, request)[0]["relocalization"]["map_status"] == "unavailable"


def test_projection_only_on_the_current_exact_stored_image(api):
    _, _, store = api
    session = _start(store)
    capture, _ = _add(store, session, 1, "fit")
    _add(store, session, 2, "check", shift=10)
    store.solve(session, validate=True)
    profile = store.get_profile(store.commit(session)["profile_id"])
    result = next(item for item in profile["results"] if item["capture_id"] == capture)
    projection = {
        "profile_id": profile["id"],
        "revision": profile["revision"],
        "capture_id": capture,
        "source_id": result["source_id"],
        "image_sha256": result["image_sha256"],
        "width": result["width"],
        "height": result["height"],
        "plane_id": result["plane_id"],
        "cabinet_region": result.get("cabinet_region"),
        "pixels": [[100, 120]],
    }
    observation = row(image_sha256=result["image_sha256"], projection=projection)
    snapshot = (store.path / "state.json").read_bytes()
    (local,) = replay(api, observation)
    assert local["projection_status"] == "local"
    assert local["local_projection"]["points"][0]["plane_xy_m"] == pytest.approx(
        [0.2, 0.3]
    )
    assert local["local_projection"]["position_error_bound_m"] is None
    assert local["capture_time"]["status"] == "missing_timestamp"
    bad_image = {**observation, "image_sha256": "1" * 64}
    wrong_source = {**observation, "source_id": "loona"}
    no_camera = {**observation, "evidence_kind": "status"}
    for invalid in (bad_image, wrong_source, no_camera):
        (result_row,) = replay(api, invalid)
        assert result_row["projection_reason"] == "observation_image_mismatch"
        assert result_row["local_projection"] is None
    for changes, reason in (
        ({"revision": 2}, "calibration_revision_changed"),
        ({"pixels": [[0, 0]]}, "outside_calibration_support"),
        ({"width": 401}, "calibration_frame_unqualified"),
        ({"profile_id": "missing"}, "calibration_projection_unavailable"),
    ):
        bad = {**observation, "projection": {**projection, **changes}}
        result_row = replay(api, bad)[0]
        assert result_row["projection_status"] == "unavailable"
        assert result_row["projection_reason"] == reason
    store._image_path(observation["image_sha256"]).write_bytes(b"corrupt")
    assert replay(api, observation)[0]["projection_status"] == "unavailable"
    assert (store.path / "state.json").read_bytes() == snapshot
    (store.path / "state.lock").unlink()
    assert (
        replay(api, observation)[0]["projection_reason"] == "calibration_store_missing"
    )
    assert not (store.path / "state.lock").exists()


def test_operator_bounded_and_unknown_fields_are_rejected(api, monkeypatch):
    client, _, _ = api
    payload = {"observations": [row()]}
    for changes in (
        {"received_ms": 1},
        {"uncertainty_ms": 1},
        {"timestamp_basis": "capture"},
        {"received_utc": "2026-01-01T14:00:00+01:00"},
        {"record_ref": "C:/private/path"},
        {"record_ref": "archive/../private"},
        {"record_ref": "x" * 161},
        {"source_id": "xiaomi"},
        {"evidence_kind": "imu", "captured_ms": 1, "capture_clock_id": "clock"},
        {"world_pose_available": True},
    ):
        response = client.post(URL, json={"observations": [row(**changes)]})
        assert response.status_code == 422 and "private" not in response.text
    response = client.post(URL, json={"observations": [row(), row()]})
    assert response.status_code == 422
    observations = [row(record_ref=f"row:{i}") for i in range(129)]
    assert client.post(URL, json={"observations": observations}).status_code == 422
    _, catalog, _ = api
    record = put(catalog)
    observations = [
        row(record_ref=f"row:{i}", candidate=candidate(record.reference()))
        for i in range(9)
    ]
    assert client.post(URL, json={"observations": observations}).status_code == 422
    assert client.post(URL, json={"data": "x" * 131_072}).status_code == 413
    assert client.post(URL, content="x").status_code == 415
    token = "Bearer smx2_" + "a" * 43
    assert (
        client.post(URL, json=payload, headers={"Authorization": token}).status_code
        == 403
    )

    def deny(_):
        raise HTTPException(403)

    monkeypatch.setattr(maps, "_require_access", deny)
    assert client.post(URL, json=payload).status_code == 403
