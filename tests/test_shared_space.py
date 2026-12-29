"""Synthetic common-space qualification and persistent exact revisions."""

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from test_spatial_observation import fixture as observation_fixture

from venom_module_vision.api import routes
from venom_module_vision.map_catalog import MapCatalog
from venom_module_vision.shared_space import (
    RegistrationSubmission,
    SharedSpaceCatalog,
    SpaceError,
    SpaceRequest,
)
from venom_module_vision.sources import Pose
from venom_module_vision.spatial_map import MapDocument
from venom_module_vision.spatial_observation import Observation, VisibleRegion, observe

FIT = [(-4, -4), (4, -4), (-4, 4), (4, 4)]
CHECK = [(-1, 0), (1, 0), (0, 1)]
QUEST_AXES = ["right", "up", "back"]
GROUND_AXES = ["right", "forward", "up"]
CELL_AXES = ["column", "row", "plane_normal"]


def put(maps, name, axes, *, unit="m", scope="ground", revision="r1"):
    status = "validated" if unit == "m" else "pending"
    document = MapDocument.model_validate(
        {
            "schema_version": 1,
            "map_id": name,
            "revision": revision,
            "created_ms": 1000,
            "building": "house" if scope else None,
            "level": scope,
            "previous_revision": "r1" if revision == "r2" else None,
            "frame": {
                "id": name,
                "unit": unit,
                "handedness": "right" if unit == "m" else "unknown",
                "axes": axes,
            },
            "status": status,
            "sources": [{"source_id": name, "revision": "s1"}],
            "layers": [
                {
                    "kind": "points",
                    "layer_id": "p",
                    "source_id": name,
                    "source_revision": "s1",
                    "frame_id": name,
                    "vertices": [[0, 0, 0]],
                    "status": status,
                }
            ],
        }
    )
    return maps.import_map(document).reference()


def submission(source, target, *, origin="measured", unit="m", qualification=True):
    def basis(ref, source_unit):
        return dict(
            ref.model_dump(),
            frame_id=ref.map_id,
            unit=source_unit,
            metric_verified=source_unit == "m",
        )

    def controls(points, prefix):
        scale = 0.25 if unit == "cell" else 1
        return [
            {
                "point_id": f"{prefix}-{i}",
                "source_xy": [x, y],
                "target_xy": [-y * scale + 5, x * scale + 2],
            }
            for i, (x, y) in enumerate(points)
        ]

    return RegistrationSubmission.model_validate_json(
        json.dumps(
            {
                "schema_version": 1,
                "building_id": "house",
                "level_id": "ground",
                "origin": origin,
                "evidence_sha256": "a" * 64,
                "registration": {
                    "version": 1,
                    "source": basis(source, unit),
                    "target": basis(target, "m"),
                    "fit": controls(FIT, "fit"),
                    "check": controls(CHECK, "check"),
                    "max_fit_error_m": 0.1,
                    "max_check_error_m": 0.1,
                },
                "qualification": {
                    "minimum_xy_m": [-2, -2],
                    "maximum_xy_m": [2, 2],
                    "error_bound_m": 0.05,
                }
                if qualification
                else None,
            }
        )
    )


def space_request(target, *registrations):
    return SpaceRequest(
        space_id="floor",
        revision="r1",
        created_ms=1000,
        building_id="house",
        level_id="ground",
        target=target,
        registrations=tuple(registrations),
    )


@pytest.fixture
def scope(tmp_path):
    maps = MapCatalog(tmp_path)
    return (
        SharedSpaceCatalog(maps),
        put(maps, "quest", QUEST_AXES),
        put(maps, "usb", GROUND_AXES),
    )


def obs(ref, *, origin="measured", low=(0.0, 8.0, -1.0), high=(1.0, 9.0, 0.0)):
    return Observation(
        source_id="rgbd",
        session_id="s",
        sequence=1,
        captured_ms=1000,
        depth_ms=1000,
        pose_ms=1000,
        map_id=ref.map_id,
        map_revision=ref.revision,
        map_sha256=ref.sha256,
        frame_id=ref.map_id,
        calibration_id="cal",
        calibration_sha256="b" * 64,
        origin=origin,
        projection_evidence_sha256="c" * 64,
        mask_sha256="d" * 64,
        rgb_sha256="e" * 64,
        depth_sha256="f" * 64,
        status="qualified",
        reason="synthetic",
        foreground_pixels=64,
        valid_depth_pixels=64,
        region=VisibleRegion(
            minimum_m=list(low),
            maximum_m=list(high),
            median_m=[(a + b) / 2 for a, b in zip(low, high, strict=True)],
            position_error_bound_m=0.01,
        ),
    )


def test_durable_metric_registration_and_horizontal_m07_projection(scope):
    catalog, quest, usb = scope
    request = submission(quest, usb)
    registration = catalog.store_registration(request)
    assert registration.record.status == "registered"
    assert registration.record.source_basis == "right_up_back"
    assert registration.record.result.method == "se2"
    assert registration.record.result.scale == 1
    assert catalog.store_registration(request) == registration

    space = catalog.store_space(space_request(usb, registration.registration_id))
    reopened = SharedSpaceCatalog(MapCatalog(catalog.maps.root))
    assert reopened.space("floor", "r1") == space
    assert reopened.registrations() == [registration]
    assert reopened.spaces() == [space]
    assert space.record.status == "qualified"
    assert all(member.vertical_reference == "native" for member in space.record.members)
    assert reopened.store_space(space.record.request) == space
    projected = reopened.project_observation(obs(quest), "floor", "r1", space.sha256)
    assert projected.status == "qualified"
    # Quest Y is height, X/-Z is the horizontal plane. Rotation maps (x,y) to (-y+5,x+2).
    np.testing.assert_allclose(projected.minimum_xy_m, (4, 2))
    np.testing.assert_allclose(projected.maximum_xy_m, (5, 3))
    assert projected.position_error_bound_m == pytest.approx(0.06)
    assert projected.registration_sha256 == registration.sha256
    assert projected.source_map == quest


def test_h40_diagnostic_and_fixture_never_qualified(scope):
    catalog, quest, usb = scope
    h40 = put(catalog.maps, "h40", CELL_AXES, unit="cell")
    cell_registration = catalog.store_registration(submission(h40, usb, unit="cell"))
    fixture_registration = catalog.store_registration(
        submission(quest, usb, origin="fixture")
    )
    assert cell_registration.record.source_basis == "column_row"
    assert cell_registration.record.status == "pending"
    assert cell_registration.record.result.method == "sim2_diagnostic"
    assert cell_registration.record.result.scale == pytest.approx(0.25)
    assert fixture_registration.record.reason == "fixture_only"
    space = catalog.store_space(
        space_request(
            usb, cell_registration.registration_id, fixture_registration.registration_id
        )
    )
    assert space.record.status == "pending"
    report = catalog.project_observation(obs(quest), "floor", "r1", space.sha256)
    assert report.status == "unknown"
    assert report.reason == "registration_not_qualified"
    assert report.minimum_xy_m is None


@pytest.mark.parametrize(
    "change,reason",
    [
        ("untested", "registration_error_unverified"),
        ("too-wide", "registration_error_unverified"),
        ("bad-check", "solver_invalid"),
        ("unknown-scope", "scope_unverified"),
        ("unknown-axis", "horizontal_basis_unverified"),
    ],
)
def test_registration_qualification_is_independent(scope, change, reason):
    catalog, quest, usb = scope
    if change == "unknown-scope":
        quest = put(catalog.maps, "unscoped", QUEST_AXES, scope=None)
    if change == "unknown-axis":
        quest = put(catalog.maps, "unoriented", ["x", "y", "z"])
    request = submission(quest, usb, qualification=change != "untested")
    if change == "too-wide":
        request = request.model_copy(
            update={
                "qualification": request.qualification.model_copy(
                    update={"maximum_xy_m": (5.0, 5.0)}
                )
            }
        )
    if change == "bad-check":
        bad = request.registration.check[0].model_copy(
            update={"target_xy": (20.0, 20.0)}
        )
        request = request.model_copy(
            update={
                "registration": request.registration.model_copy(
                    update={"check": (bad, *request.registration.check[1:])}
                )
            }
        )
    record = catalog.store_registration(request).record
    assert record.reason == reason
    assert record.status != "registered"


def test_reject_stale_binding_outside_area_and_fixture_observation(scope):
    catalog, quest, usb = scope
    registration = catalog.store_registration(submission(quest, usb))
    space = catalog.store_space(space_request(usb, registration.registration_id))

    def projection(observation):
        result = catalog.project_observation(observation, "floor", "r1", space.sha256)
        assert result.status == "unknown"
        assert result.minimum_xy_m is None
        return result.reason

    quest_r2 = put(catalog.maps, "quest", QUEST_AXES, revision="r2")
    assert projection(obs(quest_r2)) == "observation_map_binding_mismatch"
    assert projection(obs(quest, origin="fixture")) == "fixture_only"
    assert (
        projection(obs(quest).model_copy(update={"status": "unknown", "region": None}))
        == "observation_not_qualified"
    )
    assert (
        projection(obs(quest, low=(1.99, 8.0, -1.0), high=(2.0, 9.0, 0.0)))
        == "outside_registration_coverage"
    )
    assert (
        catalog.project_observation(obs(quest), "floor", "r1", space.sha256).status
        == "qualified"
    )
    with pytest.raises(SpaceError, match="space_revision_digest_mismatch"):
        catalog.project_observation(obs(quest), "floor", "r1", "0" * 64)


def test_wrong_map_digest_scope_and_immutable_space_conflict(scope):
    catalog, quest, usb = scope
    with pytest.raises(SpaceError, match="space_map_reference_mismatch"):
        catalog.store_registration(
            submission(quest.model_copy(update={"sha256": "0" * 64}), usb)
        )
    other_level = put(catalog.maps, "other", QUEST_AXES, scope="upper")
    with pytest.raises(SpaceError, match="space_scope_mismatch"):
        catalog.store_registration(submission(other_level, usb))
    registration = catalog.store_registration(submission(quest, usb))
    request = space_request(usb, registration.registration_id)
    catalog.store_space(request)
    with pytest.raises(SpaceError, match="space_revision_conflict"):
        catalog.store_space(request.model_copy(update={"created_ms": 1001}))
    usb_r2 = put(catalog.maps, "usb", GROUND_AXES, revision="r2")
    with pytest.raises(SpaceError, match="space_target_reference_mismatch"):
        catalog.store_space(
            request.model_copy(update={"target": usb_r2, "revision": "r2"})
        )
    assert (
        catalog.store_space(
            request.model_copy(update={"revision": "r2", "previous_revision": "r1"})
        ).record.request.previous_revision
        == "r1"
    )


def test_corrupt_storage_is_not_reported_as_qualified(scope):
    catalog, quest, usb = scope
    registration = catalog.store_registration(submission(quest, usb))
    catalog.store_space(space_request(usb, registration.registration_id))
    path = catalog.root / "registrations" / f"{registration.registration_id}.json"
    path.write_text(
        registration.model_copy(update={"sha256": "0" * 64}).model_dump_json()
    )
    with pytest.raises(SpaceError, match="space_storage_corrupt"):
        catalog.registration(registration.registration_id)
    with pytest.raises(SpaceError, match="space_storage_corrupt"):
        catalog.space("floor", "r1")


def test_operator_api(scope, monkeypatch):
    catalog, quest, usb = scope
    operations = []

    def same_origin(request):
        return request.headers.get("origin") == "http://localhost"

    transport = SimpleNamespace(
        is_localhost_request=lambda request: request.client.host == "127.0.0.1",
        is_same_origin_request=same_origin,
        require_operator_request=lambda request: None,
    )
    policy = SimpleNamespace(
        resolve_module_state_path=lambda **kwargs: catalog.maps.root,
        ensure_module_mutation_allowed=lambda **kwargs: operations.append(kwargs),
    )
    monkeypatch.setitem(sys.modules, "venom_core.api.transport_access", transport)
    monkeypatch.setitem(sys.modules, "venom_core.core.module_data_policy", policy)
    app = FastAPI()
    app.include_router(routes.router)
    base = "/api/vision/v1/spaces"
    with TestClient(
        app, base_url="http://localhost", client=("127.0.0.1", 5001)
    ) as client:
        assert client.get(base).json() == {"spaces": []}
        data = submission(quest, usb).model_dump(mode="json")
        denied = client.post(
            base + "/registrations", json=data, headers={"origin": "http://evil"}
        )
        assert denied.status_code == 403
        assert client.post(base + "/registrations", content="{}").status_code == 415
        assert client.post(base + "/registrations", json={}).status_code == 422
        response = client.post(base + "/registrations", json=data)
        assert (
            response.status_code == 200
            and response.headers["cache-control"] == "no-store"
        )
        stored = response.json()
        registration_id = stored["registration_id"]
        assert client.get(base + "/registrations/" + registration_id).json() == stored
        assert (
            client.get(base + "/registrations").json()["registrations"][0]["sha256"]
            == stored["sha256"]
        )
        request = space_request(usb, registration_id).model_dump(mode="json")
        space_response = client.post(base, json=request)
        assert space_response.status_code == 200
        assert client.get(base + "/revisions/floor/r1").json() == space_response.json()
        assert len(client.get(base).json()["spaces"]) == 1
        assert client.get(base + "/revisions/floor/missing").status_code == 404
    assert [operation["operation_name"] for operation in operations] == [
        "store_spatial_registration",
        "store_shared_space",
    ]


def test_actual_m07_fixture_and_unqualified_packets(scope):
    catalog, quest, usb = scope
    registration = catalog.store_registration(submission(quest, usb))
    space = catalog.store_space(space_request(usb, registration.registration_id))
    document = catalog.maps.get("quest", "r1").document
    pose = Pose(frame="quest", orientation=[0, 0, 0, 1], position_m=[0, 0, 0])
    packet, mask, evidence_mask, _, evidence = observation_fixture(
        document=document, pose=pose
    )

    def project(packet, evidence):
        measured = observe(packet, mask, evidence_mask, document, evidence).observation
        report = catalog.project_observation(measured, "floor", "r1", space.sha256)
        return measured, report

    measured, report = project(packet, evidence)
    assert measured.status == "qualified" and report.reason == "fixture_only"

    # Synthetic sensor fixture exercises the measured code path only; it is not
    # a real hardware observation, and no records are written outside tmp_path.
    measured_evidence = evidence.model_copy(update={"origin": "measured"})
    measured, report = project(packet, measured_evidence)
    assert measured.status == report.status == "qualified"
    assert report.observation_sha256
    measured, report = project(
        packet.model_copy(update={"calibration": None}), measured_evidence
    )
    assert measured.reason == "calibration_binding_mismatch"
    assert report.status == "unknown"
    measured, report = project(
        packet.model_copy(update={"depth": None}), measured_evidence
    )
    assert measured.reason == "sensor_depth_required"
    assert report.status == "unknown"
