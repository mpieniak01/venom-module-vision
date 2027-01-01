"""Consumption of validated local-plane evidence without navigation approval."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from venom_module_vision.map_catalog import MapRef
from venom_module_vision.object_observations import FrameRef
from venom_module_vision.room_calibration_consumers import (
    CalibrationMapRegistration,
    CalibrationRef,
    FloorProjection,
    MapPoint,
    PlaneProjection,
    current_profile,
    export_measurements,
    map_registration,
    project_measured_floor,
    project_measured_plane,
    room_calibration_summary,
)
from venom_module_vision.room_map_bindings import (
    BindingSnapshot,
    RoomMapBinding,
    RoomRef,
)

ROOM = RoomRef(building_id="home", level_id="one", room_id="salon")
FRAME = FrameRef(
    source_id="xiaomi",
    device_id="camera",
    session_id="session",
    epoch="epoch",
    sequence=1,
    captured_ms=100,
    sha256="a" * 64,
    width=640,
    height=480,
)
POINTS = {
    "A": [0, 0],
    "B": [100, 0],
    "C": [100, 80],
    "D": [0, 80],
    "E": [20, 20],
    "F": [80, 20],
    "G": [70, 60],
    "H": [20, 60],
}


@pytest.fixture
def profile():
    return {
        "id": "profile",
        "revision": 1,
        "template_id": "salon",
        "room_id": ROOM.room_id,
        "room": ROOM.model_dump(),
        "measurements": {"AB": 100, "AD": 80},
        "geometry": {"planes": {"floor": {"points": POINTS}}},
        "results": [
            {
                "source_id": "xiaomi",
                "device_id": "camera",
                "modality": "rgb",
                "capture_id": "capture",
                "plane_id": "floor",
                "frame_ref": FRAME.model_dump(),
                "width": 640,
                "height": 480,
                "homography": [[0.5, 0, 0], [0, 0.5, 0], [0, 0, 1]],
                "support_px": [[0, 0], [200, 0], [200, 160], [0, 160]],
                "status": "validated",
                "max_error_cm": 1.5,
            }
        ],
    }


def projection(**kw):
    return FloorProjection(
        profile_id="profile",
        revision=1,
        capture_id="capture",
        frame_ref=FRAME,
        pixels=[(100.0, 120.0)],
        **kw,
    )


def test_frame_locked_projection(profile):
    result = project_measured_floor(profile, projection())
    assert result["points"][0]["plane_xy_m"] == pytest.approx([0.5, 0.6])
    assert result["position_error_bound_m"] is None
    assert not result["map_position_available"]
    assert not result["traversability_confirmed"]


def test_rectangle_profile_preserves_tape_validation_scope(profile):
    profile["geometry"]["planes"]["floor"]["points"] = {
        name: POINTS[name] for name in "ABCD"
    }
    profile["results"][0].update(
        validation_kind="rectangle_tape", max_error_cm=None, tape_error_cm=0.8
    )
    result = project_measured_floor(profile, projection())
    assert result["validation_kind"] == "rectangle_tape"
    assert result["tape_error_cm"] == 0.8
    assert result["measured_max_residual_cm"] is None
    assert result["position_error_bound_m"] is None
    summary = room_calibration_summary([profile], ROOM)[0]
    assert summary["map_controls_available"] is False
    assert summary["sources"][0]["tape_error_cm"] == 0.8
    with pytest.raises(
        ValueError, match="calibration_map_independent_controls_missing"
    ):
        map_registration(profile, *registration_inputs())


def test_rectangle_dimensions_projection_has_no_independent_error(profile):
    profile["results"][0].update(
        validation_kind="rectangle_dimensions",
        status="calibrated",
        max_error_cm=None,
        tape_error_cm=None,
    )
    result = project_measured_floor(profile, projection())
    assert result["calibration_status"] == "calibrated"
    assert result["validation_kind"] == "rectangle_dimensions"
    assert result["points"][0]["plane_xy_m"] == pytest.approx([0.5, 0.6])
    assert result["tape_error_cm"] is None
    assert result["position_error_bound_m"] is None
    assert not result["map_position_available"]


@pytest.mark.parametrize(
    "change",
    [
        {"status": "provisional"},
        {"modality": "ir"},
        {"frame_ref": None},
        {"frame_ref": FRAME.model_copy(update={"sequence": 2}).model_dump()},
        {"frame_ref": FRAME.model_copy(update={"sha256": "b" * 64}).model_dump()},
    ],
)
def test_projection_rejects_other_frame_or_unqualified_profile(profile, change):
    profile["results"][0].update(change)
    with pytest.raises(ValueError, match="calibration_frame_unqualified"):
        project_measured_floor(profile, projection())


def test_projection_refuses_extrapolation(profile):
    request = projection().model_copy(update={"pixels": [(201.0, 100.0)]})
    with pytest.raises(ValueError, match="outside_calibration_support"):
        project_measured_floor(profile, request)


def test_current_revision_and_measurements(profile):
    newer = deepcopy(profile)
    newer.update(id="new", revision=2)
    store = SimpleNamespace(get_profile=lambda _: profile, profiles=lambda: [profile])
    reference = CalibrationRef(profile_id="profile", revision=1)
    assert current_profile(store, reference) is profile
    output = export_measurements(profile)
    assert output["floor_points_m"]["C"] == [1, 0.8]
    assert output["measurements"] == {"AB": 100, "AD": 80}
    assert not output["map_qualification"]
    store.profiles = lambda: [profile, newer]
    with pytest.raises(ValueError, match="calibration_revision_changed"):
        current_profile(store, reference)
    assert room_calibration_summary([profile, newer], ROOM)[0]["profile_id"] == "new"
    assert not room_calibration_summary(
        [profile], ROOM.model_copy(update={"level_id": "two"})
    )


def registration_inputs(unit="cell"):
    ref = MapRef(map_id="map", revision="v1", sha256="b" * 64)
    bindings = BindingSnapshot(
        revision=1, bindings=[RoomMapBinding(map=ref, room=ROOM)]
    )
    frame = SimpleNamespace(
        id="mapframe",
        unit=unit,
        axes=["column", "row", "plane_normal"]
        if unit == "cell"
        else ["right", "up", "back"],
        handedness="right",
    )
    doc = SimpleNamespace(
        frame=frame, status="pending" if unit == "cell" else "validated"
    )
    catalog = SimpleNamespace(
        get=lambda *_: SimpleNamespace(reference=lambda: ref, document=doc)
    )
    factor = 5 if unit == "cell" else 100

    def point(name):
        x, y = POINTS[name]
        return MapPoint(
            point_id=name, xy=(x / factor, (80 - y if unit == "m" else y) / factor)
        )

    request = CalibrationMapRegistration(
        profile_id="profile",
        revision=1,
        room=ROOM,
        binding_revision=1,
        map=ref,
        source_axes="column_row" if unit == "cell" else "quest_x_minus_z",
        fit=[point(name) for name in "ABCD"],
        check=[point(name) for name in "EFGH"],
        cell_m=0.05 if unit == "cell" else None,
    )
    return request, bindings, catalog


@pytest.mark.parametrize("unit,status", [("cell", "pending"), ("m", "validated")])
def test_map_registration_retains_qualification_gates(profile, unit, status):
    request, bindings, catalog = registration_inputs(unit)
    result = map_registration(profile, request, bindings, catalog)
    assert result["status"] == status
    assert result["check"]["max_m"] == pytest.approx(0, abs=1e-8)
    assert result["source_axis_transform"] == [[1, 0], [0, -1 if unit == "m" else 1]]
    for point in request.fit + request.check:
        mapped = [
            sum(coefficient * value for coefficient, value in zip(row, point.xy))
            + translation
            for row, translation in zip(
                result["source_to_target_linear"], result["translation_m"]
            )
        ]
        assert mapped == pytest.approx(
            [value / 100 for value in POINTS[point.point_id]]
        )

    assert not result["map_qualification"]
    assert not result["fusion_allowed"]
    assert not result["traversability_confirmed"]


def test_registration_rejects_wrong_control_group_and_room(profile):
    request, bindings, catalog = registration_inputs()
    bad = request.model_copy(update={"check": [*request.check[:2], request.fit[0]]})
    with pytest.raises(ValueError, match="calibration_map_control_roles"):
        map_registration(profile, bad, bindings, catalog)
    with pytest.raises(ValueError, match="calibration_map_room_mismatch"):
        map_registration(
            profile, request, bindings.model_copy(update={"revision": 2}), catalog
        )


def test_read_api_is_revision_bound(profile, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from venom_module_vision.api import missions

    def load(_):
        return profile

    store = SimpleNamespace(get_profile=load, profiles=lambda: [profile])
    monkeypatch.setattr(missions, "_calibration_store", lambda: store)
    monkeypatch.setattr(missions, "_operator_only", lambda *_: None)
    app = FastAPI()
    app.include_router(missions.router)
    with TestClient(app) as client:
        result = client.post(
            "/missions/calibrated-floor", json=projection().model_dump(mode="json")
        )
        assert result.status_code == 200
        assert result.json()["points"][0]["plane_xy_m"] == pytest.approx([0.5, 0.6])
        export = client.post(
            "/missions/calibration-measurements",
            json={"profile_id": "profile", "revision": 1},
        )
        assert export.status_code == 200
        assert export.json()["floor_points_m"]["B"] == [1, 0]
        wrong = client.post(
            "/missions/calibration-measurements",
            json={"profile_id": "profile", "revision": 2},
        )
        assert wrong.status_code == 422
        assert wrong.json()["detail"] == "calibration_revision_changed"


def test_quest_registration_rejects_unexpected_reflected_controls(profile):
    request, bindings, catalog = registration_inputs("m")

    def reflect(items):
        return [
            point.model_copy(update={"xy": (point.xy[0], -point.xy[1])})
            for point in items
        ]

    reflected = request.model_copy(
        update={"fit": reflect(request.fit), "check": reflect(request.check)}
    )
    result = map_registration(profile, reflected, bindings, catalog)
    assert result["status"] == "invalid"
    assert result["reason"] == "reflection_detected"
    assert result["source_to_target_linear"] is None


def archived(profile, source="xiaomi", plane="floor", region=None):
    row = profile["results"][0]
    row.update(
        source_id=source,
        role="fit",
        plane_id=plane,
        cabinet_region=region,
        frame_ref=FRAME.model_copy(update={"source_id": source}).model_dump()
        if source == "rider"
        else None,
        image_sha256=FRAME.sha256,
    )
    profile["geometry"] = {
        "unit": "cm",
        "planes": {plane: {"status": "measured", "right_door": {"status": "measured"}}},
    }
    return PlaneProjection(
        profile_id="profile",
        revision=1,
        capture_id="capture",
        source_id=source,
        image_sha256=FRAME.sha256,
        width=640,
        height=480,
        plane_id=plane,
        cabinet_region=region,
        pixels=[(100.0, 120.0)],
    )


@pytest.mark.parametrize(
    ("source", "plane", "region", "suffix"),
    [
        ("xiaomi", "floor", None, "floor"),
        ("rider", "cabinet", None, "cabinet"),
        ("loona", "cabinet", "right_door", "cabinet-right_door"),
    ],
)
def test_archived_plane_projection(profile, source, plane, region, suffix):
    request = archived(profile, source, plane, region)
    before = deepcopy(profile)
    result = project_measured_plane(profile, request)
    assert profile == before
    assert result["points"][0]["plane_xy_m"] == pytest.approx([0.5, 0.6])
    assert result["coordinate_frame"] == f"natural-profile-{suffix}"
    assert result["cabinet_region"] == region
    assert result["image_sha256"] == FRAME.sha256
    assert result["support_px"] == profile["results"][0]["support_px"]
    assert (result["frame_ref"] is None) == (source != "rider")
    assert result["position_error_bound_m"] is None
    for key in (
        "map_position_available",
        "world_pose_available",
        "fusion_allowed",
        "traversability_confirmed",
    ):
        assert result[key] is False


@pytest.mark.parametrize(
    "change",
    [
        {"revision": 2},
        {"profile_id": "other"},
        {"source_id": "rider"},
        {"image_sha256": "b" * 64},
        {"capture_id": "next"},
        {"width": 320},
        {"height": 240},
        {"plane_id": "floor"},
        {"cabinet_region": None},
        {"cabinet_region": "drawers"},
        {"pixels": [(10.0, 10.0), (201.0, 50.0)]},
    ],
)
def test_no_projection_on_changed_identity_or_outside_support(profile, change):
    request = archived(profile, "loona", "cabinet", "right_door")
    with pytest.raises(ValueError, match="calibration"):
        project_measured_plane(profile, request.model_copy(update=change))


@pytest.mark.parametrize(
    "change",
    [
        {"status": "calibrated"},
        {"role": "check"},
        {"modality": "ir"},
        {"frame_ref": FRAME.model_dump()},
        {"homography": [[0, 0, 0], [0, 1, 0], [0, 0, 1]]},
        {"homography": [[1, 0, 0], [0, 1, 0], [-0.01, 0, 1]]},
    ],
)
def test_invalid_archived_result(profile, change):
    request = archived(profile, "rider", "cabinet")
    profile["results"][0].update(change)
    with pytest.raises(ValueError, match="calibration"):
        project_measured_plane(profile, request)


def test_no_fallback_to_main_cabinet(profile):
    request = archived(profile, "loona", "cabinet", "right_door")
    del profile["geometry"]["planes"]["cabinet"]["right_door"]
    with pytest.raises(ValueError, match="geometry"):
        project_measured_plane(profile, request)


def test_unknown_map_units_cannot_establish_pose(profile):
    with pytest.raises(ValueError, match="calibration_map_frame_unsupported"):
        map_registration(profile, *registration_inputs("unknown"))


def test_ambiguous_capture_does_not_authorize_projection(profile):
    request = archived(profile)
    profile["results"] *= 2
    with pytest.raises(ValueError, match="frame_unqualified"):
        project_measured_plane(profile, request)


def test_native_digest_cannot_replace_archived_rgb(profile):
    request = archived(profile, "rider", "cabinet")
    profile["results"][0]["frame_ref"]["sha256"] = "b" * 64
    with pytest.raises(ValueError, match="frame_unqualified"):
        project_measured_plane(profile, request)
