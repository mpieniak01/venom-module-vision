import base64
import json
import math
from hashlib import sha256
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from venom_module_vision import room_calibration as calibration
from venom_module_vision.api import room_calibration as api
from venom_module_vision.frames import encoded
from venom_module_vision.room_calibration import (
    TEMPLATE_ID,
    Begin,
    CalibrationError,
    CaptureRequest,
    Correspondences,
    LiveCaptureCache,
    Measurements,
    References,
    RoomCalibrationStore,
    StationRequest,
    Tape,
    XiaomiView,
    _plane_pose,
    _same_configuration,
    build_geometry,
    template,
)

FLOOR = {
    "precision_cm": 0.2,
    "AB": 100.0,
    "AD": 80.0,
    "CD": 100.0,
    "BC": 80.0,
    "AC": math.hypot(100, 80),
    "E_x": 20.0,
    "E_y": 15.0,
    "F_x": 80.0,
    "F_y": 15.0,
    "G_x": 80.0,
    "G_y": 60.0,
    "H_x": 20.0,
    "H_y": 60.0,
}
PHYSICAL = {
    "A": (0, 0),
    "B": (100, 0),
    "C": (100, 80),
    "D": (0, 80),
    "E": (20, 15),
    "F": (80, 15),
    "G": (80, 60),
    "H": (20, 60),
}


def _pixel(p, shift=0):
    return (40.0 + 3 * p[0] + shift, 30.0 + 3 * p[1])


def _evidence(sequence, *, source="rider"):
    image = "data:image/png;base64," + encoded(
        np.full((320, 400, 3), sequence, np.uint8)
    )
    digest = sha256(base64.b64decode(image.split(",")[1])).hexdigest()
    ref = {
        "source_id": source,
        "device_id": "device",
        "session_id": "capture-session",
        "epoch": "epoch",
        "transport_epoch": None,
        "source_frame": None,
        "sequence": sequence,
        "captured_ms": float(100 * sequence),
        "sha256": digest,
        "width": 400,
        "height": 320,
        "modality": "rgb",
    }
    info = {
        "source_id": source,
        "device_id": "device",
        "modality": "rgb",
        "width": 400,
        "height": 320,
        "frame_ref": ref,
        "capture_metadata": {
            "session_id": "capture-session",
            "sequence": sequence,
            "captured_ms": float(100 * sequence),
            "calibration": None,
        },
    }
    return info, image


def _start(store):
    session = store.begin(Begin(room_id="salon", template_id=TEMPLATE_ID))
    store.measure(session["id"], Measurements(values=FLOOR))
    return session["id"]


def _add(
    store,
    session_id,
    sequence,
    role,
    *,
    shift=0,
    bad_holdout=False,
    tape=True,
    confirm=True,
):
    request = CaptureRequest(source_id="rider", plane_id="floor", role=role)
    info, image = _evidence(sequence)
    session = store.add_capture(session_id, request, info, image)
    capture = session["captures"][-1]
    points = {k: _pixel(v, shift) for k, v in PHYSICAL.items()}
    if bad_holdout:
        points["E"] = (points["E"][0] + 30, points["E"][1])
    marker = (
        Tape(start=_pixel((30, 30), shift), end=_pixel((70, 30), shift), length_cm=40.0)
        if tape and role == "check"
        else None
    )
    if confirm:
        store.correspond(
            session_id,
            Correspondences(capture_id=capture["id"], points=points, tape=marker),
        )
    return capture["id"], image


def test_perception_projects_only_the_committed_image(tmp_path, monkeypatch):
    from venom_module_vision.api import maps, missions, routes

    store = RoomCalibrationStore(tmp_path)
    session = _start(store)
    first, _ = _add(store, session, 1, "fit")
    _add(store, session, 2, "check", shift=10)
    store.solve(session, validate=True)
    profile = store.get_profile(store.commit(session)["profile_id"])
    row = next(item for item in profile["results"] if item["capture_id"] == first)
    body = {
        "profile_id": profile["id"],
        "revision": profile["revision"],
        "capture_id": first,
        "source_id": row["source_id"],
        "image_sha256": row["image_sha256"],
        "width": row["width"],
        "height": row["height"],
        "plane_id": row["plane_id"],
        "cabinet_region": row.get("cabinet_region"),
        "pixels": [[100.0, 120.0]],
    }
    monkeypatch.setattr(missions, "_calibration_store", lambda: store)
    monkeypatch.setattr(maps, "_require_access", lambda request: None)
    app = FastAPI()
    app.include_router(routes.router)
    client = TestClient(app, base_url="http://localhost")
    path = "/api/vision/v1/perception/calibrated-plane"
    response = client.post(path, json=body)
    assert (
        response.status_code == 200 and response.headers["cache-control"] == "no-store"
    )
    data = response.json()
    assert data["points"][0]["plane_xy_m"] == pytest.approx([0.2, 0.3])
    assert data["position_error_bound_m"] is None
    assert not data["map_position_available"]
    state = (tmp_path / "state.json").read_bytes()
    assert client.post(path, json={**body, "image_sha256": "a" * 64}).status_code == 422
    assert client.post(path, json={**body, "revision": 2}).status_code == 422
    assert client.post(path, json={**body, "pixels": [[0.0, 0.0]]}).status_code == 422
    assert client.post(path, json={**body, "profile_id": "missing"}).status_code == 404
    token = "Bearer smx2_" + "a" * 43
    assert (
        client.post(path, json=body, headers={"Authorization": token}).status_code
        == 403
    )
    assert (tmp_path / "state.json").read_bytes() == state
    store._image_path(row["image_sha256"]).write_bytes(b"corrupt")
    assert client.post(path, json=body).status_code == 503


def test_geometry_uses_independent_controls_and_cabinet_confirmation():
    geometry = build_geometry(FLOOR)
    assert geometry["planes"]["floor"]["status"] == "measured"
    assert geometry["planes"]["floor"]["points"]["C"] == pytest.approx([100, 80])
    assert (
        build_geometry({**FLOOR, "BD": 5.0})["planes"]["floor"]["status"]
        == "inconsistent_floor_diagonal"
    )
    assert (
        build_geometry({**FLOOR, "AC": 5.0})["planes"]["floor"]["status"]
        == "inconsistent_floor_lengths"
    )
    cabinet = {
        **FLOOR,
        "cabinet_width": 100.0,
        "cabinet_height": 80.0,
        "cabinet_diagonal": math.hypot(100, 80),
        "cabinet_base_height": 0.0,
        "CE_x": 0.0,
        "CE_y": 20.0,
        "CF_x": 100.0,
        "CF_y": 20.0,
        "CG_x": 0.0,
        "CG_y": 50.0,
        "CH_x": 100.0,
        "CH_y": 50.0,
        "anchor_x1": 0.0,
        "anchor_y1": -20.0,
        "anchor_x2": 100.0,
        "anchor_y2": -20.0,
    }
    assert (
        build_geometry(cabinet)["planes"]["cabinet"]["status"]
        == "cabinet_coplanarity_unconfirmed"
    )
    assert build_geometry(cabinet, True)["anchor"]["status"] == "measured"
    assert Measurements(values={"cabinet_base_height": 0.0}).values == {
        "cabinet_base_height": 0.0
    }


def test_commit_requires_distinct_confirmed_holds_and_new_verification(tmp_path):
    store = RoomCalibrationStore(tmp_path)
    session = _start(store)
    first, first_image = _add(store, session, 1, "fit")
    solved = store.solve(session, validate=True)
    assert solved["state"] == "provisional"
    assert solved["results"][0]["median_error_cm"] < 0.001
    with pytest.raises(CalibrationError, match="validation_required"):
        store.commit(session)
    second, _ = _add(store, session, 2, "check", shift=10)
    solved = store.solve(session, validate=True)
    assert solved["state"] == "validated"
    assert all(
        r["status"] == "validated" and r["independent_check"] for r in solved["results"]
    )
    assert solved["results"][0]["check_capture_id"] == second
    assert solved["results"][1]["tape_error_cm"] < 0.001
    assert store.image(session, first) == first_image
    committed = store.commit(session)
    identity = committed["profile_id"]
    profile = RoomCalibrationStore(tmp_path).get_profile(identity)
    assert profile["revision"] == 1 and profile["measurements"] == FLOOR
    assert profile["results"][0]["frame_ref"]["sequence"] == 1
    assert store.commit(session)["profile_id"] == identity
    with pytest.raises(CalibrationError, match="session_committed"):
        store.measure(session, Measurements(values={"AB": 30.0}))
    with pytest.raises(CalibrationError, match="verification_requires_new_capture"):
        store.verify_capture(identity, committed["captures"][1])
    next_session = _start(store)
    assert len(store.get_session(next_session)["captures"]) == 2
    fresh_id, _ = _add(store, next_session, 3, "check", shift=20)
    fresh = next(
        c for c in store.get_session(next_session)["captures"] if c["id"] == fresh_id
    )
    assert store.verify_capture(identity, fresh)["result"]["verification_passed"]
    store.solve(next_session, validate=True)
    competing = _start(store)
    assert store.get_session(competing)["base_profile_id"] == identity
    newer = store.commit(next_session)
    assert store.get_profile(newer["profile_id"])["revision"] == 2
    store.solve(competing, validate=True)
    with pytest.raises(CalibrationError, match="profile_revision_conflict"):
        store.commit(competing)


def test_holdout_tape_and_measurement_removal_fail_closed(tmp_path):
    store = RoomCalibrationStore(tmp_path)
    session = _start(store)
    _add(store, session, 1, "fit")
    _add(store, session, 2, "check", shift=10, bad_holdout=True)
    _add(store, session, 3, "check", shift=20, tape=False)
    _add(store, session, 4, "check", shift=30, confirm=False)
    solved = store.solve(session, validate=True)
    assert solved["state"] == "provisional"
    assert [r["reason"] for r in solved["results"]] == [
        "points_passed_awaiting_independent_capture",
        "check_error_exceeded",
        "missing_independent_tape",
        "unconfirmed_points",
    ]
    with pytest.raises(CalibrationError, match="duplicate_capture"):
        _add(store, session, 1, "check")
    edited = store.measure(session, Measurements(remove=["E_x"]))
    assert "E_x" not in edited["measurements"] and not edited["results"]
    assert store.solve(session, validate=True)["geometry"]["planes"]["floor"][
        "missing"
    ] == ["E_x"]


def test_live_cache_uses_exact_frame_identity_and_rejects_ambiguous_source():
    cache = LiveCaptureCache()
    info, image = _evidence(1)
    result = {
        "source_id": "rider",
        "width": 400,
        "height": 320,
        "images": {"rgb": image},
    }
    metadata = info["capture_metadata"]
    cache._remember(result, "device", info["frame_ref"], metadata)
    request = CaptureRequest.model_validate_json(
        json.dumps(
            {
                "source_id": "rider",
                "plane_id": "floor",
                "role": "fit",
                "frame_ref": info["frame_ref"],
            }
        )
    )
    assert cache.get(request)[1] == image
    other, other_image = _evidence(2)
    cache._remember(
        {**result, "images": {"rgb": other_image}},
        "other-device",
        other["frame_ref"],
        other["capture_metadata"],
    )
    with pytest.raises(CalibrationError, match="ambiguous_live_capture"):
        cache.get(CaptureRequest(source_id="rider", plane_id="floor", role="fit"))
    assert cache.get(request)[0]["frame_ref"] == info["frame_ref"]


def test_operator_raw_stream_without_device_id_retains_session_only_evidence():
    cache = LiveCaptureCache()
    _, image = _evidence(1, source="loona")
    packet = SimpleNamespace(
        source_id="loona",
        device_id=None,
        session_id="loona-session",
        rgb="image",
        sequence=1,
        captured_ms=100.0,
        transport_epoch=None,
        profile="raw",
        calibration=None,
    )
    result = {
        "source_id": "loona",
        "origin": "demo",
        "width": 400,
        "height": 320,
        "images": {"rgb": image},
    }
    request = CaptureRequest(source_id="loona", plane_id="floor", role="fit")
    cache.remember(packet, result)
    with pytest.raises(CalibrationError, match="live_capture_unavailable"):
        cache.get(request)
    cache.remember(packet, {**result, "origin": "upload"})
    info, saved_image = cache.get(request)
    assert saved_image == image and info["frame_ref"] is None
    assert info["device_id"] == "loona-session"
    assert info["capture_metadata"]["device_identity"] == "session_only"


def test_operator_api_flow(tmp_path, monkeypatch):
    store = RoomCalibrationStore(tmp_path)
    monkeypatch.setattr(api, "_store", lambda: store)
    monkeypatch.setattr(api, "_rooms", list)
    monkeypatch.setattr(api, "_operator_only", lambda *_: None)
    mutation_actions = []
    monkeypatch.setattr(api, "_allow_mutation", mutation_actions.append)
    monkeypatch.setattr(
        api, "capture_live", lambda req: _evidence(1 if req.role == "fit" else 2)
    )
    app = FastAPI()
    app.include_router(api.router)
    client = TestClient(app)
    templates = client.get("/room-calibration/templates")
    assert (
        templates.status_code == 200
        and templates.json()["templates"][0]["id"] == TEMPLATE_ID
    )
    begin = client.post(
        "/room-calibration/sessions",
        json={"room_id": "salon", "template_id": TEMPLATE_ID},
    )
    assert begin.status_code == 200
    endpoint = "/room-calibration/sessions/" + begin.json()["id"]
    assert (
        client.patch(endpoint + "/measurements", json={"values": FLOOR}).status_code
        == 200
    )
    for role, shift in (("fit", 0), ("check", 10)):
        captured = client.post(
            endpoint + "/captures",
            json={"source_id": "rider", "plane_id": "floor", "role": role},
        )
        assert captured.status_code == 200
        capture_id = captured.json()["captures"][-1]["id"]
        assert (
            client.get(endpoint + "/captures/" + capture_id + "/image").status_code
            == 200
        )
        points = {key: _pixel(value, shift) for key, value in PHYSICAL.items()}
        body = {"capture_id": capture_id, "points": points}
        if role == "check":
            body["tape"] = {
                "start": _pixel((30, 30), shift),
                "end": _pixel((70, 30), shift),
                "length_cm": 40.0,
            }
        confirmed = client.patch(endpoint + "/correspondences", json=body)
        assert confirmed.status_code == 200
    assert client.post(endpoint + "/commit", json={}).status_code == 409
    assert client.post(endpoint + "/validate", json={}).json()["state"] == "validated"
    result = client.post(endpoint + "/commit", json={})
    assert result.status_code == 200 and result.json()["profile_id"]
    assert (
        client.get("/room-calibration/profiles").json()["profiles"][0]["id"]
        == result.json()["profile_id"]
    )
    assert "room_calibration_commit" in mutation_actions


def test_reference_replay_is_proposal_only_and_digest_is_checked(tmp_path):
    path = tmp_path / "references"
    path.mkdir()
    random = np.random.default_rng(42)
    texture = random.integers(10, 245, (320, 400, 3), dtype=np.uint8)
    image = "data:image/png;base64," + encoded(texture)
    raw = base64.b64decode(image.split(",")[1])
    (path / "reference.png").write_bytes(raw)
    row = {
        "id": "rider-floor",
        "source_id": "rider",
        "plane_id": "floor",
        "stream": "rgb",
        "width": 400,
        "height": 320,
        "image_file": "reference.png",
        "sha256": sha256(raw).hexdigest(),
        "points": {k: _pixel(p) for k, p in PHYSICAL.items()},
        "point_quality": {"H": "low_contrast"},
        "capture_guidance": "Przestaw stolik",
        "label": "Dywan",
        "coverage": {"fit": 4, "check": 4},
    }
    (path / "manifest.json").write_text(
        json.dumps({"template_id": TEMPLATE_ID, "references": [row]})
    )
    refs = References(path)
    assert refs.public()[0]["capture_guidance"] == "Przestaw stolik"
    assert refs.public()[0]["coverage"] == {"fit": 4, "check": 4}
    assert "image_file" not in refs.public()[0]
    assert refs.image(row["id"]) == image
    shifted = cv2.warpAffine(texture, np.float32([[1, 0, 7], [0, 1, 6]]), (400, 320))
    current = "data:image/png;base64," + encoded(shifted)
    info = {
        "source_id": "rider",
        "plane_id": "floor",
        "modality": "rgb",
        "device_id": "device",
        "width": 400,
        "height": 320,
        "frame_ref": None,
        "capture_metadata": {},
    }
    proposals, reference = refs.propose(info, current)
    assert reference == row["id"] and len(proposals) >= 3 and "H" not in proposals
    for key, point in proposals.items():
        assert point == pytest.approx(
            (row["points"][key][0] + 7, row["points"][key][1] + 6), abs=1.5
        )
    store = RoomCalibrationStore(tmp_path)
    session = _start(store)
    captured = store.add_capture(
        session,
        CaptureRequest(source_id="rider", plane_id="floor", role="fit"),
        info,
        current,
    )
    proposal = captured["captures"][-1]
    assert not proposal["confirmed"] and proposal["reference_id"] == reference
    assert (
        store.solve(session, validate=True)["results"][0]["reason"]
        == "unconfirmed_points"
    )
    (path / "reference.png").write_bytes(b"corrupt")
    with pytest.raises(CalibrationError, match="reference_digest_mismatch"):
        refs.image(row["id"])
    (tmp_path / "state.json").write_text("{}")
    with pytest.raises(CalibrationError, match="calibration_storage_corrupt"):
        store.sessions()


def test_local_camera_pose_is_only_estimated_for_rectified_packet_intrinsics():
    source_cm = np.float64([PHYSICAL[k] for k in "ABCD"])
    holdout_cm = np.float64([PHYSICAL[k] for k in "EFGH"])
    intrinsics = {"fx": 540.0, "fy": 540.0, "cx": 200.0, "cy": 160.0}
    matrix = np.float64([[540, 0, 200], [0, 540, 160], [0, 0, 1]])
    rotation, translation = (
        np.float64([0.3, 0.1, 0.03]),
        np.float64([-40.0, -20.0, 200.0]),
    )

    def project(p):
        points = np.column_stack((p, np.zeros(len(p))))
        return cv2.projectPoints(points, rotation, translation, matrix, None)[
            0
        ].reshape(-1, 2)

    capture = {
        "frame_ref": {"sha256": "test"},
        "width": 400,
        "height": 320,
        "modality": "rgb",
        "capture_metadata": {
            "geometry": "packet_pixels",
            "calibration": {"rectified": True, "intrinsics": intrinsics},
        },
    }
    pose = _plane_pose(
        capture, project(source_cm), source_cm, project(holdout_cm), holdout_cm
    )
    assert pose["status"] == "provisional_local_pose"
    assert pose["plane_to_camera_translation"] == pytest.approx(translation, abs=1e-4)
    capture["capture_metadata"]["calibration"]["rectified"] = False
    assert (
        _plane_pose(
            capture, project(source_cm), source_cm, project(holdout_cm), holdout_cm
        )["status"]
        == "rectified_intrinsics_unavailable"
    )


def _rectangle_capture(store, session_id, sequence, role, *, tape_length=None, shift=0):
    info, image = _evidence(sequence)
    request = CaptureRequest(source_id="rider", plane_id="floor", role=role)
    saved = store.add_capture(session_id, request, info, image)["captures"][-1]
    points = {key: _pixel(PHYSICAL[key], shift) for key in "ABCD"}
    tape = (
        None
        if tape_length is None
        else Tape(
            start=_pixel((30, 30), shift),
            end=_pixel((70, 30), shift),
            length_cm=tape_length,
        )
    )
    store.correspond(
        session_id, Correspondences(capture_id=saved["id"], points=points, tape=tape)
    )
    return saved["id"]


def test_simple_rectangle_geometry_and_independent_tape(tmp_path):
    spec = template()
    assert [row["id"] for row in spec["measurements"]] == [
        "AB",
        "AD",
        "EG",
        "cabinet_width",
        "cabinet_height",
        "cabinet_seam_height",
        "cabinet_door_width",
    ]
    assert all(
        [landmark["role"] for landmark in plane["landmarks"]]
        == ["fit"] * 4 + ["check"] * 2
        for plane in spec["planes"]
    )
    assert [row["id"] for row in spec["measurements"] if not row["required"]] == [
        "EG",
        "cabinet_seam_height",
        "cabinet_door_width",
    ]
    store = RoomCalibrationStore(tmp_path)
    sid = store.begin(
        Begin(room_id="salon", template_id=TEMPLATE_ID, rectangle_mode=True)
    )["id"]
    store.measure(sid, Measurements(values={"AB": 100.0, "AD": 80.0}))
    geometry = store.solve(sid)["geometry"]
    assert (
        geometry["precision_cm"] == 0.5
        and geometry["validation_kind"] == "rectangle_dimensions"
    )
    assert geometry["planes"]["floor"]["points"] == {
        "A": [0.0, 0.0],
        "B": [100.0, 0.0],
        "C": [100.0, 80.0],
        "D": [0.0, 80.0],
    }
    assert geometry["planes"]["cabinet"]["missing"] == [
        "cabinet_width",
        "cabinet_height",
    ]
    cabinet = build_geometry(
        {"cabinet_width": 100.0, "cabinet_height": 80.0}, rectangle_mode=True
    )
    assert cabinet["planes"]["cabinet"]["status"] == "measured"
    assert (
        build_geometry({"cabinet_width": 100.0, "cabinet_height": 80.0}, True, True)[
            "planes"
        ]["cabinet"]["status"]
        == "measured"
    )
    fit = _rectangle_capture(store, sid, 1, "fit")
    single = store.solve(sid, validate=True)
    assert single["state"] == "calibrated"
    assert single["results"][0]["capture_id"] == fit
    assert single["results"][0]["validation_kind"] == "rectangle_dimensions"
    assert single["results"][0]["independent_check"] is False
    first_profile = store.get_profile(store.commit(sid)["profile_id"])
    assert first_profile["status"] == "calibrated"
    sid = store.begin(
        Begin(room_id="salon", template_id=TEMPLATE_ID, rectangle_mode=True)
    )["id"]
    check = _rectangle_capture(store, sid, 2, "check", tape_length=40.0, shift=10)
    _rectangle_capture(store, sid, 3, "check", tape_length=60.0, shift=20)
    solved = store.solve(sid, validate=True)
    fit_result, check_result, bad_result = solved["results"]
    assert (
        fit_result["status"] == "calibrated"
        and fit_result["reason"] == "local_plane_calibrated"
        and fit_result["validation_kind"] == "rectangle_dimensions"
    )
    assert (
        check_result["status"] == "validated"
        and check_result["validation_kind"] == "rectangle_tape"
        and check_result["independent_check"] is True
        and "paired_capture_id" not in check_result
    )
    assert check_result["check_capture_id"] == check and check_result[
        "tape_error_cm"
    ] == pytest.approx(0.0)
    assert (
        bad_result["status"] == "invalid"
        and bad_result["reason"] == "tape_error_exceeded"
    )
    assert all(
        result["point_errors"] == []
        and result["median_error_cm"] is None
        and result["fit_max_error_cm"] is None
        for result in solved["results"]
    )
    assert check_result["plane_pose"]["status"] == "not_estimated"
    assert len(check_result["support_px"]) == 4
    profile = store.get_profile(store.commit(sid)["profile_id"])
    assert (
        profile["rectangle_mode"]
        and profile["geometry"]["validation_kind"] == "rectangle_dimensions"
        and profile["status"] == "validated"
    )
    next_session = store.begin(
        Begin(room_id="salon", template_id=TEMPLATE_ID, rectangle_mode=True)
    )["id"]
    fresh = _rectangle_capture(store, next_session, 4, "fit", shift=25)
    fresh_capture = next(
        c for c in store.get_session(next_session)["captures"] if c["id"] == fresh
    )
    fresh_result = store.verify_capture(profile["id"], fresh_capture)["result"]
    assert (
        not fresh_result["verification_passed"]
        and fresh_result["status"] == "calibrated"
    )
    taped = _rectangle_capture(
        store, next_session, 5, "fit", tape_length=40.0, shift=30
    )
    taped_capture = next(
        c for c in store.get_session(next_session)["captures"] if c["id"] == taped
    )
    assert store.verify_capture(profile["id"], taped_capture)["result"][
        "verification_passed"
    ]
    results = store.solve(next_session, validate=True)["results"]
    assert next(r for r in results if r["capture_id"] == taped)["status"] == "validated"


def test_rectangle_natural_distance_is_an_optional_independent_check(tmp_path):
    store = RoomCalibrationStore(tmp_path)
    sid = store.begin(
        Begin(room_id="salon", template_id=TEMPLATE_ID, rectangle_mode=True)
    )["id"]
    store.measure(sid, Measurements(values={"AB": 100.0, "AD": 80.0, "EG": 75.0}))
    capture_id = _rectangle_capture(store, sid, 1, "fit")
    points = {k: _pixel(PHYSICAL[k]) for k in "ABCDEG"}

    def solve(marked, tape=None):
        store.correspond(
            sid, Correspondences(capture_id=capture_id, points=marked, tape=tape)
        )
        return store.solve(sid, validate=True)["results"][0]

    missing = solve({key: points[key] for key in "ABCD"})
    assert missing["status"] == "calibrated"
    assert missing["natural_check_status"] == "missing_points"
    partial = solve({key: points[key] for key in "ABCDE"})
    assert partial["status"] == "calibrated" and partial["natural_check_count"] == 1
    natural = solve(points)
    assert natural["status"] == "validated"
    assert natural["validation_kind"] == "rectangle_natural"
    assert natural["natural_check_status"] == "passed"
    assert natural["natural_check_count"] == 2
    assert natural["natural_error_cm"] == pytest.approx(0.0, abs=1e-8)
    assert natural["max_error_cm"] is None and natural["tape_error_cm"] is None
    assert natural["homography"] == missing["homography"]
    assert natural["independent_check"] is True
    store.measure(sid, Measurements(values={"EG": 71.4}))
    relaxed = solve(points)
    assert relaxed["status"] == "validated"
    assert relaxed["natural_error_cm"] == pytest.approx(3.6)
    store.measure(sid, Measurements(values={"EG": 70.9}))
    assert solve(points)["reason"] == "natural_error_exceeded"
    store.measure(sid, Measurements(values={"EG": 75.0}))
    tape = Tape(start=_pixel((30, 30)), end=_pixel((70, 30)), length_cm=40.0)
    opposite = solve({**points, "G": _pixel((80, 40))}, tape)
    assert opposite["status"] == "invalid"
    assert opposite["validation_kind"] == "rectangle_natural_tape"
    assert opposite["reason"] == "natural_error_exceeded"
    assert opposite["natural_error_cm"] > 3.0
    assert opposite["tape_error_cm"] == pytest.approx(0.0, abs=1e-8)
    combined = solve(points, tape)
    assert combined["status"] == "validated"
    assert combined["validation_kind"] == "rectangle_natural_tape"
    assert combined["tape_error_cm"] == pytest.approx(0.0, abs=1e-8)
    profile = store.get_profile(store.commit(sid)["profile_id"])
    assert profile["geometry"]["planes"]["floor"]["natural_check"]["value_cm"] == 75
    new_sid = store.begin(
        Begin(room_id="salon", template_id=TEMPLATE_ID, rectangle_mode=True)
    )["id"]
    new_id = _rectangle_capture(store, new_sid, 2, "fit", shift=10)
    new_points = {key: _pixel(PHYSICAL[key], 10) for key in "ABCDEG"}
    store.correspond(new_sid, Correspondences(capture_id=new_id, points=new_points))
    new_capture = next(
        c for c in store.get_session(new_sid)["captures"] if c["id"] == new_id
    )
    verified = store.verify_capture(profile["id"], new_capture)["result"]
    assert verified["verification_passed"]
    assert verified["validation_kind"] == "rectangle_natural"


def test_guided_robot_station_workflow_and_versioned_profile(tmp_path):
    store = RoomCalibrationStore(tmp_path)
    sid = store.begin(
        Begin(room_id="salon", template_id=TEMPLATE_ID, rectangle_mode=True)
    )["id"]
    info, image = _evidence(1, source="xiaomi")
    reported_pose = {"pan_deg": 23, "tilt_deg": 14}
    info["capture_metadata"]["pose"] = reported_pose
    view = XiaomiView(
        preset_id=2, preset_name="Dywan", pan_deg=20.0, orientation_confirmed=True
    )
    scene = store.add_capture(
        sid,
        CaptureRequest(
            source_id="xiaomi", plane_id="floor", role="fit", xiaomi_view=view
        ),
        info,
        image,
    )["captures"][-1]
    request = StationRequest(
        source_id="rider",
        scene_capture_id=scene["id"],
        position=_pixel((20, 20)),
        heading=_pixel((40, 20)),
    )
    with pytest.raises(CalibrationError, match="station_scene_unconfirmed"):
        store.upsert_station(sid, request)
    store.correspond(
        sid,
        Correspondences(
            capture_id=scene["id"],
            points={key: _pixel(PHYSICAL[key]) for key in "ABCD"},
        ),
    )
    station = store.upsert_station(sid, request)["stations"][0]
    assert station["status"] == "awaiting_scene_calibration"
    assert station["position_cm"] is None
    assert station["scene_frame_ref"] == info["frame_ref"]
    assert station["scene_image_sha256"] == info["frame_ref"]["sha256"]
    assert station["position_reference"] == "front_center_floor_projection"
    assert station["cabinet_distance_reference"] == "perpendicular_to_cabinet_front"
    store.measure(sid, Measurements(values={"AB": 100.0, "AD": 80.0}))
    station = store.get_session(sid)["stations"][0]
    assert station["position_cm"] == pytest.approx((20, 20))
    assert station["heading_cm"] == pytest.approx((40, 20))
    assert station["heading_deg"] == pytest.approx(0.0, abs=1e-8)
    assert station["status"] == "awaiting_distance"
    assert scene["xiaomi_view"]["pan_deg"] == 20
    assert scene["xiaomi_view_origin"] == "operator"
    assert scene["capture_metadata"]["pose"] == reported_pose
    station_id = station["id"]

    robot_info, image = _evidence(2, source="rider")
    robot_info["capture_metadata"]["device_identity"] = "packet_device"
    robot = store.add_capture(
        sid,
        CaptureRequest(
            source_id="rider", plane_id="cabinet", role="fit", station_id=station_id
        ),
        robot_info,
        image,
    )["captures"][-1]
    assert robot["station_id"] == station_id
    linked_station = store.get_session(sid)["stations"][0]
    assert linked_station["cabinet_distance_cm"] is None
    assert linked_station["robot_device_id"] == "device"
    assert linked_station["robot_device_identity"] == "packet_device"
    different, different_image = _evidence(3, source="rider")
    different["device_id"] = different["frame_ref"]["device_id"] = "other-device"
    different["capture_metadata"]["device_identity"] = "packet_device"
    with pytest.raises(CalibrationError, match="station_device_mismatch"):
        store.add_capture(
            sid,
            CaptureRequest(
                source_id="rider", plane_id="cabinet", role="fit", station_id=station_id
            ),
            different,
            different_image,
        )
    store.correspond(
        sid,
        Correspondences(
            capture_id=robot["id"],
            points={
                "CA": (40, 270),
                "CB": (340, 270),
                "CC": (340, 30),
                "CD": (40, 30),
            },
        ),
    )
    store.measure(
        sid, Measurements(values={"cabinet_width": 100.0, "cabinet_height": 80.0})
    )
    solved = store.solve(sid, validate=True)
    assert solved["results"][1]["status"] == "calibrated"
    assert solved["results"][1]["guided_station_status"] == "awaiting_distance"
    with pytest.raises(CalibrationError, match="station_calibration_incomplete"):
        store.commit(sid)
    with pytest.raises(CalibrationError, match="station_in_use"):
        store.upsert_station(
            sid,
            request.model_copy(update={"id": station_id, "position": _pixel((25, 20))}),
        )
    updated = store.upsert_station(
        sid, request.model_copy(update={"id": station_id, "cabinet_distance_cm": 50.0})
    )
    assert updated["stations"][0]["status"] == "awaiting_cabinet_calibration"
    with pytest.raises(CalibrationError, match="station_scene_in_use"):
        store.delete_capture(sid, scene["id"])
    with pytest.raises(CalibrationError, match="station_in_use"):
        store.delete_station(sid, station_id)
    validated = store.solve(sid, validate=True)
    assert validated["stations"][0]["status"] == "complete"
    assert validated["results"][1]["guided_station_status"] == "complete"
    assert validated["results"][0]["xiaomi_view"]["preset_id"] == 2
    profile_id = store.commit(sid)["profile_id"]
    reopened = RoomCalibrationStore(tmp_path)
    profile = reopened.get_profile(profile_id)
    assert profile["stations"] == validated["stations"]
    assert profile["results"][1]["station_id"] == station_id
    new = reopened.begin(
        Begin(room_id="salon", template_id=TEMPLATE_ID, rectangle_mode=True)
    )
    assert new["captures"] == validated["captures"]
    assert new["stations"][0]["id"] == station_id
    assert new["stations"][0]["cabinet_distance_cm"] == 50
    assert (
        reopened.solve(new["id"], validate=True)["stations"][0]["status"] == "complete"
    )
    assert (
        reopened.delete_capture(new["id"], robot["id"])["stations"][0]["status"]
        == "awaiting_cabinet_capture"
    )
    assert reopened.delete_station(new["id"], station_id)["stations"] == []
    assert reopened.delete_capture(new["id"], scene["id"])["captures"] == []
    assert reopened.get_profile(profile_id)["stations"][0]["status"] == "complete"


def test_station_api_bounds_source_and_legacy_default(tmp_path, monkeypatch):
    store = RoomCalibrationStore(tmp_path)
    monkeypatch.setattr(api, "_store", lambda: store)
    monkeypatch.setattr(api, "_operator_only", lambda *_: None)
    monkeypatch.setattr(api, "_allow_mutation", lambda *_: None)
    app = FastAPI()
    app.include_router(api.router)
    client = TestClient(app)
    sid = store.begin(
        Begin(room_id="salon", template_id=TEMPLATE_ID, rectangle_mode=True)
    )["id"]
    # State saved before stations were introduced still returns the empty collection.
    state_path = tmp_path / "state.json"
    state = json.loads(state_path.read_text())
    del state["sessions"][sid]["stations"]
    state_path.write_text(json.dumps(state))
    assert store.get_session(sid)["stations"] == []
    xiaomi_info, image = _evidence(1, source="xiaomi")
    scene = store.add_capture(
        sid,
        CaptureRequest(source_id="xiaomi", plane_id="floor", role="fit"),
        xiaomi_info,
        image,
    )["captures"][-1]
    store.correspond(
        sid,
        Correspondences(
            capture_id=scene["id"],
            points={key: _pixel(PHYSICAL[key]) for key in "ABCD"},
        ),
    )
    path = f"/room-calibration/sessions/{sid}/stations"
    item = {
        "source_id": "loona",
        "scene_capture_id": scene["id"],
        "position": list(_pixel((20, 20))),
        "heading": list(_pixel((30, 20))),
    }
    assert (
        client.patch(path, json=item).json()["detail"]
        == "station_scene_orientation_unconfirmed"
    )
    from venom_module_vision import room_calibration_xiaomi

    async def attach(capture_info):
        capture_info["capture_metadata"]["xiaomi_control"] = {
            "status": "reported",
            "patrol": capture_info["frame_ref"]["sequence"] == 2,
            "human_tracking": False,
            "active_preset": 1,
        }

    monkeypatch.setattr(room_calibration_xiaomi, "attach_xiaomi_capture_state", attach)
    for sequence in (2, 3):
        monkeypatch.setattr(
            api, "capture_live", lambda _, seq=sequence: _evidence(seq, source="xiaomi")
        )
        response = client.post(
            f"/room-calibration/sessions/{sid}/captures",
            json={
                "source_id": "xiaomi",
                "plane_id": "floor",
                "role": "fit",
                "xiaomi_view": {"orientation_confirmed": True},
            },
        )
        assert response.status_code == 200
        scene = response.json()["captures"][-1]
        assert scene["capture_metadata"]["xiaomi_control"]["active_preset"] == 1
        store.correspond(
            sid,
            Correspondences(
                capture_id=scene["id"],
                points={key: _pixel(PHYSICAL[key]) for key in "ABCD"},
            ),
        )
        item["scene_capture_id"] = scene["id"]
        if sequence == 2:
            assert (
                client.patch(path, json=item).json()["detail"]
                == "station_scene_unstable"
            )
    assert (
        client.patch(path, json={**item, "position": [5, 5]}).json()["detail"]
        == "station_outside_floor_surface"
    )
    assert (
        client.patch(path, json={**item, "heading": item["position"]}).status_code
        == 422
    )
    assert (
        client.patch(path, json={**item, "cabinet_distance_cm": -10}).status_code == 422
    )
    assert client.patch(path, json={**item, "id": "missing"}).status_code == 404
    saved = client.patch(path, json=item)
    assert saved.status_code == 200
    station_id = saved.json()["stations"][0]["id"]
    robot_info, robot_image = _evidence(2, source="rider")
    with pytest.raises(CalibrationError, match="station_source_mismatch"):
        store.add_capture(
            sid,
            CaptureRequest(
                source_id="rider", plane_id="cabinet", role="fit", station_id=station_id
            ),
            robot_info,
            robot_image,
        )
    for fields in (
        {"source_id": "rider", "plane_id": "floor", "station_id": station_id},
        {"source_id": "xiaomi", "plane_id": "cabinet", "station_id": station_id},
        {"source_id": "rider", "plane_id": "cabinet", "xiaomi_view": {}},
    ):
        with pytest.raises(ValueError):
            CaptureRequest.model_validate_json(json.dumps({**fields, "role": "fit"}))
    assert client.delete(path + "/" + station_id).json()["stations"] == []
    assert client.delete(path + "/" + station_id).status_code == 404


def test_heading_correction_preserves_committed_station_evidence(tmp_path, monkeypatch):
    store = RoomCalibrationStore(tmp_path)
    begin = Begin(room_id="salon", template_id=TEMPLATE_ID, rectangle_mode=True)
    sid = store.begin(begin)["id"]
    scene_info, scene_image = _evidence(1, source="xiaomi")
    scene = store.add_capture(
        sid,
        CaptureRequest(
            source_id="xiaomi",
            plane_id="floor",
            role="fit",
            xiaomi_view=XiaomiView(orientation_confirmed=True),
        ),
        scene_info,
        scene_image,
    )["captures"][-1]
    store.correspond(
        sid,
        Correspondences(
            capture_id=scene["id"],
            points={k: _pixel(PHYSICAL[k]) for k in "ABCD"},
        ),
    )
    request = StationRequest(
        source_id="rider",
        scene_capture_id=scene["id"],
        position=_pixel((20, 20)),
        heading=_pixel((40, 20)),
        cabinet_distance_cm=50,
    )
    station_id = store.upsert_station(sid, request)["stations"][0]["id"]
    robot_info, robot_image = _evidence(2, source="rider")
    robot = store.add_capture(
        sid,
        CaptureRequest(
            source_id="rider",
            plane_id="cabinet",
            role="fit",
            station_id=station_id,
        ),
        robot_info,
        robot_image,
    )["captures"][-1]
    store.correspond(
        sid,
        Correspondences(
            capture_id=robot["id"],
            points={
                "CA": (40, 270),
                "CB": (340, 270),
                "CC": (340, 30),
                "CD": (40, 30),
            },
        ),
    )
    store.measure(
        sid,
        Measurements(
            values={
                "AB": 100,
                "AD": 80,
                "cabinet_width": 100,
                "cabinet_height": 80,
            }
        ),
    )

    monkeypatch.setattr(api, "_store", lambda: store)
    monkeypatch.setattr(api, "_operator_only", lambda *_: None)
    monkeypatch.setattr(api, "_allow_mutation", lambda *_: None)
    app = FastAPI()
    app.include_router(api.router)
    client = TestClient(app)

    def path(session_id):
        return f"/room-calibration/sessions/{session_id}/stations/{station_id}/heading-correction"

    body = {
        "base_profile_id": "missing",
        "scene_capture_id": scene["id"],
        "scene_image_sha256": scene["image_sha256"],
        "expected_heading": list(request.heading),
        "heading": list(_pixel((20, 40))),
        "reason": "Operator corrected the direction on the same recorded frame.",
    }
    assert (
        client.patch(path(sid), json=body).json()["detail"]
        == "station_heading_clone_required"
    )
    store.solve(sid, validate=True)
    committed = store.commit(sid)
    base = store.get_profile(committed["profile_id"])
    body["base_profile_id"] = base["id"]
    assert client.patch(path(sid), json=body).json()["detail"] == "session_committed"
    new = store.begin(begin)
    other = store.begin(begin)
    store.correspond(
        other["id"],
        Correspondences(
            capture_id=scene["id"],
            points={
                **{k: _pixel(PHYSICAL[k]) for k in "ABCD"},
                "E": _pixel(PHYSICAL["E"]),
            },
        ),
    )
    assert (
        client.patch(path(other["id"]), json=body).json()["detail"]
        == "station_heading_evidence_changed"
    )
    for fields, detail in [
        ({"base_profile_id": "missing"}, "profile_revision_conflict"),
        ({"scene_image_sha256": "0" * 64}, "station_heading_evidence_changed"),
        ({"expected_heading": list(_pixel((30, 20)))}, "station_heading_conflict"),
        ({"heading": list(request.position)}, "station_heading_not_resolved"),
        ({"heading": [5, 5]}, "station_outside_floor_surface"),
        ({"position": list(_pixel((25, 20)))}, "invalid_room_calibration_request"),
        ({"reason": "  "}, "invalid_room_calibration_request"),
    ]:
        assert (
            client.patch(path(new["id"]), json={**body, **fields}).json()["detail"]
            == detail
        )
    assert store.get_session(new["id"]) == new
    with pytest.raises(CalibrationError, match="station_in_use"):
        store.upsert_station(
            new["id"],
            request.model_copy(
                update={
                    "id": station_id,
                    "heading": _pixel((20, 40)),
                }
            ),
        )
    response = client.patch(path(new["id"]), json=body)
    assert response.status_code == 200
    corrected = response.json()
    assert corrected["state"] == "draft"
    assert corrected["revision"] == new["revision"] + 1
    assert corrected["captures"] == committed["captures"]
    station = corrected["stations"][0]
    assert station["position"] == list(request.position)
    assert station["position_cm"] == pytest.approx((20, 20))
    assert station["heading_cm"] == pytest.approx((20, 40))
    assert station["heading_deg"] == pytest.approx(90)
    assert station["scene_image_sha256"] == scene["image_sha256"]
    assert corrected["station_heading_corrections"] == [
        {
            "station_id": station_id,
            "source_id": "rider",
            "base_profile_id": base["id"],
            "scene_capture_id": scene["id"],
            "scene_image_sha256": scene["image_sha256"],
            "previous_heading": body["expected_heading"],
            "heading": body["heading"],
            "reason": body["reason"],
            "corrected_at": corrected["updated_at"],
            "session_id": new["id"],
            "session_revision": corrected["revision"],
        }
    ]
    assert (
        client.patch(path(new["id"]), json=body).json()["detail"]
        == "station_heading_conflict"
    )
    with pytest.raises(CalibrationError, match="validation_required"):
        store.commit(new["id"])
    store.solve(new["id"], validate=True)
    profile = store.get_profile(store.commit(new["id"])["profile_id"])
    assert profile["revision"] == 2
    assert profile["previous_profile_id"] == base["id"]
    assert (
        profile["station_heading_corrections"]
        == corrected["station_heading_corrections"]
    )
    assert profile["stations"][0]["heading_deg"] == pytest.approx(90)
    assert store.get_profile(base["id"]) == base
    assert store.get_session(sid) == committed
    assert store.image(sid, scene["id"]) == scene_image
    assert store.image(new["id"], scene["id"]) == scene_image
    assert store.image(new["id"], robot["id"]) == robot_image
    assert (
        store.begin(begin)["station_heading_corrections"]
        == profile["station_heading_corrections"]
    )
    assert (
        client.patch(path(other["id"]), json=body).json()["detail"]
        == "profile_revision_conflict"
    )


def test_xiaomi_reported_state_qualifies_legacy_pair_conservatively():
    first, _ = _evidence(1, source="xiaomi")
    second, _ = _evidence(2, source="xiaomi")
    assert _same_configuration(first, second)
    for capture in (first, second):
        capture["capture_metadata"]["xiaomi_control"] = {
            "status": "reported",
            "camera_on": True,
            "patrol": False,
            "human_tracking": False,
            "active_preset": 2,
        }
    assert _same_configuration(first, second)
    second["capture_metadata"]["xiaomi_control"]["active_preset"] = 3
    assert not _same_configuration(first, second)
    second["capture_metadata"]["xiaomi_control"]["active_preset"] = 2
    second["capture_metadata"]["xiaomi_control"]["human_tracking"] = True
    assert not _same_configuration(first, second)


def test_rectangle_cabinet_seam_checks_height_and_both_edges(tmp_path):
    store = RoomCalibrationStore(tmp_path)
    sid = store.begin(
        Begin(room_id="salon", template_id=TEMPLATE_ID, rectangle_mode=True)
    )["id"]
    store.measure(
        sid,
        Measurements(
            values={
                "cabinet_width": 100.0,
                "cabinet_height": 80.0,
                "cabinet_seam_height": 40.0,
            }
        ),
    )
    info, image = _evidence(1)
    capture = store.add_capture(
        sid,
        CaptureRequest(source_id="rider", plane_id="cabinet", role="fit"),
        info,
        image,
    )["captures"][-1]
    points = {
        "CA": (40, 270),
        "CB": (340, 270),
        "CC": (340, 30),
        "CD": (40, 30),
        "CE": (38, 150),
        "CF": (342, 150),
    }

    def solve(marked):
        store.correspond(sid, Correspondences(capture_id=capture["id"], points=marked))
        return store.solve(sid, validate=True)["results"][0]

    valid = solve(points)
    assert valid["status"] == "validated"
    assert valid["natural_error_cm"] == pytest.approx(2 / 3)
    assert (
        solve({key: points[key] for key in ("CA", "CB", "CC", "CD")})["status"]
        == "calibrated"
    )
    for changed in ({"CE": (70, 150)}, {"CF": (340, 180)}):
        bad = solve({**points, **changed})
        assert bad["status"] == "invalid"
        assert bad["reason"] == "natural_error_exceeded"
        assert bad["natural_error_cm"] == pytest.approx(10.0)


def test_right_door_reuses_cabinet_height_and_shared_seam(tmp_path):
    store = RoomCalibrationStore(tmp_path)
    sid = store.begin(
        Begin(room_id="salon", template_id=TEMPLATE_ID, rectangle_mode=True)
    )["id"]
    store.measure(
        sid,
        Measurements(
            values={
                "cabinet_width": 62,
                "cabinet_height": 72,
                "cabinet_door_width": 42.5,
                "cabinet_seam_height": 54,
            }
        ),
    )
    info, image = _evidence(1)
    capture_id = store.add_capture(
        sid,
        CaptureRequest(source_id="rider", plane_id="cabinet", role="fit"),
        info,
        image,
    )["captures"][-1]["id"]
    points = {
        "CA": (40, 260),
        "CB": (125, 260),
        "CC": (125, 116),
        "CD": (40, 116),
        "CE": (40, 152),
    }
    store.correspond(
        sid,
        Correspondences(
            capture_id=capture_id, points=points, cabinet_region="right_door"
        ),
    )
    session = store.solve(sid, validate=True)
    result = session["results"][0]
    assert result["status"] == "validated"
    assert result["natural_error_cm"] == pytest.approx(0, abs=1e-8)
    assert result["natural_check_count"] == 1
    assert session["geometry"]["planes"]["cabinet"]["points"]["CC"] == [62, 72]
    assert session["geometry"]["planes"]["cabinet"]["right_door"]["points"]["CC"] == [
        104.5,
        72,
    ]
    store.correspond(
        sid, Correspondences(capture_id=capture_id, points={**points, "CE": (40, 176)})
    )
    assert (
        store.solve(sid, validate=True)["results"][0]["reason"]
        == "natural_error_exceeded"
    )


def test_delete_drafts_and_captures_preserves_shared_evidence(tmp_path, monkeypatch):
    store = RoomCalibrationStore(tmp_path)
    monkeypatch.setattr(api, "_store", lambda: store)
    monkeypatch.setattr(api, "_operator_only", lambda *_: None)
    mutation_actions = []
    monkeypatch.setattr(api, "_allow_mutation", mutation_actions.append)
    app = FastAPI()
    app.include_router(api.router)
    client = TestClient(app)
    legacy = _start(store)
    switched = store.measure(legacy, Measurements(rectangle_mode=True))
    assert switched["rectangle_mode"] and switched["measurements"] == FLOOR
    fit = _rectangle_capture(store, legacy, 1, "fit")
    fit_info, _ = _evidence(1)
    check = _rectangle_capture(store, legacy, 2, "check", tape_length=40.0, shift=10)
    store.solve(legacy, validate=True)
    store.commit(legacy)
    path = "/room-calibration/sessions/" + legacy
    assert client.delete(path).status_code == 409
    assert client.delete(path + "/captures/" + check).status_code == 409
    draft = store.begin(
        Begin(room_id="salon", template_id=TEMPLATE_ID, rectangle_mode=True)
    )["id"]
    draft_path = "/room-calibration/sessions/" + draft
    removed = client.delete(draft_path + "/captures/" + fit)
    assert removed.status_code == 200 and len(removed.json()["captures"]) == 1
    assert store.image(legacy, fit)
    assert (tmp_path / "images" / fit_info["frame_ref"]["sha256"]).exists()
    unique = _rectangle_capture(store, draft, 3, "fit", shift=20)
    unique_info, _ = _evidence(3)
    deleted = client.delete(draft_path + "/captures/" + unique)
    assert deleted.status_code == 200 and deleted.json()["state"] == "draft"
    assert not (tmp_path / "images" / unique_info["frame_ref"]["sha256"]).exists()
    assert client.delete(draft_path).json() == {"deleted": draft}
    assert client.get(draft_path).status_code == 404
    assert store.image(legacy, check)
    assert (
        "room_calibration_delete_session" in mutation_actions
        and "room_calibration_delete_capture" in mutation_actions
    )


def test_optional_tape_on_single_capture_and_rectangle_cabinet(tmp_path):
    store = RoomCalibrationStore(tmp_path)
    sid = store.begin(
        Begin(room_id="salon", template_id=TEMPLATE_ID, rectangle_mode=True)
    )["id"]
    store.measure(
        sid,
        Measurements(
            values={
                "AB": 100.0,
                "AD": 80.0,
                "cabinet_width": 100.0,
                "cabinet_height": 80.0,
            }
        ),
    )
    check = _rectangle_capture(store, sid, 1, "fit", tape_length=40.0)
    solved = store.solve(sid, validate=True)
    assert solved["state"] == "validated" and len(solved["results"]) == 1
    assert solved["results"][0]["capture_id"] == check
    assert solved["results"][0]["validation_kind"] == "rectangle_tape"
    info, image = _evidence(2)
    cabinet = store.add_capture(
        sid,
        CaptureRequest(source_id="rider", plane_id="cabinet", role="fit"),
        info,
        image,
    )["captures"][-1]
    points = {
        "CA": (40.0, 270.0),
        "CB": (340.0, 270.0),
        "CC": (340.0, 30.0),
        "CD": (40.0, 30.0),
    }
    store.correspond(sid, Correspondences(capture_id=cabinet["id"], points=points))
    checked = store.solve(sid, validate=True)["results"][-1]
    assert (
        checked["status"] == "calibrated"
        and checked["validation_kind"] == "rectangle_dimensions"
    )
    assert checked["tape_error_cm"] is None and not checked["independent_check"]
    bad_marker = Tape(start=(20.0, 100.0), end=(140.0, 100.0), length_cm=40.0)
    store.correspond(
        sid, Correspondences(capture_id=cabinet["id"], points=points, tape=bad_marker)
    )
    bad = store.solve(sid, validate=True)["results"][-1]
    assert bad["status"] == "invalid" and bad["reason"] == "tape_outside_fit_surface"


def test_failed_capture_state_write_removes_only_new_image(tmp_path, monkeypatch):
    store = RoomCalibrationStore(tmp_path)
    session_id = _start(store)
    other_id = store.begin(Begin(room_id="other", template_id=TEMPLATE_ID))["id"]
    request = CaptureRequest(source_id="rider", plane_id="floor", role="fit")
    existing_info, existing_image = _evidence(1)
    store.add_capture(other_id, request, existing_info, existing_image)
    previous = (tmp_path / "state.json").read_bytes()
    monkeypatch.setattr(calibration, "MAX_STATE_BYTES", len(previous))
    info, image = _evidence(2)
    with pytest.raises(CalibrationError, match="calibration_storage_limit"):
        store.add_capture(session_id, request, info, image)
    assert not (tmp_path / "images" / info["frame_ref"]["sha256"]).exists()
    with pytest.raises(CalibrationError, match="calibration_storage_limit"):
        store.add_capture(session_id, request, existing_info, existing_image)
    assert (tmp_path / "images" / existing_info["frame_ref"]["sha256"]).exists()
    assert (tmp_path / "state.json").read_bytes() == previous
