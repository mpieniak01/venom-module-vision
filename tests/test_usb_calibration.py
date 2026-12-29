"""Exercise the bounded optical/station workflow with synthetic observations only."""

import json
import time

import cv2
import numpy as np
import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from venom_module_vision.api import usb_calibration as api
from venom_module_vision.calibration import Camera
from venom_module_vision.usb_calibration import (
    GuidedOptical,
    StationRequest,
    board_pdf,
    common_support,
    read_optical,
    station_candidate,
)
from venom_module_vision.usb_ir import Pair
from venom_module_vision.usb_provider import BridgeError, UsbProvider


def board_pair(i, x=0, y=0, z=0.5):
    board = np.kron(
        (np.indices((7, 8)).sum(axis=0) % 2) * 255, np.ones((60, 60))
    ).astype(np.uint8)
    pixels = np.float32([[0, 0], [479, 0], [479, 419], [0, 419]])
    plane = np.float32([[-4, -3.5, 0], [4, -3.5, 0], [4, 3.5, 0], [-4, 3.5, 0]]) * 0.022
    lens = Camera(fx=520, fy=520, cx=320, cy=240, width=640, height=480)
    rotation = np.random.default_rng(i).uniform(-0.15, 0.15, 3)
    images = []
    for offset in (0, -0.03):
        target = cv2.projectPoints(
            plane, rotation, np.array([x + offset, y, z]), lens.K, lens.D
        )[0]
        matrix = cv2.getPerspectiveTransform(pixels, target)
        images.append(cv2.warpPerspective(board, matrix, (640, 480), borderValue=150))
    return Pair(
        cv2.cvtColor(images[0], cv2.COLOR_GRAY2RGB),
        images[1],
        i * 100,
        i * 100 + 10,
        "synthetic",
        (640, 480),
        (640, 480),
    )


@pytest.fixture(scope="module")
def calibrated(tmp_path_factory):
    folder = tmp_path_factory.mktemp("optical")
    guided = GuidedOptical()
    session = "a" * 32
    assert guided.begin(session, 22)["fit_poses"] == 0
    with pytest.raises(ValueError, match="not_enough"):
        guided.solve(session)
    first = board_pair(1)
    assert guided.add(session, first)["quality"]["code"] == "accepted"
    with pytest.raises(ValueError, match="fresh"):
        guided.add(session, first)
    duplicate = Pair(
        first.rgb, first.ir, 210, 220, first.device, first.rgb_size, first.ir_size
    )
    assert guided.add(session, duplicate)["quality"]["code"] == "duplicate"
    blur = board_pair(99)
    blur = Pair(
        cv2.GaussianBlur(blur.rgb, (41, 41), 15),
        cv2.GaussianBlur(blur.ir, (41, 41), 15),
        blur.color_ms,
        blur.ir_ms,
        blur.device,
        blur.rgb_size,
        blur.ir_size,
    )
    assert guided.add(session, blur)["quality"]["code"] != "accepted"
    for i, (x, y) in enumerate(
        [(x, y) for x in (-0.15, 0, 0.15) for y in (-0.11, 0, 0.11)]
        + [(-0.08, 0.055), (0.08, -0.055), (0.12, 0.065)],
        start=3,
    ):
        guided.add(session, board_pair(i, x, y, 0.45 + 0.01 * (i % 3)))
    state = guided.solve(session)
    assert state["fit_poses"] >= 10 and state["coverage_ready"]
    assert state["rms_px"] < 1 and not guided.board.samples
    with pytest.raises(ValueError, match="three_independent"):
        guided.save(session, folder)
    for i, (x, y, distance) in enumerate(
        [(0.015, 0.018, 0.6), (-0.04, -0.03, 0.7), (0.05, 0.04, 0.82)], start=40
    ):
        guided.check(
            session,
            board_pair(i, x, y, distance),
            float(np.linalg.norm([x, y, distance])),
        )
    key = guided.save(session, folder)
    assert guided.save(session, folder) == key
    profile = read_optical(folder, key)
    assert len(profile.checks) == 3
    assert profile.alignment.rig.translation_m[0] == pytest.approx(-0.03, abs=0.003)
    support = common_support(profile.alignment, profile.rgb_size, profile.ir_size)
    assert 0.5 < support["fraction"] <= 1 and len(support["polygon"]) >= 3
    guided.end(session)
    assert guided.status()["session_id"] is None
    return folder, profile


def test_board_and_profile_roundtrip(calibrated):
    folder, profile = calibrated
    assert board_pdf(22).startswith(b"%PDF")
    with pytest.raises(ValueError, match="squares"):
        board_pdf(24)
    assert read_optical(folder, profile.profile_id).digest == profile.digest
    with pytest.raises(ValueError, match="invalid_usb_profile_id"):
        read_optical(folder, "../bad")


def survey_for(profile):
    camera = profile.alignment.rig.first
    points = np.float64(
        [
            [-0.5, -0.2, 2],
            [0.4, -0.25, 2.2],
            [-0.1, 0.5, 2.1],
            [0.4, 0.3, 3],
            [-0.6, 0.4, 2.8],
            [0.15, -0.4, 3.1],
            [-0.15, 0.12, 3.2],
            [0.3, 0.58, 2.7],
            [-0.4, -0.5, 2.7],
        ]
    )
    translation = np.float64([0.03, -0.02, 0.1])
    pixels = cv2.projectPoints(points, np.zeros(3), translation, camera.K, camera.D)[
        0
    ].reshape(-1, 2)
    survey = [
        {"world_m": point.tolist(), "pixel": pixel.tolist()}
        for point, pixel in zip(points, pixels, strict=True)
    ]
    data = {
        "profile_id": profile.profile_id,
        "station_id": "usb",
        "frame_id": "room",
        "frame_revision": "one",
        "fit": survey[:6],
        "check": survey[6:],
        "reference_pose": {
            "frame": "room",
            "position_m": (-translation).tolist(),
            "orientation": [0, 0, 0, 1],
        },
    }
    return data, survey, translation


def test_station_survey_independent_errors(calibrated):
    _, profile = calibrated
    data, survey, translation = survey_for(profile)
    candidate = station_candidate(
        profile, StationRequest.model_validate_json(json.dumps(data))
    )
    assert candidate["qualification"] == "candidate"
    assert candidate["pose"]["position_m"] == pytest.approx(-translation, abs=1e-5)
    assert candidate["pose"]["orientation"] == pytest.approx([0, 0, 0, 1], abs=1e-5)
    data["reference_pose"]["position_m"] = [0.5, 0.5, 0.5]
    assert (
        station_candidate(
            profile, StationRequest.model_validate_json(json.dumps(data))
        )["qualification"]
        == "rejected"
    )
    data["check"][0] = survey[0]
    with pytest.raises(ValueError, match="survey_geometry"):
        station_candidate(profile, StationRequest.model_validate_json(json.dumps(data)))


def test_api_auth_invalidation_and_freshness(calibrated, monkeypatch, tmp_path):
    folder, profile = calibrated
    (tmp_path / f"{profile.profile_id}.json").write_bytes(
        (folder / f"{profile.profile_id}.json").read_bytes()
    )
    manager = UsbProvider()
    monkeypatch.setattr(api, "provider", manager)
    monkeypatch.setattr(api, "_folder", lambda: tmp_path)
    monkeypatch.setattr(api, "optical", GuidedOptical())
    app = FastAPI()
    app.include_router(api.router)
    route = "/usb-rgb-ir/calibration"

    def forbidden(*args):
        raise HTTPException(403)

    monkeypatch.setattr(api, "_operator", forbidden)
    with TestClient(app) as client:
        assert client.get(route + "/profiles").status_code == 403
        monkeypatch.setattr(api, "_operator", lambda *args: None)
        assert len(client.get(route + "/profiles").json()["profiles"]) == 1
        assert client.get(route + "/profiles/" + profile.profile_id).status_code == 200
        assert (
            client.post(route + "/begin", json={"session_id": "b" * 32}).status_code
            == 409
        )
        assert (
            client.post(
                route + "/begin", json={"session_id": "b" * 32, "square_mm": 4}
            ).status_code
            == 422
        )
        assert (
            client.post(
                route + "/invalidate", json={"profile_id": profile.profile_id}
            ).status_code
            == 200
        )
        assert client.get(route + "/profiles").json()["profiles"] == []
        assert client.get(route + "/profiles/" + profile.profile_id).status_code == 422
    manager.state = {"state": "running", "session_id": "a" * 32}
    manager.latest = (time.monotonic() - 3, board_pair(2))
    with pytest.raises(BridgeError, match="fresh_usb_pair"):
        manager.latest_pair("a" * 32)


def test_operator_trial_and_station_candidate(calibrated, monkeypatch, tmp_path):
    _, profile = calibrated
    manager = UsbProvider()
    session = "b" * 32
    manager.state = {"state": "running", "session_id": session}
    trial = GuidedOptical()
    app = FastAPI()
    app.include_router(api.router)
    monkeypatch.setattr(api, "provider", manager)
    monkeypatch.setattr(api, "optical", trial)
    monkeypatch.setattr(api, "_folder", lambda: tmp_path)
    monkeypatch.setattr(api, "_operator", lambda *args: None)
    root = "/usb-rgb-ir/calibration"
    with TestClient(app) as client:

        def send(action, **extra):
            response = client.post(
                root + "/" + action, json={"session_id": session, **extra}
            )
            assert response.status_code == 200, response.text
            return response.json()

        frame = board_pair(1)
        manager.latest = (time.monotonic(), frame)
        assert client.get(root + "/board").status_code == 200
        assert send("begin", square_mm=22)["fit_poses"] == 0
        assert send("sample")["fit_poses"] == 1
        assert (
            client.post(root + "/solve", json={"session_id": session}).status_code
            == 422
        )
        # The stored profile comes from the independent synthetic fit and checks,
        # including the valid saved raw sizes.
        file = tmp_path / (profile.profile_id + ".json")
        file.write_text(profile.model_dump_json())
        aligned = send("align", profile_id=profile.profile_id)
        assert aligned["alignment_id"] == profile.profile_id
        assert aligned["common_support"]["fraction"] > 0
        assert send("align", profile_id=None)["alignment_id"] is None
        data, _, _ = survey_for(profile)
        response = client.post(root + "/station", json=data)
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["qualification"] == "candidate"
        artifact = tmp_path / "stations" / (result["candidate_id"] + ".json")
        assert json.loads(artifact.read_text())["survey"] == data
        client.post(root + "/invalidate", json={"profile_id": profile.profile_id})
        assert (
            client.post(
                root + "/align",
                json={"session_id": session, "profile_id": profile.profile_id},
            ).status_code
            == 422
        )
