import asyncio
import json
import sys
import time
from base64 import b64encode
from contextlib import aclosing
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from venom_module_vision import live
from venom_module_vision.api import routes
from venom_module_vision.environment_depth import EnvironmentObservation
from venom_module_vision.environment_metric import (
    align_depth,
    alignment_reasons,
    readiness,
)
from venom_module_vision.frames import encoded

URL = "/api/vision/v1/live"
VIEW = "/api/vision/v1/view"
KEY = {"X-Vision-View": "a" * 32}
AUTH = {"X-Vision-Automation": "b" * 32}
BODY = {
    "source_id": "usb",
    "session_id": "station",
    "sequence": 1,
    "captured_ms": 1,
    "profile": "hog",
    "rgb": encoded(np.full((180, 320, 3), 110, np.uint8), jpeg=True),
}


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(routes, "profiles", routes.LiveProfiles(tmp_path / "live.json"))
    app = FastAPI()
    monkeypatch.setattr(routes, "pipeline", routes.Pipeline(device="cpu"))
    monkeypatch.setattr(live, "_views", {})
    monkeypatch.setattr(live, "_operator_quest", None)
    monkeypatch.setattr(live, "_quest_public", None)
    monkeypatch.setattr(live, "_quest_sessions", {})
    monkeypatch.setattr(live, "quest_control", live.QuestControl())
    monkeypatch.setattr(live, "_environment_latest", None)
    monkeypatch.setattr(live, "_environment_frozen", None)
    monkeypatch.setattr(routes, "_last_frame", {})
    monkeypatch.setattr(live, "_readings", {})
    monkeypatch.delenv("VISION_AUTOMATION_TOKEN", raising=False)
    app.include_router(routes.router)
    with TestClient(app) as c:
        yield c


def test_live_preferences(client, monkeypatch):
    url = "/api/vision/v1/live-profile"

    def select(source, profile):
        return client.put(url, json={"source": source, "profile": profile})

    for source in ("recording", "other"):
        assert select(source, "raw").status_code == 422
    assert select("default", "inherit").status_code == 422
    assert select("default", "raw").json() == {"default": "raw"}
    assert select("usb", "hog").is_success
    assert client.post(URL, json=BODY).json()["profile"] == "hog"
    assert select("usb", "inherit").json() == {"default": "raw"}
    assert routes.LiveProfiles(routes.profiles.path).snapshot() == {"default": "raw"}
    assert client.post("/api/vision/v1/analyze", json=BODY).json()["profile"] == "hog"
    monkeypatch.setattr(routes.pipeline.engine, "analyze", lambda *_: pytest.fail())
    frame = client.post(URL, json=BODY, headers=KEY).json()
    assert frame["profile"] == "raw" and frame["objects"] == []
    assert frame["diagnostics"]["inference_ms"] == 0
    assert list(frame["images"]) == ["rgb"]
    assert client.post(VIEW, headers=KEY).json()["profile"] == "raw"
    assert client.post(URL, json=BODY).status_code == 409
    assert client.post(URL, json=BODY | {"rgb": None}).status_code == 422
    monkeypatch.setattr(routes.pipeline.engine, "catalog", list)
    assert select("usb", "scene").status_code == 422


def test_passive_sources(client, monkeypatch):
    status = "/api/vision/v1/status"
    assert client.post("/api/vision/v1/analyze", json=BODY).is_success
    assert client.get(status).json()["recent_sources"] == []
    assert client.post(URL, headers=KEY, json=BODY).is_success
    response = client.get(status)
    assert response.headers["cache-control"] == "no-store"
    assert response.json()["recent_sources"] == ["usb"]
    assert KEY["X-Vision-View"] not in response.text
    monkeypatch.setattr(routes, "monotonic", lambda: routes._last_frame["usb"] + 16)
    assert client.get(status).json()["recent_sources"] == []


def test_operator_camera_previews(client, monkeypatch):
    from fastapi import HTTPException

    url = "/api/vision/v1/camera-previews"
    monkeypatch.setattr(routes, "_operator_view", lambda *_: None)
    monkeypatch.setattr(routes.usb_provider, "preview_key", lambda: None)
    assert client.get(url).json() == {"frames": []}
    quest = BODY | {"source_id": "quest"}
    assert client.post(URL, json=quest, headers=KEY).is_success
    assert client.get(url).json() == {"frames": []}
    assert client.post(URL, json=quest | {"sequence": 2, "captured_ms": 2}).is_success
    assert client.get(url).json()["frames"][0]["source_id"] == "quest"
    monkeypatch.setattr(
        routes.usb_provider, "preview_key", lambda: KEY["X-Vision-View"]
    )
    assert client.post(
        URL, json=BODY | {"source_id": "rgbd", "session_id": "camera"}, headers=KEY
    ).is_success
    assert {frame["source_id"] for frame in client.get(url).json()["frames"]} == {
        "rgbd",
        "quest",
    }
    monkeypatch.setattr(routes.usb_provider, "preview_key", lambda: None)
    monkeypatch.setattr(
        live, "monotonic", lambda: live._operator_quest[1] + live.VIEW_TTL + 1
    )
    assert client.get(url).json() == {"frames": []}

    def deny(*_):
        raise HTTPException(403)

    monkeypatch.setattr(routes, "_operator_view", deny)
    assert client.get(url).status_code == 403


def test_quest_environment_depth_scope_epoch_and_stop(client, monkeypatch):
    root = "/api/vision/v1"
    url = root + "/quest/environment-observation"
    monkeypatch.setattr(routes, "_operator_view", lambda *_: None)
    monkeypatch.setattr(routes.usb_provider, "preview_key", lambda: None)
    item = {
        "version": 1,
        "source_id": "quest",
        "session_id": "environment-one",
        "scope": "operator",
        "sequence": 1,
        "tracking_epoch": "epoch-one",
        "depth": {
            "timestamp": {
                "ns": "9007199254740993",
                "clock_domain": "quest",
                "kind": "sample",
            },
            "valid": True,
            "width": 2,
            "height": 2,
            "encoding": "float32-le-meters",
            "data_base64": "AACAPwAAAEAAAAAAAABAQA==",
        },
    }

    def frame():
        return client.get(root + "/camera-previews").json()["frames"][0]

    def send(**changes):
        return client.post(url, json=item | changes)

    assert send(scope="private").status_code == 422
    assert client.post(url, json=item, headers=AUTH).status_code == 403
    assert client.put(
        root + "/live-profile", json={"source": "quest", "profile": "raw"}
    ).is_success
    previous = BODY | {
        "source_id": "quest",
        "session_id": "previous-rgb",
        "rgb": encoded(np.full((640, 640, 3), 110, np.uint8), jpeg=True),
    }
    assert client.post(
        root + "/quest/live",
        headers={
            "X-Vision-Quest-Scope": "operator",
            "X-Vision-Quest-Profile": "rgb_640",
        },
        json=previous,
    ).is_success
    assert client.get(root + "/quest/status").json()["streaming"]
    assert send().is_success
    result = frame()
    assert result["images"].keys() == {"environment_depth"}
    assert result["depth_kind"] == "none"
    assert result["objects"] == []
    meta = result["environment_observation"]
    assert meta["map_status"] == "unqualified"
    assert meta["depth"]["timestamp"]["ns"] == item["depth"]["timestamp"]["ns"]
    assert meta["depth"]["valid_fraction"] == 0.75
    assert "data_base64" not in meta["depth"]
    assert result["captured_ms"] is None
    assert not live._readings
    status = client.get(root + "/quest/status").json()
    assert status["reason"] == "depth_only" and not status["streaming"]
    assert client.get(root + "/quest/preview.mjpg").status_code == 404
    assert send().status_code == 409
    invalid = item["depth"] | {"data_base64": "AAAA"}
    assert send(sequence=2, depth=invalid).status_code == 422

    # Position is from a distinct predicted clock; it must not establish a map.
    pose = {
        "valid": True,
        "timestamp": {"ns": "1", "clock_domain": "predicted", "kind": "predicted"},
        "frame_id": "tracking",
        "position_m": [0.0, 0.0, 0.0],
        "orientation_xyzw": [0.0, 0.0, 0.0, 1.0],
    }
    assert send(sequence=2, pose=pose).is_success
    assert frame()["environment_observation"]["map_status"] == "unqualified"
    assert frame()["environment_observation"]["depth"]["fresh"] is False
    assert frame()["images"] == {}
    invalid_depth = item["depth"] | {"valid": False, "data_base64": None}
    assert send(sequence=3, tracking_epoch="epoch-two", depth=invalid_depth).is_success
    assert frame()["images"] == {}
    assert "pose" not in frame()["environment_observation"]
    assert send(sequence=4).status_code == 409

    # An environment session supersedes the old one; a delayed STOP for the old
    # session cannot erase the new session or revive its prior RGB.
    assert send(session_id="environment-two").is_success
    stop = {key: item[key] for key in ("version", "source_id", "session_id", "scope")}
    assert client.post(root + "/quest/environment-stop", json=stop).is_success
    assert frame()["session_id"] == "environment-two"
    assert client.post(
        root + "/quest/environment-stop", json=stop | {"session_id": "environment-two"}
    ).is_success
    assert client.get(root + "/camera-previews").json() == {"frames": []}
    assert send(session_id="environment-two", sequence=2).status_code == 409


def test_quest_environment_reference_is_volatile_and_unqualified(client, monkeypatch):
    root = "/api/vision/v1/quest/environment-"
    monkeypatch.setattr(routes, "_operator_view", lambda *_: None)
    lens = {"fx": 50.0, "fy": 50.0, "cx": 31.0, "cy": 31.0, "frame_id": "depth"}
    depth = np.full((64, 64), 1.5, dtype="<f4")
    depth[0, 0] = np.nan
    item = {
        "version": 1,
        "source_id": "quest",
        "session_id": "measure-one",
        "scope": "operator",
        "sequence": 1,
        "tracking_epoch": "epoch-one",
        "depth": {
            "timestamp": {"clock_domain": "depth-clock", "kind": "unknown"},
            "valid": True,
            "width": 64,
            "height": 64,
            "frame_id": "depth",
            "calibration": lens,
            "encoding": "float32-le-meters",
            "data_base64": b64encode(depth.tobytes()).decode(),
            "geometry": {
                "depth_kind": "axial_z_m",
                "projection_source": "meta_depth_view_projection",
                "tracking_frame_id": "tracking",
                "position_m": [0.0, 0.0, 0.0],
                "orientation_xyzw": [0.0, 0.0, 0.0, 1.0],
                "view_projection_row_major": [1.0] * 16,
            },
        },
    }
    selection = {
        "session_id": item["session_id"],
        "tracking_epoch": item["tracking_epoch"],
    }
    empty = item | {
        "session_id": "empty-depth",
        "depth": item["depth"]
        | {
            "data_base64": b64encode(np.zeros_like(depth).tobytes()).decode(),
        },
    }
    assert client.post(root + "observation", json=empty).is_success
    empty_readiness = client.get(root + "readiness").json()
    assert not empty_readiness["native_reference_available"]
    assert "depth_unavailable" in empty_readiness["native_reasons"]
    assert not empty_readiness["reference_measurement_available"]

    assert routes._environment_read_slots.acquire(blocking=False)
    assert routes._environment_read_slots.acquire(blocking=False)
    try:
        assert client.post(root + "observation", json=item).status_code == 429
    finally:
        routes._environment_read_slots.release()
        routes._environment_read_slots.release()
    assert client.post(root + "observation", json=item).is_success
    readiness = client.get(root + "readiness").json()
    assert (
        readiness["geometry"] == "pending" and readiness["native_reference_available"]
    )
    assert not readiness["registered_reference_available"]
    assert client.post(root + "reference", json=selection).status_code == 409
    frozen = client.post(root + "reference", json=selection | {"mode": "native"}).json()
    assert frozen["mode"] == "native" and frozen["width"] == 64
    measurement = {
        "reference_id": frozen["reference_id"],
        "geometry_sha256": frozen["geometry_sha256"],
        "calibration": {
            "calibration_id": "fixture",
            "source_id": "quest",
            "width": 64,
            "height": 64,
            "calibration": {
                "intrinsics": {k: v for k, v in lens.items() if k != "frame_id"},
                "depth_aligned": True,
            },
        },
        "reference": {"reference_m": 1.6, "roi": [0, 0, 64, 64]},
    }
    result = client.post(root + "measure", json=measurement)
    assert result.is_success, result.text
    report = result.json()
    assert report["physical_qualification"] == "unverified"
    assert report["zero_pixels"] == 1 and report["mae_m"] == pytest.approx(0.1)
    assert report["rgb_sha256"] is None and report["native_depth_sha256"]
    assert client.get(root + "readiness").json()["map"] == "unqualified"
    assert (
        client.post(root + "measure", json=measurement, headers=AUTH).status_code == 403
    )
    assert client.post(
        root + "observation", json=item | {"sequence": 2, "tracking_epoch": "epoch-two"}
    ).is_success
    assert client.post(root + "measure", json=measurement).status_code == 409
    assert client.post(
        root + "stop",
        json={k: item[k] for k in ("version", "source_id", "session_id", "scope")},
    ).is_success
    assert client.get(root + "readiness").json()["reasons"] == ["sample_unavailable"]


def test_quest_environment_registered_zbuffer_is_not_physical_qualification():
    stamp = {
        "ns": "1000000000",
        "clock_domain": "common",
        "kind": "sample",
        "uncertainty_ns": "1000",
    }
    depth = np.array([[2.0, 1.0], [3.0, np.nan]], dtype="<f4")
    payload = {
        "version": 1,
        "source_id": "quest",
        "session_id": "synthetic",
        "scope": "operator",
        "sequence": 1,
        "tracking_epoch": "epoch",
        "rgb": {
            "timestamp": stamp,
            "valid": True,
            "width": 64,
            "height": 64,
            "frame_id": "rgb",
            "jpeg_base64": encoded(np.zeros((64, 64, 3), dtype=np.uint8), jpeg=True),
            "calibration": {
                "frame_id": "rgb",
                "fx": 10.0,
                "fy": 10.0,
                "cx": 31.0,
                "cy": 31.0,
            },
        },
        "depth": {
            "timestamp": stamp,
            "valid": True,
            "width": 2,
            "height": 2,
            "frame_id": "depth",
            "data_base64": b64encode(depth.tobytes()).decode(),
            "encoding": "float32-le-meters",
            "calibration": {
                "frame_id": "depth",
                "fx": 100.0,
                "fy": 100.0,
                "cx": 0.0,
                "cy": 0.0,
            },
        },
        "geometry": {
            "camera_model": "undistorted_pinhole_axial_z",
            "convention": "optical_to_optical_xyzw",
            "clock_domain": "common",
            "rgb_frame_id": "rgb",
            "depth_frame_id": "depth",
            "depth_to_rgb": {
                "translation_m": [0.0, 0.0, 0.0],
                "orientation_xyzw": [0.0, 0.0, 0.0, 1.0],
            },
        },
    }
    item = EnvironmentObservation.model_validate_json(json.dumps(payload))
    registered = align_depth(item, set()).depth
    assert registered[31, 31] == 1000 and np.count_nonzero(registered) == 1
    status = readiness(item, set(), native_preview_available=True)
    assert status["geometry"] == "ready" and status["map"] == "unqualified"
    assert status["qualification"] == "unverified"
    payload["depth"]["timestamp"] = stamp | {"uncertainty_ns": "40000000"}
    item = EnvironmentObservation.model_validate_json(json.dumps(payload))
    assert alignment_reasons(item, set()) == ["measurement_time_skew"]


def test_live_contract(client, monkeypatch):
    for changes in ({"rgb": None}, {"profile": "demo"}, {"source_id": "recording"}):
        assert client.post(URL, json=BODY | changes).status_code == 422
    assert client.post(URL, headers=AUTH, json=BODY).status_code == 403
    assert (
        client.post(URL, headers={"X-Vision-View": "invalid"}, json=BODY).status_code
        == 422
    )
    monkeypatch.setattr(routes.pipeline.engine, "catalog", list)
    response = client.post(URL, json=BODY | {"profile": "auto"})
    assert response.status_code == 200 and response.json()["profile"] == "hog"
    assert response.json()["origin"] == "upload"
    assert client.post(URL, json=BODY).status_code == 409
    assert client.post(VIEW, headers=KEY).status_code == 404
    assert not live.automation_sources() and not live._readings


def test_paired_view_expiry(client, monkeypatch):
    monkeypatch.setattr(live, "MAX_VIEWS", 1)
    monkeypatch.setattr(live, "VIEW_TTL", 0.15)
    for i, headers in enumerate([KEY, KEY, {"X-Vision-View": "c" * 32}], start=1):
        assert client.post(
            URL, json=BODY | {"sequence": i, "captured_ms": i}, headers=headers
        ).is_success
        res = client.post(VIEW, headers=headers)
        assert (
            res.json()["sequence"] == i and res.headers["cache-control"] == "no-store"
        )
    assert client.post(VIEW, headers=KEY).status_code == 404
    time.sleep(0.2)
    assert client.post(VIEW, headers=headers).status_code == 404
    assert not live._views


@pytest.mark.parametrize("source", ["loona", "rider"])
def test_blind_frames_invalidate_rules_and_need_new_confirmation(
    client, monkeypatch, source
):
    monkeypatch.setenv("VISION_AUTOMATION_TOKEN", "b" * 32)
    signal = "vision." + source

    def send(seq, value):
        body = BODY | {
            "sequence": seq,
            "captured_ms": seq,
            "source_id": source,
            "rgb": encoded(
                value
                if isinstance(value, np.ndarray)
                else np.full((180, 320, 3), value, np.uint8),
                jpeg=True,
            ),
        }
        response = client.post(URL, headers=AUTH, json=body)
        assert response.is_success
        return response.json()["quality"]["state"]

    send(1, 110)
    send(2, 110)
    assert live.reading(signal, "vision.objects")[0] == 0
    assert send(3, 0) == "too_dark"
    assert live.reading(signal, "vision.objects") is None
    assert send(4, 255) == "overexposed"
    send(5, 110)
    assert live.reading(signal, "vision.person") is None
    send(6, 110)
    assert live.reading(signal, "vision.person")[0] is False
    partial = np.zeros((180, 320, 3), np.uint8)
    partial[:, :80] = 90
    assert send(7, partial) == "low_light"
    assert send(8, partial) == "low_light"
    assert live.reading(signal, "vision.person") is None


def test_only_authenticated_samples_feed_rules(client, monkeypatch):
    monkeypatch.setenv("VISION_AUTOMATION_TOKEN", "b" * 32)
    assert "vision.usb" in live.automation_sources()
    assert (
        client.post(
            URL, headers={"X-Vision-Automation": "x" * 32}, json=BODY
        ).status_code
        == 403
    )
    assert client.post(URL, json=BODY).is_success
    assert client.post(
        URL.replace("/live", "/analyze"), headers=AUTH, json=BODY
    ).is_success
    assert not live._readings
    assert client.post(URL, headers=AUTH, json=BODY).is_success
    assert not live.reading("vision.usb", "vision.person")
    assert client.post(
        URL, headers=AUTH, json=BODY | {"sequence": 2, "captured_ms": 2}
    ).is_success
    assert live.reading("vision.usb", "vision.person")[0] is False
    result = {
        "source_id": "usb",
        "session_id": "station",
        "objects": [{"label": "person", "motion": "moving", "score": 0.94}],
    }
    for seq in [3, 4, 4]:
        live.observe(result | {"sequence": seq})
    assert live.reading("vision.usb", "vision.person")[0] is True
    assert live.reading("vision.usb", "vision.motion")[0] is True
    assert live.reading("vision.usb", "vision.objects")[0] == 1
    monkeypatch.setattr(live, "VIEW_TTL", 0)
    assert live.reading("vision.usb", "vision.person") is None


def test_stable_object_signals_require_continuous_semantic_frames(client, monkeypatch):
    monkeypatch.setenv("VISION_AUTOMATION_TOKEN", "b" * 32)
    clock = [0.0]
    monkeypatch.setattr(live, "monotonic", lambda: clock[0])
    objects = [
        {"label": "television receiver", "motion": "new", "score": 0.9},
        {"label": "chair", "motion": "new", "score": 0.59},
    ]

    def send(seq, session="a", profile="segformer"):
        live.observe(
            {
                "source_id": "xiaomi",
                "session_id": session,
                "sequence": seq,
                "objects": objects,
                "profile": profile,
            }
        )

    def read(name):
        row = live.reading("vision.xiaomi", "vision." + name)
        return row[0] if row else None

    send(1)
    send(3)
    assert read("television") is None
    send(4)
    assert read("television") is True
    assert read("chair") is False
    assert read("motion") is None
    assert read("objects") == 1
    previous = live.reading("vision.xiaomi", "vision.television")
    objects.clear()
    send(5)
    assert live.reading("vision.xiaomi", "vision.television") == previous
    send(6)
    assert read("television") is False
    send(7, "b")
    assert read("television") is None
    clock[0] += 3
    send(8, "b")
    assert read("television") is None
    send(9, "b", "hog")
    send(10, "b", "hog")
    assert read("television") is None
    assert read("person") is False


def test_unconfirmed_changes_never_extend_ttl(client, monkeypatch):
    monkeypatch.setenv("VISION_AUTOMATION_TOKEN", "b" * 32)
    clock = [0.0]
    monkeypatch.setattr(live, "monotonic", lambda: clock[0])

    def sample(seq, present):
        obj = {"label": "chair", "score": 0.8, "motion": "still"}
        live.observe(
            {
                "source_id": "usb",
                "session_id": "one",
                "sequence": seq,
                "profile": "segformer",
                "objects": [obj] if present else [],
            }
        )
        return live.reading("vision.usb", "vision.chair")

    assert sample(1, False) is None
    baseline = sample(2, False)
    assert baseline[0] is False
    clock[0] = 1.5
    assert sample(3, True) == baseline
    clock[0] = 2.6
    assert sample(4, False) is None
    assert sample(5, False)[0] is False
    assert sample(7, False) is None


@pytest.mark.parametrize("owner", ["unknown", "local", "venom"])
def test_rider_preview_has_one_owner(client, monkeypatch, owner):
    from types import SimpleNamespace

    client.app.state.rider = SimpleNamespace(preview_owner=lambda: owner)
    if owner != "venom":
        monkeypatch.setattr(routes.pipeline.engine, "analyze", lambda *_: pytest.fail())
    frame = client.post(URL, json=BODY | {"source_id": "rider"}).json()
    assert frame["profile"] == ("hog" if owner == "venom" else "raw")
    assert frame["analysis_location"] == owner


def test_extended_signals_keep_legacy_exact_match(client, monkeypatch):
    monkeypatch.setenv("VISION_AUTOMATION_TOKEN", "b" * 32)
    result = {
        "source_id": "usb",
        "session_id": "taxonomy-test",
        "sequence": 1,
        "profile": "segformer",
        "objects": [
            {"label": "armchair", "motion": "static", "score": 0.9},
            {"label": "microwave", "motion": "static", "score": 0.9},
            {"label": "seat", "motion": "static", "score": 0.9},
        ],
    }
    live.observe(result)
    live.observe({**result, "sequence": 2})
    assert live.reading("vision.usb", "vision.chair")[0] is False
    assert live.reading("vision.usb", "vision.microwave")[0] is True
    assert live.reading("vision.usb", "vision.furniture") is None
    assert live.reading("vision.usb", "vision.floor") is None
    assert live.signal_labels()["vision.microwave"]["pl"] == "Kuchenka mikrofalowa"


def test_public_taxonomy(client):
    data = client.get("/api/vision/v1/taxonomy").json()
    classes = data["model_classes"]["ade20k"]
    assert [item["class_id"] for item in classes] == list(range(150))
    assert {item["category_id"] for item in classes} <= {
        item["category_id"] for item in data["categories"]
    }


QUEST = "/api/vision/v1/quest"


def quest_headers(scope, profile="rgb_640", **extras):
    return {"X-Vision-Quest-Scope": scope, "X-Vision-Quest-Profile": profile, **extras}


@pytest.fixture
def quest(client, monkeypatch):
    from fastapi import HTTPException

    def operator(request, response):
        if request.headers.get("origin") != "https://venom.test":
            raise HTTPException(403)

    monkeypatch.setattr(routes, "_operator_view", operator)
    monkeypatch.setattr(routes.usb_provider, "preview_key", lambda: None)
    client.put(
        "/api/vision/v1/live-profile", json={"source": "quest", "profile": "raw"}
    )
    return BODY | {
        "source_id": "quest",
        "rgb": encoded(np.full((640, 640, 3), 110, np.uint8), jpeg=True),
    }


def test_quest_local_and_private_scope(client, quest, monkeypatch):
    origin = {"Origin": "https://venom.test"}
    cap = client.get(QUEST + "/capabilities").json()
    assert cap["version"] == 1 and "rgb_1280" in cap["profiles"]
    assert client.post(QUEST + "/live", json=quest).status_code == 422
    assert client.get(QUEST + "/status").status_code == 403
    from starlette.websockets import WebSocketDisconnect

    with pytest.raises(WebSocketDisconnect), client.websocket_connect(QUEST + "/ws"):
        pass
    monkeypatch.setattr(
        routes, "decorate", lambda *a: pytest.fail("private decoration")
    )
    local = client.post(
        QUEST + "/live", headers=quest_headers("local", **origin), json=quest
    )
    assert local.is_success and local.json()["quest_scope"] == "local"
    assert "object_memory_key" not in local.json()["diagnostics"]
    assert (
        client.post(
            URL, json=quest | {"sequence": 2, "captured_ms": 2}, headers=origin
        ).status_code
        == 409
    )
    private = quest | {"session_id": "private"}
    headers = quest_headers("private", **KEY, **origin)
    assert (
        client.post(
            QUEST + "/live", json=private, headers=quest_headers("private")
        ).status_code
        == 422
    )
    assert client.post(QUEST + "/live", json=private, headers=headers).is_success
    assert client.post(VIEW, headers=KEY).json()["session_id"] == "private"
    assert client.get(QUEST + "/status", headers=origin).json()["reason"] == "unknown"
    assert client.get("/api/vision/v1/camera-previews", headers=origin).json() == {
        "frames": []
    }
    assert "quest" not in client.get("/api/vision/v1/status").json()["recent_sources"]
    assert client.get(QUEST + "/preview.mjpg", headers=origin).status_code == 404
    stop = {"session_id": "private", "scope": "private"}
    wrong = {"X-Vision-View": "f" * 32}
    assert client.post(QUEST + "/stop", headers=wrong, json=stop).status_code == 403
    assert client.post(QUEST + "/stop", headers=KEY, json=stop).is_success
    assert client.post(VIEW, headers=KEY).status_code == 404
    assert (
        client.post(
            QUEST + "/live",
            json=private | {"sequence": 2, "captured_ms": 2},
            headers=headers,
        ).status_code
        == 409
    )


def test_quest_operator_preview_and_stop(client, quest):
    origin = {"Origin": "https://venom.test"}
    headers = quest_headers("operator", **origin)
    assert (
        client.post(
            QUEST + "/live", headers=quest_headers("operator"), json=quest
        ).status_code
        == 403
    )
    assert (
        client.post(QUEST + "/live", headers=headers | KEY, json=quest).status_code
        == 422
    )
    with client.websocket_connect(QUEST + "/ws", headers=origin) as ws:
        assert ws.receive_json()["reason"] == "unknown"
        result = client.post(QUEST + "/live", headers=headers, json=quest)
        assert result.is_success, result.text[:500]
        state = client.get(QUEST + "/status", headers=origin).json()
        assert state["streaming"] and state["available"] and state["enabled"]
        state = ws.receive_json()
        if state["reason"] == "starting":
            state = ws.receive_json()
        assert state["reason"] == "live"
        assert (
            client.get("/api/vision/v1/camera-previews", headers=origin).json()[
                "frames"
            ][0]["quest_scope"]
            == "operator"
        )
        assert client.get(QUEST + "/preview.mjpg").status_code == 403

        async def first_image():
            async with aclosing(routes._quest_preview(quest["session_id"])) as stream:
                return await anext(stream)

        assert b"Content-Type: image/jpeg" in asyncio.run(first_image())
        payload = {"session_id": quest["session_id"], "scope": "operator"}
        assert client.post(QUEST + "/stop", json=payload).status_code == 403
        assert client.post(QUEST + "/stop", headers=origin, json=payload).is_success
        assert ws.receive_json()["reason"] == "stopped"
    assert client.get(QUEST + "/status", headers=origin).json()["streaming"] is False
    assert client.get(QUEST + "/preview.mjpg", headers=origin).status_code == 404
    assert client.get("/api/vision/v1/camera-previews", headers=origin).json() == {
        "frames": []
    }
    assert (
        client.post(
            QUEST + "/live",
            headers=headers,
            json=quest | {"sequence": 2, "captured_ms": 2},
        ).status_code
        == 409
    )


def test_quest_profiles_and_late_frame(client, quest):
    from venom_module_vision.sources import Packet

    wrong_size = client.post(
        QUEST + "/live", headers=quest_headers("local", "rgb_1280"), json=quest
    )
    assert (
        wrong_size.status_code == 422
        and wrong_size.json()["detail"] == "quest_profile_size_mismatch"
    )
    wrong_pair = client.post(
        QUEST + "/live",
        headers=quest_headers("local", "stereo_640"),
        json=quest | {"session_id": "pair"},
    )
    assert (
        wrong_pair.status_code == 422
        and wrong_pair.json()["detail"] == "quest_profile_stream_mismatch"
    )
    full = quest | {
        "session_id": "full",
        "rgb": encoded(np.full((1280, 1280, 3), 110, np.uint8), jpeg=True),
    }
    response = client.post(
        QUEST + "/live", headers=quest_headers("local", "rgb_1280"), json=full
    )
    assert (
        response.is_success
        and response.json()["width"] == response.json()["height"] == 1280
    )
    packet = Packet.model_validate(quest | {"session_id": "pending"})
    value = live.begin_quest(packet, "operator", "rgb_640", None)
    live.stop_quest(packet.session_id, "operator", None)
    live.finish_quest(value, {"session_id": packet.session_id, "sequence": 1})
    assert live.operator_quest() is None


def test_quest_expired_and_rejected_legacy_result(client, quest, monkeypatch):
    origin = {"Origin": "https://venom.test"}
    assert client.post(
        QUEST + "/live", headers=quest_headers("operator", **origin), json=quest
    ).is_success
    now = live._quest_public[1]
    monkeypatch.setattr(live, "monotonic", lambda: now + live.VIEW_TTL + 1)
    state = client.get(QUEST + "/status", headers=origin).json()
    assert state["reason"] == "frame_expired" and not state["streaming"]
    assert state["available"] is None and state["enabled"] is None
    live.stop_quest(quest["session_id"], "operator", None)
    live.share_operator_quest({"session_id": quest["session_id"], "sequence": 2})
    assert live.operator_quest() is None
    assert live.quest_status()["reason"] == "stopped"


def test_quest_operator_can_switch_capture_profile(client, quest):
    origin = {"Origin": "https://venom.test"}
    selection = {"session_id": quest["session_id"], "profile": "stereo_1280"}
    assert client.put(QUEST + "/profile", json=selection).status_code == 403
    assert (
        client.put(QUEST + "/profile", json=selection, headers=origin).status_code
        == 409
    )
    headers = quest_headers(
        "operator", **origin, **{"X-Vision-Quest-Profile-Control": "1"}
    )
    assert client.post(QUEST + "/live", headers=headers, json=quest).is_success
    assert not client.get(QUEST + "/status", headers=origin).json()["profile_control"]
    # Opt-in during RGB capture cannot authorize opening a second camera.
    assert (
        client.put(QUEST + "/profile", json=selection, headers=origin).status_code
        == 409
    )

    lens = {
        "width": 1280,
        "height": 1280,
        "intrinsics": [1000, 1000, 640, 640, 0],
        "rotation": [0, 0, 0, 1],
        "translation": [0, 0, 0],
    }
    stereo = quest | {
        "session_id": "stereo",
        "right": quest["rgb"],
        "camera2": {"left": lens, "right": lens | {"translation": [0.06, 0, 0]}},
        "timestamps": {"right": 1},
    }
    headers = quest_headers(
        "operator", "stereo_640", **origin, **{"X-Vision-Quest-Profile-Control": "1"}
    )
    response = client.post(QUEST + "/live", headers=headers, json=stereo)
    assert response.is_success, response.text[:500]
    selection["session_id"] = stereo["session_id"]
    state = client.put(QUEST + "/profile", json=selection, headers=origin).json()
    assert state["profile"] == "stereo_640"
    assert state["requested_profile"] == "stereo_1280" and state["profile_control"]
    result = client.post(
        QUEST + "/live",
        headers=headers,
        json=stereo | {"sequence": 2, "captured_ms": 2, "timestamps": {"right": 2}},
    ).json()
    assert result["quest_requested_profile"] == "stereo_1280"
    replacement = stereo | {"session_id": "replacement"}
    assert client.post(QUEST + "/live", headers=headers, json=replacement).is_success
    assert (
        client.get(QUEST + "/status", headers=origin).json()["requested_profile"]
        is None
    )
    assert (
        client.put(QUEST + "/profile", json=selection, headers=origin).status_code
        == 409
    )


def test_quest_pending_upload_does_not_hold_analysis_slot(client, quest, monkeypatch):
    import httpx

    packet = routes._packet

    async def run():
        entered, release = asyncio.Event(), asyncio.Event()

        async def delayed(request):
            if request.headers.get("x-vision-quest-scope") == "local":
                entered.set()
                await release.wait()
            return await packet(request)

        monkeypatch.setattr(routes, "_packet", delayed)
        origin = {"Origin": "https://venom.test"}
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=client.app), base_url="http://test"
        ) as requests:
            upload = asyncio.create_task(
                requests.post(
                    QUEST + "/live", json=quest, headers=quest_headers("local")
                )
            )
            try:
                await asyncio.wait_for(entered.wait(), 2)
                result = await requests.post(
                    QUEST + "/live",
                    json=quest | {"session_id": "operator"},
                    headers=quest_headers("operator", **origin),
                )
                assert result.is_success, result.text[:200]
            finally:
                release.set()
                assert (await upload).is_success

    asyncio.run(run())


def test_invalid_operator_quest_does_not_replace_valid_session(client, quest):
    origin = {"Origin": "https://venom.test"}
    headers = quest_headers("operator", **origin)
    assert client.post(QUEST + "/live", json=quest, headers=headers).is_success
    wrong = client.post(
        QUEST + "/live",
        json=quest | {"session_id": "invalid"},
        headers=quest_headers("operator", "rgb_1280", **origin),
    )
    assert wrong.status_code == 422
    assert live.operator_quest()["session_id"] == quest["session_id"]
    assert client.post(
        QUEST + "/live", json=quest | {"sequence": 2, "captured_ms": 2}, headers=headers
    ).is_success
    assert client.post(
        QUEST + "/live", json=quest | {"session_id": "replacement"}, headers=headers
    ).is_success
    assert live.operator_quest()["session_id"] == "replacement"
    assert (
        client.post(
            QUEST + "/live",
            json=quest | {"sequence": 3, "captured_ms": 3},
            headers=headers,
        ).status_code
        == 409
    )


def test_quest_stop_tombstones_have_separate_scope_budgets(client, quest, monkeypatch):
    monkeypatch.setattr(live, "MAX_QUEST_SESSIONS", 6)
    for scope, headers in (("local", {}), ("private", KEY)):
        for i in range(2):
            assert client.post(
                QUEST + "/stop",
                headers=headers,
                json={"session_id": f"{scope}-{i}", "scope": scope},
            ).is_success
        assert (
            client.post(
                QUEST + "/stop",
                headers=headers,
                json={"session_id": f"{scope}-extra", "scope": scope},
            ).status_code
            == 429
        )
    assert (
        client.post(
            QUEST + "/live",
            json=quest | {"session_id": "local-0"},
            headers=quest_headers("local"),
        ).status_code
        == 409
    )
    origin = {"Origin": "https://venom.test"}
    assert client.post(
        QUEST + "/live", json=quest, headers=quest_headers("operator", **origin)
    ).is_success
    assert client.post(
        QUEST + "/stop",
        headers=origin,
        json={"session_id": quest["session_id"], "scope": "operator"},
    ).is_success
    now = live.monotonic()
    monkeypatch.setattr(live, "monotonic", lambda: now + live.QUEST_SESSION_TTL + 1)
    assert client.post(
        QUEST + "/stop", json={"session_id": "local-extra", "scope": "local"}
    ).is_success


@pytest.fixture
def quest_policy(monkeypatch):
    guard = Mock()
    monkeypatch.setitem(
        sys.modules,
        "venom_core.core.module_data_policy",
        SimpleNamespace(ensure_module_mutation_allowed=guard),
    )
    return guard


def test_quest_remote_sensor_grant_and_ack(client, monkeypatch, quest_policy):
    from venom_module_vision import quest_control

    root = "/api/vision/v1/quest"
    monkeypatch.setattr(routes, "_operator_view", lambda *_: None)
    clock = [100.0]
    monkeypatch.setattr(quest_control, "monotonic", lambda: clock[0])
    off = {"rgb": False, "depth": False, "pose": False}
    depth = off | {"depth": True}
    grant = {
        "device_id": "consent-1",
        "actual": off,
        "state": "starting",
        "initial": depth,
    }

    def poll(**change):
        return client.post(root + "/control/poll", json=grant | change)

    def update(mode, revision):
        return client.put(
            root + "/control", json=mode | {"expected_revision": revision}
        )

    assert update(depth, 1).status_code == 409
    initial = poll().json()
    assert initial["desired"] == depth and initial["revision"] == 1
    assert initial["capabilities"] == depth
    assert poll(device_id="different").status_code == 409
    active = poll(
        actual=depth, state="active", revision=1, session_id="capture-1"
    ).json()
    assert active["state"] == "active" and active["applied_revision"] == 1
    assert update(off | {"rgb": True}, 1).status_code == 409

    observation = {
        "version": 1,
        "source_id": "quest",
        "session_id": "capture-1",
        "scope": "operator",
        "sequence": 1,
        "tracking_epoch": "epoch",
        "control_id": "consent-1",
        "control_revision": 1,
        "depth": {
            "timestamp": {"ns": "1", "clock_domain": "quest", "kind": "sample"},
            "valid": True,
            "width": 2,
            "height": 2,
            "encoding": "float32-le-meters",
            "data_base64": "AACAPwAAAEAAAAAAAABAQA==",
        },
    }
    assert client.post(root + "/environment-observation", json=observation).is_success
    assert live.operator_quest() is not None
    quest_policy.reset_mock()
    quest_policy.side_effect = PermissionError
    pending = update(off, 1).json()
    quest_policy.assert_not_called()
    quest_policy.side_effect = None
    assert pending["state"] == "stopping" and pending["actual"] == depth
    assert pending["revision"] == 2 and pending["applied_revision"] == 1
    assert live.operator_quest() is None
    assert (
        client.post(
            root + "/environment-observation", json=observation | {"sequence": 2}
        ).status_code
        == 409
    )
    assert update(depth, 1).status_code == 409

    stopped = poll(actual=off, state="idle", revision=2).json()
    assert stopped["state"] == "idle" and stopped["applied_revision"] == 2
    assert stopped["can_control"]
    assert client.get(root + "/status").json()["control"] == stopped
    for error, status in ((PermissionError, 403), (OSError, 503), (ImportError, 503)):
        quest_policy.side_effect = error
        assert update(depth, 2).status_code == status
        quest_policy.assert_called_with(
            module_id="vision", operation_name="quest_sensor_control"
        )
        assert client.get(root + "/control").json() == stopped
    quest_policy.side_effect = None
    assert update(depth, 2).json()["state"] == "starting"

    clock[0] += 11
    expired = client.get(root + "/control").json()
    assert expired["available"] is None and expired["actual"] is None
    assert not expired["can_control"] and expired["desired"] == off
    assert poll(revision=3).status_code == 409
    fresh = poll(device_id="new-consent").json()
    assert fresh["can_control"]
    revoked = poll(device_id="new-consent", authorized=False, state="revoked").json()
    assert not revoked["can_control"] and revoked["state"] == "idle"
    assert update(depth, 1).status_code == 409
    assert poll(device_id="new-consent").status_code == 409


def test_quest_unconfirmed_stop_expires_even_with_ongoing_polls(
    client, monkeypatch, quest_policy
):
    from venom_module_vision import quest_control

    root = "/api/vision/v1/quest"
    monkeypatch.setattr(routes, "_operator_view", lambda *_: None)
    clock = [100.0]
    monkeypatch.setattr(quest_control, "monotonic", lambda: clock[0])
    off = {"rgb": False, "depth": False, "pose": False}
    rgb = off | {"rgb": True}
    grant = {
        "device_id": "consent-timeout",
        "actual": rgb,
        "state": "active",
        "initial": rgb,
    }
    assert client.post(root + "/control/poll", json=grant).is_success
    assert client.post(root + "/control/poll", json=grant | {"revision": 1}).is_success
    pending = client.put(root + "/control", json=off | {"expected_revision": 1}).json()
    assert pending["state"] == "stopping"
    for _ in range(2):
        clock[0] += 5
        row = client.post(root + "/control/poll", json=grant | {"revision": 2})
        assert row.json()["state"] == "stopping"
    clock[0] += 3
    expired = client.get(root + "/control").json()
    assert expired["state"] == "error" and expired["reason"] == "quest_control_timeout"
    assert not expired["can_control"] and expired["desired"] == off
    assert (
        client.post(root + "/control/poll", json=grant | {"revision": 2}).status_code
        == 409
    )
