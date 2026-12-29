"""W1 HTTP acceptance over deterministic frames, without physical devices."""

import re
from concurrent.futures import ThreadPoolExecutor
from threading import BoundedSemaphore, Event

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from venom_module_vision import live, pipeline
from venom_module_vision.api import routes
from venom_module_vision.frames import encoded, scene
from venom_module_vision.sources import SOURCES

ROOT = "/api/vision/v1"
ANALYZE = ROOT + "/analyze"
LIVE = ROOT + "/live"
STATES = ROOT + "/object-states"
VIEW = ROOT + "/view"
TOKEN = {"X-Vision-Automation": "b" * 32}
VIEW_KEY = {"X-Vision-View": "a" * 32}
BASE = {"source_id": "usb", "session_id": "w1", "profile": "demo"}


@pytest.fixture
def client(monkeypatch, tmp_path):
    app = FastAPI()
    monkeypatch.setattr(
        routes,
        "pipeline",
        routes.Pipeline(device="cpu", object_memory=True, memory_readback=True),
    )
    monkeypatch.setattr(routes, "profiles", routes.LiveProfiles(tmp_path / "live.json"))
    monkeypatch.setattr(live, "_views", {})
    monkeypatch.setattr(live, "_readings", {})
    monkeypatch.setattr(routes, "_last_frame", {})
    monkeypatch.delenv("VISION_AUTOMATION_TOKEN", raising=False)
    app.include_router(routes.router)
    with TestClient(app) as c:
        yield c


def packet(seq, **changes):
    return BASE | {"sequence": seq, "captured_ms": 100 * seq} | changes


def diagnostics(response):
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    return response.json()["diagnostics"]


def read(client, key, headers=None):
    return client.post(STATES, headers={"X-Vision-Memory": key} | (headers or {}))


def state(data, label="red"):
    return next(row for row in data["object_states"] if row["label"] == label)


def image_pair():
    rgb = scene(SOURCES["usb"], 1).rgb
    dropout = rgb.copy()
    # Muting red makes this region invisible to the demo detector while
    # preserving grayscale texture for the existing motion tracker.
    dropout[66:142, 80:134] = (112, 65, 41)
    return encoded(rgb), encoded(dropout)


def test_api_default_enables_bounded_memory():
    info = routes.pipeline.status()["object_memory"]
    assert info == {
        "enabled": True,
        "readback": True,
        "fresh_ms": 1000,
        "expire_ms": 10000,
        "max_objects": 128,
        "max_sessions": 24,
        "idle_seconds": 60,
    }


def test_real_demo_dropout_stale_no_frame_and_recovery(client, monkeypatch):
    clock = [50.0]
    monkeypatch.setattr(pipeline, "monotonic", lambda: clock[0])
    original, dropout = image_pair()

    first = state(diagnostics(client.post(ANALYZE, json=packet(1, rgb=original))))
    response = client.post(ANALYZE, json=packet(2, rgb=dropout))
    missing = diagnostics(response)
    key = missing["object_memory_key"]
    assert re.fullmatch("[0-9a-f]{32}", key)
    assert all(obj["label"] != "red" for obj in response.json()["objects"])
    last = state(missing)
    assert last["status"] == "unobserved"
    assert last["last_seen_ms"] == first["last_seen_ms"] == 100
    assert last["bbox"] == first["bbox"]

    clock[0] += 0.01
    snapshot = read(client, key)
    assert (
        snapshot.status_code == 200 and snapshot.headers["cache-control"] == "no-store"
    )
    assert state(snapshot.json())["reason"] == "no_frame"
    assert snapshot.json()["captured_ms"] == 200

    recovered = diagnostics(client.post(ANALYZE, json=packet(3, rgb=original)))
    assert recovered["object_memory_key"] == key
    assert state(recovered)["instance_id"] == first["instance_id"]
    assert state(recovered)["reason"] == "tracker_recovered"
    stale = client.post(ANALYZE, json=packet(3, rgb=original))
    assert stale.status_code == 409

    clock[0] += 1.01
    aged = read(client, key).json()
    assert state(aged)["status"] == "uncertain" and state(aged)["reason"] == "stale"
    assert state(aged)["last_seen_ms"] == 300
    clock[0] += 10
    assert state(read(client, key).json())["status"] == "unknown"
    clock[0] += 60
    assert read(client, key).status_code == 404


def fake_hog(monkeypatch):
    infer = routes.pipeline.engine.analyze

    def detect(rgb, profile):
        return {**infer(rgb, "demo"), "quality": {"state": "ok"}}

    monkeypatch.setattr(routes.pipeline.engine, "analyze", detect)


def test_live_channels_preview_authorization_and_profile_reset(client, monkeypatch):
    fake_hog(monkeypatch)
    monkeypatch.setenv("VISION_AUTOMATION_TOKEN", "b" * 32)
    original, _ = image_pair()
    body = packet(1, profile="hog", rgb=original)

    offline = diagnostics(client.post(ANALYZE, json=body))
    panel = diagnostics(client.post(LIVE, json=body, headers=VIEW_KEY))
    trusted = diagnostics(client.post(LIVE, json=body, headers=TOKEN | VIEW_KEY))
    keys = [row["object_memory_key"] for row in (offline, panel, trusted)]
    assert len(set(keys)) == 3
    assert len({state(row)["instance_id"] for row in (offline, panel, trusted)}) == 3
    assert read(client, keys[0]).is_success and read(client, keys[1]).is_success
    assert read(client, keys[2]).status_code == 404
    assert read(client, keys[2], TOKEN).is_success
    assert read(client, keys[1], TOKEN).status_code == 404
    assert read(client, keys[2], {"X-Vision-Automation": "x" * 32}).status_code == 403
    shared = diagnostics(client.post(VIEW, headers=VIEW_KEY))
    assert "object_memory_key" not in shared and "object_states" not in shared
    assert all(key not in client.get(ROOT + "/status").text for key in keys)

    panel2 = diagnostics(
        client.post(LIVE, json=packet(2, profile="hog", rgb=original), headers=VIEW_KEY)
    )
    shared = diagnostics(client.post(VIEW, headers=VIEW_KEY))
    assert "object_memory_key" not in shared
    assert shared["object_states"] == panel2["object_states"]
    profile = ROOT + "/live-profile"
    assert client.put(profile, json={"source": "usb", "profile": "raw"}).is_success
    with monkeypatch.context() as context:
        context.setattr(routes.pipeline.engine, "analyze", lambda *_: pytest.fail())
        raw = diagnostics(
            client.post(LIVE, json=packet(3, profile="hog", rgb=original))
        )
        assert "object_states" not in raw and "object_memory_key" not in raw
    assert read(client, keys[1]).status_code == 404
    assert read(client, keys[2], TOKEN).is_success
    assert client.put(profile, json={"source": "usb", "profile": "inherit"}).is_success
    reset = diagnostics(client.post(LIVE, json=packet(4, profile="hog", rgb=original)))
    assert reset["object_memory_key"] != keys[1]
    # The tracker can have its own discontinuity; the next confirmed observation
    # in the restored profile must belong to a fresh W1 epoch.
    restored = diagnostics(
        client.post(LIVE, json=packet(5, profile="hog", rgb=original))
    )
    assert state(restored)["epoch"] != state(panel2)["epoch"]


def test_readback_eviction_validation_and_capture_clock_boundary(client, monkeypatch):
    clock = [1.0]
    monkeypatch.setattr(pipeline, "monotonic", lambda: clock[0])
    monkeypatch.setattr(pipeline, "MAX_SESSIONS", 2)
    first = diagnostics(client.post(ANALYZE, json=packet(1, captured_ms=2**53 - 1)))[
        "object_memory_key"
    ]
    clock[0] += 10.01
    assert state(read(client, first).json())["status"] == "unknown"
    second = diagnostics(client.post(ANALYZE, json=packet(1, session_id="second")))[
        "object_memory_key"
    ]
    third = diagnostics(client.post(ANALYZE, json=packet(1, source_id="xiaomi")))[
        "object_memory_key"
    ]
    assert len({first, second, third}) == 3
    assert read(client, first).status_code == 404
    assert read(client, second).json()["session_id"] == "second"
    assert read(client, third).json()["source_id"] == "xiaomi"
    assert read(client, "sensitive_value").status_code == 422
    assert "sensitive_value" not in read(client, "sensitive_value").text
    assert read(client, "f" * 32).status_code == 404
    assert routes.pipeline.memory_snapshot("ą" * 32) is None
    monkeypatch.setattr(routes, "_slots", BoundedSemaphore(1))
    monkeypatch.setattr(routes, "_memory_slots", BoundedSemaphore(1))
    with routes._slots:
        assert read(client, second).is_success
    with routes._memory_slots:
        busy = read(client, second)
        assert busy.status_code == 429 and busy.json()["detail"] == "memory_busy"
        assert client.post(ANALYZE, json=packet(2, session_id="second")).is_success
    assert read(client, second).is_success


def test_poor_quality_live_frame_does_not_confirm_or_change_rules(client, monkeypatch):
    monkeypatch.setenv("VISION_AUTOMATION_TOKEN", "b" * 32)
    original, _ = image_pair()
    infer = routes.pipeline.engine.analyze
    exposures = iter(("ok", "low_light", "ok"))

    def detect(rgb, profile):
        return {**infer(rgb, "demo"), "quality": {"state": next(exposures)}}

    monkeypatch.setattr(routes.pipeline.engine, "analyze", detect)
    first, poor, fresh = (
        client.post(LIVE, json=packet(seq, profile="hog", rgb=original), headers=TOKEN)
        for seq in (1, 2, 3)
    )
    old = state(diagnostics(first))
    bad = state(diagnostics(poor))
    new = state(diagnostics(fresh))
    assert bad["status"] == "uncertain" and bad["reason"] == "poor_quality"
    assert bad["last_seen_ms"] == old["last_seen_ms"] == 100
    assert len(poor.json()["objects"]) == len(first.json()["objects"])
    assert new["last_seen_ms"] == 300 and new["instance_id"] != old["instance_id"]
    assert live.reading("vision.usb", "vision.objects")[0] == len(
        fresh.json()["objects"]
    )


def test_readback_during_inference_uses_last_committed_frame(client, monkeypatch):
    first = diagnostics(client.post(ANALYZE, json=packet(1)))
    key = first["object_memory_key"]
    infer = routes.pipeline.engine.analyze
    entered, finish = Event(), Event()

    def blocked(*args):
        entered.set()
        assert finish.wait(timeout=10)
        return infer(*args)

    monkeypatch.setattr(routes.pipeline.engine, "analyze", blocked)
    monkeypatch.setattr(routes, "_slots", BoundedSemaphore(1))
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = pool.submit(client.post, ANALYZE, json=packet(2))
        try:
            assert entered.wait(timeout=3)
            snapshot = pool.submit(read, client, key).result(timeout=3)
            assert snapshot.status_code == 200 and snapshot.json()["sequence"] == 1
            assert snapshot.json()["captured_ms"] == 100
            assert state(snapshot.json())["last_seen_ms"] == 100
            assert not pending.done()
        finally:
            finish.set()
        second = diagnostics(pending.result(timeout=3))
    assert second["object_memory_key"] == key
    assert read(client, key).json()["sequence"] == 2


def test_readback_preserves_quality_uncertainty_until_stale(client, monkeypatch):
    clock = [1.0]
    monkeypatch.setattr(pipeline, "monotonic", lambda: clock[0])
    infer = routes.pipeline.engine.analyze
    exposures = iter(("ok", "low_light"))

    def detect(rgb, profile):
        return {**infer(rgb, "demo"), "quality": {"state": next(exposures)}}

    monkeypatch.setattr(routes.pipeline.engine, "analyze", detect)
    original, _ = image_pair()
    diagnostics(client.post(ANALYZE, json=packet(1, rgb=original)))
    poor = diagnostics(client.post(ANALYZE, json=packet(2, rgb=original)))
    key = poor["object_memory_key"]
    clock[0] += 0.001
    assert state(read(client, key).json())["reason"] == "poor_quality"
    clock[0] += 1
    assert state(read(client, key).json())["reason"] == "stale"
    clock[0] += 10
    assert state(read(client, key).json())["reason"] == "expired"
