import time

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from venom_module_vision import live
from venom_module_vision.api import routes
from venom_module_vision.frames import encoded

URL = "/api/vision/v1/live"
VIEW = "/api/vision/v1/view"
KEY = {"X-Vision-View": "a" * 32}
AUTH = {"X-Vision-Automation": "b" * 32}
BODY = dict(
    source_id="usb",
    session_id="station",
    sequence=1,
    captured_ms=1,
    profile="hog",
    rgb=encoded(np.full((180, 320, 3), 110, np.uint8), jpeg=True),
)


@pytest.fixture
def client(monkeypatch):
    app = FastAPI()
    monkeypatch.setattr(routes, "pipeline", routes.Pipeline(device="cpu"))
    monkeypatch.setattr(live, "_views", {})
    monkeypatch.setattr(live, "_readings", {})
    monkeypatch.delenv("VISION_AUTOMATION_TOKEN", raising=False)
    app.include_router(routes.router)
    with TestClient(app) as c:
        yield c


def test_live_contract(client, monkeypatch):
    for changes in ({"rgb": None}, {"profile": "demo"}, {"source_id": "recording"}):
        assert client.post(URL, json=BODY | changes).status_code == 422
    assert client.post(URL, headers=AUTH, json=BODY).status_code == 403
    assert (
        client.post(URL, headers={"X-Vision-View": "invalid"}, json=BODY).status_code
        == 422
    )
    monkeypatch.setattr(routes.pipeline.engine, "catalog", lambda: [])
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
            URL, json=BODY | dict(sequence=i, captured_ms=i), headers=headers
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
        body = BODY | dict(
            sequence=seq,
            captured_ms=seq,
            source_id=source,
            rgb=encoded(
                value
                if isinstance(value, np.ndarray)
                else np.full((180, 320, 3), value, np.uint8),
                jpeg=True,
            ),
        )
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
        URL, headers=AUTH, json=BODY | dict(sequence=2, captured_ms=2)
    ).is_success
    assert live.reading("vision.usb", "vision.person")[0] is False
    result = dict(
        source_id="usb",
        session_id="station",
        objects=[dict(label="person", motion="moving", score=0.94)],
    )
    for seq in [3, 4, 4]:
        live.observe(result | dict(sequence=seq))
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
        dict(label="television receiver", motion="new", score=0.9),
        dict(label="chair", motion="new", score=0.59),
    ]

    def send(seq, session="a", profile="segformer"):
        live.observe(
            dict(
                source_id="xiaomi",
                session_id=session,
                sequence=seq,
                objects=objects,
                profile=profile,
            )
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
        obj = dict(label="chair", score=0.8, motion="still")
        live.observe(
            dict(
                source_id="usb",
                session_id="one",
                sequence=seq,
                profile="segformer",
                objects=[obj] if present else [],
            )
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
