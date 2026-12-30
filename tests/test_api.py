from threading import BoundedSemaphore

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from venom_module_vision.api import routes

ROOT = "/api/vision/v1"
URL = ROOT + "/analyze"
BODY = {"source_id": "xiaomi", "session_id": "abc", "sequence": 1, "captured_ms": 0}


@pytest.fixture
def client(monkeypatch):
    app = FastAPI()
    monkeypatch.setattr(routes, "pipeline", routes.Pipeline())
    app.include_router(routes.router)
    with TestClient(app) as session:
        yield session


def test_status_analyze_and_replay(client):
    status = client.get(ROOT + "/status").json()
    assert len(status["sources"]) == 8 and len(status["models"]) == 5
    assert status["mode"] == "offline"
    schema = client.get(ROOT + "/schema").json()
    assert "rgb" in schema["properties"]
    assert schema["additionalProperties"] is False
    response = client.post(URL, json=BODY)
    assert (
        response.status_code == 200 and response.headers["cache-control"] == "no-store"
    )
    assert response.json()["origin"] == "demo"
    assert client.post(URL, json=BODY).status_code == 409
    assert client.post(URL, json={**BODY, "session_id": "another"}).status_code == 200
    assert client.post(URL, json={**BODY, "profile": "unknown"}).status_code == 422


def test_limits_and_redaction(client, monkeypatch):
    assert client.post(URL, content="x").status_code == 415
    for extra in (
        {"rtsp": "hidden_url"},
        {"ir": "hidden_bytes"},
        {"rgb": "hidden_value"},
        {"profile": "hidden_profile"},
    ):
        response = client.post(URL, json={**BODY, **extra})
        assert response.status_code == 422
        assert "hidden" not in response.text
    monkeypatch.setattr(routes, "MAX_BODY", 32)
    assert client.post(URL, json=BODY).status_code == 413


def test_overload_and_recovery(client, monkeypatch):
    monkeypatch.setattr(routes, "_slots", BoundedSemaphore(1))
    with routes._slots:
        assert client.post(URL, json=BODY).status_code == 429

    def failure(*args):
        raise RuntimeError("secret")

    with monkeypatch.context() as context:
        context.setattr(routes.pipeline, "analyze", failure)
        response = client.post(URL, json=BODY)
        assert response.status_code == 503 and "secret" not in response.text
    assert client.post(URL, json=BODY).status_code == 200


def test_stereo_configuration(client, monkeypatch):
    from fastapi import HTTPException

    def denied(request, response):
        raise HTTPException(403)

    path = ROOT + "/stereo-config"
    settings = {"backend": "cuda", "disparities": 128, "paths": 8}
    monkeypatch.setattr(routes, "_operator_view", denied)
    assert client.put(path, json=settings).status_code == 403
    monkeypatch.setattr(routes, "_operator_view", lambda *args: None)
    response = client.put(path, json=settings)
    assert response.status_code == 200
    assert response.json()["requested"] == "cuda"
    assert response.json()["cuda_disparities"] == 128
    assert response.json()["cuda_paths"] == 8
    assert client.get(ROOT + "/status").json()["stereo"] == response.json()
    assert client.put(path, json={**settings, "paths": 6}).status_code == 422
    assert client.put(path, json={"backend": "cpu"}).json()["requested"] == "cpu"
