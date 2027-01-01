from copy import deepcopy

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from venom_module_vision.api import maps, routes

URL = "/api/vision/v1/perception/plan"
ATTENTION = {
    "object_id": "object",
    "clock_id": "clock",
    "priority": 80,
    "now_ms": 1500,
    "deadline_ms": 2000,
    "max_age_ms": 1000,
    "age_ms": 100,
    "budget_ms": 200,
    "views": [
        {"source_id": "loona", "enabled": True, "available": True, "cost_ms": 100}
    ],
}
SAMPLE = {
    "scope": {
        "track_id": "object",
        "source_id": "loona",
        "session_id": "session",
        "capture_clock_id": "clock",
        "frame_id": "local",
        "unit": "local",
        "origin": "fixture",
    },
    "evidence_sha256": "a" * 64,
    "sequence": 2,
    "captured_ms": 1400,
    "status": "qualified",
    "position": [2.0, 0.0, 0.0],
    "measurement_error": 0.1,
}
PREDICTION = {
    "latest": SAMPLE,
    "previous": {
        **SAMPLE,
        "evidence_sha256": "b" * 64,
        "sequence": 1,
        "captured_ms": 900,
        "position": [1.0, 0.0, 0.0],
    },
    "as_of_ms": 1500,
    "max_age_ms": 1000,
    "min_interval_ms": 1,
    "max_interval_ms": 1000,
}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(maps, "_require_access", lambda request: None)
    app = FastAPI()
    app.include_router(routes.router)
    return TestClient(app, base_url="http://localhost")


def test_combined_plan(client):
    response = client.post(URL, json={"attention": ATTENTION, "prediction": PREDICTION})
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    data = response.json()
    assert data["mode"] == "dry_run" and data["evidence_basis"] == "submitted"
    assert data["prediction"]["kind"] == "hypothesis"
    assert len(data["prediction"]["hypotheses"]) == 6
    assert data["attention"]["action"] == "wait"
    assert data["attention"]["age_ms"] == 100


def test_attention_only_and_missing_prediction(client):
    response = client.post(URL, json={"attention": ATTENTION})
    data = response.json()
    assert response.status_code == 200 and data["prediction"] is None
    assert data["attention"]["action"] == "wait"

    body = {"attention": ATTENTION, "prediction": {**PREDICTION, "previous": None}}
    response = client.post(URL, json=body)
    data = response.json()
    assert data["prediction"]["velocity_reason"] == "missing_previous"
    assert data["attention"]["action"] == "request"
    assert data["attention"]["reason"] == "uncertain"
    assert data["attention"]["remaining_ms"] == 100
    assert data["attention"]["age_ms"] == 100


def test_unknown_prediction_does_not_refresh_evidence(client):
    body = deepcopy({"attention": ATTENTION, "prediction": PREDICTION})
    body["prediction"]["latest"].update(
        status="unknown", position=None, measurement_error=None
    )
    body["attention"]["age_ms"] = None
    data = client.post(URL, json=body).json()
    assert data["prediction"]["status"] == "unknown"
    assert data["attention"]["action"] == "request"
    assert data["attention"]["reason"] == "missing"
    assert data["attention"]["age_ms"] is None


@pytest.mark.parametrize(
    "field,value", [("object_id", "wrong"), ("clock_id", None), ("now_ms", 1501)]
)
def test_context_must_match(client, field, value):
    body = {"attention": {**ATTENTION, field: value}, "prediction": PREDICTION}
    assert client.post(URL, json=body).status_code == 422


def test_same_evidence_age_cannot_be_understated(client):
    body = {
        "attention": {
            **ATTENTION,
            "observation_sha256": SAMPLE["evidence_sha256"],
            "age_ms": 99,
        },
        "prediction": PREDICTION,
    }
    assert client.post(URL, json=body).status_code == 422
    body["attention"]["age_ms"] = 100
    assert client.post(URL, json=body).status_code == 200


def test_access_and_bounded_input(client, monkeypatch):
    token = "Bearer smx2_" + "a" * 43
    body = {"attention": ATTENTION}
    assert (
        client.post(URL, json=body, headers={"Authorization": token}).status_code == 403
    )
    assert client.post(URL, content="x").status_code == 415
    response = client.post(URL, json={**body, "secret_path": "private"})
    assert response.status_code == 422 and "private" not in response.text
    assert client.post(URL, json={"data": "x" * 32768}).status_code == 413

    def deny(request):
        raise HTTPException(403)

    monkeypatch.setattr(maps, "_require_access", deny)
    assert client.post(URL, json=body).status_code == 403


def test_next_attention_shares_budget_and_clock(client):
    path = "/api/vision/v1/perception/next"
    low = {**ATTENTION, "object_id": "low", "priority": 10, "age_ms": None}
    high = {**ATTENTION, "object_id": "high", "priority": 100, "age_ms": None}
    data = client.post(path, json={"requests": [low, high]}).json()
    assert data["object_id"] == "high" and data["remaining_ms"] == 100
    assert client.post(path, json={"requests": []}).json() is None
    response = client.post(
        path, json={"requests": [low, {**high, "clock_id": "other"}]}
    )
    assert response.status_code == 422


def shadow_body():
    scope = {
        "report_sha256": "a" * 64,
        "baseline_sha256": "b" * 64,
        "policy_sha256": "c" * 64,
        "model_sha256": "d" * 64,
        "profile": "vision-yolo",
        "mapping_version": "v1",
        "map_id": "salon",
        "map_revision": "r1",
        "map_sha256": "e" * 64,
        "catalog_sha256": "f" * 64,
        "pair": [
            {"source_id": "loona", "calibration_sha256": "1" * 64},
            {"source_id": "xiaomi", "calibration_sha256": "2" * 64},
        ],
        "modality": "rgb",
        "variant": "C",
        "max_age_ms": 1000,
    }
    ref = {
        "observation_id": "3" * 64,
        "capture_sha256": "4" * 64,
        "source_id": "loona",
        "session_id": "session",
        "capture_clock_id": "clock",
        "sequence": 1,
        "captured_ms": 100,
    }
    body = {
        "scope": scope,
        "manual": {
            "ref": ref,
            "status": "confirmed",
            "object_id": "obj1",
            "catalog_revision": 1,
            "confirmation_id": "decision",
        },
        "suggestion": {
            "ref": ref,
            "status": "proposed",
            "object_id": "obj2",
            "catalog_revision": 1,
            "reason": "m09_rank",
            "scope": scope,
            "observed_ms": 150,
        },
        "as_of_ms": 200,
        "capture_clock_id": "clock",
    }
    return body


def test_shadow_diagnostic_only(client):
    path = "/api/vision/v1/perception/shadow"
    body = shadow_body()
    result = client.post(path, json=body)
    assert result.status_code == 200
    assert result.json()["status"] == "disabled"
    assert result.json()["suggestion"] is None
    replay = {**body, "mode": "replay"}
    result = client.post(path, json=replay)
    assert result.status_code == 200
    assert result.headers["cache-control"] == "no-store"
    data = result.json()
    assert data["status"] == "blocked" and data["comparison"] == "different"
    assert data["effects"] == "none" and data["evidence_basis"] == "submitted"
    stale = client.post(path, json={**replay, "as_of_ms": 1200}).json()
    assert stale["comparison_reason"] == "stale_observation"
    assert stale["suggestion"] is None
    assert client.post(path, json={**body, "mode": "shadow"}).status_code == 409
    assert client.post(path, json={**replay, "approval": {}}).status_code == 422
    assert client.post(path, json={"data": "x" * 32768}).status_code == 413
    token = "Bearer smx2_" + "a" * 43
    assert (
        client.post(path, json=replay, headers={"Authorization": token}).status_code
        == 403
    )


def test_suggestion_review_diagnostic_endpoint(client):
    path = "/api/vision/v1/perception/suggestion-review"
    shadow = shadow_body()
    body = {"shadow": shadow}
    response = client.post(path, json=body)
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    disabled = response.json()
    assert disabled["status"] == "disabled"
    assert disabled["effects"] == "none"
    assert disabled["evidence_basis"] == "submitted"
    replay = {"shadow": {**shadow, "mode": "replay"}}
    blocked = client.post(path, json=replay)
    assert blocked.status_code == 200
    assert blocked.json()["status"] == "blocked"
    assert blocked.json()["effects"] == "none"
    assert (
        client.post(path, json={"shadow": {**shadow, "mode": "shadow"}}).status_code
        == 409
    )
    assert client.post(path, json={**replay, "approval": {}}).status_code == 422
    assert client.post(path, json={"data": "x" * 32768}).status_code == 413
    assert client.post(path, content="x").status_code == 415
    token = "Bearer smx2_" + "a" * 43
    assert (
        client.post(path, json=replay, headers={"Authorization": token}).status_code
        == 403
    )


def test_suggestion_review_receipt_and_source_loss(client):
    path = "/api/vision/v1/perception/suggestion-review"
    shadow = shadow_body()
    shadow["mode"] = "replay"
    shadow["manual"] = {"ref": shadow["manual"]["ref"], "status": "unknown"}
    context = {
        "scope": shadow["scope"],
        "ref": shadow["manual"]["ref"],
        "manual": shadow["manual"],
        "as_of_ms": 210,
        "capture_clock_id": "clock",
        "source_availability": [
            {"source_id": "loona", "status": "available"},
            {"source_id": "xiaomi", "status": "available"},
        ],
        "catalog_revision": 1,
    }
    body = {"shadow": shadow, "current": context}
    first = client.post(path, json=body)
    assert first.status_code == 200
    review = first.json()
    assert review["status"] == "eligible"
    assert review["effects"] == "none"
    assert client.post(path, json=body).json() == review
    rejected = client.post(
        path,
        json={**body, "action": "reject", "prior_receipt_id": review["receipt_id"]},
    ).json()
    assert rejected["status"] == "rejected" and rejected["suggestion"] is None
    assert rejected["proposal_id"] == review["proposal_id"]
    degraded = deepcopy(context)
    degraded["source_availability"][0]["status"] = "unavailable"
    stale = client.post(path, json={**body, "current": degraded}).json()
    assert stale["status"] == "blocked" and stale["suggestion"] is None
    withdrawn = client.post(
        path,
        json={
            **body,
            "current": degraded,
            "action": "withdraw",
            "prior_context": context,
            "prior_receipt_id": review["receipt_id"],
        },
    ).json()
    assert withdrawn["status"] == "withdrawn" and withdrawn["suggestion"] is None
    assert withdrawn["proposal_id"] == review["proposal_id"]
    assert withdrawn["effects"] == "none"
