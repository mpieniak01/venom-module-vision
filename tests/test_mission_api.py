import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from venom_module_vision.api import maps, missions, routes
from test_mission import example


@pytest.fixture
def client(monkeypatch):
    app = FastAPI()
    app.include_router(routes.router)
    monkeypatch.setattr(maps, "_require_access", lambda request: None)
    return TestClient(app, base_url="http://localhost/api/vision/v1/missions/")


@pytest.mark.parametrize(
    "endpoint,field,expected",
    [
        ("preview", "status", "route"),
        ("pose", "age_ms", 60),
        ("compare", "newly_blocked_cells", 2),
        ("dispatch", "status", "selected"),
        ("replay", "status", "arrived"),
        ("trace", "stop_count", 2),
        ("motion", "strategy", "detour"),
        ("explore", "mode", "offline"),
        ("benchmark", "mode", "offline"),
        ("stop", "status", "within_limits"),
    ],
)
def test_examples_over_http(client, endpoint, field, expected):
    data = example("compare")["pose"] if endpoint == "pose" else example(endpoint)
    response = client.post(endpoint, json=data)
    assert response.status_code == 200, response.text
    assert response.headers["cache-control"] == "no-store"
    assert response.json()[field] == expected


def test_search_import_and_pose_errors(client):
    response = client.post("preview", json=example("search"))
    assert response.json()["search"]["view_id"] == "v1"
    bad = example("compare")["pose"]
    bad["now_ms"] = 10000
    response = client.post("pose", json=bad)
    assert (
        response.status_code == 422
        and response.json()["detail"] == "pose_unqualified_exposure"
    )
    bad.update(image="xxxx", now_ms=150)
    del bad["corners"], bad["tag_id"]
    assert client.post("pose", json=bad).json() == {"detail": "invalid_mission"}


def test_operator_check_precedes_parsing_and_no_cache(client, monkeypatch):
    token = "Bearer smx2_" + "a" * 43
    response = client.post("preview", headers={"Authorization": token}, content=b"")
    assert response.status_code == 403
    assert response.headers["cache-control"] == "no-store"

    def deny(request):
        raise missions.HTTPException(403, "operator_denied")

    monkeypatch.setattr(maps, "_require_access", deny)
    for endpoint in (
        "preview",
        "dispatch",
        "pose",
        "trace",
        "replay",
        "compare",
        "patch",
        "motion",
        "explore",
        "benchmark",
        "stop",
    ):
        assert client.post(endpoint, json={}).status_code == 403


def test_no_extraneous_command_invalid_input_or_oversized_request(client):
    assert client.post("preview", content=b"abc").status_code == 415
    response = client.post("preview", json=example() | dict(command="secret-data"))
    assert response.status_code == 422 and "secret-data" not in response.text
    assert response.headers["cache-control"] == "no-store"
    assert client.post("dispatch", json={"a": "x" * 65536}).status_code == 413


def test_bounded_work(client):
    with missions._capacity, missions._capacity:
        assert client.post("preview", json=example()).status_code == 429
    assert client.post("preview", json=example()).status_code == 200


def test_pixel_mask_over_http(client):
    data = example("compare")
    del data["xiaomi_grid"]
    data.update(
        mask_frame=data["pose"]["frame"],
        mask_captured_ms=data["pose"]["captured_ms"],
        mask=["." * 960] * 720,
    )
    response = client.post("patch", json=data)
    assert response.status_code == 200
    assert response.json()["comparison"]["pose_and_obstacles"]["status"] == "route"
    data["mask"][360] = "?" * 960
    assert (
        client.post("patch", json=data).json()["comparison"]["pose_and_obstacles"][
            "status"
        ]
        == "blocked"
    )
