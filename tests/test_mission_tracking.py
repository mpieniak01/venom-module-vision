from base64 import b64decode
from hashlib import sha256

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from venom_module_vision.api import maps, routes
from venom_module_vision.frames import encoded


@pytest.fixture
def client(monkeypatch):
    app = FastAPI()
    app.include_router(routes.router)
    monkeypatch.setattr(maps, "_require_access", lambda request: None)
    return TestClient(app, base_url="http://localhost/api/vision/v1/missions/")


def exposure(n, x=120):
    rng = np.random.default_rng(42)
    pixels = rng.integers(10, 240, (240, 384, 3), dtype=np.uint8)
    pixels[60:180, 60:324] = 120
    if x:
        pixels[88:136, x : x + 48] = rng.integers(0, 255, (48, 48, 3), dtype=np.uint8)
    pixels[0, 0] = n
    rgb = encoded(pixels)
    return dict(
        rgb=rgb,
        frame_ref=dict(
            source_id="xiaomi",
            device_id="cam",
            session_id="room",
            epoch="epoch1",
            sequence=n,
            captured_ms=n * 200,
            width=384,
            height=240,
            sha256=sha256(b64decode(rgb)).hexdigest(),
        ),
    )


def sample(n=2, x=126, previous=None):
    return dict(
        robot="rider-pi",
        reference=exposure(1),
        current=exposure(n, x),
        bbox=[120, 88, 168, 136],
        area=[60, 60, 324, 180],
        seed=[70, 80, 100, 100],
        previous=previous,
    )


def post(client, data):
    response = client.post("track", json=data)
    assert response.status_code == 200, response.text
    assert response.headers["cache-control"] == "no-store"
    assert '"rgb":' not in response.text
    return response.json()


def test_live_updates(client):
    first = post(client, sample())
    assert first["mode"] == "advisory" and not first["recognition"]["stable"]
    assert first["floor"]["status"] == "tracking"
    assert "#" in first["floor"]["grid"][3] and "." in first["floor"]["grid"][0]
    second = post(client, sample(3, 130, first))
    assert second["recognition"]["stable"]
    assert second["recognition"]["bbox"][0] == pytest.approx(130, abs=2)
    jump = post(client, sample(4, 240, second))
    assert jump["recognition"]["consecutive"] == 1
    lost = post(client, sample(5, None, jump))
    assert lost["recognition"]["status"] == "lost"
    assert not post(client, sample(6, 240, lost))["recognition"]["stable"]
    gap = post(client, sample(40, 130, second))
    assert not gap["recognition"]["stable"]
    assert "." not in "".join(gap["floor"]["grid"])


def test_separate_modes_and_scope(client):
    data = sample()
    data.pop("bbox")
    floor = post(client, data)
    assert floor["recognition"] is None
    data = sample(3, 130, floor)
    assert client.post("track", json=data).status_code == 422
    data = sample()
    data.pop("area")
    assert client.post("track", json=data).status_code == 422
    data.pop("seed")
    single = post(client, data)
    assert single["floor"] is None
    data["previous"] = single
    assert client.post("track", json=data).status_code == 422
    assert (
        client.post(
            "track", json=sample(3, previous=single | {"scope": floor["scope"]})
        ).status_code
        == 422
    )


@pytest.mark.parametrize(
    "changes",
    [
        dict(epoch="other"),
        dict(session_id="other"),
        dict(sequence=1),
        dict(captured_ms=100),
        dict(sha256="0" * 64),
        dict(width=383),
        dict(source_id="loona"),
    ],
)
def test_bad_stream(client, changes):
    data = sample()
    data["current"]["frame_ref"].update(changes)
    assert client.post("track", json=data).status_code == 422


def test_bad_frames(client):
    for changes in (dict(source_id="loona"), dict(height=250)):
        data = sample()
        for frame in ("reference", "current"):
            data[frame]["frame_ref"].update(changes)
        assert client.post("track", json=data).status_code == 422
    data = sample(2, 120)
    data["current"] = exposure(1)
    data["current"]["frame_ref"].update(sequence=3, captured_ms=800)
    assert client.post("track", json=data).status_code == 422
    data = sample()
    for key in ("reference", "current"):
        data[key]["frame_ref"]["source_frame"] = dict(
            camera_session="a",
            sequence=3,
            transport_epoch=1,
            pipeline_revision=1,
            frame_id="a-3",
            sha256="a" * 64,
        )
    assert client.post("track", json=data).status_code == 422


@pytest.mark.parametrize("replay", ["reference", "current", "previous"])
def test_rejects_reuse_across_preview_and_native_frame(client, replay):
    data = sample(3)
    for name in ("reference", "current"):
        ref = data[name]["frame_ref"]
        sequence = ref["sequence"]
        ref["source_frame"] = dict(
            camera_session="cam",
            sequence=sequence,
            frame_id=f"cam-{sequence}",
            transport_epoch=1,
            pipeline_revision=1,
            sha256=str(sequence) * 64,
        )
    if replay == "previous":
        data["previous"] = post(client, data)
        data["current"] = exposure(4)
        data["current"]["frame_ref"]["source_frame"] = dict(
            data["previous"]["frame_ref"]["source_frame"],
            sequence=4,
            frame_id="cam-4",
            sha256=data["previous"]["frame_ref"]["sha256"],
        )
    else:
        other = "current" if replay == "reference" else "reference"
        data[replay]["frame_ref"]["source_frame"]["sha256"] = data[other]["frame_ref"][
            "sha256"
        ]
    assert client.post("track", json=data).status_code == 422


def _side(n, x=120, *, front=False):
    from venom_module_vision.frames import decode

    data = exposure(n, x if front else None)
    img = decode(data["rgb"], "rgb")
    img[88:136, 220:268] = np.random.default_rng(77).integers(
        0, 255, (48, 48, 3), dtype=np.uint8
    )
    data["rgb"] = encoded(img)
    data["frame_ref"]["sha256"] = sha256(b64decode(data["rgb"])).hexdigest()
    return data


def test_independent_view_rescues_new_appearance_and_never_uses_its_floor(client):
    data = sample(3)
    data["current"] = _side(3)
    before = post(client, data)
    assert before["recognition"]["status"] == "lost"
    second = _side(2)
    second["frame_ref"]["source_id"] = "rider"
    data["gallery"] = [dict(**second, bbox=[220, 88, 268, 136])]
    recovered = post(client, data)
    assert recovered["recognition"]["view_index"] == 1
    assert recovered["recognition"]["bbox"] == [220, 88, 268, 136]
    assert recovered["floor"]["reference_id"] == before["floor"]["reference_id"]
    data.update(previous=recovered, current=_side(4))
    assert post(client, data)["recognition"]["stable"]
    data["gallery"][0]["bbox"] = [220, 88, 268, 134]
    assert client.post("track", json=data).status_code == 422


def test_disagreement_and_duplicate_candidates(client):
    data = sample(4)
    data["gallery"] = [dict(**_side(2), bbox=[220, 88, 268, 136])]
    data["current"] = _side(4, front=True)
    conflict = post(client, data)["recognition"]
    assert conflict["reason"] == "conflicting_views"
    assert conflict["view_index"] is None and conflict["bbox"] is None
    data["gallery"] = [dict(**exposure(2), bbox=data["bbox"])]
    data["current"] = exposure(4, 125)
    assert post(client, data)["recognition"]["status"] == "matched"
    data["current"] = _side(4, x=125, front=True)
    from venom_module_vision.frames import decode

    frame = data["current"]
    img = decode(frame["rgb"], "rgb")
    img[88:136, 220:268] = img[88:136, 125:173]
    frame["rgb"] = encoded(img)
    frame["frame_ref"]["sha256"] = sha256(b64decode(frame["rgb"])).hexdigest()
    assert post(client, data)["recognition"]["status"] == "ambiguous"


def test_invalid_gallery(client):
    from venom_module_vision.mission_multiview import recognize_views

    with pytest.raises(ValueError):
        recognize_views([], np.zeros((20, 20, 3), dtype=np.uint8))
    data = sample(4)
    extra = dict(**exposure(2), bbox=data["bbox"])
    foreign = extra | {"frame_ref": extra["frame_ref"] | {"source_id": "loona"}}
    for gallery in (
        [extra, extra],
        [extra] * 3,
        [foreign],
        [dict(**data["current"], bbox=data["bbox"])],
        [extra | {"rgb": data["current"]["rgb"]}],
        [dict(**exposure(5), bbox=data["bbox"])],
    ):
        assert client.post("track", json=data | {"gallery": gallery}).status_code == 422
    assert (
        client.post("track", json=data | {"gallery": [extra], "bbox": None}).status_code
        == 422
    )
    views = [extra, dict(**exposure(3), bbox=data["bbox"])]
    for view in views:
        view["frame_ref"].update(
            source_id="rider",
            source_frame=dict(
                camera_session="cam",
                sequence=3,
                transport_epoch=1,
                pipeline_revision=1,
                frame_id="cam-3",
                sha256=("b" if view is views[0] else "c") * 64,
            ),
        )
    assert client.post("track", json=data | {"gallery": views}).status_code == 422
    views[1]["frame_ref"]["source_frame"].update(
        frame_id="cam-4", sequence=4, sha256="b" * 64
    )
    assert client.post("track", json=data | {"gallery": views}).status_code == 422
    views[1]["frame_ref"]["source_frame"]["sha256"] = "d" * 64
    assert post(client, data | {"gallery": views})["recognition"]["status"] == "matched"
