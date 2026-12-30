import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from pydantic import ValidationError

from venom_module_vision import pipeline
from venom_module_vision.frames import encoded, scene
from venom_module_vision.pipeline import Pipeline, StaleFrame
from venom_module_vision.sources import SOURCES, Packet, Source, registry


def sample(source="usb", seq=1, **kwargs):
    return Packet(
        source_id=source,
        session_id="trial",
        sequence=seq,
        captured_ms=100 * seq,
        **kwargs,
    )


def test_all_sources_two_frames_concurrent():
    engine = Pipeline()

    def process(key):
        first, second = [engine.analyze(sample(key, i)) for i in [1, 2]]
        json.dumps(second, allow_nan=False)
        assert all(
            obj["category_id"] == "demo_" + obj["label"] for obj in second["objects"]
        )
        assert all(
            set(obj["category_labels"]) == {"pl", "en", "de"}
            for obj in second["objects"]
        )
        assert [x["track_id"] for x in first["objects"]] == [
            x["track_id"] for x in second["objects"]
        ]
        assert [x["motion"] for x in second["objects"]] == [
            "static",
            "static",
            "moving",
        ]
        assert second["camera"]["state"] == (
            "stable" if SOURCES[key].motion == "fixed" else "moving"
        )
        if key == "rgbd":
            assert second["depth_kind"] == "sensor"
            assert [x["distance_m"] for x in second["objects"]] == [2, 1.5, 1]
            assert second["images"]["ir"].startswith("data:image/png;base64,")
        if key == "quest":
            assert second["depth_kind"] == "stereo"
            assert all(
                x["distance_m"] == pytest.approx(2, abs=0.05) for x in second["objects"]
            )
        assert second["diagnostics"]["elapsed_ms"] > 0

    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(process, SOURCES))


def test_identity_replay_expiry_and_limit(monkeypatch):
    engine = Pipeline()
    monkeypatch.setattr(pipeline, "MAX_SESSIONS", 2)
    engine.analyze(sample())
    with pytest.raises(StaleFrame):
        engine.analyze(sample())
    with pytest.raises(StaleFrame):
        engine.analyze(sample(seq=2).model_copy(update={"captured_ms": 99}))
    engine.analyze(sample("loona"))
    engine.analyze(sample("rider"))
    assert len(engine._sessions) == 2
    engine.analyze(sample())
    monkeypatch.setattr(pipeline, "IDLE_SECONDS", 0)
    engine.analyze(sample())
    assert len(engine._sessions) == 1


def test_new_source():
    source = Source(id="lab", name="Custom", motion="fixed", provider="byte-stream")
    assert Pipeline(registry(source)).analyze(sample("lab"))["source_id"] == "lab"
    with pytest.raises(ValueError):
        registry(source, source)


def test_rgbd_upload_validity_and_precedence(monkeypatch):
    frame = scene(SOURCES["rgbd"], 1)
    engine = Pipeline()
    original = engine.engine.analyze
    monkeypatch.setattr(
        engine.engine,
        "analyze",
        lambda *a: {**original(*a), "depth": np.ones((270, 480), np.float32)},
    )
    rgb = encoded(frame.rgb)
    result = engine.analyze(sample("rgbd", rgb=rgb))
    assert result["depth_kind"] == "estimated"
    assert all(o["distance_m"] is None for o in result["objects"])
    frame.depth[66:142, 80:134] = 0
    result = engine.analyze(
        sample(
            "rgbd",
            2,
            rgb=rgb,
            depth=encoded(frame.depth),
            ir=encoded(frame.ir),
            timestamps={"ir": 205, "depth": 180},
            calibration={"depth_aligned": True},
        )
    )
    assert result["diagnostics"]["skew_ms"] == 25
    assert result["origin"] == "upload" and result["depth_kind"] == "sensor"
    assert [o["distance_m"] for o in result["objects"]] == [None, 1.5, 1]


def test_stereo_requires_rectification_and_calibration():
    frame = scene(SOURCES["quest"], 1)
    engine = Pipeline()

    def upload(seq, calib):
        return engine.analyze(
            sample(
                "quest",
                seq,
                rgb=encoded(frame.rgb),
                right=encoded(frame.right),
                pose={
                    "frame": "room",
                    "orientation": [0, 0, 0, 1],
                    "position_m": [1, 2, 3],
                },
                timestamps={"right": 100 * seq, "pose": 100 * seq},
                calibration=calib,
            )
        )

    assert upload(1, None)["depth_kind"] == "none"
    assert upload(2, frame.calibration)["depth_kind"] == "stereo"


@pytest.mark.parametrize(
    "changes",
    [
        {"pose": {"frame": "world", "orientation": [0, 0, 0, 2]}},
        {"pose": {"frame": "world", "pan_deg": 1}},
        {
            "pose": {
                "frame": "world",
                "orientation": [0, 0, 0, 1],
                "pan_deg": 1,
                "tilt_deg": 0,
            }
        },
        {"pose": {"frame": "world"}},
        {"depth": "test", "timestamps": {"depth": 100}},
        {"ir": "test", "right": "test", "timestamps": {"ir": 70, "right": 130}},
        {"timestamps": {"ir": 100}},
        {"ir": "test", "rgb": None, "timestamps": {"ir": 100}},
        {"url": "rtsp://invalid.test"},
    ],
)
def test_bad_streams(changes):
    with pytest.raises(ValidationError):
        sample("recording", **{"rgb": "test", **changes})


def test_reject_bad_uploads_without_advancing_tracker():
    engine = Pipeline()
    rgb = encoded(np.zeros((64, 64, 3), np.uint8))
    for packet in (
        sample(rgb="!!!!"),
        sample(rgb=encoded(np.zeros((20, 64, 3), np.uint8))),
        sample("usb", rgb=rgb, ir=rgb, timestamps={"ir": 100}),
        sample(
            "rgbd",
            rgb=rgb,
            ir=encoded(np.zeros((80, 80), np.uint8)),
            timestamps={"ir": 100},
        ),
        sample(
            "rgbd",
            rgb=rgb,
            depth=rgb,
            timestamps={"depth": 100},
            calibration={"depth_aligned": True},
        ),
        sample(
            "rgbd",
            rgb=rgb,
            calibration={"intrinsics": {"fx": 1, "fy": 1, "cx": 100, "cy": 30}},
        ),
        sample("unknown"),
    ):
        with pytest.raises(ValueError):
            engine.analyze(packet)
    assert not engine._sessions
    assert engine.analyze(sample(rgb=rgb))["width"] == 64
