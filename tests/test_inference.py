"""Model tests use synthetic RGB only. No stream acquisition."""

import os

import numpy as np
import pytest

from venom_module_vision import inference


def sample():
    frame = np.full((180, 240, 3), 110, np.uint8)
    frame[10:30, :50] = [255, 0, 0]
    frame[60:90, 60:75] = [0, 230, 0]
    frame[125:, 200:] = [48, 57, 245]
    return frame


def test_demo_boxes_color_coordinates_and_no_mutation():
    frame = sample()
    result = inference.Engine().analyze(frame)
    assert result["objects"] == [
        {"label": "red", "score": 1.0, "bbox": [0, 10, 50, 30]},
        {"label": "green", "score": 1.0, "bbox": [60, 60, 75, 90]},
        {"label": "blue", "score": 1.0, "bbox": [200, 125, 240, 180]},
    ]
    assert result["depth"] is None
    assert result["segmentation"][0, 0].tolist() == [0, 0, 0]
    assert result["segmentation"][-1, -1].tolist() == [0, 0, 255]
    np.testing.assert_array_equal(frame, sample())


def test_demo_distinguishes_disconnected_regions():
    frame = sample()
    frame[40:100, 10:20] = [220, 48, 52]
    frame[160, 1] = [255, 0, 0]
    assert len(inference.Engine().analyze(frame)["objects"]) == 4


def test_hog_and_guard_small_frames():
    engine = inference.Engine()
    for frame in [sample(), sample()[:64, :64]]:
        result = engine.analyze(frame, "hog")
        assert result.pop("quality")["luma_median"] == 110
        assert result == {
            "objects": [],
            "segmentation": None,
            "depth": None,
        }


def test_hog_maps_scaled_coordinates(monkeypatch):
    class Detector:
        def detectMultiScale(self, gray, **kwargs):
            assert gray.shape == (480, 960)
            return [[200, 100, 100, 180]], [1.5]

    monkeypatch.setattr(inference, "_hog", Detector)
    engine = inference.Engine()
    frame = np.full((960, 1920, 3), 110, np.uint8)
    objects = engine.analyze(frame, "hog")["objects"]
    assert objects[0]["label"] == "person"
    assert objects[0]["bbox"] == [400, 200, 600, 560]
    assert 0.5 < objects[0]["score"] < 1
    dark = engine.analyze(np.zeros_like(frame), "hog")
    assert dark["objects"] == []
    assert dark["quality"]["rejected"] == 1


def test_scene_only_lifts_detection_input(monkeypatch):
    frame = np.full((180, 240, 3), 30, np.uint8)
    frame[:40] = 100
    original = frame.copy()

    def segment(image, device):
        assert image.mean() > original.mean()
        return [{"label": "chair", "score": 0.45, "bbox": [0, 0, 60, 60]}], None

    monkeypatch.setattr(inference, "_segment", segment)
    monkeypatch.setattr(inference, "_depth", lambda image, device: image[:, :, 0])
    result = inference.Engine()._run(frame, "scene")
    assert result["quality"]["enhanced"]
    assert result["objects"] == []
    np.testing.assert_array_equal(result["depth"], original[:, :, 0])
    np.testing.assert_array_equal(frame, original)


@pytest.mark.parametrize(
    "frame",
    [
        None,
        np.zeros(2),
        np.zeros((1, 3, 3)),
        np.zeros((0, 1, 3), np.uint8),
        np.zeros((2, 1, 4), np.uint8),
    ],
)
def test_bad_input(frame):
    with pytest.raises(ValueError):
        inference.Engine().analyze(frame)


def test_missing_weights_no_fallback(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    engine = inference.Engine()
    assert [item["id"] for item in engine.catalog() if item["available"]] == [
        "demo",
        "hog",
    ]
    for profile in ("other", "segformer", "depth", "scene"):
        with pytest.raises(ValueError):
            engine.analyze(sample(), profile)


def test_scene_outputs(monkeypatch):
    def predict(rgb, key, size, device):
        if key == "depth":
            assert size == (518, 392)
            return np.ones((392, 518), np.float32)
        assert size == (512, 512)
        classes = np.zeros((12, 12), int)
        classes[3:9, 3:6] = 1
        classes[0:2, 0:4] = 2
        scores = np.full(classes.shape, 0.75)
        scores[0:2] = 0.1
        return classes, scores, {0: "wall", 1: "chair ", 2: "bed"}

    monkeypatch.setattr(inference, "_available", lambda key: True)
    monkeypatch.setattr(inference, "_predict", predict)
    result = inference.Engine("cpu").analyze(sample(), "scene")
    assert result["objects"] == [
        {"label": "chair", "score": 0.75, "bbox": [60, 45, 120, 135]}
    ]
    assert result["depth"].shape == (180, 240)
    assert result["segmentation"].shape == (180, 240, 3)


def test_invalid_depth(monkeypatch):
    monkeypatch.setattr(inference, "_available", lambda key: True)
    monkeypatch.setattr(inference, "_predict", lambda *args: np.array([[np.nan]]))
    with pytest.raises(ValueError, match="Non-finite"):
        inference.Engine().analyze(sample(), "depth")


@pytest.mark.skipif(
    os.getenv("VISION_TEST_LOCAL_MODELS") != "1",
    reason="Requires local offline model snapshots",
)
def test_real_local_models():
    engine = inference.Engine()
    result = engine.analyze(sample(), "scene")
    depth, segmentation = result["depth"], result["segmentation"]
    assert depth.shape == (180, 240) and depth.dtype == np.float32
    assert np.isfinite(depth).all() and np.ptp(depth) > 0
    assert segmentation.shape == (180, 240, 3) and segmentation.dtype == np.uint8
    for box in result["objects"]:
        x1, y1, x2, y2 = box["bbox"]
        assert 0 <= x1 < x2 <= 240 and 0 <= y1 < y2 <= 180
        assert box["label"] and 0 <= box["score"] <= 1


def test_cpu_only_profiles_and_invalid_device(monkeypatch):
    monkeypatch.setattr(
        inference, "_cuda_available", lambda: pytest.fail("unexpected CUDA probe")
    )
    for profile in ("hog", "demo"):
        engine = inference.Engine("cuda")
        engine.analyze(sample(), profile)
        assert engine.diagnostics()["device"] == "cpu"
        assert engine.diagnostics()["precision"] == "opencv"
    monkeypatch.setenv("VISION_DEVICE", "wrong")
    with pytest.raises(ValueError, match="VISION_DEVICE"):
        inference.Engine()


@pytest.mark.parametrize(
    "reason",
    [
        "cuda_unavailable",
        "cuda_probe_failed",
        "cuda_inference_failed:RuntimeError",
        None,
    ],
)
def test_device_fallback_and_sticky_failure(monkeypatch, reason):
    calls = []
    probes = []

    def available():
        probes.append(1)
        if reason == "cuda_probe_failed":
            raise RuntimeError("Cannot initialize")
        return reason != "cuda_unavailable"

    def predict(rgb, key, size, device):
        calls.append(device)
        if device == "cuda" and reason:
            raise RuntimeError("CUDA out of memory")
        return np.ones((size[1], size[0]), np.float32)

    monkeypatch.setattr(inference, "_available", lambda key: True)
    monkeypatch.setattr(inference, "_cuda_available", available)
    monkeypatch.setattr(inference, "_predict", predict)
    engine = inference.Engine("auto")
    for _ in range(2):
        result = engine.analyze(sample(), "depth")
        assert result["depth"].mean() == 1
        assert engine.diagnostics()["fallback"] == reason
        assert engine.device == ("cpu" if reason else "cuda")
    assert len(probes) == (1 if reason else 2)
    if reason:
        assert calls[-2:] == ["cpu", "cpu"]


def test_repeated_error_is_reported(monkeypatch):
    monkeypatch.setattr(inference, "_available", lambda key: True)
    monkeypatch.setattr(inference, "_cuda_available", lambda: True)

    def predict(*args):
        raise RuntimeError("bad snapshot")

    monkeypatch.setattr(inference, "_predict", predict)
    with pytest.raises(RuntimeError, match="bad snapshot"):
        inference.Engine("cuda").analyze(sample(), "scene")
