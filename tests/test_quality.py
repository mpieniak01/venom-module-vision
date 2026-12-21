"""Image quality and model score filtering on deterministic RGB fixtures."""

import json

import numpy as np
import pytest

from venom_module_vision.quality import filter_objects, prepare


def _ramp(stop=256):
    return np.broadcast_to(
        np.arange(stop, dtype=np.uint8)[None, :, None], (32, stop, 3)
    ).copy()


def _box(score, left=0, right=16):
    return {"label": "chair", "score": score, "bbox": [left, 0, right, 32]}


def test_normal_light_no_change_and_serializable_diagnostics():
    frame = _ramp()
    result, info = prepare(frame)
    assert result is frame
    assert info["state"] == "ok" and not info["enhanced"]
    assert (info["luma_p05"], info["luma_median"], info["luma_p95"]) == (12, 127, 243)
    assert info["black_fraction"] == info["white_fraction"] == 0.0352
    assert json.loads(json.dumps(info)) == info
    assert filter_objects([_box(0.4), _box(0.39)], info, frame) == [_box(0.4)]


@pytest.mark.parametrize("value, state", [(0, "too_dark"), (255, "overexposed")])
def test_clipping_suppresses_even_confident_detections(value, state):
    frame = np.full((32, 64, 3), value, np.uint8)
    frame[:2, :2] = 255 - value
    result, info = prepare(frame)
    assert result is frame and not info["enhanced"]
    assert info["state"] == state and info["min_score"] is None
    assert filter_objects([_box(1.0)], info, frame) == []


def test_lift_is_bounded_and_preserves_input_and_highlights():
    frame = _ramp(80)
    frame[:, :8] = 0
    frame[:, -8:] = 255
    original = frame.copy()
    enhanced, info = prepare(frame)
    assert info["state"] == "low_light" and info["enhanced"]
    assert enhanced.shape == frame.shape and enhanced.dtype == np.uint8
    assert not np.shares_memory(frame, enhanced)
    np.testing.assert_array_equal(frame, original)
    assert 20 < enhanced[10, 20, 1] <= 60
    assert enhanced[10, 0, 0] == 0 and enhanced[10, -1, 0] == 255
    assert np.all(np.diff(enhanced[10, :, 0].astype(int)) >= 0)


def test_original_shadow_and_glare_do_not_support_objects():
    frame = _ramp(64)
    frame[:, :32] = 0
    frame[:, -8:] = 255
    enhanced, info = prepare(frame)
    assert info["luma_median"] == 0 and info["state"] == "low_light"
    assert enhanced[10, 35, 0] > frame[10, 35, 0]
    good = _box(0.6, 32, 48)
    candidates = [_box(0.99), _box(0.97, 56, 64), _box(0.59, 32, 48), good]
    assert filter_objects(candidates, info, frame) == [good]
    assert good["score"] == 0.6
    assert filter_objects([], info, frame) == []


def test_dim_unclipped_image_retains_weak_display_candidates():
    frame = _ramp(64) + 10
    _, info = prepare(frame)
    assert info["state"] == "low_light"
    assert filter_objects([_box(0.49), _box(0.5)], info, frame) == [_box(0.5)]


def test_dark_full_frame_region_does_not_mask_tracker_background():
    frame = _ramp(64)
    frame[:, :44] = 0
    _, info = prepare(frame)
    assert info["state"] == "low_light"
    assert info["limited_view"]
    local = _box(0.7, 44, 64)
    assert filter_objects([_box(0.85, 0, 64), local], info, frame) == [local]


def test_low_contrast_avoids_amplifying_noise():
    frame = np.full((32, 64, 3), 38, np.uint8)
    frame[:, ::2] += 3
    result, info = prepare(frame)
    assert result is frame and info["state"] == "low_contrast"
    assert not info["enhanced"]
    assert filter_objects([_box(0.6), _box(0.65)], info) == [_box(0.65)]


@pytest.mark.parametrize(
    "bad",
    [
        None,
        np.zeros((0, 3, 3), np.uint8),
        np.zeros((3, 3, 3)),
        np.zeros((3, 3), np.uint8),
    ],
)
def test_reject_invalid_rgb(bad):
    with pytest.raises(ValueError, match="RGB"):
        prepare(bad)
