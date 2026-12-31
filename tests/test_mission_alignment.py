"""Synthetic RGB pairs only. No private images, camera or network required."""

import json

import cv2
import numpy as np
import pytest

from venom_module_vision.mission_alignment import check_alignment

ANCHORS = [[40, 40], [155, 40], [270, 40], [40, 190], [155, 190], [270, 190]]


@pytest.fixture
def reference():
    rng = np.random.default_rng(42)
    noise = rng.integers(30, 200, (240, 320), dtype=np.uint8)
    gray = cv2.GaussianBlur(noise, (3, 3), 0.6)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


def _check(reference, current, anchors=ANCHORS):
    result = check_alignment(reference, current, anchors)
    json.dumps(result, allow_nan=False)
    assert type(result["aligned"]) is bool
    assert isinstance(result["reason"], str)
    return result


def test_identical_frame_still_requires_all_anchor_checks(reference):
    result = _check(reference, reference)
    assert result["aligned"] and result["reason"] == "aligned"
    assert result["max_shift_px"] == result["max_roundtrip_px"] == 0
    assert result["anchor_count"] == 6


def test_check_against_first_frame_catches_accumulated_drift(reference):
    frames = [np.roll(reference, dx, axis=1) for dx in range(4)]
    for i in range(1, 4):
        assert _check(frames[i - 1], frames[i])["aligned"]
    result = _check(frames[0], frames[-1])
    assert not result["aligned"] and result["reason"] == "shift_exceeded"
    assert result["max_shift_px"] == pytest.approx(3, abs=0.01)


def test_one_moving_anchor_is_not_averaged_away(reference):
    current = reference.copy()
    current[10:70, 10:70] = reference[10:70, 6:66]
    result = _check(reference, current)
    assert not result["aligned"]
    assert result["max_shift_px"] == pytest.approx(4, abs=0.02)


def test_changes_outside_manual_background_patches_are_allowed(reference):
    current = reference.copy()
    current[100:135, 85:180] = 0
    assert _check(reference, current)["aligned"]


@pytest.mark.parametrize("kind", ["flat", "edge", "occlusion", "weak", "noise"])
def test_missing_or_unreliable_texture_disqualifies_pair(reference, kind):
    current = reference.copy()
    if kind == "occlusion":
        current[10:70, 10:70] = 100
    elif kind == "noise":
        current = np.flip(reference, axis=1)
    else:
        reference.fill(100)
        if kind == "edge":
            reference[:, 40:] = 220
        if kind == "weak":
            reference[:] = current // 80 + 100
        current = reference
    result = _check(reference, current)
    assert not result["aligned"]
    assert result["max_shift_px"] is None


@pytest.mark.parametrize(
    "current",
    [
        None,
        "missing",
        np.zeros((0, 0, 3), np.uint8),
        np.zeros((240, 320), np.uint8),
        np.zeros((240, 320, 4), np.uint8),
        np.zeros((240, 320, 3), np.float32),
    ],
)
def test_bad_frames(reference, current):
    assert _check(reference, current)["reason"] == "invalid_frame"
    assert _check(current, current)["reason"] == "invalid_frame"


@pytest.mark.parametrize(
    "anchors,reason",
    [
        (None, "insufficient_anchors"),
        (ANCHORS[:5], "insufficient_anchors"),
        (ANCHORS * 22, "too_many_anchors"),
        (ANCHORS + [[10]], "invalid_anchor"),
        (ANCHORS + [[True, 16]], "invalid_anchor"),
        (ANCHORS + [[22.1, 40]], "invalid_anchor"),
        (ANCHORS + [[3, 100]], "anchor_out_of_bounds"),
        (ANCHORS + [[311, 100]], "anchor_out_of_bounds"),
        (ANCHORS + [[41, 41]], "anchors_too_close"),
        (ANCHORS + ANCHORS, "anchors_too_close"),
        ([[40 + i * 22, 40 + i * 25] for i in range(6)], "poor_distribution"),
        (
            [[40 + i * 22, 40 + j * 22] for i in range(3) for j in range(2)],
            "poor_distribution",
        ),
    ],
)
def test_invalid_or_insufficiently_distributed_anchors(reference, anchors, reason):
    result = _check(reference, reference, anchors)
    assert not result["aligned"] and result["reason"] == reason


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("exception", "optical_flow_error"),
        ("missing", "weak_or_lost_track"),
        ("partial", "weak_or_lost_track"),
        ("outside", "weak_or_lost_track"),
        ("nonfinite", "weak_or_lost_track"),
        ("residual", "appearance_changed"),
        ("backward", "inconsistent_track"),
    ],
)
def test_discard_invalid_optical_flow(reference, monkeypatch, fault, reason):
    calls = 0

    def track(source, target, points, unused, **options):
        nonlocal calls
        calls += 1
        moved = points.copy()
        ok = np.ones((len(points), 1), np.uint8)
        error = np.zeros((len(points), 1), np.float32)
        if calls == 2:
            if fault == "exception":
                raise cv2.error("unavailable")
            if fault == "missing":
                return None, None, None
            if fault == "partial":
                ok[-1] = 0
            if fault == "outside":
                moved[-1, 0, 1] = 239
            if fault == "nonfinite":
                moved[0, 0, 0] = np.nan
            if fault == "residual":
                error[-1] = 30
            if fault == "backward":
                moved[1, 0, 1] += 0.75
        return moved, ok, error

    monkeypatch.setattr(cv2, "calcOpticalFlowPyrLK", track)
    result = _check(reference, reference)
    assert calls == 2
    assert not result["aligned"] and result["reason"] == reason
    assert result["max_shift_px"] is None


@pytest.mark.parametrize("shift,accepted", [((2, 0), True), ((1.5, 1.5), False)])
def test_threshold_is_euclidean_and_inclusive(reference, monkeypatch, shift, accepted):
    calls = 0

    def track(source, target, points, unused, **options):
        nonlocal calls
        calls += 1
        direction = 1 if calls == 1 else -1
        moved = points + direction * np.float32(shift)
        return moved, np.ones((6, 1), np.uint8), np.zeros((6, 1), np.float32)

    monkeypatch.setattr(cv2, "calcOpticalFlowPyrLK", track)
    result = _check(reference, reference)
    assert result["aligned"] is accepted
    assert result["max_shift_px"] == pytest.approx(np.linalg.norm(shift))
