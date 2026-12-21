"""Offline sequences with known camera and object motion."""

import json
from math import cos, radians, sin

import cv2
import numpy as np
import pytest

from venom_module_vision.motion import Tracker


def frame(seed=42):
    texture = np.random.default_rng(seed).integers(0, 255, (240, 320), dtype=np.uint8)
    return cv2.cvtColor(cv2.GaussianBlur(texture, (5, 5), 0.9), cv2.COLOR_GRAY2RGB)


def item(x=160, y=120, label="box"):
    return {"label": label, "bbox": [x - 15, y - 15, x + 15, y + 15], "score": 0.95}


def update(tracker, image, objects, seq=1, t=None, **kwargs):
    rgb = image.copy()
    for obj in objects:
        x, y, u, v = obj["bbox"]
        rgb[y:v, x:u] = [255, 0, 0]
    result = tracker.update(
        rgb,
        objects,
        sequence=seq,
        captured_ms=t if t is not None else seq * 100,
        **kwargs,
    )
    json.dumps(result, allow_nan=False)
    return result


def test_pan_and_independent_motion_with_reordered_objects():
    tracker = Tracker()
    original = frame()
    translated = cv2.warpAffine(
        original, np.float32([[1, 0, 9], [0, 1, -4]]), (320, 240)
    )
    detections = [item(80, 60), item(220, 130)]
    first = update(tracker, original, detections)
    assert first["camera"]["state"] == "initial"
    assert first["objects"][0]["center_offset"] == [-0.5, -0.5]
    assert "track_id" not in detections[0]
    result = update(tracker, translated, [item(240, 126), item(89, 56)], 2)
    camera = result["camera"]
    assert camera["state"] == "moving"
    assert camera["method"] == "flow"
    assert camera["dx_px"] == pytest.approx(9, abs=0.3)
    assert camera["dy_px"] == pytest.approx(-4, abs=0.3)
    assert camera["inliers"] >= 8
    a, b = result["objects"]
    assert (a["track_id"], a["motion"]) == (2, "moving")
    assert a["residual_px"] == pytest.approx(11, abs=0.4)
    assert (b["track_id"], b["motion"]) == (1, "static")


def test_background_rotation_and_zoom():
    original = frame()
    affine = cv2.getRotationMatrix2D((160, 120), 4, 1.04)
    rotated = cv2.warpAffine(original, affine, (320, 240))
    center = np.rint(affine @ [80, 80, 1]).astype(int).tolist()
    tracker = Tracker()
    update(tracker, original, [item(80, 80)])
    result = update(tracker, rotated, [item(*center)], 2)
    assert result["camera"]["state"] == "moving"
    assert result["objects"][0]["motion"] == "static"


@pytest.mark.parametrize(
    ("seq", "t", "reason"),
    [
        (4, 500, "discontinuity"),
        (2, 1200, "discontinuity"),
        (2, 95, "discontinuity"),
        (2, 150, "insufficient_background"),
    ],
)
def test_gap_and_scene_change_do_not_reuse_tracks(seq, t, reason):
    tracker = Tracker()
    update(tracker, frame(), [item()])
    result = update(tracker, frame(555), [item()], seq, t)
    assert result["camera"]["reason"] == reason
    assert result["objects"][0]["track_id"] == 2
    assert result["objects"][0]["motion"] == "unknown"
    recovered = update(tracker, frame(555), [item()], seq + 1, t + 100)
    assert recovered["camera"]["state"] == "stable"
    assert recovered["objects"][0]["motion"] == "static"
    assert recovered["objects"][0]["track_id"] == 2


@pytest.mark.parametrize(
    "pose", [{"pan_deg": 40, "tilt_deg": 0}, {"zoom": 1.5}, {"frame": "recentered"}]
)
def test_ptz_jump_and_origin_reset(pose):
    tracker = Tracker()
    start = {"frame": "map", "pan_deg": 0, "tilt_deg": 0, "zoom": 1.0}
    update(tracker, frame(), [item()], pose=start)
    result = update(tracker, frame(), [item()], 2, pose={**start, **pose})
    assert result["camera"]["reason"] == "pose_jump"
    assert result["objects"][0]["track_id"] == 2


@pytest.mark.parametrize("ptz", [True, False])
def test_calibrated_rotation_on_featureless_surface(ptz):
    blank = np.zeros_like(frame())
    tracker = Tracker()
    k = {"fx": 200, "fy": 200, "cx": 160, "cy": 120}
    half = radians(2.5)
    origin = {"pan_deg": 0, "tilt_deg": 0} if ptz else {"orientation": [0, 0, 0, 1]}
    turned = (
        {"pan_deg": 5, "tilt_deg": 0}
        if ptz
        else {"orientation": [0, sin(half), 0, cos(half)]}
    )
    update(tracker, blank, [item()], pose=origin, intrinsics=k)
    result = update(tracker, blank, [item(143)], 2, pose=turned, intrinsics=k)
    assert result["camera"]["method"] == "rotation"
    assert result["camera"]["dx_px"] == pytest.approx(-17.5, abs=0.1)
    assert result["objects"][0]["motion"] == "static"
    result = update(
        tracker,
        blank,
        [item()],
        3,
        pose={**turned, "position_m": [1, 0, 0]},
        intrinsics=k,
    )
    assert result["camera"]["state"] == "lost"


@pytest.mark.parametrize(
    "pose",
    [{"orientation": [0, 0, 0, 0]}, {"frame": "map"}, {"pan_deg": 0, "tilt_deg": 0}],
)
def test_no_claim_when_uncalibrated_or_bad_pose(pose):
    tracker = Tracker()
    blank = np.zeros_like(frame())
    update(tracker, blank, [], pose=pose)
    assert update(tracker, blank, [], 2, pose=pose)["camera"]["state"] == "lost"


def test_competing_detections_unrelated_labels_and_occlusion():
    tracker = Tracker()
    update(tracker, frame(), [item()])
    large = {**item(), "bbox": [120, 80, 200, 160]}
    result = update(
        tracker, frame(), [item(170), item(), item(label="other"), item(290), large], 2
    )
    assert [obj["track_id"] for obj in result["objects"]] == [2, 1, 3, 4, 5]
    update(tracker, frame(), [], 3)
    assert update(tracker, frame(), [item()], 4)["objects"][0]["track_id"] == 6


def test_resize_and_calibrated_projection_out_of_view_reset_tracking():
    tracker = Tracker()
    blank = np.zeros_like(frame())
    k = {"fx": 1500, "fy": 1500, "cx": 160, "cy": 120}
    update(tracker, blank, [], pose={"pan_deg": 0, "tilt_deg": 0}, intrinsics=k)
    result = update(
        tracker, blank, [], 2, pose={"pan_deg": 15, "tilt_deg": 0}, intrinsics=k
    )
    assert result["camera"]["reason"] == "view_jump"
    assert update(tracker, blank[:80], [], 3)["camera"]["reason"] == "discontinuity"


def test_follow_a_walking_subject_across_two_large_ptz_steps():
    tracker = Tracker()
    original = frame()
    for seq, pan in enumerate([0, 45, 45, 90, 90], 1):
        scene = cv2.warpAffine(
            original, np.float32([[1, 0, -pan], [0, 1, 0]]), (320, 240)
        )
        x = 225 - pan + 7 * (seq - 1)
        result = update(tracker, scene, [item(x, 100, "person")], seq)
        obj = result["objects"][0]
        assert obj["track_id"] == 1
        if seq > 1:
            assert obj["motion"] == "moving"
        if seq in (2, 4):
            assert result["camera"]["dx_px"] == pytest.approx(-45, abs=1.0)


def test_same_class_ambiguous_intersection_does_not_transfer_a_track():
    tracker = Tracker()
    update(tracker, frame(), [item(145), item(175)])
    merged = update(tracker, frame(), [item(160)], 2)
    assert merged["objects"][0]["track_id"] == 3
    split = update(tracker, frame(), [item(145), item(175)], 3)
    assert [obj["track_id"] for obj in split["objects"]] == [4, 5]


def test_box_jitter_in_low_light_does_not_move_the_image():
    tracker = Tracker()
    image = frame() // 3
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    rng = np.random.default_rng(42)
    for seq, box in enumerate(
        [[90, 90, 190, 130], [119, 90, 219, 130], [116, 102, 210, 117]], 1
    ):
        noisy = gray + rng.integers(0, 4, gray.shape, dtype=np.uint8)
        obj = tracker.update(
            cv2.cvtColor(noisy, cv2.COLOR_GRAY2RGB),
            [{**item(), "bbox": box}],
            sequence=seq,
            captured_ms=seq * 200,
        )["objects"][0]
        assert obj["track_id"] == 1
        if seq > 1:
            assert obj["motion"] == "static"


def test_textureless_region_cannot_confirm_motion_or_stillness():
    image = frame()
    image[60:160, 100:220] = 12
    tracker = Tracker()
    for seq, x in enumerate([160, 160, 170], 1):
        result = tracker.update(image, [item(x)], sequence=seq, captured_ms=seq * 100)
        if seq > 1:
            assert result["camera"]["state"] == "stable"
            assert result["objects"][0]["motion"] == "unknown"
            assert result["objects"][0]["residual_px"] is None


def test_moving_textured_patch_agrees_with_box():
    image = frame()
    texture = frame(43)[20:50, 20:50]
    tracker = Tracker()
    for seq, x in enumerate([120, 132, 145], 1):
        rgb = image.copy()
        rgb[105:135, x - 15 : x + 15] = texture
        obj = tracker.update(rgb, [item(x)], sequence=seq, captured_ms=seq * 100)[
            "objects"
        ][0]
        assert obj["track_id"] == 1
        if seq > 1:
            assert obj["motion"] == "moving"


def test_one_missing_detection_preserves_visible_target_during_pan():
    tracker = Tracker()
    original = frame()
    original[105:135, 145:175] = [255, 0, 0]
    for seq, pan in enumerate([0, 5, 10], 1):
        image = np.roll(original, pan, axis=1)
        objects = [] if seq == 2 else [item(160 + pan)]
        result = tracker.update(image, objects, sequence=seq, captured_ms=seq * 200)
        if seq == 2:
            assert not result["objects"]
        if seq == 3:
            assert result["objects"][0]["track_id"] == 1
            assert result["objects"][0]["motion"] == "static"


@pytest.mark.parametrize(
    "reason", ["gap", "too_long", "different_appearance", "overlap"]
)
def test_never_resume_expired_or_ambiguous_track(reason):
    tracker = Tracker()
    original = frame()
    original[105:135, 145:175] = [255, 0, 0]
    tracker.update(original, [item()], sequence=1, captured_ms=100)
    middle = [item(label="other")] if reason == "overlap" else []
    tracker.update(original, middle, sequence=2, captured_ms=200)
    if reason == "too_long":
        tracker.update(original, [], sequence=3, captured_ms=300)
    if reason == "different_appearance":
        original[105:135, 145:175] = frame()[105:135, 145:175]
    seq = 4 if reason in ("too_long", "gap") else 3
    result = tracker.update(original, [item()], sequence=seq, captured_ms=seq * 100)
    assert result["objects"][0]["track_id"] != 1


def test_moving_patch_survives_one_missed_detection():
    tracker = Tracker()
    for seq, x in enumerate([100, 108, 116, 124], 1):
        rgb = frame()
        rgb[105:135, x - 15 : x + 15] = frame(8)[90:120, 50:80]
        out = tracker.update(
            rgb, [] if seq == 3 else [item(x)], sequence=seq, captured_ms=100 * seq
        )
        if seq == 3:
            assert not out["objects"]
        else:
            assert out["objects"][0]["track_id"] == 1
    assert out["objects"][0]["motion"] == "moving"
