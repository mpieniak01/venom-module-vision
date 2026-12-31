import json

import numpy as np
import pytest

from venom_module_vision.mission_range import RangeReference
from venom_module_vision.mission_rider_tilt import (
    estimate_rider_tilt,
    estimate_scene_tilt,
)


def reference(visible=True):
    f, h, w, t = 180, 14, 16, np.deg2rad(4)
    d = np.array([20.0, 25.0, 40.0, 55.0, 60.0])
    y = 120 + f * (h - (d + 3) * np.tan(t)) / (d + 3 + h * np.tan(t))
    rows = np.array([160.0, 210.0])
    span = w / h * (f * np.sin(t) + (rows - 120) * np.cos(t))
    return RangeReference(
        purpose="visual_reference_only",
        version=1,
        revision=1,
        values=dict(
            reference_pose="lowest",
            frame_size=[320, 240],
            camera_height_cm=h,
            robot_width_cm=11,
            track_width_cm=w,
            visible=visible,
            markers=np.column_stack((d, y / 240)).tolist(),
            left_edge=np.column_stack((0.5 - span / 640, rows / 240)).tolist(),
            right_edge=np.column_stack((0.5 + span / 640, rows / 240)).tolist(),
        ),
    )


def test_known_offset_with_independent_lane_check():
    report = estimate_rider_tilt(reference())
    json.dumps(report, allow_nan=False)
    assert not report["posture_verified"] and not report["metric_verified"]
    assert report["markers_zero_offset"]["pitch_deg"] != pytest.approx(4)
    for k in ("markers_free_offset", "markers_and_lane"):
        fit = report[k]
        assert fit["pitch_deg"] == pytest.approx(4)
        assert fit["focal_px"] == pytest.approx(180)
        assert fit["camera_behind_origin_cm"] == pytest.approx(3)
        assert fit["track_width_errors_px"] == pytest.approx([0, 0], abs=1e-5)
    assert report["pitch_sensitivity_deg"] == pytest.approx([4, 4])
    assert report["focal_sensitivity_px"] == pytest.approx([180, 180])


def test_inconsistent_width_is_visible_in_residuals():
    ref = reference()
    ref.values.left_edge[0][0] -= 0.05
    report = estimate_rider_tilt(ref)
    assert report["markers_free_offset"]["track_width_errors_px"][0] == pytest.approx(
        -16
    )
    assert not report["posture_verified"]


def test_missing_reference():
    with pytest.raises(ValueError, match="reference_hidden"):
        estimate_rider_tilt(reference(False))


def scene(roll, pitch):
    r, t = np.radians([roll, pitch])
    normal = np.array([-np.sin(r) * np.cos(t), np.cos(r) * np.cos(t), np.sin(t)])
    forward = np.array([np.sin(r) * np.sin(t), -np.cos(r) * np.sin(t), np.cos(t)])
    right = np.cross(normal, forward)

    def project(p):
        return (np.array([160, 120]) + 200 * p[:2] / p[2]).tolist()

    verticals = [
        project(2 * forward + right * x)
        + project(2 * forward + right * x + normal * 0.6)
        for x in (-0.7, 0, 0.7)
    ]
    edges = [
        project(forward + right * x + normal * 0.4)
        + project(3 * forward + right * x + normal * 0.4)
        for x in (-0.3, 0.3)
    ]
    return verticals, edges


@pytest.mark.parametrize("roll,pitch", [(5, 4), (-5, -4), (0, 0)])
def test_vanishing_point_conventions(roll, pitch):
    v, e = scene(roll, pitch)
    result = estimate_scene_tilt(v, e, (320, 240), 200)
    assert result["roll_deg"] == pytest.approx(roll)
    assert result["pitch_deg"] == pytest.approx(pitch)
    lo, hi = result["pitch_one_pixel_sensitivity_deg"]
    assert lo < pitch < hi
    assert not result["posture_verified"]


def test_invalid_lines_are_rejected():
    v, e = scene(0, 0)
    for segments, edges in [
        (v[:2], e),
        (v, [e[0]] * 2),
        (v, [[0] * 4, e[0]]),
        (v, [[0, 0, np.inf, 2], e[0]]),
    ]:
        with pytest.raises(ValueError):
            estimate_scene_tilt(segments, edges, (320, 240), 200)


def test_nearly_identical_distances_are_degenerate():
    ref = reference()
    for i, marker in enumerate(ref.values.markers):
        marker[0] = 18 + i * 1e-12
    with pytest.raises(ValueError, match="degenerate_reference"):
        estimate_rider_tilt(ref)


def test_horizontal_feature_is_not_a_vertical():
    verticals, edges = scene(0, 0)
    verticals[0] = [0, 12, 100, 12]
    with pytest.raises(ValueError, match="ambiguous_vertical"):
        estimate_scene_tilt(verticals, edges, (320, 240), 200)


def test_perturbation_changes_the_assumed_tilt():
    ref = reference()
    ref.values.markers[0][1] += 0.02
    result = estimate_rider_tilt(ref)
    assert result["markers_free_offset"]["converged"]
    assert abs(result["markers_free_offset"]["pitch_deg"] - 4) > 0.1
    assert min(result["pitch_sensitivity_deg"]) < 4.01
