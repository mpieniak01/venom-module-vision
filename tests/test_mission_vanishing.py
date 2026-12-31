"""Synthetic pinhole scene without stored camera landmarks."""

import json

import numpy as np
import pytest

from venom_module_vision.mission_vanishing import estimate_vanishing


def _segments(point):
    midpoints = np.array(
        [[150, 130], [300, 420], [430, 150], [630, 250], [750, 400]], float
    )
    offsets = point - midpoints
    offsets *= 50 / np.linalg.norm(offsets, axis=1, keepdims=True)
    return np.column_stack((midpoints - offsets, midpoints + offsets)).tolist()


def _scene(pitch=15, roll=4, focal=550):
    p, r = np.deg2rad([pitch, roll])
    down = np.array([-np.sin(r) * np.cos(p), np.cos(r) * np.cos(p), np.sin(p)])
    horizontal = np.array([np.cos(r), np.sin(r), 0])
    forward = np.cross(horizontal, down)
    result = {"frame_size": [960, 540]}
    for key, ray in zip(
        ("floor_a", "floor_b", "vertical"),
        (forward - horizontal, forward + horizontal, down),
    ):
        result[key] = _segments([479.5, 269.5] + focal * ray[:2] / ray[2])
    return result


@pytest.mark.parametrize("p,r,f", [(15, 4, 550), (25, -7, 700)])
def test_known_camera_and_sensitivity(p, r, f):
    report = estimate_vanishing(_scene(p, r, f))
    assert report["accepted"] and report["diagnostic_only"]
    assert report["pitch_deg"] == pytest.approx(p)
    assert report["roll_deg"] == pytest.approx(r)
    assert report["focal_px"] == pytest.approx(f)
    assert report["principal_px"] == [479.5, 269.5]
    assert report["sensitivity"]["omissions"] == 15
    assert report["sensitivity"]["focal_px"] == pytest.approx([f, f])
    assert report["vertical_error_deg"] < 1e-4
    json.dumps(report, allow_nan=False)


def test_wrong_vertical_independently_rejected():
    spec = _scene()
    spec["vertical"] = _scene(pitch=30)["vertical"]
    result = estimate_vanishing(spec)
    assert not result["accepted"]
    assert result["reason"] == "inconsistent_vertical"
    assert result["vertical_error_deg"] == pytest.approx(15)


def test_outlier_line_and_omission():
    spec = _scene()
    spec["floor_a"][0][3] += 20
    result = estimate_vanishing(spec)
    assert result["reason"] == "inconsistent_lines"
    assert (
        result["sensitivity"]["focal_px"][1] - result["sensitivity"]["focal_px"][0] > 10
    )


def test_reject_upward_camera_and_degenerate_omission():
    assert estimate_vanishing(_scene(-12))["reason"] == "nonphysical_view"
    spec = _scene()
    spec["vertical"] = [[80, 100, 80, 330], [370, 100, 370, 330], [660, 100, 610, 330]]
    assert estimate_vanishing(spec)["reason"] == "degenerate_omission"


@pytest.mark.parametrize(
    "spec,error",
    [
        ({}, "invalid_line_spec"),
        ({"frame_size": [960.1, 540]}, "invalid_frame_size"),
        ({"floor_b": []}, "invalid_line_family"),
        ({"floor_b": [[1, 2, 3, 4]] * 4}, "short_line"),
        ({"floor_b": [[1, 2, 300, np.nan]] * 4}, "outside_image"),
        ({"floor_b": [[1, 2, 301, 4]] * 4}, "duplicate_segment"),
        (
            {"floor_b": [[1, y, 301, y] for y in range(10, 100, 10)]},
            "unstable_vanishing_point",
        ),
    ],
)
def test_bad_input(spec, error):
    with pytest.raises(ValueError, match=error):
        estimate_vanishing(_scene() | spec if spec else spec)


def test_reject_coincident_directions():
    spec = _scene()
    spec["floor_a"] = spec["floor_b"]
    with pytest.raises(ValueError, match="nonphysical_focal_length"):
        estimate_vanishing(spec)


def test_floor_order_does_not_change_pitch_or_roll():
    spec = _scene()
    spec["floor_a"], spec["floor_b"] = spec["floor_b"], spec["floor_a"]
    result = estimate_vanishing(spec)
    assert result["accepted"]
    assert result["pitch_deg"] == pytest.approx(15)
    assert result["roll_deg"] == pytest.approx(4)


def test_small_line_error_can_still_make_focal_length_unstable():
    spec = _scene()
    spec["floor_a"][4][3] -= 4
    result = estimate_vanishing(spec)
    assert result["line_error_deg"] < 2
    assert result["reason"] == "sensitive_to_omission"


def test_vanishing_point_at_segment_centre_is_not_directional():
    spec = _scene()
    spec["floor_a"] = [[10, 50, 90, 50], [50, 10, 50, 90], [20, 20, 80, 80]]
    with pytest.raises(ValueError, match="invalid_vanishing_point"):
        estimate_vanishing(spec)
