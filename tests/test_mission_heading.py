import json

import cv2
import numpy as np
import pytest

from venom_module_vision.mission_heading import estimate_heading
from venom_module_vision.mission_overlap import PairReview


def review(shared=()):
    ref = dict(reference_sha256="b" * 64, anchors=[[1, 2]] * 6)
    points = [
        (10, 30),
        (30, 10),
        (70, 10),
        (90, 30),
        (90, 70),
        (70, 90),
        (30, 90),
        (10, 70),
    ]
    return PairReview.model_validate(
        dict(
            rider=ref,
            xiaomi=ref,
            landmarks=[
                dict(
                    group="shared" if i in shared else str(i),
                    rider=[x, y],
                    xiaomi=[200 - y, 50 + x],
                )
                for i, (x, y) in enumerate(points)
            ],
        )
    )


def check(spec, width=101):
    result = estimate_heading(spec, (width, 101), (240, 200))
    json.dumps(result, allow_nan=False)
    return result


def test_upright_center_column_maps_bottom_to_top_and_stays_inside_all_hulls():
    spec = review()
    result = check(spec, 100)
    assert result["diagnostic_only"]
    assert result["frame"] == "xiaomi_image_clockwise_from_right"
    assert result["within_pixel_tolerance"]
    assert result["rejection_reasons"] == []
    assert result["extrapolated_groups"] == []
    assert result["heading_deg"] == pytest.approx(0, abs=1e-6)
    assert result["spread_deg"] < 1e-6
    near, far = result["rider_segment_px"]
    assert near[0] == far[0] == 49.5
    assert near[1] > far[1]
    for g in result["held_out_by_group_deg"]:
        for name in ("rider", "xiaomi"):
            train = [getattr(p, name) for p in spec.landmarks if p.group != g]
            hull = cv2.convexHull(np.array(train, dtype=np.float32))
            for point in result[name + "_segment_px"]:
                assert cv2.pointPolygonTest(hull, tuple(point), True) >= -1e-4


def test_circular_spread_around_right():
    spec = review()
    for i in [1, 2]:
        spec.landmarks[i].xiaomi[1] += 0.5 if i == 1 else -0.5
    result = check(spec)
    angles = result["held_out_by_group_deg"].values()
    assert min(angles) < 1 and max(angles) > 359
    assert 0 < result["max_deviation_deg"] <= result["spread_deg"] < 1


def test_bad_calibration_still_reports_diagnostic_omitting_whole_features():
    spec = review((0, 1))
    for i in [0, 1]:
        spec.landmarks[i].xiaomi[1] += 5
    result = check(spec)
    assert result["rejection_reasons"] == ["overlap_rejected"]
    assert not result["within_pixel_tolerance"]
    assert len(result["held_out_by_group_deg"]) == 7
    assert result["held_out_by_group_deg"]["shared"] == pytest.approx(0, abs=1e-6)
    assert result["max_deviation_deg"] > 0
    assert 0 <= result["heading_deg"] < 360


def test_no_extrapolation_outside_all_landmarks():
    result = check(review(), 211)
    assert result["rejection_reasons"] == ["center_column_outside_support"]
    assert result["heading_deg"] is result["spread_deg"] is None
    assert result["rider_segment_px"] is result["xiaomi_segment_px"] is None


def test_held_out_extrapolation_rejects_even_with_zero_pixel_residual():
    spec = review((3, 4))
    result = check(spec, 161)
    assert result["within_pixel_tolerance"]
    assert result["rejection_reasons"] == ["extrapolation"]
    assert "shared" in result["extrapolated_groups"]
    assert result["heading_deg"] is not None


def test_short_projection_is_rejected():
    spec = review()
    for point in spec.landmarks:
        point.xiaomi[0] *= 0.04
    result = check(spec)
    assert result["within_pixel_tolerance"]
    assert result["rejection_reasons"] == ["short_segment"]


def test_invalid_correspondences_fail_before_estimation():
    spec = review()
    spec.landmarks[0].xiaomi[0] = 1000
    with pytest.raises(ValueError, match="outside_image"):
        check(spec)


def test_perspective_horizon_outside_hull():
    # Normalizing the homography at y=0 flips its denominator on this patch.
    spec = review()
    for point in spec.landmarks:
        x, y = point.rider
        point.xiaomi[:] = [100 + 100 / (y - 5), 100 + (x - 50) * 10 / (y - 5)]
    result = check(spec)
    assert result["rejection_reasons"] == []
    assert result["max_deviation_deg"] < 1e-4
    assert min(result["heading_deg"], 360 - result["heading_deg"]) < 1e-4
