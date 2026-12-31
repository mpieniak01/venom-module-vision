"""Synthetic masks keep the offline diagnostic independent of private frames."""

import json

import numpy as np
import pytest

from venom_module_vision.mission_joint_map import (
    CODES,
    PairReview,
    joint_map,
    rider_projections,
)


def _spec(scale=1, dx=0, dy=0):
    reference = dict(reference_sha256="b" * 64, anchors=[[1, 2]] * 6)
    points = [(2, 2), (36, 2), (36, 36), (2, 36), (16, 11), (23, 24), (10, 25)]
    return PairReview.model_validate(
        dict(
            rider=reference,
            xiaomi=reference,
            landmarks=[
                dict(
                    group=str(i),
                    rider=[x, y],
                    xiaomi=[scale * x + dx, scale * y + dy],
                )
                for i, (x, y) in enumerate(points)
            ],
        )
    )


def _inputs(shape=(40, 40)):
    def masks(size):
        return {key: np.zeros(size, bool) for key in ("rug", "floor")}

    return (
        masks((40, 40)),
        masks(shape),
        np.zeros((40, 40), bool),
        np.zeros(shape, bool),
    )


def test_all_class_pairs_and_exclusions_in_xiaomi_coordinates():
    rider, xiaomi, re, xe = _inputs((50, 60))
    for i, a in enumerate((None, "rug", "floor", "excluded")):
        for j, b in enumerate((None, "rug", "floor", "excluded")):
            if a == "excluded":
                re[8 + i, 9 + j] = True
                rider["floor"][8 + i, 9 + j] = True
            elif a:
                rider[a][8 + i, 9 + j] = True
            if b == "excluded":
                xe[11 + i, 13 + j] = True
                xiaomi["rug"][11 + i, 13 + j] = True
            elif b:
                xiaomi[b][11 + i, 13 + j] = True
    xe[0, 0] = True
    xiaomi["floor"][-1, -1] = True
    report, labels = joint_map(_spec(dx=4, dy=3), rider, xiaomi, re, xe)
    assert labels.dtype == np.uint8 and labels.shape == (50, 60)
    np.testing.assert_array_equal(
        labels[11:15, 13:17],
        [[0, 4, 5, 1], [2, 6, 8, 1], [3, 8, 7, 1], [1, 1, 1, 1]],
    )
    assert np.count_nonzero(labels) == 15
    assert report["counts"] == {
        "unknown": 2985,
        "excluded": 7,
        "rider_only_rug": 1,
        "rider_only_floor": 1,
        "xiaomi_only_rug": 1,
        "xiaomi_only_floor": 1,
        "both_rug": 1,
        "both_floor": 1,
        "conflict": 2,
    }
    assert report["codes"] == CODES
    assert report["within_pixel_tolerance"] and report["diagnostic_only"]
    assert report["confirmed_free_pixels"] == report["unstable_pixels"] == 0
    assert report["common_hull_pixels"] == 35**2
    assert report["outside_pixels"] == labels.size - 35**2
    assert report["max_shift_rider_px"] < 1e-5
    json.dumps(report, allow_nan=False)


def test_fractional_sample_requires_full_cell_and_exclusion_wins():
    rider, xiaomi, re, xe = _inputs((80, 80))
    rider["rug"][12:25, 12:25] = True
    xiaomi["rug"].fill(True)
    re[15, 15] = True
    report, labels = joint_map(_spec(scale=2), rider, xiaomi, re, xe)
    assert labels[23, 23] == CODES["unknown"]
    assert labels[22, 22] == CODES["xiaomi_only_rug"]
    assert labels[24, 24] == CODES["both_rug"]
    assert labels[29, 29] == labels[31, 31] == CODES["excluded"]
    assert report["unstable_pixels"] > 0
    assert report["counts"]["excluded"] == 9


def test_rejected_fit_still_compares_consistent_candidates():
    spec = _spec()
    spec.landmarks[0].xiaomi[0] += 5
    rider, xiaomi, re, xe = _inputs()
    rider["floor"][:, 10:] = True
    xiaomi["floor"].fill(True)
    report, labels = joint_map(spec, rider, xiaomi, re, xe)
    assert not report["within_pixel_tolerance"]
    assert report["diagnostic_only"] and report["confirmed_free_pixels"] == 0
    assert report["projection_count"] == 8
    assert report["max_shift_rider_px"] > 1
    assert report["counts"]["both_floor"] > 0
    assert report["unstable_pixels"] > 0
    assert (
        report["counts"]["unknown"]
        == report["outside_pixels"] + report["unstable_pixels"]
    )
    assert np.all(labels[:2] == CODES["unknown"])


def test_empty_hull_at_pixel_resolution():
    inputs = _inputs()
    inputs[1]["rug"].fill(True)
    report, labels = joint_map(_spec(scale=0.01, dx=4.2, dy=5.1), *inputs)
    assert report["max_shift_rider_px"] is None
    assert report["common_hull_pixels"] == 0
    assert np.all(labels == CODES["unknown"])


def test_invalid_masks_and_geometry():
    rider, xiaomi, re, xe = _inputs()
    spec = _spec()
    with pytest.raises(ValueError, match="invalid_surface_keys"):
        joint_map(spec, {}, xiaomi, re, xe)
    for wrong in (None, re[:, :-1], re.astype(np.uint8), re[:, :, None], re[:0]):
        with pytest.raises(ValueError, match="invalid_surface_mask"):
            joint_map(spec, rider, xiaomi, wrong, xe)
    with pytest.raises(ValueError, match="outside_image"):
        joint_map(_spec(dx=10), rider, xiaomi, re, xe)
    xiaomi["rug"][20, 20] = xiaomi["floor"][20, 20] = True
    with pytest.raises(ValueError, match="ambiguous_surface"):
        joint_map(spec, rider, xiaomi, re, xe)


def test_projection_order_units_and_omission_of_entire_group():
    spec = _spec(scale=2, dx=3, dy=5)
    spec.landmarks[1] = spec.landmarks[1].model_copy(update={"group": "0"})
    for p in spec.landmarks[:2]:
        p.rider[1] += 4
    projections = list(rider_projections(spec, np.array([[23, 15], [27, 21]])))
    assert len(projections) == 7
    expected = [[10, 5], [12, 8]]
    assert np.linalg.norm(projections[0] - expected) > 1
    np.testing.assert_allclose(projections[1], expected, atol=1e-6)
    with pytest.raises(ValueError, match="invalid_projection_pixels"):
        next(rider_projections(spec, np.array([2, 3])))
