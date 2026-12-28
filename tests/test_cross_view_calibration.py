from dataclasses import asdict

import cv2
import numpy as np
import pytest
from test_handoff_geometry import pattern

from venom_module_vision.cross_view_calibration import (
    _competing_mapping,
    fit_planar_calibration,
    inspect_cross_view,
    project_planar_roi,
)
from venom_module_vision.handoff_geometry import _Features


def landmarks():
    fit = np.float64([[0.10, 0.10], [0.85, 0.10], [0.85, 0.85], [0.10, 0.85]])
    heldout = np.float64(
        [[0.20, 0.20], [0.75, 0.20], [0.75, 0.75], [0.20, 0.75], [0.45, 0.55]]
    )
    return fit, heldout


def known_mapping(points):
    matrix = np.array([[0.8, 0.06, 0.07], [0.04, 0.83, 0.09], [0.05, 0.06, 1]])
    return cv2.perspectiveTransform(points[None, :, :], matrix)[0]


def pairs(points, destinations=None):
    if destinations is None:
        destinations = known_mapping(points)
    return list(zip(points.tolist(), destinations.tolist(), strict=True))


def test_manual_planar_fit_uses_only_independent_fit_points():
    fit, heldout = landmarks()
    result = fit_planar_calibration(pairs(fit), pairs(heldout))
    assert result.qualified
    assert result.reason == "validated_manual_planar_surface"
    assert result.fit_pairs == result.fit_inliers == 4
    assert result.heldout_pairs == result.heldout_inliers == 5
    assert result.fit_max_error < 1e-6
    assert result.heldout_max_error < 1e-6
    corners = np.float64([[0.35, 0.36], [0.6, 0.36], [0.6, 0.62], [0.35, 0.62]])
    projected = project_planar_roi(result, (0.35, 0.36, 0.6, 0.62))
    assert np.allclose(projected, known_mapping(corners), atol=1e-6)
    assert project_planar_roi(result, (0, 0, 0.1, 0.1)) is None
    assert project_planar_roi(result, (0.12, 0.12, 0.18, 0.18)) is None


def test_inconsistent_holdout_refuses_even_though_fit_succeeds():
    fit, heldout = landmarks()
    wrong = known_mapping(heldout)
    wrong[-1] += 0.09
    result = fit_planar_calibration(pairs(fit), pairs(heldout, wrong))
    assert not result.qualified
    assert result.reason == "excessive_reprojection_error"
    assert result.fit_max_error < 1e-6
    assert result.heldout_max_error > 0.02
    assert result.heldout_inliers == 4
    assert result.matrix is None
    assert project_planar_roi(result, (0.3, 0.3, 0.4, 0.4)) is None


def test_wrong_fit_landmark_requires_independent_confirmation():
    fit, heldout = landmarks()
    wrong = known_mapping(fit)
    wrong[-1] += 0.12
    result = fit_planar_calibration(pairs(fit, wrong), pairs(heldout))
    assert not result.qualified
    assert result.heldout_max_error > 0.02


def test_mirrored_plane_rejects_even_when_error_is_zero():
    fit, heldout = landmarks()
    result = fit_planar_calibration(
        pairs(fit, fit * [-1, 1] + [1, 0]),
        pairs(heldout, heldout * [-1, 1] + [1, 0]),
    )
    assert not result.qualified
    assert result.reason == "invalid_projection"
    assert result.heldout_max_error < 1e-6
    assert result.matrix is None


def test_collinear_and_clustered_points_refuse_qualification():
    _, heldout = landmarks()
    collinear = np.float64([[0.1, 0.1], [0.2, 0.1], [0.3, 0.1], [0.4, 0.1]])
    result = fit_planar_calibration(pairs(collinear), pairs(heldout))
    assert not result.qualified and result.reason == "insufficient_spatial_support"
    fit, _ = landmarks()
    clustered = np.float64([[0.4, 0.4], [0.42, 0.4], [0.42, 0.42], [0.4, 0.42]])
    result = fit_planar_calibration(pairs(fit), pairs(clustered))
    assert not result.qualified and result.reason == "insufficient_spatial_support"


def test_reused_and_near_duplicate_landmarks_rejected():
    fit, heldout = landmarks()
    heldout[-1] = fit[0] + 0.001
    result = fit_planar_calibration(pairs(fit), pairs(heldout))
    assert not result.qualified
    assert result.reason == "duplicate_or_overlapping_points"
    _, heldout = landmarks()
    wrong = known_mapping(heldout)
    wrong[-1] = known_mapping(fit)[0]
    result = fit_planar_calibration(pairs(fit), pairs(heldout, wrong))
    assert not result.qualified and result.reason == "duplicate_or_overlapping_points"


@pytest.mark.parametrize(
    "invalid",
    [
        [],
        None,
        0,
        [[0, 0]] * 4,
        [[["x", "y"], [0, 0]]] * 4,
        [[[np.nan, 0], [1, 1]]] * 4,
        [[[1.1, 0], [1, 1]]] * 4,
        [[[0, 0], [1, 1]]] * 129,
        [[[0, 0], [1, 1]], [[0, 0], [1, 1, 2]], [[0, 0]], [[0, 0]]],
    ],
)
def test_invalid_manual_input_refuses(invalid):
    fit, heldout = landmarks()
    assert (
        fit_planar_calibration(invalid, pairs(heldout)).reason
        == "invalid_correspondences"
    )
    assert (
        fit_planar_calibration(pairs(fit), invalid).reason == "invalid_correspondences"
    )


@pytest.mark.parametrize(
    "roi",
    [
        None,
        "invalid",
        [0.4, 0.4, 0.3, 0.5],
        [0.4, 0.4, np.nan, 0.5],
        [-0.1, 0.3, 0.5, 0.6],
    ],
)
def test_invalid_roi_is_not_projected(roi):
    fit, heldout = landmarks()
    result = fit_planar_calibration(pairs(fit), pairs(heldout))
    assert result.qualified
    assert project_planar_roi(result, roi) is None


def test_auto_proposal_is_disjoint_and_has_no_mapping():
    first = pattern(11)
    second = np.clip(first.astype(float) * 0.8 + 14, 0, 255).astype(np.uint8)
    result = inspect_cross_view(first, second)
    assert result.status == "proposal_supported", result
    assert result.fit_pairs + result.heldout_pairs == result.matches
    assert abs(result.fit_pairs - result.heldout_pairs) <= 1
    assert result.heldout_inliers >= 8
    assert result.heldout_median_error < 0.012
    assert result.heldout_source_coverage >= 0.005
    assert "matrix" not in asdict(result)
    assert project_planar_roi(result, (0.3, 0.3, 0.4, 0.4)) is None


def test_auto_proposal_supports_planar_perspective_in_larger_frame():
    image = pattern(19)
    matrix = cv2.getPerspectiveTransform(
        np.float32([[0, 0], [199, 0], [199, 159], [0, 159]]),
        np.float32([[22, 31], [219, 14], [196, 184], [56, 144]]),
    )
    warped = cv2.warpPerspective(image, matrix, (250, 220), borderValue=(125, 125, 125))
    result = inspect_cross_view(image, warped)
    assert result.status == "proposal_supported", result
    assert result.heldout_max_error is not None
    assert result.heldout_inliers <= result.heldout_pairs


def test_auto_disjoint_mirror_and_repeated_patterns_abstain():
    image = pattern(11)
    for candidate in (pattern(31), cv2.flip(image, 1), np.hstack((image, image))):
        assert inspect_cross_view(image, candidate).status == "abstain"
    blurred_copy = np.hstack((image, cv2.GaussianBlur(image, (5, 5), 0)))
    result = inspect_cross_view(image, blurred_copy)
    assert result.status == "abstain", result


def test_auto_invalid_or_weak_images_refuse():
    image = pattern(11)
    for invalid in (None, image[:, :, 0], image.astype(float), image[:20]):
        assert inspect_cross_view(invalid, image).reason == "first_invalid_image"
        assert inspect_cross_view(image, invalid).reason == "second_invalid_image"
    flat = np.full_like(image, 127)
    assert inspect_cross_view(flat, image).reason == "first_weak_texture"
    assert inspect_cross_view(image, flat).reason == "second_weak_texture"
    oversized = np.zeros((1081, 1920, 3), dtype=np.uint8)
    assert inspect_cross_view(oversized, image).reason == "first_input_work_limit"


def test_degenerate_homography_with_nonlinear_collinearity_abstains():
    _, heldout = landmarks()
    fit = np.float64([[0.1, 0.1], [0.3, 0.1], [0.5, 0.1], [0.5, 0.8]])
    targets = fit.copy()
    targets[1, 1] += 0.15
    result = fit_planar_calibration(pairs(fit, targets), pairs(heldout, heldout))
    assert not result.qualified
    assert result.reason == "invalid_homography"
    assert result.matrix is None


def test_horizon_crossing_cannot_qualify_even_with_exact_finite_landmarks():
    fit, heldout = landmarks()
    heldout[-1] = [0.72, 0.44]
    matrix = np.float64([[0.5, 0, -0.15], [0.5, 0.07, -0.25], [1, 0, -0.5]])
    fit_target = cv2.perspectiveTransform(fit[None, :, :], matrix)[0]
    heldout_target = cv2.perspectiveTransform(heldout[None, :, :], matrix)[0]
    result = fit_planar_calibration(
        pairs(fit, fit_target), pairs(heldout, heldout_target)
    )
    # Every supplied point maps inside the image. The fitted plane still
    # crosses infinity inside its hull and is invalid for projecting ROIs.
    assert result.heldout_max_error < 1e-6
    assert not result.qualified and result.reason == "invalid_projection"


def test_unrelated_features_report_failed_heldout_after_ransac():
    result = inspect_cross_view(pattern(11), pattern(14))
    assert result.status == "abstain"
    assert result.reason == "insufficient_geometric_support"
    assert result.fit_pairs >= 8 and result.heldout_pairs >= 8
    assert result.heldout_max_error is not None
    assert result.heldout_inliers == 0


def test_competing_feature_planes_refuse_in_both_source_directions():
    image = pattern(11)
    duplicated = np.hstack((image, cv2.GaussianBlur(image, (5, 5), 0)))
    for first, second in ((image, duplicated), (duplicated, image)):
        result = inspect_cross_view(first, second)
        assert result.reason == "ambiguous_feature_location"
        assert result.status == "abstain"


def test_alternative_location_not_hidden_by_unmodeled_horizon():
    source = np.float32(
        [
            [10, 10],
            [20, 10],
            [30, 10],
            [10, 35],
            [30, 35],
            [10, 60],
            [20, 60],
            [30, 60],
            [50, 40],
        ]
    )
    target = source + np.float32([40, 10])
    primary = np.float64([[0.6, 0, -0.26], [0.5, 0.12, -0.25], [1, 0, -0.5]])
    hull = cv2.convexHull(source[:8] / 100).reshape(-1, 2)
    first = _Features(source, np.zeros((9, 128), np.float32), 101, 101)
    second = _Features(target, np.zeros((9, 128), np.float32), 101, 101)
    reverse = {index: cv2.DMatch(index, index, 0) for index in range(9)}
    assert _competing_mapping(first, second, reverse, primary, hull)
