"""V21 spatial pair contracts on independently rendered foreground fixtures."""

import cv2
import numpy as np
import pytest

from venom_module_vision import spatial_evidence as v21
from venom_module_vision.partial_masks import PartialEvidence


def scene(side=128):
    rgb = np.full((128, 128, 3), (15, 70, 25), np.uint8)
    mask = np.zeros((128, 128), np.uint8)
    silhouette = np.array(
        [[22, 25], [95, 15], [110, 56], [96, 108], [40, 114], [13, 78]],
        np.int32,
    )
    cv2.fillPoly(mask, [silhouette], 1)
    rgb[mask > 0] = [95, 105, 145]
    cv2.circle(rgb, (48, 44), 13, (230, 55, 60), -1)
    cv2.rectangle(rgb, (74, 58), (90, 88), (50, 215, 140), -1)
    cv2.line(rgb, (30, 76), (63, 100), (210, 190, 40), 4)
    if side != 128:
        rgb = cv2.resize(rgb, (side, side), interpolation=cv2.INTER_AREA)
        mask = cv2.resize(mask, (side, side), interpolation=cv2.INTER_NEAREST)
    return rgb, mask


def project(rgb, mask):
    corners = np.float32([[0, 0], [127, 0], [0, 127], [127, 127]])
    observed = np.float32([[20, 4], [119, 18], [3, 116], [99, 123]])
    transform = cv2.getPerspectiveTransform(corners, observed)
    moved = cv2.warpPerspective(rgb, transform, (128, 128))
    visible = cv2.warpPerspective(mask, transform, (128, 128), flags=cv2.INTER_NEAREST)
    # Asymmetric brightness and channel gains are applied after projection.
    exposed = np.clip(moved.astype(float) * [0.70, 0.85, 0.67] + 11, 0, 255)
    return exposed.astype(np.uint8), visible


def test_same_spatial_foreground_under_projective_view_and_lighting():
    rgb, mask = scene()
    moved, visible = project(rgb, mask)
    result = v21.compare_spatial_evidence(rgb, mask, moved, visible)
    assert result.status == "consistent"
    assert result.reason == "compatible_spatial_foreground"
    assert result.shape_score >= v21.MIN_COMPLETE_OVERLAP
    assert result.appearance_score >= v21.MIN_SPATIAL_AGREEMENT
    assert result == v21.compare_spatial_evidence(moved, visible, rgb, mask)


def test_same_silhouette_different_local_marker_layout_is_conflicting():
    rgb, mask = scene()
    other = rgb.copy()
    other[mask > 0] = [95, 105, 145]
    cv2.circle(other, (48, 44), 13, (50, 215, 140), -1)
    cv2.rectangle(other, (74, 58), (90, 88), (230, 55, 60), -1)
    cv2.line(other, (65, 77), (85, 104), (210, 190, 40), 4)
    result = v21.compare_spatial_evidence(rgb, mask, other, mask)
    assert result.status == "inconsistent"
    assert result.reason == "spatial_appearance_conflict"
    assert result.appearance_score <= v21.MAX_SPATIAL_CONFLICT
    assert result.shape_score > 0.8
    assert result == v21.compare_spatial_evidence(other, mask, rgb, mask)


def test_local_marker_intermediate_difference_stays_inconclusive():
    rgb, mask = scene()
    other = rgb.copy()
    cv2.circle(other, (48, 44), 13, (179, 100, 82), -1)
    result = v21.compare_spatial_evidence(rgb, mask, other, mask)
    assert result.status == "unavailable"
    assert result.reason == "inconclusive_spatial_pair"
    assert (
        v21.MAX_SPATIAL_CONFLICT < result.appearance_score < v21.MIN_SPATIAL_AGREEMENT
    )


@pytest.mark.parametrize("side", [31, 128, 700])
def test_pair_background_is_excluded_even_when_image_is_downsampled(side):
    rgb, mask = scene(side)
    other = rgb.copy()
    other[mask == 0] = [255, 0, 255]
    before = rgb.copy(), mask.copy()
    result = v21.compare_spatial_evidence(rgb, mask, other, mask)
    expected = v21.compare_spatial_evidence(rgb, mask, rgb, mask)
    assert result == expected
    assert result.status == "consistent"
    assert result.appearance_score == 1
    assert np.array_equal(rgb, before[0])
    assert np.array_equal(mask, before[1])


@pytest.mark.parametrize("mode", ["uniform", "gradient"])
def test_shape_and_smooth_illumination_alone_are_not_spatial_evidence(mode):
    rgb, mask = scene()
    if mode == "gradient":
        brightness = np.tile(np.arange(128, dtype=np.uint8) + 55, (128, 1))
        rgb = np.repeat(brightness[:, :, None], 3, axis=2)
    else:
        rgb[mask != 0] = [115, 145, 90]
    result = v21.compare_spatial_evidence(rgb, mask, rgb, mask)
    assert result == PartialEvidence(reason="weak_spatial_evidence")


def test_degenerate_visible_core_is_weak_and_never_promoted():
    rgb, _ = scene()
    mask = np.zeros((128, 128), np.uint8)
    cv2.circle(mask, (64, 64), 50, 1, -1)
    cv2.circle(mask, (64, 64), 40, 0, -1)
    result = v21.compare_spatial_evidence(rgb, mask, rgb, mask)
    assert result == PartialEvidence(reason="weak_spatial_evidence")


def test_low_overlap_does_not_assert_conflict():
    rgb, mask = scene()
    y, x = np.indices((128, 128))
    ring = np.zeros((128, 128), np.uint8)
    cv2.circle(ring, (64, 64), 50, 1, -1)
    cv2.circle(ring, (64, 64), 30, 0, -1)
    other = np.stack(
        [
            (x % 15 < 7) * 170 + 60,
            (y % 14 < 6) * 130 + 60,
            ((x + y) % 18 < 8) * 100 + 50,
        ],
        axis=2,
    ).astype(np.uint8)
    result = v21.compare_spatial_evidence(rgb, mask, other, ring)
    assert result.reason == "insufficient_spatial_overlap"
    assert result.status == "unavailable"
    assert 0 <= result.shape_score < v21.MIN_COMPLETE_OVERLAP
    assert result.appearance_score is None
    assert result == v21.compare_spatial_evidence(other, ring, rgb, mask)


def test_severe_partial_same_observation_may_abstain_without_asserting_conflict():
    rgb, mask = scene()
    result = v21.compare_spatial_evidence(rgb, mask, rgb[:, 45:], mask[:, 45:])
    assert result.partial
    assert result.status == "unavailable"
    assert result.reason == "inconclusive_spatial_pair"
    assert result.appearance_score <= v21.MAX_SPATIAL_CONFLICT
    assert result == v21.compare_spatial_evidence(rgb[:, 45:], mask[:, 45:], rgb, mask)
    # When the same observed part is available in both views, spatial details
    # are still comparable despite contact with the native ROI boundary.
    same = v21.compare_spatial_evidence(
        rgb[:, 45:], mask[:, 45:], rgb[:, 45:], mask[:, 45:]
    )
    assert same.partial and same.status == "consistent"


def test_invalid_or_non_native_support_receipts():
    rgb, mask = scene()
    multi = np.zeros_like(mask)
    multi[10:45, 10:45] = 1
    multi[75:110, 75:110] = 1
    degenerate = np.zeros_like(mask)
    degenerate[36:42, 4:124] = 1
    invalid = (
        (None, mask),
        (rgb.astype(float), mask),
        (rgb[:, :, 0], mask),
        (rgb[:, :, :2], mask),
        (rgb[:23], mask[:23]),
        (np.zeros((1001, 1000, 3), np.uint8), None),
        (np.zeros((24, 20000, 3), np.uint8), np.zeros((24, 20000), np.uint8)),
        (rgb, mask[:, :-1]),
        (rgb, mask.astype(np.float32)),
        (rgb, mask * 3),
        (rgb, np.zeros_like(mask)),
        (rgb, multi),
        (rgb, degenerate),
    )
    for observation, region in invalid:
        assert (
            v21.compare_spatial_evidence(observation, region, rgb, mask)
            == PartialEvidence()
        )
        assert (
            v21.compare_spatial_evidence(rgb, mask, observation, region)
            == PartialEvidence()
        )


def test_mask_encoding_equivalence():
    rgb, mask = scene()
    assert v21.compare_spatial_evidence(rgb, mask.astype(bool), rgb, mask * 255) == (
        v21.compare_spatial_evidence(rgb, mask, rgb, mask)
    )


def test_local_residual_has_bounded_sparse_support_fallback():
    mask = np.zeros((v21.CANVAS_SIDE, v21.CANVAS_SIDE), bool)
    mask[10:12, 10:12] = True
    zeros = np.zeros((*mask.shape, 3), np.float32)
    values = zeros.copy()
    values[mask] = 0.5
    first = v21._SpatialForeground(mask, mask, zeros, False, True)
    score = v21._spatial_agreement(first, values, mask)
    assert 0 < score < 1


def test_both_projected_views_with_independent_gradient_and_channel_gain():
    rgb, mask = scene()
    second, second_mask = project(rgb, mask)
    y, x = np.indices((128, 128))
    corners = np.float32([[0, 0], [127, 0], [0, 127], [127, 127]])
    first_corners = np.float32([[5, 5], [120, 2], [8, 125], [115, 121]])
    transform = cv2.getPerspectiveTransform(corners, first_corners)
    first = cv2.warpPerspective(rgb, transform, (128, 128))
    first_mask = cv2.warpPerspective(
        mask, transform, (128, 128), flags=cv2.INTER_NEAREST
    )
    first = np.clip(
        first.astype(float) * (0.85 + 0.22 * y / 127)[:, :, None] * [0.95, 0.80, 0.92],
        0,
        255,
    ).astype(np.uint8)
    second = np.clip(
        second.astype(float) * (0.88 + 0.32 * x / 127 + 0.08 * y / 127)[:, :, None],
        0,
        255,
    ).astype(np.uint8)
    result = v21.compare_spatial_evidence(first, first_mask, second, second_mask)
    assert result.status == "consistent"
    assert result == v21.compare_spatial_evidence(
        second, second_mask, first, first_mask
    )


def test_rotationally_repeated_texture_on_same_outline_abstains():
    y, x = np.indices((128, 128))
    mask = np.zeros((128, 128), np.uint8)
    cv2.circle(mask, (63, 63), 48, 1, -1)
    theta = np.arctan2(y - 63, x - 63)
    rgb = np.full((128, 128, 3), (90, 110, 140), np.uint8)
    rgb[(np.cos(theta * 4) > 0) & (mask > 0)] = [210, 65, 35]
    other = np.rot90(rgb, 2).copy()
    other_mask = np.rot90(mask, 2).copy()
    result = v21.compare_spatial_evidence(rgb, mask, other, other_mask)
    assert result.status == "unavailable"
    assert result.reason == "ambiguous_spatial_alignment"
    assert result.appearance_score >= v21.MIN_SPATIAL_AGREEMENT
    assert result == v21.compare_spatial_evidence(other, other_mask, rgb, mask)


def test_thin_connected_region_without_measurable_core_is_weak():
    rgb, _ = scene()
    mask = np.zeros((128, 128), np.uint8)
    mask[8:119, 8:10] = 1
    for start in range(8, 119, 7):
        mask[start : start + 2, 8:119] = 1
    result = v21.compare_spatial_evidence(rgb, mask, rgb, mask)
    assert result == PartialEvidence(reason="weak_spatial_evidence")


def test_extreme_covariance_does_not_inflate_native_thin_region():
    rgb = np.full((32, 256, 3), (80, 140, 180), np.uint8)
    mask = np.zeros((32, 256), np.uint8)
    mask[10:20, 10:246] = 1
    assert v21.compare_spatial_evidence(rgb, mask, rgb, mask) == PartialEvidence()


def test_native_multiple_components_cannot_disappear_in_downsampling():
    rgb = np.full((700, 700, 3), (80, 140, 180), np.uint8)
    mask = np.zeros((700, 700), np.uint8)
    mask[30:300, 30:300] = 1
    mask[400:670, 400:670] = 1
    assert v21.compare_spatial_evidence(rgb, mask, rgb, mask) == PartialEvidence()


def test_empty_normalized_mask_stops_pair_and_empty_rotation_has_zero_overlap(
    monkeypatch,
):
    rgb, mask = scene()
    foreground = v21._prepare(rgb, mask)
    empty = np.zeros_like(foreground.mask)
    overlap, common = v21._overlap(foreground, empty, empty, partial=True)
    assert overlap == 0
    assert not common.any()
    overlap, common = v21._overlap(foreground, empty, empty, partial=False)
    assert overlap == 0
    assert not common.any()

    monkeypatch.setattr(v21, "_warp", lambda *_args, **_kwargs: empty)
    assert v21.compare_spatial_evidence(rgb, mask, rgb, mask) == PartialEvidence()
