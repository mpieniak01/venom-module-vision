"""V20 native visible-region and independent foreground evidence contracts."""

from dataclasses import fields

import cv2
import numpy as np
import pytest

from venom_module_vision import partial_masks as v20
from venom_module_vision.contour_masks import ContourMask
from venom_module_vision.instance_masks import _mask_iou


def scene(size=64, *, clipped=False, color=(180, 35, 70)):
    mask = np.zeros((size, size), np.uint8)
    left = 0 if clipped else 5
    contour = np.array(
        [
            [left, 10],
            [size - 7, 5],
            [size - 5, size - 8],
            [left + 10, size - 5],
            [left, size - 14],
        ],
        np.int32,
    )
    cv2.fillPoly(mask, [contour], 1)
    rgb = np.full((size, size, 3), (48, 60, 55), np.uint8)
    rgb[mask > 0] = color
    return rgb, mask


def missing():
    return ContourMask(
        reason="closed_contour_unavailable",
        fallback_attempted=True,
        fallback_work_pixels=4096,
        adaptive_attempted=True,
        adaptive_work_pixels=4096,
        contour_attempted=True,
        contour_work_pixels=4096,
    )


def bbox(image):
    return 0, 0, image.shape[1], image.shape[0]


@pytest.mark.parametrize("size", [24, 31, 40, 64])
@pytest.mark.parametrize("clipped", [False, True])
def test_native_visible_region_recovery(size, clipped):
    rgb, truth = scene(size, clipped=clipped)
    baseline = missing()
    result = v20.estimate_partial_mask(rgb, bbox(rgb), contour_result=baseline)
    assert result.status == "estimated"
    assert result.partial_attempted
    assert result.partial_work_pixels == size**2
    assert result.partial_stability == 1
    assert result.strategy == "stable_visible_region"
    assert result.reason == "stable_visible_component"
    assert _mask_iou(result.mask, truth) == 1
    assert not result.mask.flags.writeable
    assert v20._touches_border(result.mask) is clipped
    for name in (
        "fallback_attempted",
        "fallback_work_pixels",
        "adaptive_attempted",
        "adaptive_work_pixels",
        "contour_attempted",
        "contour_work_pixels",
        "contour_stability",
    ):
        assert getattr(result, name) == getattr(baseline, name)


def test_real_small_native_baseline_and_cutoff():
    for size in (24, 31):
        rgb, truth = scene(size, clipped=True)
        result = v20.estimate_partial_mask(rgb, bbox(rgb))
        assert result.status == "estimated"
        assert _mask_iou(result.mask, truth) == 1
    for size in (20, 23):
        rgb, _ = scene(size)
        result = v20.estimate_partial_mask(rgb, bbox(rgb))
        assert not result.partial_attempted
        assert result.mask is None


@pytest.mark.parametrize("status", ["estimated", "ambiguous"])
def test_preserve_entire_previous_receipt(status):
    rgb, truth = scene()
    baseline = ContourMask(
        mask=truth if status == "estimated" else None,
        status=status,
        reason="prior_decision",
        strategy="stable_contour",
        fallback_attempted=True,
        fallback_work_pixels=4096,
        adaptive_attempted=True,
        adaptive_work_pixels=4096,
        contour_attempted=True,
        contour_work_pixels=4096,
        contour_stability=0.9,
    )
    result = v20.estimate_partial_mask(rgb, bbox(rgb), contour_result=baseline)
    assert not result.partial_attempted
    assert result.partial_stability is None
    assert result.partial_work_pixels == 0
    assert result.mask is baseline.mask
    for field in fields(ContourMask):
        if field.name not in {"elapsed_ms", "mask"}:
            assert getattr(result, field.name) == getattr(baseline, field.name)


def test_large_region_native_limit_and_bounded_resize():
    small_rgb, small_mask = scene(64, clipped=True)
    rgb = cv2.resize(small_rgb, (700, 700), interpolation=cv2.INTER_NEAREST)
    truth = cv2.resize(small_mask, (700, 700), interpolation=cv2.INTER_NEAREST)
    result = v20.estimate_partial_mask(rgb, bbox(rgb), contour_result=missing())
    assert result.partial_attempted
    assert result.partial_work_pixels == 384**2
    assert result.mask.shape == truth.shape
    assert _mask_iou(result.mask, truth) > 0.96
    too_large = np.zeros((1001, 1000, 3), np.uint8)
    result = v20.estimate_partial_mask(
        too_large, bbox(too_large), contour_result=missing()
    )
    assert not result.partial_attempted
    # Native short side fits but shrinks below the admissible working size.
    skinny = np.zeros((24, 2000, 3), np.uint8)
    result = v20.estimate_partial_mask(skinny, bbox(skinny), contour_result=missing())
    assert not result.partial_attempted


def test_reject_invalid_geometry_or_previous_failure():
    rgb, _ = scene()
    unsupported = ContourMask(reason="invalid_cheap_result")
    result = v20.estimate_partial_mask(rgb, bbox(rgb), contour_result=unsupported)
    assert not result.partial_attempted
    result = v20.estimate_partial_mask(rgb, (-1, 0, 64, 64), contour_result=missing())
    assert not result.partial_attempted
    assert result.reason == missing().reason


def test_competing_visible_components_remain_ambiguous():
    rgb = np.full((64, 64, 3), (48, 60, 55), np.uint8)
    rgb[8:30, 0:20] = (180, 35, 70)
    rgb[40:59, 35:59] = (180, 35, 70)
    result = v20.estimate_partial_mask(rgb, bbox(rgb), contour_result=missing())
    assert result.partial_attempted
    assert result.status == "ambiguous"
    assert result.reason == "multiple_visible_components"
    assert result.mask is None
    assert result.partial_stability is None


def test_unreliable_background_and_opposing_border_rejected():
    rgb = np.zeros((64, 64, 3), np.uint8)
    rgb[:32, :32] = (60, 220, 20)
    rgb[:32, 32:] = (220, 60, 20)
    rgb[32:, :32] = (20, 60, 220)
    result = v20.estimate_partial_mask(rgb, bbox(rgb), contour_result=missing())
    assert result.reason == "partial_background_unreliable"
    assert result.mask is None
    rgb[:] = (48, 60, 55)
    rgb[:, 20:40] = (180, 35, 70)
    result = v20.estimate_partial_mask(rgb, bbox(rgb), contour_result=missing())
    assert result.status == "unavailable"
    assert result.mask is None


def test_corner_consensus_with_one_occluded_corner():
    rgb = np.full((64, 64, 3), (48, 60, 55), np.uint8)
    mask = np.zeros((64, 64), np.uint8)
    cv2.fillPoly(mask, [np.array([[0, 0], [25, 0], [30, 25], [0, 30]])], 1)
    rgb[mask != 0] = (180, 35, 70)
    result = v20.estimate_partial_mask(rgb, bbox(rgb), contour_result=missing())
    assert result.status == "estimated"
    assert _mask_iou(result.mask, mask) == 1


def test_low_contrast_and_no_real_internal_boundary_rejected():
    rgb = np.full((64, 64, 3), 80, np.uint8)
    rgb[20:40, 20:44] = 83
    result = v20.estimate_partial_mask(rgb, bbox(rgb), contour_result=missing())
    assert result.mask is None
    # The residual is gradual, so thresholding alone would create a region.
    _, mask = scene()
    assert not v20._visible_boundary_supported(rgb.astype(np.float32), mask)


def test_failed_visible_attempt_keeps_cost(monkeypatch):
    def fail(_):
        raise cv2.error("injected")

    monkeypatch.setattr(v20, "_recover_visible", fail)
    rgb, _ = scene()
    result = v20.estimate_partial_mask(rgb, bbox(rgb), contour_result=missing())
    assert result.partial_attempted
    assert result.partial_work_pixels == 64**2
    assert result.reason == "partial_failed"


def test_threshold_disagreement_is_ambiguous(monkeypatch):
    _, mask = scene()
    other = np.roll(mask, 32, axis=1)
    calls = iter([(mask, "visible_component"), (other, "visible_component")])
    monkeypatch.setattr(v20, "_visible_trial", lambda *args: next(calls))
    rgb, _ = scene()
    result = v20.estimate_partial_mask(rgb, bbox(rgb), contour_result=missing())
    assert result.status == "ambiguous"
    assert 0 <= result.partial_stability < v20.MIN_PARTIAL_AGREEMENT


def test_partial_evidence_is_symmetric_compatible_and_foreground_only():
    rgb, mask = scene()
    clipped, clipped_mask = scene(48, clipped=True)
    # Independently change all pixels outside the visible foreground.
    clipped[clipped_mask == 0] = (180, 190, 160)
    forward = v20.compare_partial_evidence(rgb, mask, clipped, clipped_mask)
    reverse = v20.compare_partial_evidence(clipped, clipped_mask, rgb, mask)
    assert forward == reverse
    assert forward.partial
    assert forward.status == "consistent"
    assert forward.reason == "compatible_foreground"
    assert forward.shape_score >= 0.6
    assert forward.appearance_score >= 0.95


def test_same_silhouette_different_color_is_conflict():
    rgb, mask = scene()
    other, other_mask = scene(color=(25, 180, 60))
    result = v20.compare_partial_evidence(rgb, mask, other, other_mask)
    assert result.shape_score == 1
    assert result.appearance_score < 0.35
    assert result.reason == "appearance_conflict"
    assert result.status == "inconsistent"


def test_neutral_flat_silhouettes_do_not_prove_appearance():
    rgb, mask = scene(color=(95, 95, 95))
    result = v20.compare_partial_evidence(rgb, mask, rgb, mask)
    assert result.shape_score == 1
    assert result.appearance_score == 1
    assert not result.partial
    assert result.status == "unavailable"
    assert result.reason == "weak_foreground_evidence"


def test_off_grid_rotation_thin_silhouette():
    mask = np.zeros((96, 96), np.uint8)
    mask[9:87, 42:54] = 1
    rotation = cv2.getRotationMatrix2D((47.5, 47.5), 7.5, 1)
    other = cv2.warpAffine(mask, rotation, (96, 96), flags=cv2.INTER_NEAREST)
    first, second = [np.zeros((96, 96, 3), np.uint8) for _ in range(2)]
    first[mask > 0] = (180, 35, 70)
    second[other > 0] = (180, 35, 70)
    result = v20.compare_partial_evidence(first, mask, second, other)
    assert result.shape_score >= 0.8
    assert result.status == "consistent"


@pytest.mark.parametrize(
    "invalid",
    [None, "bad", np.zeros((63, 64, 3), np.uint8), np.zeros((64, 64, 3), np.float32)],
)
def test_invalid_or_missing_pair_scores_are_null(invalid):
    rgb, mask = scene()
    first = v20.compare_partial_evidence(invalid, mask, rgb, mask)
    assert first == v20.PartialEvidence()
    assert v20.compare_partial_evidence(rgb, None, rgb, mask) == v20.PartialEvidence()
    assert (
        v20.compare_partial_evidence(rgb, mask.astype(np.float32), rgb, mask)
        == v20.PartialEvidence()
    )


def test_bounded_pair_downsamples_oversized_native_representation():
    smaller_rgb, smaller_mask = scene(64)
    rgb = cv2.resize(smaller_rgb, (650, 650), interpolation=cv2.INTER_NEAREST)
    mask = cv2.resize(smaller_mask, (650, 650), interpolation=cv2.INTER_NEAREST)
    result = v20.compare_partial_evidence(rgb, mask, smaller_rgb, smaller_mask)
    assert result.shape_score is not None
    assert 0 <= result.appearance_score <= 1
    overlarge = np.zeros((1001, 1000, 3), np.uint8)
    assert (
        v20.compare_partial_evidence(overlarge, None, rgb, mask)
        == v20.PartialEvidence()
    )


def test_shape_and_inconclusive_reasons(monkeypatch):
    rgb, mask = scene()
    monkeypatch.setattr(v20, "_shape_agreement", lambda *args: 0.39)
    result = v20.compare_partial_evidence(rgb, mask, rgb, mask)
    assert result.status == "inconsistent"
    assert result.reason == "shape_conflict"
    monkeypatch.setattr(v20, "_shape_agreement", lambda *args: 0.50)
    result = v20.compare_partial_evidence(rgb, mask, rgb, mask)
    assert result.status == "unavailable"
    assert result.reason == "inconclusive_pair"
    clipped, clipped_mask = scene(clipped=True)
    monkeypatch.setattr(v20, "_shape_agreement", lambda *args: 0.20)
    result = v20.compare_partial_evidence(clipped, clipped_mask, rgb, mask)
    assert result.status == "unavailable"
    assert result.reason == "inconclusive_pair"


def test_internal_occlusion_is_not_detected_as_border_clipping():
    rgb, mask = scene()
    occluded = mask.copy()
    # Interior missing observation does not meet the observable border proxy.
    occluded[25:40, 25:44] = 0
    modified = rgb.copy()
    modified[occluded == 0] = (48, 60, 55)
    result = v20.compare_partial_evidence(rgb, mask, modified, occluded)
    assert not result.partial
    assert result.shape_score is not None


def test_dark_foreground_has_no_unobserved_hole_filling():
    rgb = np.full((64, 64, 3), 28, np.uint8)
    rgb[12:52, 0:40] = (4, 18, 30)
    rgb[22:36, 12:28] = 28
    # Foreground contrast is too weak to qualify as a reliable observation.
    result = v20.estimate_partial_mask(rgb, bbox(rgb), contour_result=missing())
    assert result.mask is None or not np.any(result.mask[22:36, 12:28])


def test_nonbinary_mask_and_bad_image_channels_fail_closed():
    rgb, mask = scene()
    malformed = mask.copy()
    malformed[0, 0] = 2
    assert (
        v20.compare_partial_evidence(rgb, malformed, rgb, mask) == v20.PartialEvidence()
    )
    assert (
        v20.compare_partial_evidence(rgb[:, :, :2], mask, rgb, mask)
        == v20.PartialEvidence()
    )


def test_crop_small_appearance_core_is_unavailable():
    rgb = np.zeros((64, 64, 3), np.uint8)
    mask = np.zeros((64, 64), np.uint8)
    for x in range(5, 59, 3):
        mask[6:58, x] = 1
    mask[6, 5:59] = 1
    rgb[mask > 0] = (180, 35, 70)
    result = v20.compare_partial_evidence(rgb, mask, rgb, mask)
    assert result == v20.PartialEvidence()


def test_textured_corners_allow_independently_corroborated_border():
    rgb, truth = scene()
    checkerboard = np.indices((5, 5)).sum(axis=0) % 2 == 0
    for ys, xs in (
        (slice(0, 5), slice(0, 5)),
        (slice(0, 5), slice(-5, None)),
        (slice(-5, None), slice(0, 5)),
        (slice(-5, None), slice(-5, None)),
    ):
        patch = rgb[ys, xs]
        patch[checkerboard] = (120, 115, 115)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    assert v20._corner_background(lab) is None
    assert v20._pooled_border_background(lab) is not None
    result = v20.estimate_partial_mask(rgb, bbox(rgb), contour_result=missing())
    assert result.status == "estimated"
    assert _mask_iou(result.mask, truth) == 1


def test_pooled_border_requires_three_independent_side_votes():
    # Two opposed colour populations dominate individual sides.
    lab = np.full((64, 64, 3), (100, 128, 128), np.float32)
    lab[0, 1:-1] = (75, 120, 120)
    lab[-1, 1:-1] = (125, 136, 136)
    # Force half of the two remaining sides farther from the pooled median.
    lab[1:33, 0] = (65, 110, 110)
    lab[32:-1, -1] = (135, 146, 146)
    assert v20._pooled_border_background(lab) is None


def test_same_silhouette_different_texture_is_conflict():
    mask = np.zeros((80, 80), np.uint8)
    cv2.circle(mask, (40, 40), 27, 1, -1)
    smooth = np.full((80, 80, 3), 34, np.uint8)
    smooth[mask > 0] = (130, 50, 45)
    patterned = smooth.copy()
    y, x = np.indices(mask.shape)
    alternating = (x // 3 + y // 3) % 2 == 0
    patterned[(mask > 0) & alternating] = (200, 95, 85)
    patterned[(mask > 0) & ~alternating] = (60, 15, 12)
    result = v20.compare_partial_evidence(smooth, mask, patterned, mask)
    assert result.shape_score == 1
    assert result.appearance_score < 0.35
    assert result.reason == "appearance_conflict"


@pytest.mark.parametrize("shape", [(24, 20000), (20000, 24)])
def test_extreme_aspect_ratio_is_unavailable_without_resize_error(shape):
    rgb = np.zeros((*shape, 3), np.uint8)
    mask = np.zeros(shape, np.uint8)
    result = v20.estimate_partial_mask(rgb, bbox(rgb))
    assert result.status == "unavailable"
    assert not result.partial_attempted
    assert result.partial_work_pixels == 0
    assert v20.compare_partial_evidence(rgb, mask, rgb, mask) == v20.PartialEvidence()


def test_vanishing_tiny_normalized_silhouette_is_unavailable():
    mask = np.zeros((64, 1000), np.uint8)
    mask[13:21, 20:980] = 1
    rgb = np.full((*mask.shape, 3), (160, 30, 60), np.uint8)
    rgb[mask > 0] = (180, 35, 70)
    result = v20.compare_partial_evidence(rgb, mask, rgb, mask)
    assert result == v20.PartialEvidence()


def test_foreground_comparison_ignores_background_even_when_downsampling():
    mask = np.zeros((64, 1000), np.uint8)
    mask[13:29, 20:980] = 1
    rgb = np.full((*mask.shape, 3), (160, 30, 60), np.uint8)
    rgb[mask > 0] = (180, 35, 70)
    other = rgb.copy()
    other[mask == 0] = (255, 255, 255)
    reference = v20.compare_partial_evidence(rgb, mask, rgb, mask)
    compared = v20.compare_partial_evidence(rgb, mask, other, mask)
    assert reference.status == "consistent"
    assert compared == reference
    assert compared.appearance_score == 1
