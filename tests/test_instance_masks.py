from dataclasses import asdict

import cv2
import numpy as np
import pytest
from test_handoff_geometry import pattern

from venom_module_vision import foreground_search
from venom_module_vision import instance_masks as instance
from venom_module_vision.instance_masks import (
    CHEAP_PEAKS,
    REFINEMENT_PEAKS,
    estimate_instance_mask,
    measure_feature_support,
)


def _rectangle():
    rgb = np.full((220, 280, 3), 30, np.uint8)
    mask = np.zeros(rgb.shape[:2], np.uint8)
    mask[40:180, 50:225] = 1
    rgb[mask > 0] = 200
    return rgb, mask


def _box(rgb):
    return 0, 0, rgb.shape[1], rgb.shape[0]


@pytest.mark.parametrize("refine", [False, True])
def test_closed_boundary_is_image_evidence(refine):
    rgb, expected = _rectangle()
    before = rgb.copy()
    result = estimate_instance_mask(rgb, _box(rgb), refine=refine)
    assert result.status == "estimated"
    assert result.strategy == "boundary"
    assert result.mask.dtype == np.uint8
    assert not result.mask.flags.writeable
    assert np.array_equal(result.mask, expected)
    assert np.array_equal(rgb, before)
    count = REFINEMENT_PEAKS if refine else CHEAP_PEAKS
    assert result.proposals_evaluated <= (count * (count - 1) // 2) ** 2
    assert result.work_pixels == expected.size
    assert result.refinement_iterations == 0
    assert result.area_fraction == pytest.approx(expected.mean())


def test_offset_crop_and_scaled_bound():
    rgb = np.full((720, 900, 3), 30, np.uint8)
    rgb[200:520, 200:700] = 205
    bbox = 40, 30, 860, 680
    result = estimate_instance_mask(rgb, bbox, refine=True)
    assert result.status == "estimated"
    assert result.mask.shape == (650, 820)
    truth = np.zeros((650, 820), np.uint8)
    truth[170:490, 160:660] = 1
    assert instance._mask_iou(truth, result.mask) > 0.96
    assert result.work_pixels <= 512**2


@pytest.mark.parametrize("refine", [False, True])
def test_multiple_candidates_are_ambiguous(refine):
    rgb = np.full((220, 280, 3), 30, np.uint8)
    rgb[25:100, 18:108] = 200
    rgb[110:185, 170:260] = 200
    result = estimate_instance_mask(rgb, _box(rgb), refine=refine)
    assert result.status == "ambiguous"
    assert result.mask is None
    assert result.reason == "multiple_boundaries"


@pytest.mark.parametrize("refine", [False, True])
@pytest.mark.parametrize("transpose", [False, True])
def test_shared_edges_do_not_conceal_two_disjoint_instances(refine, transpose):
    rgb = np.full((200, 300, 3), 30, np.uint8)
    rgb[40:160, 30:130] = 200
    rgb[40:160, 150:250] = 200
    if transpose:
        rgb = rgb.transpose(1, 0, 2).copy()
    result = estimate_instance_mask(rgb, _box(rgb), refine=refine)
    assert result.status == "ambiguous"
    assert result.reason == "multiple_boundaries"
    assert result.mask is None


def test_irregular_boundary_refinement_is_bounded_and_repeatable():
    rgb = np.full((220, 280, 3), 30, np.uint8)
    truth = np.zeros(rgb.shape[:2], np.uint8)
    cv2.circle(truth, (135, 110), 70, 1, -1)
    rgb[truth > 0] = 190
    cheap = estimate_instance_mask(rgb, _box(rgb))
    assert cheap.status == "unavailable"
    results = [estimate_instance_mask(rgb, _box(rgb), refine=True) for _ in range(2)]
    assert results[0].status == "estimated"
    assert results[0].strategy == "seeded_grabcut"
    assert results[0].refinement_iterations == 4
    assert instance._mask_iou(results[0].mask, truth) > 0.95
    assert np.array_equal(results[0].mask, results[1].mask)


@pytest.mark.parametrize("dtype, scale", [(bool, 1), (np.uint8, 255)])
def test_semantic_mask_is_local_read_only_component(dtype, scale):
    rgb, expected = _rectangle()
    hint = (expected * scale).astype(dtype)
    result = estimate_instance_mask(rgb, _box(rgb), hint)
    assert result.status == "estimated"
    assert result.strategy == "semantic_component"
    assert np.array_equal(result.mask, expected)
    assert not result.mask.flags.writeable
    assert hint.flags.writeable
    assert result.work_pixels == expected.size


def test_semantic_hint_rejects_connected_competitors_and_narrow_bridge():
    rgb, _ = _rectangle()
    hint = np.zeros(rgb.shape[:2], np.uint8)
    hint[40:100, 40:115] = 1
    hint[40:100, 170:245] = 1
    for reason in ("multiple_components", "multiple_component_cores"):
        result = estimate_instance_mask(rgb, _box(rgb), hint, refine=True)
        assert result.status == "ambiguous"
        assert result.reason == reason
        assert result.mask is None
        hint[69:71, 115:170] = 1


@pytest.mark.parametrize("refine", [False, True])
def test_flat_crop_without_hint_abstains(refine):
    rgb = np.full((100, 120, 3), 127, np.uint8)
    result = estimate_instance_mask(rgb, _box(rgb), refine=refine)
    assert result.mask is None
    assert result.status == "unavailable"
    assert (
        result.refinement_iterations == 4
        if refine
        else result.refinement_iterations == 0
    )


@pytest.mark.parametrize(
    "hint",
    [
        np.ones((100, 100), np.uint8),
        np.full((220, 280), 2, np.uint8),
        np.ones((220, 280), np.int32),
        "invalid",
    ],
)
def test_invalid_semantic_hint(hint):
    rgb, _ = _rectangle()
    result = estimate_instance_mask(rgb, _box(rgb), hint)
    assert result.reason == "invalid_semantic_hint"
    assert result.mask is None


def test_region_limits_and_bad_crop():
    rgb = np.zeros((1001, 1000, 3), np.uint8)
    result = estimate_instance_mask(rgb, _box(rgb))
    assert (result.status, result.reason, result.work_pixels) == (
        "unavailable",
        "input_work_limit",
        0,
    )
    for bad in ((-1, 0, 80, 80), (0, 0, 3, 3), (0, 1, 2)):
        assert estimate_instance_mask(rgb, bad).reason == "invalid_crop"
    assert estimate_instance_mask("bad", (0, 0, 80, 80)).reason == "invalid_crop"


def test_shape_bound_and_cv_failure(monkeypatch):
    slender = np.zeros((100, 12000, 3), np.uint8)
    assert (
        estimate_instance_mask(slender[:50], _box(slender[:50])).reason
        == "work_shape_unsupported"
    )
    rgb, _ = _rectangle()

    def failure(*args, **kwargs):
        raise cv2.error("injected")

    monkeypatch.setattr(instance, "_boundary_candidates", failure)
    assert estimate_instance_mask(rgb, _box(rgb)).reason == "segmentation_failed"


def test_hint_and_refinement_conflict_abstains():
    rgb, _ = _rectangle()
    hint = np.zeros(rgb.shape[:2], np.uint8)
    hint[20:100, 20:100] = 1
    cheap = estimate_instance_mask(rgb, _box(rgb), hint)
    assert cheap.status == "estimated"
    assert cheap.strategy == "semantic_component"
    assert cheap.proposals_evaluated == 0
    result = estimate_instance_mask(rgb, _box(rgb), hint, refine=True)
    assert result.status == "ambiguous"
    assert result.reason == "semantic_boundary_disagreement"
    assert result.mask is None


def test_empty_or_full_semantic_hint_must_not_be_used_as_evidence():
    rgb, expected = _rectangle()
    for hint in (np.zeros_like(expected), np.ones_like(expected)):
        result = estimate_instance_mask(rgb, _box(rgb), hint)
        assert result.strategy == "boundary"
        assert np.array_equal(result.mask, expected)


@pytest.mark.parametrize(
    "reason,second,expected_reason",
    [
        ("multiple_components", "single_component", "multiple_refined_components"),
        ("region_area_unreliable", "single_component", "refinement_unavailable"),
        ("single_component", "single_component", "refinement_disagreement"),
    ],
)
def test_refinement_disagreement_and_absence(
    monkeypatch, reason, second, expected_reason
):
    rgb, expected = _rectangle()
    other = np.zeros_like(expected)
    other[30:130, 10:60] = 1
    values = iter(
        [(expected if reason == "single_component" else None, reason), (other, second)]
    )
    monkeypatch.setattr(instance, "_grabcut_trial", lambda *args: next(values))
    mask, actual_reason = instance._stable_refinement(rgb)
    assert mask is None
    assert actual_reason == expected_reason


def test_refinement_needs_visible_border(monkeypatch):
    rgb, expected = _rectangle()
    monkeypatch.setattr(
        instance, "_grabcut_trial", lambda *args: (expected, "single_component")
    )
    mask, reason = instance._stable_refinement(np.full_like(rgb, 127))
    assert mask is None
    assert reason == "refinement_border_unobservable"


def test_competing_refined_region_and_hint_abstain(monkeypatch):
    rgb, hint = _rectangle()
    other = np.zeros_like(hint)
    other[25:100, 20:100] = 1
    monkeypatch.setattr(
        instance, "_boundary_candidates", lambda *a: (None, "no_closed_boundary", 1)
    )
    monkeypatch.setattr(
        instance, "_stable_refinement", lambda *a: (other, "stable_refined_region")
    )
    result = estimate_instance_mask(rgb, _box(rgb), hint, refine=True)
    assert result.status == "ambiguous"
    assert result.reason == "semantic_refinement_disagreement"


def test_refinement_unavailable_preserves_explicit_semantic_origin(monkeypatch):
    rgb, hint = _rectangle()
    monkeypatch.setattr(
        instance, "_boundary_candidates", lambda *a: (None, "no_closed_boundary", 1)
    )
    monkeypatch.setattr(
        instance, "_stable_refinement", lambda *a: (None, "refinement_unavailable")
    )
    result = estimate_instance_mask(rgb, _box(rgb), hint, refine=True)
    assert result.strategy == "semantic_component"
    assert result.reason == "refinement_unavailable"


def test_feature_support_compares_same_strict_footprint_and_excludes_payload():
    rgb = pattern(601)
    truth = np.zeros(rgb.shape[:2], np.uint8)
    truth[:, :100] = 1
    same = measure_feature_support(rgb, _box(rgb), truth, truth)
    wrong = measure_feature_support(rgb, _box(rgb), 1 - truth, truth)
    missing = measure_feature_support(rgb, _box(rgb), None, truth)
    assert same.status == wrong.status == missing.status == "measured"
    assert same.retained == same.true_retained == same.truth_supported
    assert same.retained > 0
    assert same.false_retained == wrong.true_retained == missing.retained == 0
    assert wrong.false_retained == wrong.retained
    assert missing.truth_supported == same.truth_supported
    assert set(asdict(same)) == {
        "status",
        "retained",
        "true_retained",
        "false_retained",
        "truth_supported",
    }


def test_feature_support_matches_i6_on_the_same_keypoint_cohort(monkeypatch):
    rgb = pattern(601)
    truth = np.zeros(rgb.shape[:2], dtype=bool)
    truth[:, :100] = True
    interior = [cv2.KeyPoint(x, 50, 3.0) for x in range(25, 75, 4)]
    near_border = [cv2.KeyPoint(95, 50, 3.0), cv2.KeyPoint(1, 50, 3.0)]
    points = interior + near_border

    class Sift:
        def detect(self, _):
            return points

        def detectAndCompute(self, _gray, _mask):
            return points, np.ones((len(points), 128), dtype=np.float32)

    monkeypatch.setattr(cv2, "SIFT_create", lambda **kwargs: Sift())
    _, kept, status = foreground_search._masked_description(rgb, truth)
    audit = measure_feature_support(rgb, _box(rgb), truth, truth)
    assert status == "described"
    assert audit.retained == audit.truth_supported == kept == len(interior)


def test_feature_support_resize_and_invalid_data():
    rgb = cv2.resize(_rectangle()[0], (700, 560))
    truth = np.ones(rgb.shape[:2], bool)
    result = measure_feature_support(rgb, _box(rgb), truth, truth)
    assert result.status == "measured"
    assert result.true_retained == result.retained
    assert (
        measure_feature_support(rgb, _box(rgb), None, truth[1:]).status
        == "invalid_mask"
    )
    assert (
        measure_feature_support(rgb, _box(rgb), truth[1:], truth).status
        == "invalid_mask"
    )
    assert (
        measure_feature_support(rgb, (0, 0, 2, 2), None, truth).status == "invalid_crop"
    )
    big = np.zeros((1001, 1000, 3), np.uint8)
    assert (
        measure_feature_support(
            big, _box(big), None, np.ones(big.shape[:2], bool)
        ).status
        == "input_work_limit"
    )
    slender = np.zeros((50, 12000, 3), np.uint8)
    assert (
        measure_feature_support(
            slender, _box(slender), None, np.ones(slender.shape[:2], bool)
        ).status
        == "work_shape_unsupported"
    )


def test_feature_support_limit_and_cv_failure(monkeypatch):
    rgb, truth = _rectangle()

    class Sift:
        def detect(self, _):
            return [None] * (instance.MAX_FEATURES + 1)

    monkeypatch.setattr(cv2, "SIFT_create", lambda **kwargs: Sift())
    result = measure_feature_support(rgb, _box(rgb), truth, truth)
    assert result.status == "feature_work_limit"

    def failure(**kwargs):
        raise cv2.error("injected")

    monkeypatch.setattr(cv2, "SIFT_create", failure)
    assert (
        measure_feature_support(rgb, _box(rgb), truth, truth).status
        == "measurement_failed"
    )
