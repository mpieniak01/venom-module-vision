from dataclasses import asdict, replace

import cv2
import numpy as np
import pytest
from test_foreground_search import mount
from test_handoff_geometry import bbox, pattern

from venom_module_vision import budgeted_handoff as v17
from venom_module_vision.contrastive_handoff import inspect_contrastive_candidates
from venom_module_vision.instance_masks import estimate_instance_mask


def circle(side):
    image = np.full((side, side, 3), 30, np.uint8)
    truth = np.zeros(image.shape[:2], np.uint8)
    cv2.circle(truth, (side // 2, side // 2), side // 3, 1, -1)
    image[truth > 0] = 190
    return image, truth


@pytest.mark.parametrize("side", [32, 40, 220])
def test_color_fallback_closed_region_without_grabcut(side, monkeypatch):
    image, truth = circle(side)
    cheap = estimate_instance_mask(image, bbox(image))
    assert cheap.status == "unavailable"

    def unexpected(*args, **kwargs):
        pytest.fail("the V17 mask must never call GrabCut")

    monkeypatch.setattr(cv2, "grabCut", unexpected)
    first = v17.estimate_budgeted_mask(image, bbox(image), cheap)
    second = v17.estimate_budgeted_mask(image, bbox(image))
    assert first.status == "estimated" and first.fallback_attempted
    assert first.strategy == "stable_border_color"
    assert first.fallback_work_pixels == side * side
    assert np.array_equal(first.mask, truth)
    assert np.array_equal(first.mask, second.mask)
    assert not first.mask.flags.writeable


def test_keep_existing_mask_pixels_and_ambiguity(monkeypatch):
    image = np.full((100, 120, 3), 30, np.uint8)
    image[20:80, 20:100] = 200
    cheap = estimate_instance_mask(image, bbox(image))
    assert cheap.mask is not None

    def unexpected(*args, **kwargs):
        pytest.fail("accepted or ambiguous masks cannot invoke the fallback")

    monkeypatch.setattr(v17, "_border_color", unexpected)
    reused = v17.estimate_budgeted_mask(image, bbox(image), cheap)
    assert reused.mask is cheap.mask and not reused.fallback_attempted
    mutable = cheap.mask * 255
    copied = v17.estimate_budgeted_mask(
        image, bbox(image), replace(cheap, mask=mutable)
    )
    assert np.array_equal(copied.mask, mutable)
    assert mutable.flags.writeable and not copied.mask.flags.writeable
    uncertain = v17.estimate_budgeted_mask(
        image,
        bbox(image),
        replace(cheap, status="ambiguous", mask=None, reason="multiple_boundaries"),
    )
    assert uncertain.status == "ambiguous" and not uncertain.fallback_attempted
    assert uncertain.reason == "multiple_boundaries" and uncertain.mask is None


def test_fallback_rejects_weak_open_and_multiple_regions():
    image, _ = circle(220)
    flat = np.full(image.shape, 127, np.uint8)
    opened = image.copy()
    opened[100:120, :110] = 190
    two = np.full(image.shape, 30, np.uint8)
    cv2.circle(two, (55, 110), 34, (190, 190, 190), -1)
    cv2.circle(two, (165, 110), 34, (190, 190, 190), -1)
    for rgb in (flat, opened, two):
        result = v17.estimate_budgeted_mask(rgb, bbox(rgb))
        assert result.mask is None and result.fallback_attempted
        assert result.status == ("ambiguous" if rgb is two else "unavailable")


def test_input_limits_and_invalid_prior_skip_fallback(monkeypatch):
    image, _ = circle(220)
    cheap = estimate_instance_mask(image, bbox(image))
    invalid_crop = v17.estimate_budgeted_mask(image, (0, 0, 31, 220), cheap)
    assert (
        invalid_crop.reason == "invalid_input" and not invalid_crop.fallback_attempted
    )
    flat = np.zeros((32, 900, 3), np.uint8)
    narrow = v17.estimate_budgeted_mask(flat, bbox(flat))
    assert narrow.reason == "work_shape_unsupported" and not narrow.fallback_attempted
    invalid = v17.estimate_budgeted_mask(
        image,
        bbox(image),
        replace(cheap, status="estimated", mask=np.ones((1, 1), np.uint8)),
    )
    assert invalid.reason == "invalid_cheap_mask" and not invalid.fallback_attempted
    skipped = v17.estimate_budgeted_mask(
        image, bbox(image), replace(cheap, reason="invalid_semantic_hint")
    )
    assert skipped.reason == "invalid_semantic_hint" and not skipped.fallback_attempted
    monkeypatch.setattr(v17, "MAX_INSTANCE_INPUT_PIXELS", 8)
    limited = v17.estimate_budgeted_mask(image, bbox(image), cheap)
    assert limited.reason == "input_work_limit" and not limited.fallback_attempted


def test_fallback_failure_preserves_work_receipt(monkeypatch):
    image, _ = circle(220)
    cheap = estimate_instance_mask(image, bbox(image))

    def fail(*args):
        raise cv2.error("injected")

    monkeypatch.setattr(v17, "_border_color", fail)
    result = v17.estimate_budgeted_mask(image, bbox(image), cheap)
    assert result.reason == "fallback_failed" and result.fallback_attempted
    assert result.fallback_work_pixels == 220**2 and result.mask is None


def compare(first, mask, second, other_mask, *, veto=True):
    return v17.inspect_budgeted_candidates(
        first,
        bbox(first),
        second,
        [("target", bbox(second))],
        mask,
        {"target": other_mask},
        use_context_veto=veto,
    )


def test_ablation_is_exact_v15_local_and_global_background_veto_restored():
    rgb, mask = mount(pattern(11), 93, 10, 10)
    local = compare(rgb, mask, rgb, mask, veto=False)
    baseline = inspect_contrastive_candidates(
        rgb,
        bbox(rgb),
        rgb,
        [("target", bbox(rgb))],
        mask,
        {"target": mask},
        use_context_veto=False,
    )
    assert asdict(local) == {
        **asdict(replace(baseline, elapsed_ms=local.elapsed_ms)),
        "context_evaluated": False,
    }
    assert local.status == "proposal_supported"
    result = compare(rgb, mask, rgb, mask)
    assert result.status == "abstain" and result.reason == "context_dominates_target"
    assert result.context_evaluated and result.candidate_id is None
    assert result.candidates[0].context_inliers > 0


def test_context_uses_cached_descriptions_and_checks_only_winner(monkeypatch):
    rgb, mask = mount(pattern(11), 93, 10, 10)
    other, other_mask = mount(pattern(31), 94, 10, 10)
    described = []
    context = []
    original_describe = v17.v15._describe_input
    original_context = v17.v15._context

    def record_describe(crop, supplied):
        result = original_describe(crop, supplied)
        described.append(result)
        return result

    def record_context(image, region, supplied):
        context.append(region)
        return original_context(image, region, supplied)

    monkeypatch.setattr(v17.v15, "_describe_input", record_describe)
    monkeypatch.setattr(v17.v15, "_context", record_context)
    result = v17.inspect_budgeted_candidates(
        rgb,
        bbox(rgb),
        np.hstack([other, rgb]),
        [("other", bbox(other)), ("winner", (360, 0, 720, 300))],
        mask,
        {"other": other_mask, "winner": mask},
    )
    assert len(described) == 3 and len(context) == 2
    assert context[1] == (360, 0, 720, 300)
    assert result.context_evaluated
    assert result.candidate_id in (None, "winner")
    assert result.candidates[0].context_inliers is None


def test_ambiguous_unavailable_and_unsupported_cohorts_skip_context(monkeypatch):
    rgb, mask = mount(pattern(11), 93, 10, 10)
    other, other_mask = mount(pattern(31), 94, 10, 10)

    def unexpected(*args, **kwargs):
        pytest.fail("no context until a unique local proposal exists")

    monkeypatch.setattr(v17.v15, "_context", unexpected)
    no_match = compare(rgb, mask, other, other_mask)
    assert no_match.status == "abstain" and not no_match.context_evaluated
    missing = compare(rgb, mask, rgb, None)
    assert missing.status == "unavailable" and not missing.context_evaluated
    ambiguous = v17.inspect_budgeted_candidates(
        rgb,
        bbox(rgb),
        np.hstack([rgb, rgb]),
        [("a", bbox(rgb)), ("b", (360, 0, 720, 300))],
        mask,
        {"a": mask, "b": mask},
    )
    assert ambiguous.status == "ambiguous" and not ambiguous.context_evaluated
    invalid = v17.inspect_budgeted_candidates(
        rgb, bbox(rgb), rgb, [("a", bbox(rgb)), ("a", bbox(rgb))]
    )
    assert invalid.reason == "invalid_input_or_geometry"


def test_context_unavailable_or_failure_cannot_promote(monkeypatch):
    rgb = pattern(11)
    mask = np.ones(rgb.shape[:2], dtype=np.uint8)
    assert compare(rgb, mask, rgb, mask, veto=False).status == "proposal_supported"
    denied = compare(rgb, mask, rgb, mask)
    assert denied.reason == "context_not_evaluable" and denied.candidate_id is None
    assert denied.context_evaluated

    def fail(*args):
        raise cv2.error("injected")

    monkeypatch.setattr(v17.v15, "_context", fail)
    denied = compare(rgb, mask, rgb, mask)
    assert (
        denied.status == "abstain" and denied.reason == "context_geometry_unavailable"
    )
    assert denied.context_evaluated and denied.candidate_id is None


def test_invalid_cheap_status_and_candidate_masks_are_unavailable():
    rgb, mask = circle(220)
    cheap = estimate_instance_mask(rgb, bbox(rgb))
    invalid = v17.estimate_budgeted_mask(
        rgb, bbox(rgb), replace(cheap, status="invalid")
    )
    assert invalid.reason == "invalid_cheap_result"
    result = v17.inspect_budgeted_candidates(
        rgb, bbox(rgb), rgb, [("target", bbox(rgb))], mask, []
    )
    assert result.reason == "invalid_input_or_geometry"


@pytest.mark.parametrize("lighting", [False, True])
def test_same_target_different_background_survives_full_context(lighting):
    image = pattern(11)
    first, mask = mount(image, 93, 10, 10)
    if lighting:
        image = np.clip(image.astype(float) * 0.75 + 10, 0, 255).astype(np.uint8)
    second, other_mask = mount(image, 94, 150, 130)
    proposed = compare(first, mask, second, other_mask)
    assert proposed.status == "proposal_supported", proposed
    assert proposed.context_evaluated and proposed.candidate_id == "target"
    assert not proposed.candidates[0].context_veto
