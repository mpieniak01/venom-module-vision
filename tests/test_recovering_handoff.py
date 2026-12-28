from dataclasses import asdict, replace

import cv2
import numpy as np
import pytest
from test_foreground_search import mount
from test_handoff_geometry import bbox, pattern

from venom_module_vision import recovering_handoff as v16
from venom_module_vision.contrastive_handoff import inspect_contrastive_candidates
from venom_module_vision.instance_masks import estimate_instance_mask


def circle():
    image = np.full((220, 280, 3), 30, np.uint8)
    truth = np.zeros(image.shape[:2], np.uint8)
    cv2.circle(truth, (135, 110), 70, 1, -1)
    image[truth > 0] = 190
    return image, truth


def test_recover_irregular_mask_is_bounded_repeatable_and_read_only():
    image, truth = circle()
    cheap = estimate_instance_mask(image, bbox(image))
    assert cheap.status == "unavailable"
    first = v16.recover_instance_mask(image, bbox(image), cheap)
    second = v16.recover_instance_mask(image, bbox(image), cheap)
    assert first.status == "estimated", first
    assert first.recovery_attempted
    assert first.strategy == "refined_color_agreement"
    assert np.array_equal(first.mask, second.mask)
    assert v16._mask_iou(first.mask, truth) > 0.95
    assert not first.mask.flags.writeable


def test_preserve_cheap_mask_or_ambiguity_without_refinement(monkeypatch):
    image = np.full((220, 280, 3), 30, np.uint8)
    image[40:180, 50:225] = 200
    cheap = estimate_instance_mask(image, bbox(image))
    ambiguous = replace(
        cheap, mask=None, status="ambiguous", reason="multiple_boundaries"
    )

    def unexpected(*args, **kwargs):
        pytest.fail("accepted/ambiguous cheap masks must not call recovery")

    monkeypatch.setattr(v16, "_recovery_result", unexpected)
    kept = v16.recover_instance_mask(image, bbox(image), cheap)
    assert kept.mask is cheap.mask
    assert (kept.status, kept.reason, kept.strategy) == (
        cheap.status,
        cheap.reason,
        cheap.strategy,
    )
    assert not kept.recovery_attempted
    unresolved = v16.recover_instance_mask(image, bbox(image), ambiguous)
    assert unresolved.status == "ambiguous"
    assert not unresolved.recovery_attempted and unresolved.mask is None


def test_independent_estimates_disagree_without_recovering(monkeypatch):
    image, truth = circle()
    cheap = estimate_instance_mask(image, bbox(image))
    unrelated = np.roll(truth, 95, axis=1)
    monkeypatch.setattr(
        v16, "_border_color", lambda crop: (unrelated, "color_region_supported")
    )
    result = v16.recover_instance_mask(image, bbox(image), cheap)
    assert result.status == "ambiguous"
    assert result.reason == "recovery_region_disagreement"
    assert result.mask is None and result.recovery_attempted


def test_flat_crop_and_hint_only_fallback_are_unavailable():
    image = np.full((220, 280, 3), 127, np.uint8)
    cheap = estimate_instance_mask(image, bbox(image))
    hint = np.zeros(image.shape[:2], dtype=np.uint8)
    hint[40:180, 40:200] = 1
    for semantic_hint in (None, hint):
        result = v16.recover_instance_mask(image, bbox(image), cheap, semantic_hint)
        assert result.status == "unavailable"
        assert result.mask is None and result.recovery_attempted


def test_recovery_limit_does_not_attempt_work(monkeypatch):
    image, _ = circle()
    cheap = estimate_instance_mask(image, bbox(image))
    monkeypatch.setattr(v16, "MAX_INSTANCE_INPUT_PIXELS", 8)
    result = v16.recover_instance_mask(image, bbox(image), cheap)
    assert result.reason == "input_work_limit"
    assert result.mask is None and not result.recovery_attempted


def compare(first, mask, second, other_mask, *, veto=True):
    return v16.inspect_target_context_candidates(
        first,
        bbox(first),
        second,
        [("target", bbox(second))],
        mask,
        {"target": other_mask},
        use_context_veto=veto,
    )


def test_ablation_is_exact_v15_local_and_shared_context_does_not_veto():
    first, mask = mount(pattern(11), 93, 10, 10)
    v15_local = inspect_contrastive_candidates(
        first,
        bbox(first),
        first,
        [("target", bbox(first))],
        mask,
        {"target": mask},
        use_context_veto=False,
    )
    old_veto = inspect_contrastive_candidates(
        first,
        bbox(first),
        first,
        [("target", bbox(first))],
        mask,
        {"target": mask},
    )
    no_context = compare(first, mask, first, mask, veto=False)
    assert asdict(no_context) == {
        **asdict(replace(v15_local, elapsed_ms=no_context.elapsed_ms)),
        "context_evaluated": False,
    }
    assert (
        old_veto.status == "abstain" and old_veto.reason == "context_dominates_target"
    )
    target_context = compare(first, mask, first, mask)
    assert target_context.status == "proposal_supported", target_context
    assert target_context.context_evaluated
    assert target_context.candidates[0].context_matches is None


def test_target_repeated_in_context_vetoes_unique_proposal():
    image = pattern(11)
    first = cv2.resize(pattern(93), (500, 350))
    second = cv2.resize(pattern(94), (500, 350))
    first[20:180, 20:220] = image
    second[20:180, 20:220] = image
    second[170:330, 280:480] = image
    mask = np.zeros(first.shape[:2], dtype=np.uint8)
    mask[20:180, 20:220] = 1
    local = compare(first, mask, second, mask, veto=False)
    assert local.status == "proposal_supported", local
    selective = compare(first, mask, second, mask)
    assert selective.status == "abstain", selective
    assert selective.context_evaluated
    assert selective.reason == "target_repeated_in_context"


def test_unique_local_with_unevaluable_context_is_explicit_abstention():
    rgb = pattern(11)
    mask = np.ones(rgb.shape[:2], dtype=np.uint8)
    assert compare(rgb, mask, rgb, mask, veto=False).status == "proposal_supported"
    result = compare(rgb, mask, rgb, mask)
    assert result.status == "abstain" and result.reason == "context_not_evaluable"
    assert result.context_evaluated


def test_skip_context_on_unresolved_or_ambiguous_local_cohort(monkeypatch):
    rgb, mask = mount(pattern(11), 93, 10, 10)
    unrelated, unrelated_mask = mount(pattern(31), 94, 10, 10)

    def unexpected(*args, **kwargs):
        pytest.fail("context must only run for a unique local proposal")

    monkeypatch.setattr(v16, "_evaluate_winner", unexpected)
    no_match = compare(rgb, mask, unrelated, unrelated_mask)
    assert no_match.status == "abstain" and not no_match.context_evaluated
    missing = compare(rgb, mask, rgb, None)
    assert missing.status == "unavailable" and not missing.context_evaluated
    ambiguous = v16.inspect_target_context_candidates(
        rgb,
        bbox(rgb),
        np.hstack([rgb, rgb]),
        [("a", bbox(rgb)), ("b", (360, 0, 720, 300))],
        mask,
        {"a": mask, "b": mask},
    )
    assert ambiguous.status == "ambiguous" and not ambiguous.context_evaluated


def test_only_winner_is_evaluated(monkeypatch):
    first, mask = mount(pattern(11), 93, 10, 10)
    other, other_mask = mount(pattern(31), 94, 10, 10)
    calls = []
    original = v16._evaluate_winner

    def track(row, *args):
        calls.append(row.candidate_id)
        return original(row, *args)

    monkeypatch.setattr(v16, "_evaluate_winner", track)
    result = v16.inspect_target_context_candidates(
        first,
        bbox(first),
        np.hstack([other, first]),
        [("other", bbox(other)), ("winner", (360, 0, 720, 300))],
        mask,
        {"other": other_mask, "winner": mask},
    )
    assert result.context_evaluated and calls == ["winner"]
    assert result.status in ("abstain", "proposal_supported")
    assert result.candidate_id in (None, "winner")
    assert result.candidates[0].target_context_reason is None


def test_color_recovery_requires_closed_component_and_agreeing_thresholds(monkeypatch):
    image, truth = circle()
    cheap = estimate_instance_mask(image, bbox(image))
    monkeypatch.setattr(v16, "estimate_instance_mask", lambda *args, **kwargs: cheap)
    result = v16.recover_instance_mask(image, bbox(image), cheap)
    assert result.status == "estimated" and result.strategy == "stable_border_color"
    assert np.array_equal(result.mask, truth)

    two_regions = np.full(image.shape, 30, dtype=np.uint8)
    cv2.circle(two_regions, (65, 110), 43, (190, 190, 190), -1)
    cv2.circle(two_regions, (200, 110), 43, (190, 190, 190), -1)
    result = v16.recover_instance_mask(two_regions, bbox(two_regions), cheap)
    assert result.status == "ambiguous"
    assert result.reason == "multiple_color_components"

    touching = image.copy()
    touching[80:140, :135] = 190
    result = v16.recover_instance_mask(touching, bbox(touching), cheap)
    assert result.status == "unavailable"


def test_recovery_keeps_refinement_when_color_not_evaluable_and_respects_ambiguity(
    monkeypatch,
):
    image, truth = circle()
    cheap = estimate_instance_mask(image, bbox(image))
    monkeypatch.setattr(
        v16, "_border_color", lambda crop: (None, "color_region_unavailable")
    )
    result = v16.recover_instance_mask(image, bbox(image), cheap)
    assert result.status == "estimated"
    assert result.strategy == "seeded_grabcut"
    assert v16._mask_iou(result.mask, truth) > 0.95
    ambiguous = replace(cheap, status="ambiguous", reason="refinement_disagreement")
    monkeypatch.setattr(
        v16, "estimate_instance_mask", lambda *args, **kwargs: ambiguous
    )
    result = v16.recover_instance_mask(image, bbox(image), cheap)
    assert result.status == "ambiguous"
    assert result.reason == "refinement_disagreement" and result.recovery_attempted


def test_recovery_errors_and_invalid_inputs_are_explicit(monkeypatch):
    image, _ = circle()
    cheap = estimate_instance_mask(image, bbox(image))
    assert (
        v16.recover_instance_mask(image, (0, 0, 1, 1), cheap).reason == "invalid_input"
    )
    invalid = replace(cheap, status="estimated", mask=np.ones((1, 1), np.uint8))
    assert (
        v16.recover_instance_mask(image, bbox(image), invalid).reason
        == "invalid_cheap_mask"
    )
    skipped = replace(cheap, reason="invalid_semantic_hint")
    assert not v16.recover_instance_mask(image, bbox(image), skipped).recovery_attempted
    assert (
        v16.recover_instance_mask(
            image, bbox(image), cheap, np.zeros((1, 1), np.uint8)
        ).reason
        == "invalid_semantic_hint"
    )

    def failure(*args, **kwargs):
        raise cv2.error("injected")

    monkeypatch.setattr(v16, "_border_color", failure)
    result = v16.recover_instance_mask(image, bbox(image), cheap)
    assert result.reason == "recovery_failed" and result.recovery_attempted


def test_context_errors_cannot_promote_or_change_a_local_winner(monkeypatch):
    first, mask = mount(pattern(11), 93, 10, 10)

    def failure(*args, **kwargs):
        raise cv2.error("injected")

    monkeypatch.setattr(v16, "_winner_context", failure)
    result = compare(first, mask, first, mask)
    assert (
        result.status == "abstain" and result.reason == "context_geometry_unavailable"
    )
    assert result.context_evaluated and result.candidate_id is None
