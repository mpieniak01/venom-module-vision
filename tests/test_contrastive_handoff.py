import json
from dataclasses import asdict, replace

import numpy as np
import pytest
from test_foreground_search import mount
from test_handoff_geometry import bbox, pattern

from venom_module_vision import contrastive_handoff
from venom_module_vision.contrastive_handoff import inspect_contrastive_candidates


def compare(first, mask, second, other_mask, *, veto=True):
    return inspect_contrastive_candidates(
        first,
        bbox(first),
        second,
        [("target", bbox(second))],
        mask,
        {"target": other_mask},
        use_context_veto=veto,
    )


@pytest.mark.parametrize("lighting", [False, True])
def test_same_target_different_context(lighting):
    image = pattern(11)
    first, mask = mount(image, 93, 10, 10)
    if lighting:
        image = np.clip(image.astype(float) * 0.75 + 10, 0, 255).astype(np.uint8)
    second, other_mask = mount(image, 94, 150, 130)
    local = compare(first, mask, second, other_mask, veto=False)
    assert local.status == "proposal_supported", local
    assert local.candidates[0].context_matches is None
    contrastive = compare(first, mask, second, other_mask)
    assert contrastive.status == "proposal_supported", contrastive
    assert contrastive.candidate_id == "target"
    assert contrastive.candidates[0].heldout_inliers >= 8
    assert contrastive.candidates[0].context_veto is False
    assert json.dumps(asdict(contrastive), allow_nan=False)


def test_same_background_with_oracle_mask_does_not_support():
    first, mask = mount(pattern(11), 93, 10, 10)
    second, other_mask = mount(pattern(31), 93, 10, 10)
    for veto in (False, True):
        result = compare(first, mask, second, other_mask, veto=veto)
        assert result.status == "abstain" and result.candidate_id is None
    assert result.candidates[0].context_reason == "heldout_features_supported"


def test_contaminated_mask_and_context_veto():
    first, _ = mount(pattern(11), 93, 10, 10)
    second, _ = mount(pattern(31), 93, 10, 10)
    mask = np.ones(first.shape[:2], dtype=bool)
    # A mistaken foreground region includes shared background. Its excluded
    # context still contains a substantial portion of the same background.
    mask[180:, :] = False
    local = compare(first, mask, second, mask, veto=False)
    assert local.status == "proposal_supported", local
    result = compare(first, mask, second, mask)
    assert result.status == "abstain", result
    assert result.candidates[0].context_veto


def test_order_independent_competing_candidates_and_missing_mask():
    first, mask = mount(pattern(11), 93, 10, 10)
    second = np.hstack([first, first])
    candidates = [("b", (360, 0, 720, 300)), ("a", bbox(first))]
    masks = {"a": mask, "b": mask}
    for veto in (True, False):
        result = inspect_contrastive_candidates(
            first, bbox(first), second, candidates, mask, masks, use_context_veto=veto
        )
        assert result.status == "ambiguous", result
        reversed_result = inspect_contrastive_candidates(
            first,
            bbox(first),
            second,
            candidates[::-1],
            mask,
            masks,
            use_context_veto=veto,
        )
        assert replace(reversed_result, elapsed_ms=result.elapsed_ms) == result
        assert result.candidate_id is None
    masks.pop("b")
    result = inspect_contrastive_candidates(
        first, bbox(first), second, candidates, mask, masks
    )
    assert result.status == "unavailable"
    assert result.candidates[1].candidate_mask_mode == "bbox_proxy"


@pytest.mark.parametrize(
    "mask_mode", ["none", "wrong_shape", "mixed", "empty", "wrong_type", "binary"]
)
def test_mask_validation(mask_mode):
    rgb = pattern(11)
    mask = np.ones(rgb.shape[:2], dtype=np.uint8) * 255
    invalid = {
        "none": None,
        "wrong_shape": mask[:1],
        "mixed": np.where(mask > 0, 13, 0).astype(np.uint8),
        "empty": np.zeros_like(mask),
        "wrong_type": mask.astype(float),
        "binary": mask,
    }[mask_mode]
    result = compare(rgb, invalid, rgb, mask, veto=False)
    assert result.status == (
        "proposal_supported" if mask_mode == "binary" else "unavailable"
    ), result
    if mask_mode == "none":
        assert result.candidates[0].reference_mask_mode == "bbox_proxy"


def test_unavailable_context_blocks_local_only_support():
    rgb = pattern(11)
    mask = np.ones(rgb.shape[:2], dtype=bool)
    local = compare(rgb, mask, rgb, mask, veto=False)
    assert local.status == "proposal_supported"
    result = compare(rgb, mask, rgb, mask)
    assert result.status == "abstain"
    assert result.reason == "context_not_evaluable"


@pytest.mark.parametrize(
    "candidates",
    [
        [],
        "invalid",
        [("a", bbox(pattern(11)))] * 5,
        [("a", (0, 0, 10, 10))],
        [("a", bbox(pattern(11)))] * 2,
        [(None, bbox(pattern(11)))],
        [("a",)],
    ],
)
def test_bad_candidate_input(candidates):
    rgb = pattern(11)
    result = inspect_contrastive_candidates(rgb, bbox(rgb), rgb, candidates)
    assert result.status == "unavailable"


def test_work_limits(monkeypatch):
    rgb = pattern(11)
    mask = np.ones(rgb.shape[:2], dtype=bool)
    monkeypatch.setattr(contrastive_handoff, "MAX_INPUT_PIXELS", 8)
    result = compare(rgb, mask, rgb, mask)
    assert result.status == "unavailable"
    assert result.candidates[0].reason == "input_work_limit"


@pytest.mark.parametrize("dtype", [np.uint8, np.uint64, np.int64])
def test_context_coordinates_are_independent_of_integer_dtype(dtype):
    first, _ = mount(pattern(11), 93, 10, 10)
    second, _ = mount(pattern(11), 94, 10, 10)
    target_box = (10, 10, 210, 170)
    mask = np.ones((160, 200), dtype=bool)

    def evaluate(box):
        return inspect_contrastive_candidates(
            first, box, second, [("target", box)], mask, {"target": mask}
        )

    original = evaluate(target_box)
    converted = evaluate(tuple(dtype(value) for value in target_box))
    assert original.status == "proposal_supported", original
    assert replace(converted, elapsed_ms=original.elapsed_ms) == original
