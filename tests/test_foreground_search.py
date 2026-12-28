from dataclasses import asdict, replace

import cv2
import numpy as np
import pytest
from test_handoff_geometry import bbox, pattern

from venom_module_vision import foreground_search, region_search
from venom_module_vision.cross_view_calibration import CrossViewProposal
from venom_module_vision.foreground_search import (
    MAX_HYPOTHESES,
    inspect_foreground_candidates,
)


def mount(tile, seed, x, y):
    rgb = cv2.resize(pattern(seed), (360, 300))
    h, w = tile.shape[:2]
    rgb[y : y + h, x : x + w] = tile
    mask = np.zeros(rgb.shape[:2], dtype=bool)
    mask[y : y + h, x : x + w] = True
    return rgb, mask


def compare(first, reference_mask, second, candidate_mask):
    return inspect_foreground_candidates(
        first,
        bbox(first),
        second,
        [("target", bbox(second))],
        reference_mask=reference_mask,
        candidate_masks={"target": candidate_mask},
    )


def test_background_only_support_is_refused():
    reference, reference_mask = mount(pattern(11), 93, 10, 10)
    other, other_mask = mount(pattern(31), 93, 10, 10)
    result = compare(reference, reference_mask, other, other_mask)
    candidate = result.candidates[0]
    assert result.status == "abstain" and result.candidate_id is None
    assert candidate.reason == "background_only_support"
    assert candidate.foreground.status == "abstain"
    assert candidate.background.status == "proposal_supported"
    assert result.hypotheses_executed == result.hypotheses_planned == 50
    assert result.descriptions_attempted == 20
    assert set(asdict(candidate)) == {
        "candidate_id",
        "status",
        "reason",
        "mask_mode",
        "foreground",
        "background",
    }


@pytest.mark.parametrize("lighting", [False, True])
def test_shifted_foreground_with_unrelated_background(lighting):
    image = pattern(11)
    first, first_mask = mount(image, 93, 10, 10)
    if lighting:
        image = np.clip(image.astype(float) * 0.75 + 10, 0, 255).astype(np.uint8)
    second, second_mask = mount(image, 94, 150, 130)
    result = compare(first, first_mask, second, second_mask)
    assert result.status == "proposal_supported", result
    assert result.candidate_id == "target"
    assert (
        result.reference_mask_mode == result.candidates[0].mask_mode == "provided_mask"
    )
    assert result.candidates[0].foreground.supported_hypotheses > 0
    assert result.candidates[0].background.status == "abstain"


def test_same_background_and_same_foreground_are_independent():
    image, mask = mount(pattern(11), 93, 10, 10)
    result = compare(image, mask, image, mask.astype(np.uint8) * 255)
    assert result.candidate_id == "target", result
    assert result.candidates[0].foreground.status == "proposal_supported"
    assert result.candidates[0].background.status == "proposal_supported"


def test_unrelated_foreground_and_background():
    first, first_mask = mount(pattern(11), 93, 10, 10)
    second, second_mask = mount(pattern(31), 94, 150, 130)
    result = compare(first, first_mask, second, second_mask)
    assert result.status == "abstain"
    assert result.candidates[0].reason == "no_foreground_support"


def test_unverified_proxy_cannot_support_or_eliminate_a_competitor():
    image, mask = mount(pattern(11), 93, 80, 70)
    proxy = inspect_foreground_candidates(
        image, bbox(image), image, [("a", bbox(image))]
    )
    assert proxy.reference_mask_mode == proxy.candidates[0].mask_mode == "bbox_proxy"
    assert proxy.candidates[0].reason == "foreground_mask_unverified"
    assert proxy.candidates[0].foreground.status == "proposal_supported"
    assert proxy.status == "abstain" and proxy.candidate_id is None
    candidates = [("a", bbox(image)), ("b", (360, 0, 720, 300))]
    result = inspect_foreground_candidates(
        image,
        bbox(image),
        np.hstack([image, image]),
        candidates,
        reference_mask=mask,
        candidate_masks={"a": mask},
    )
    assert result.status == "abstain"
    assert result.reason == "candidate_not_evaluable"
    assert result.candidates[0].status == "proposal_supported"
    assert result.candidates[1].reason == "foreground_mask_unverified"


def test_duplicate_foregrounds_ambiguous_independent_of_order():
    image, mask = mount(pattern(11), 93, 10, 10)
    candidates = [("a", bbox(image)), ("b", (360, 0, 720, 300))]
    masks = {"a": mask, "b": mask}
    other = np.hstack([image, image])
    result = inspect_foreground_candidates(
        image,
        bbox(image),
        other,
        candidates,
        reference_mask=mask,
        candidate_masks=masks,
    )
    assert result.status == "ambiguous", result
    assert result.candidate_id is None
    assert result.reason == "competing_foreground_proposals"
    reordered = inspect_foreground_candidates(
        image,
        bbox(image),
        other,
        candidates[::-1],
        reference_mask=mask,
        candidate_masks=masks,
    )
    assert replace(reordered, elapsed_ms=result.elapsed_ms) == result


def test_flat_foreground_unavailable_despite_shared_background():
    first, first_mask = mount(pattern(11), 93, 10, 10)
    second, second_mask = mount(np.full((160, 200, 3), 127, np.uint8), 93, 10, 10)
    result = compare(first, first_mask, second, second_mask)
    assert result.status == "abstain"
    assert result.candidates[0].reason == "foreground_not_evaluable"
    assert result.candidates[0].background.status in ("proposal_supported", "ambiguous")


def test_full_foreground_mask_has_explicit_unobservable_background():
    image = pattern(11)
    mask = np.ones(image.shape[:2], bool)
    result = compare(image, mask, image, mask)
    assert result.candidate_id == "target"
    assert result.candidates[0].background.status == "unavailable"


@pytest.mark.parametrize(
    "invalid",
    [
        [],
        np.ones((1, 1), bool),
        np.ones((160, 200), float),
        np.full((160, 200), 3, np.uint8),
        np.zeros((160, 200), bool),
    ],
)
def test_invalid_masks_fail_closed(invalid):
    image = pattern(11)
    mask = np.ones(image.shape[:2], bool)
    result = compare(image, invalid, image, mask)
    assert result.reason == "reference_unavailable"
    assert result.hypotheses_planned == result.hypotheses_executed == 0
    result = compare(image, mask, image, invalid)
    assert result.reason == "candidate_unavailable"
    assert result.hypotheses_planned == 50
    assert result.hypotheses_executed == 0
    assert result.candidates[0].mask_mode == "unavailable"


def test_preflight_invalid_inputs_and_complete_plan(monkeypatch):
    image = pattern(11)
    mask = np.ones(image.shape[:2], bool)
    candidates = [(str(index), bbox(image)) for index in range(4)]
    monkeypatch.setattr(
        foreground_search,
        "_masked_description",
        lambda *_: pytest.fail("unplanned work"),
    )
    for budget in (False, 0, MAX_HYPOTHESES + 1):
        assert (
            inspect_foreground_candidates(
                image, bbox(image), image, candidates, max_hypotheses=budget
            ).reason
            == "invalid_hypothesis_budget"
        )
    budget_result = inspect_foreground_candidates(
        image, bbox(image), image, candidates, max_hypotheses=99
    )
    assert budget_result.reason == "hypothesis_budget_exceeded"
    assert budget_result.hypotheses_planned == MAX_HYPOTHESES == 200
    assert budget_result.descriptions_attempted == 0
    assert (
        inspect_foreground_candidates(image, (0, 0, 20, 20), image, candidates).reason
        == "reference_unavailable"
    )
    assert (
        inspect_foreground_candidates(image, bbox(image), image, []).reason
        == "candidate_count_out_of_bounds"
    )
    assert (
        inspect_foreground_candidates(
            image, bbox(image), image, candidates, candidate_masks={"extra": mask}
        ).reason
        == "invalid_candidate_masks"
    )
    assert (
        inspect_foreground_candidates(
            image, bbox(image), image, [("a", (0, 0, 20, 20))]
        ).reason
        == "candidate_unavailable"
    )


def test_ambiguous_foreground_and_failed_description_are_not_supported(monkeypatch):
    image = pattern(11)
    mask = np.ones(image.shape[:2], bool)
    monkeypatch.setattr(
        region_search,
        "_inspect_described_views",
        lambda *_: CrossViewProposal(reason="ambiguous_feature_location"),
    )
    assert compare(image, mask, image, mask).status == "ambiguous"
    monkeypatch.undo()
    monkeypatch.setattr(
        foreground_search,
        "_masked_description",
        lambda *_: (_ for _ in ()).throw(cv2.error("test")),
    )
    result = compare(image, mask, image, mask)
    assert result.status == "abstain"
    assert result.candidates[0].reason == "foreground_not_evaluable"


def test_native_mask_work_limit_and_small_support():
    oversize = np.zeros((1441, 1441, 3), np.uint8)
    small = pattern(11)
    mask = np.ones(small.shape[:2], bool)
    assert compare(oversize, None, small, mask).reason == "reference_unavailable"
    sparse = np.zeros(small.shape[:2], bool)
    sparse[80, 80] = True
    result = compare(small, sparse, small, sparse)
    assert result.candidates[0].foreground.status == "unavailable"


def test_mask_boundary_excludes_exterior_descriptors():
    image = pattern(11)
    mask = np.zeros(image.shape[:2], bool)
    # Thin strips contain texture but no full SIFT descriptor support.
    mask[:, ::4] = True
    result = compare(image, mask, image, mask)
    assert result.candidates[0].foreground.status == "unavailable"
    assert result.candidate_id is None


def test_downsampled_mask_has_foreground_support():
    image = np.full((520, 600, 3), 127, np.uint8)
    image[180:340, 200:400] = pattern(11)
    mask = np.ones(image.shape[:2], bool)
    features, count, reason = foreground_search._masked_description(image, mask)
    assert reason == "described"
    assert features.width == 512
    assert 10 <= count <= 640


def test_background_control_runtime_failure_blocks_foreground_proposal(monkeypatch):
    image, mask = mount(pattern(11), 93, 10, 10)
    original = foreground_search._masked_description

    def describe(rgb, channel_mask):
        if not channel_mask.all():
            raise cv2.error("background runtime error")
        return original(rgb, channel_mask)

    monkeypatch.setattr(foreground_search, "_masked_description", describe)
    result = compare(image, mask, image, mask)
    assert result.status == "abstain"
    assert result.candidates[0].foreground.status == "proposal_supported"
    assert result.candidates[0].reason == "background_control_incomplete"


def test_ambiguous_background_cannot_hide_processing_failure():
    foreground = region_search.RegionCandidateDiagnostic(
        "target",
        "proposal_supported",
        "heldout_features_supported",
        25,
        25,
        25,
        25,
    )
    background = region_search.RegionCandidateDiagnostic(
        "target",
        "ambiguous",
        "ambiguous_feature_location",
        25,
        25,
        24,
        hypothesis_reasons=(("ambiguous_feature_location", 24), ("geometry_failed", 1)),
    )
    assert foreground_search._candidate_status(
        "provided_mask", "provided_mask", foreground, background
    ) == ("unavailable", "background_control_incomplete")
