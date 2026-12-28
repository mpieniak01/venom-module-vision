from dataclasses import asdict, replace

import cv2
import numpy as np
import pytest
from test_handoff_geometry import bbox, pattern

from venom_module_vision import region_search
from venom_module_vision.cross_view_calibration import (
    CrossViewProposal,
    inspect_cross_view,
)
from venom_module_vision.region_search import (
    MAX_HYPOTHESES,
    inspect_region_candidates,
)


@pytest.mark.parametrize("position", [(0, 0), (200, 160), (0, 160)])
def test_shared_region_in_distinct_positions(position):
    image = pattern(19)
    first = np.full((340, 420, 3), 208, np.uint8)
    second = first.copy()
    first[20:180, 20:220] = image
    x, y = position
    second[y : y + 160, x : x + 200] = np.clip(
        image.astype(float) * 0.8 + 14, 0, 255
    ).astype(np.uint8)
    result = inspect_region_candidates(
        first, bbox(first), second, [("target", bbox(second))]
    )
    assert result.status == "proposal_supported", result
    assert result.candidate_id == "target"
    assert result.hypotheses_planned == result.hypotheses_executed == 25
    assert result.descriptions_attempted == 10
    candidate = result.candidates[0]
    assert candidate.supported_hypotheses > 0
    assert candidate.hypotheses_evaluable >= candidate.supported_hypotheses
    assert sum(count for _, count in candidate.hypothesis_reasons) == 25
    assert all(
        0 <= coordinate <= 1
        for roi in (candidate.reference_roi, candidate.candidate_roi)
        for coordinate in roi
    )
    assert set(asdict(candidate)) == {
        "candidate_id",
        "status",
        "reason",
        "hypotheses_planned",
        "hypotheses_executed",
        "hypotheses_evaluable",
        "supported_hypotheses",
        "reference_roi",
        "candidate_roi",
        "hypothesis_reasons",
    }


def test_roi_is_normalized_to_full_image():
    image = pattern(11)
    first = np.full((240, 260, 3), 127, np.uint8)
    second = np.full((220, 280, 3), 127, np.uint8)
    first[20:180, 30:230] = image
    second[40:200, 70:270] = image
    result = inspect_region_candidates(
        first, (30, 20, 230, 180), second, [("target", (70, 40, 270, 200))]
    )
    candidate = result.candidates[0]
    assert result.status == "proposal_supported", result
    assert candidate.reference_roi == (30 / 260, 20 / 240, 230 / 260, 180 / 240)
    assert candidate.candidate_roi == (70 / 280, 40 / 220, 270 / 280, 200 / 220)


def test_wrong_pattern_and_duplicate_candidate_are_not_identity():
    image = pattern(11)
    unrelated = pattern(31)
    result = inspect_region_candidates(
        image, bbox(image), unrelated, [("other", bbox(unrelated))]
    )
    assert result.status == "abstain", result
    assert result.reason == "no_supported_candidate"
    repeated = np.hstack((image, image))
    candidates = [("a", (0, 0, 200, 160)), ("b", (200, 0, 400, 160))]
    result = inspect_region_candidates(image, bbox(image), repeated, candidates)
    assert result.status == "ambiguous", result
    assert result.candidate_id is None
    reordered = inspect_region_candidates(
        image, bbox(image), repeated, candidates[::-1]
    )
    assert replace(reordered, elapsed_ms=result.elapsed_ms) == result
    assert all(c.hypotheses_executed == 25 for c in reordered.candidates)


def test_unevaluable_candidate_blocks_supported_other_candidate():
    image = pattern(11)
    flat = np.full_like(image, 127)
    candidates = [("match", (0, 0, 200, 160)), ("flat", (200, 0, 400, 160))]
    result = inspect_region_candidates(
        image, bbox(image), np.hstack((image, flat)), candidates
    )
    assert result.status == "abstain" and result.reason == "candidate_not_evaluable"
    assert result.hypotheses_executed == result.hypotheses_planned == 50
    assert result.candidate_id is None
    assert [row.status for row in result.candidates] == [
        "unavailable",
        "proposal_supported",
    ]


def test_preflight_hypothesis_limits_and_candidate_validation(monkeypatch):
    image = pattern(11)
    candidates = [(str(index), bbox(image)) for index in range(4)]
    monkeypatch.setattr(
        region_search, "_describe_view", lambda _: pytest.fail("unplanned work")
    )
    result = inspect_region_candidates(
        image, bbox(image), image, candidates, max_hypotheses=99
    )
    assert result.reason == "hypothesis_budget_exceeded"
    assert result.hypotheses_planned == MAX_HYPOTHESES == 100
    assert result.hypotheses_executed == result.descriptions_attempted == 0
    assert (
        inspect_region_candidates(
            image, bbox(image), image, candidates + [("5", bbox(image))]
        ).reason
        == "candidate_count_out_of_bounds"
    )
    assert (
        inspect_region_candidates(
            image, bbox(image), image, [], max_hypotheses=101
        ).reason
        == "invalid_hypothesis_budget"
    )
    for malformed in (None, "x", 42, [42]):
        assert (
            inspect_region_candidates(image, bbox(image), image, malformed).reason
            == "invalid_candidates"
        )
    assert (
        inspect_region_candidates(image, bbox(image), image, [("", bbox(image))]).reason
        == "invalid_candidate_id"
    )
    assert (
        inspect_region_candidates(image, bbox(image), image, [candidates[0]] * 2).reason
        == "duplicate_candidate_id"
    )
    assert (
        inspect_region_candidates(image, (0, 0, 20, 30), image, candidates).reason
        == "reference_unavailable"
    )
    bad = [candidates[0], ("bad", (0, 0, 20, 30))]
    result = inspect_region_candidates(image, bbox(image), image, bad)
    assert result.reason == "candidate_unavailable"
    assert result.hypotheses_executed == 0
    assert result.candidates[1].status == "unavailable"


def test_maximum_plan_caches_descriptions_and_executes_every_hypothesis(monkeypatch):
    image = pattern(11)
    described = []
    compared = []

    def describe(rgb):
        described.append(rgb.shape)
        return object(), 32, "described"

    def compare(first, second):
        compared.append((first, second))
        return CrossViewProposal(
            status="proposal_supported", reason="heldout_features_supported"
        )

    monkeypatch.setattr(region_search, "_describe_view", describe)
    monkeypatch.setattr(region_search, "_inspect_described_views", compare)
    result = inspect_region_candidates(
        image, bbox(image), image, [(str(index), bbox(image)) for index in range(4)]
    )
    assert result.status == "ambiguous"
    assert len(described) == result.descriptions_attempted == 25
    assert (
        len(compared) == result.hypotheses_executed == result.hypotheses_planned == 100
    )


def test_partial_runtime_failure_cannot_support_a_candidate(monkeypatch):
    image = pattern(11)
    probes = 0

    def compare(first, second):
        nonlocal probes
        probes += 1
        if probes == 25:
            raise cv2.error("test runtime failure")
        return CrossViewProposal(
            status="proposal_supported", reason="heldout_features_supported"
        )

    monkeypatch.setattr(region_search, "_inspect_described_views", compare)
    result = inspect_region_candidates(
        image, bbox(image), image, [("target", bbox(image))]
    )
    assert result.hypotheses_executed == 25
    assert result.status == "abstain", result
    assert result.candidates[0].status == "unavailable"
    assert result.candidates[0].supported_hypotheses == 24


def test_small_valid_box_uses_only_native_full_hypothesis(monkeypatch):
    image = np.zeros((60, 60, 3), np.uint8)
    monkeypatch.setattr(
        region_search, "_describe_view", lambda _: (None, None, "weak_texture")
    )
    result = inspect_region_candidates(
        image, bbox(image), image, [("target", bbox(image))]
    )
    assert result.status == "abstain"
    assert result.hypotheses_executed == result.hypotheses_planned == 1
    assert result.descriptions_attempted == 2


@pytest.mark.parametrize("failed_tile", [False, True])
def test_failed_feature_budget_needs_covered_tiles(monkeypatch, failed_tile):
    image = pattern(11)
    descriptions = 0

    def describe(rgb):
        nonlocal descriptions
        descriptions += 1
        # The tenth description is the last candidate tile. All other
        # windows are evaluable and have supporting geometry.
        if failed_tile and descriptions == 10:
            return None, 650, "feature_work_limit"
        return object(), 32, "described"

    def compare(first, second):
        if second[0] is None:
            return CrossViewProposal(reason="second_feature_work_limit")
        return CrossViewProposal(
            status="proposal_supported", reason="heldout_features_supported"
        )

    monkeypatch.setattr(region_search, "_describe_view", describe)
    monkeypatch.setattr(region_search, "_inspect_described_views", compare)
    result = inspect_region_candidates(
        image, bbox(image), image, [("target", bbox(image))]
    )
    candidate = result.candidates[0]
    assert candidate.hypotheses_executed == 25
    if failed_tile:
        assert candidate.supported_hypotheses == candidate.hypotheses_evaluable == 20
        assert result.status == "abstain"
        assert candidate.status == "unavailable"
    else:
        assert candidate.supported_hypotheses == 25
        assert result.status == "proposal_supported"
        assert result.candidate_id == "target"


def test_tiles_recover_shared_region_when_whole_view_is_weak():
    first = np.full((800, 800, 3), 208, np.uint8)
    second = first.copy()
    shared = pattern(19)
    first[5:165, 5:205] = shared
    second[630:790, 590:790] = shared
    for offset in range(220, 600, 200):
        first[offset : offset + 160, offset : offset + 200] = pattern(offset)
        second[offset - 160 : offset, offset - 100 : offset + 100] = pattern(offset + 1)
    assert inspect_cross_view(first, second).status == "abstain"
    result = inspect_region_candidates(
        first, bbox(first), second, [("target", bbox(second))]
    )
    assert result.status == "proposal_supported", result
    support = result.candidates[0]
    assert support.reference_roi == (0.0, 0.0, 0.75, 0.75)
    assert support.candidate_roi == (0.25, 0.25, 1.0, 1.0)


def test_two_occurrences_inside_one_bbox_remain_ambiguous():
    image = pattern(11)
    repeated = np.hstack((image, image))
    result = inspect_region_candidates(
        image, bbox(image), repeated, [("repeated", bbox(repeated))]
    )
    assert result.status == "ambiguous", result
    assert result.candidates[0].reason == "ambiguous_feature_location"
    assert result.candidate_id is None


def test_full_crop_budget_failure_can_be_recovered_by_tiles(monkeypatch):
    image = pattern(11)

    def describe(rgb):
        if rgb.shape == image.shape:
            return None, 650, "feature_work_limit"
        return object(), 32, "described"

    monkeypatch.setattr(region_search, "_describe_view", describe)

    def compare(first, second):
        if first[0] is None or second[0] is None:
            return CrossViewProposal(reason="feature_work_limit")
        return CrossViewProposal(
            status="proposal_supported", reason="heldout_features_supported"
        )

    monkeypatch.setattr(region_search, "_inspect_described_views", compare)
    result = inspect_region_candidates(
        image, bbox(image), image, [("target", bbox(image))]
    )
    assert result.candidate_id == "target"
    assert result.hypotheses_executed == 25
    assert result.candidates[0].hypotheses_evaluable == 16


def test_description_failure_blocks_partial_support(monkeypatch):
    image = pattern(11)
    calls = 0

    def describe(rgb):
        nonlocal calls
        calls += 1
        if calls == 10:
            raise cv2.error("synthetic runtime failure")
        return object(), 32, "described"

    def compare(first, second):
        if second[0] is None:
            return CrossViewProposal(reason="second_description_failed")
        return CrossViewProposal(
            status="proposal_supported", reason="heldout_features_supported"
        )

    monkeypatch.setattr(region_search, "_describe_view", describe)
    monkeypatch.setattr(region_search, "_inspect_described_views", compare)
    result = inspect_region_candidates(
        image, bbox(image), image, [("target", bbox(image))]
    )
    assert result.candidates[0].supported_hypotheses == 20
    assert result.status == "abstain"
    assert result.candidates[0].status == "unavailable"
