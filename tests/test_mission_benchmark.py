"""Synthetic reference masks are separate from the grids sent to the planner."""

from copy import deepcopy
import json
from pathlib import Path

import pytest

from venom_module_vision.mission_benchmark import BenchmarkRequest, benchmark

EXAMPLE = Path(__file__).resolve().parents[1] / "docs/examples/mission-benchmark.json"


@pytest.fixture
def case():
    return json.loads(EXAMPLE.read_bytes())["scenes"][0]


def run(*cases):
    return benchmark(BenchmarkRequest.model_validate({"scenes": list(cases)}))


def test_example_disqualifies_actual_path_even_when_reference_has_a_detour():
    report = benchmark(BenchmarkRequest.model_validate_json(EXAMPLE.read_bytes()))
    assert report.mode == "offline"
    local, combined, loona = report.trials
    assert local.reference_cost_s is not None
    assert local.verdict == "false_admission" and local.unsafe_segments == [1, 2]
    assert combined.verdict == "valid_route" and combined.unsafe_segments == []
    assert loona.verdict == "false_block" and loona.route is None
    summaries = {(s.robot, s.variant): s for s in report.summaries}
    assert summaries["rider-pi", "local"].disqualified
    assert not summaries["rider-pi", "combined"].disqualified
    assert summaries["loona", "local"].false_blocks == 1
    assert not summaries["loona", "local"].disqualified


def test_diagonal_midpoint_collides_although_endpoints_fit(case):
    # Corner distance 1.581 cells at each end and 1.414 midway.
    mission = case["mission"]
    mission.update(
        grid=["........."] * 9,
        cell_m=0.1,
        start={"x": 3, "y": 3, "heading": 1},
        goal={"x": 4, "y": 4},
    )
    mission["profile"].update(radius_m=0.12, margin_m=0.03)
    case["reference_grid"] = ["........."] * 9
    case["reference_grid"][2] = ".....#..."
    result = run(case).trials[0]
    assert result.route.cells == ((3, 3), (4, 4))
    assert result.reference_cost_s is not None
    assert result.unsafe_segments == [0]
    assert result.verdict == "false_admission"


def test_stationary_turn_still_requires_clearance(case):
    mission = case["mission"]
    mission["goal"] = {"x": 1, "y": 2, "heading": 3}
    case["reference_grid"][2] = ".#....."
    result = run(case).trials[0]
    assert result.route.cells == ((1, 2),) and result.route.final_heading == 3
    assert result.reference_cost_s is None and result.unsafe_segments == [0]
    assert result.verdict == "false_admission"


def test_one_failed_case_disqualifies_the_whole_group(case):
    valid = deepcopy(case)
    valid["id"] = "empty"
    valid["reference_grid"] = valid["mission"]["grid"]
    blocked = deepcopy(case)
    blocked["id"] = "blocked"
    blocked["reference_grid"][2] = blocked["mission"]["grid"][2] = ".....#."
    report = run(case, valid, blocked)
    assert report.trials[2].verdict == "valid_block"
    (summary,) = report.summaries
    assert summary.count == 3 and summary.false_admissions == 1
    assert summary.false_blocks == 0 and summary.disqualified


def test_longer_but_valid_path_does_not_count_as_an_error(case):
    case["reference_grid"] = ["......."] * 5
    case["mission"]["grid"][2] = "...?..."
    trial = run(case).trials[0]
    assert trial.route.cost_s > trial.reference_cost_s
    assert trial.verdict == "valid_route"


def test_duplicate_scene_cannot_inflate_denominator(case):
    with pytest.raises(ValueError, match="duplicate_benchmark_case"):
        run(case, case)


def test_same_case_cannot_change_reference_between_variants(case):
    other = deepcopy(case)
    other["variant"] = "combined"
    other["reference_grid"][2] = "......."
    with pytest.raises(ValueError, match="inconsistent_benchmark_setup"):
        run(case, other)


@pytest.mark.parametrize(
    "row,reason",
    [("...", "reference_size_mismatch"), ("...?...", "string_pattern_mismatch")],
)
def test_reference_must_have_exact_dimensions_and_no_unknowns(case, row, reason):
    case["reference_grid"][2] = row
    with pytest.raises(ValueError, match=reason):
        run(case)


def test_estimated_pose_is_not_an_independently_specified_start(case):
    compare = json.loads((EXAMPLE.parent / "mission-compare.json").read_bytes())
    del case["mission"]["start"]
    case["mission"]["pose"] = compare["pose"]
    with pytest.raises(ValueError, match="benchmark_requires_start_and_goal"):
        run(case)


def test_same_narrow_gate_disqualifies_only_the_larger_synthetic_envelope(case):
    # Synthetic footprints. Both centre lines fit, but only one envelope
    # clears the sides of the 0.25 m opening including the stopping margin.
    case["id"] = "gate"
    case["reference_grid"] = ["...#...", "...#...", ".......", "...#...", "...#..."]
    larger = deepcopy(case)
    larger["mission"]["robot"] = "loona"
    larger["mission"]["profile"].update(radius_m=0.1, margin_m=0.025)
    corrected = deepcopy(larger)
    corrected["variant"] = "combined"
    corrected["mission"]["grid"] = corrected["reference_grid"]
    report = run(case, larger, corrected)
    small, large, blocked = report.trials
    assert small.verdict == "valid_route" and small.route.cells == large.route.cells
    assert large.verdict == "false_admission" and large.unsafe_segments == [1, 2]
    assert blocked.verdict == "valid_block" and blocked.route is None
    assert [(s.robot, s.variant) for s in report.summaries if s.disqualified] == [
        ("loona", "local")
    ]
