"""Offline regression logs for map revisions and observed arrival."""

import json
from pathlib import Path

import pytest

from venom_module_vision.mission_replay import ReplayRequest, replay

EXAMPLE = Path(__file__).resolve().parents[1] / "docs/examples/mission-replay.json"


@pytest.fixture(params=["rider-pi", "loona"])
def log(request):
    data = json.loads(EXAMPLE.read_bytes())
    data["mission"]["robot"] = request.param
    for obs in data["observations"]:
        obs["robot"] = request.param
    return data


def run(log):
    return replay(ReplayRequest.model_validate(log))


@pytest.mark.parametrize(
    "change,reason",
    [
        ("....#..", "no_corridor"),
        ("....?..", "no_corridor"),
        (".....#.", "goal_occupied"),
        (".....?.", "no_corridor"),
    ],
)
def test_cutoff_mid_detour_is_terminal_even_if_corridor_reopens(log, change, reason):
    frames = log["observations"]
    assert frames[6]["observed"] == dict(x=3, y=1, heading=0)
    frames[6]["grid"] = [change] * 5
    frames[7]["grid"] = frames[0]["grid"]
    result = run(log)
    assert (result.status, result.reason, result.last_index) == ("halted", reason, 6)
    initial, detour = result.plans
    assert (initial.index, detour.index) == (-1, 0)
    assert detour.route.cells[0] == (2, 2)
    assert initial.route.cells[-1] == detour.route.cells[-1] == (5, 2)


def test_second_blockage_replans_from_current_pose_without_stopping(log):
    frames = log["observations"]
    frames[6]["grid"] = [".......", "....#..", "...#...", ".......", "......."]
    result = run(log | {"observations": frames[:7]})
    assert result.status == "incomplete"
    initial, first, second = result.plans
    assert (4, 1) in first.route.cells
    assert second.index == 6 and not frames[6]["stopped"]
    assert second.route.cells[0] == (3, 1)
    assert (4, 1) not in second.route.cells and (3, 2) not in second.route.cells
    assert second.route.cells[-1] == initial.route.cells[-1] == (5, 2)
    # Logs continuing along the invalidated route cannot count as arrivals.
    assert run(log).reason == "outside_corridor"


def test_stop_requires_unchanged_heading_even_if_goal_allows_any_direction(log):
    frames = log["observations"]
    frames[-1]["observed"]["heading"] = 5
    assert run(log).status == "incomplete"
    frames.append(frames[-1] | dict(captured_ms=11700, now_ms=11730))
    result = run(log)
    assert (result.status, result.last_index) == ("arrived", len(frames) - 1)


def test_fresh_delivery_cannot_hide_a_capture_gap_before_stop(log):
    frames = log["observations"]
    # Each frame arrives fresh and deliveries stay 900 ms apart, but the
    # two observations used to infer a stop were taken 1100 ms apart.
    frames[-2]["captured_ms"] -= 200
    result = run(log)
    assert (result.status, result.reason) == ("halted", "stale")


@pytest.mark.parametrize("mark", ["#", "?"])
def test_obstruction_touches_only_margin_during_second_stop_observation(log, mark):
    mission = log["mission"]
    mission["profile"].update(radius_m=0.1, margin_m=0.025)
    # Approach on a wide patch. At B a neighbouring cell becomes unavailable.
    frames = log["observations"]
    frames[0].pop("grid")
    frames[1]["observed"] = dict(x=3, y=2, heading=0)
    frames[2]["observed"] = dict(x=4, y=2, heading=0)
    frames[3]["observed"] = frames[4]["observed"] = dict(x=5, y=2, heading=0)
    frames[3]["stopped"] = frames[4]["stopped"] = True
    log["observations"] = frames[:5]
    assert run(log).status == "arrived"
    frames[4]["grid"] = ["......."] * 5
    frames[4]["grid"][1] = "....." + mark + "."
    result = run(log)
    assert (result.status, result.reason, result.last_index) == (
        "halted",
        "no_corridor",
        4,
    )
    mission["profile"].update(margin_m=0.024)
    assert run(log).status == "arrived"


def test_result_preserves_original_pose_and_footprint(log):
    result = run(log)
    assert result.status == "arrived"
    assert result.start.model_dump() == log["mission"]["start"]
    assert result.effective_radius_m == pytest.approx(0.10)


@pytest.mark.parametrize("gap", [10, 991])
def test_stationary_samples_require_ordered_continuous_exposures(log, gap):
    # Both samples have a 5 ms clock bound, hence a possible difference
    # of zero or 1001 ms despite the nominal gap being in range.
    before, last = log["observations"][-2:]
    for key in ("captured_ms", "now_ms"):
        last[key] = before[key] + gap
    result = run(log)
    assert (result.status, result.reason) == ("halted", "stale")


def test_rapid_adjacent_steps_cannot_accumulate_a_teleport(log):
    for i, observation in enumerate(log["observations"]):
        observation.update(captured_ms=100 * i + 90, now_ms=100 * i + 100)
    result = run(log)
    assert (result.status, result.reason) == ("halted", "impossible_displacement")


@pytest.mark.parametrize("step_ms", [100, 142])
def test_diagonal_progress_respects_euclidean_speed_over_multiple_cells(log, step_ms):
    mission = log["mission"]
    mission.update(
        grid=["." * 11] * 11, start=dict(x=1, y=1, heading=1), goal=dict(x=9, y=9)
    )
    mission["profile"]["speed_m_s"] = 2.5  # 0.01 cells/ms
    frames = log["observations"][:10]
    log["observations"] = frames
    for i, frame in enumerate(frames):
        pos = min(i + 1, 9)
        frame.update(
            captured_ms=i * step_ms,
            now_ms=i * step_ms + 10,
            uncertainty_ms=0,
            observed=dict(x=pos, y=pos, heading=1),
            stopped=pos == 9,
            grid=None,
        )
    result = run(log)
    if step_ms == 100:
        # Cells 1 and 5 are at least 3*sqrt(2) apart in only four cell times.
        assert (result.status, result.reason, result.last_index) == (
            "halted",
            "impossible_displacement",
            4,
        )
    else:
        assert result.status == "arrived"
