"""Offline geometry, velocity and temporary blockage scenarios."""

import json
from cmath import exp
from itertools import pairwise
from math import hypot, pi, radians
from pathlib import Path

import pytest
from pydantic import ValidationError

from venom_module_vision.mission_motion import (
    MotionRequest,
    _corner,
    _disk_clear,
    simulate_motion,
)

EXAMPLES = Path(__file__).resolve().parents[1] / "docs/examples"


def example(name="motion"):
    return json.loads((EXAMPLES / f"mission-{name}.json").read_text())


def simulate(data):
    return simulate_motion(MotionRequest.model_validate(data))


@pytest.mark.parametrize("robot", ["rider-pi", "loona"])
def test_detour_tangent_sweep_and_continuous_velocity(robot):
    data = example()
    data["mission"]["robot"] = robot
    request = MotionRequest.model_validate(data)
    result = simulate_motion(request)
    assert result == simulate_motion(request)
    assert result.mode == "offline" and result.robot == robot
    assert result.strategy == "detour"
    assert result.detour_total_s == result.metrics.total_s < result.wait_total_s
    assert result.metrics.intermediate_stops == 0
    assert result.metrics.arcs > 0
    assert result.metrics.moving_fraction == 1
    assert result.segments[0].entry_m_s == result.segments[-1].exit_m_s == 0
    for previous, following in pairwise(result.segments):
        assert previous.end_m == following.start_m
        assert previous.exit_m_s == following.entry_m_s > 0
        assert (previous.heading_deg + previous.turn_deg) % 360 == following.heading_deg

    limits, profile = request.limits, request.mission.profile
    for part in result.segments:
        v = part.peak_m_s
        assert max(part.entry_m_s, part.exit_m_s) <= v <= profile.speed_m_s
        accel = (v - part.entry_m_s) / limits.accel_m_s2
        brake = (v - part.exit_m_s) / limits.brake_m_s2
        cruise = part.duration_s - accel - brake
        assert cruise >= (limits.latency_s if brake > 1e-10 else 0) - 1e-10
        assert part.length_m == pytest.approx(
            (part.entry_m_s + v) * accel / 2
            + v * cruise
            + (part.exit_m_s + v) * brake / 2
        )
        if part.kind == "arc":
            assert v**2 <= limits.lateral_m_s2 * part.radius_m + 1e-10
            assert v / part.radius_m <= pi / (4 * profile.turn_s_45) + 1e-10
            assert part.radius_m >= limits.min_turn_radius_m
        # Independently integrate the tangent around the arc. Check the disk
        # against the closed obstacle box and all four patch boundaries.
        pos = complex(*part.start_m)
        for k in range(1000):
            pos += (
                part.length_m
                / 1000
                * exp(1j * radians(part.heading_deg + part.turn_deg * (k + 0.5) / 1000))
            )
            x, y = pos.real, pos.imag
            gap = hypot(max(1.25 - x, 0, x - 1.5), max(0.75 - y, 0, y - 1))
            assert (
                min(gap, x, y, 2.75 - x, 1.75 - y) > profile.radius_m + profile.margin_m
            )
        assert abs(pos - complex(*part.end_m)) < 1e-7


def test_latency_reduces_peak_on_short_run_and_reserves_stopping_distance():
    data = example()
    data.pop("obstacle")
    data["mission"]["goal"]["x"] = 2
    data["mission"]["profile"]["speed_m_s"] = 2
    data["limits"]["latency_s"] = 0
    instant = simulate(data)
    data["limits"]["latency_s"] = 0.5
    delayed = simulate(data)
    assert delayed.strategy == "direct"
    assert delayed.metrics.peak_m_s < instant.metrics.peak_m_s
    assert delayed.metrics.total_s > instant.metrics.total_s
    v = delayed.metrics.peak_m_s
    assert delayed.metrics.max_stop_distance_m == pytest.approx(v * 0.5 + v**2 / 1.4)
    assert v**2 + delayed.metrics.max_stop_distance_m == pytest.approx(0.25)


def test_temporary_blocker_can_clear_before_arrival_or_require_waiting():
    data = example()
    data["obstacle"]["clear_s"] = 1
    direct = simulate(data)
    assert direct.strategy == "direct" and direct.metrics.wait_s == 0
    data["obstacle"]["clear_s"] = 2.7
    wait = simulate(data)
    assert wait.strategy == "wait"
    assert wait.wait_total_s == wait.metrics.total_s < wait.detour_total_s
    assert 0 < wait.metrics.wait_s < 2.7
    assert wait.metrics.wait_s + (1.25 - 0.375 - 0.1) / 0.32 >= 2.7
    assert wait.metrics.moving_fraction < 1
    data["obstacle"]["x"] = 9
    data["obstacle"]["clear_s"] = 30
    wait_only = simulate(data)
    assert wait_only.strategy == "wait" and wait_only.detour_total_s is None


def test_obstacle_outside_corridor_does_not_delay_departure():
    data = example()
    data["obstacle"]["y"] = 4
    result = simulate(data)
    assert result.strategy == "direct" and result.metrics.wait_s == 0


@pytest.mark.parametrize("arcs,minimum", [(False, 0.08), (True, 4)])
def test_stop_at_corners_when_fillet_unavailable(arcs, minimum):
    data = example()
    data["limits"].update(allow_arcs=arcs, min_turn_radius_m=minimum)
    result = simulate(data)
    assert result.strategy == "detour"
    assert result.metrics.arcs == 0
    assert result.metrics.intermediate_stops > 0
    for segment in result.segments:
        if segment.kind == "pivot":
            assert segment.entry_m_s == segment.exit_m_s == segment.peak_m_s == 0
            assert segment.start_m == segment.end_m
    data["limits"]["allow_pivot"] = False
    assert simulate(data).strategy == "wait"


def test_initial_and_final_heading_and_pivot_permissions():
    data = example()
    data.pop("obstacle")
    data["mission"]["start"]["heading"] = 7
    data["mission"]["goal"]["heading"] = 4
    result = simulate(data)
    assert result.segments[0].turn_deg == 45
    assert result.segments[-1].turn_deg == -180
    assert result.metrics.pivots == 2 and result.metrics.intermediate_stops == 0
    data["limits"]["allow_pivot"] = False
    assert simulate(data).status == "blocked"


def test_zero_length_is_not_motion():
    data = example()
    data["mission"]["goal"]["x"] = 1
    result = simulate(data)
    assert result.metrics.total_s == 0
    assert result.metrics.moving_fraction == 0
    assert result.segments == ()


@pytest.mark.parametrize("mark", ["#", "?"])
def test_reject_fillet_that_sweeps_into_inside_corner(mark):
    data = example()
    data["mission"]["grid"][4] = "...." + mark + "......"

    # Both straight legs are clear. A large fillet cuts across the blocked
    # inside corner between the two tangent points.
    def corner():
        request = MotionRequest.model_validate(data)
        return _corner(
            request,
            request.mission.grid,
            0.1,
            0.375 + 0.875j,
            1.375 + 0.875j,
            1.375 + 1.625j,
            0,
            2,
        )

    assert corner().radius == pytest.approx(0.08)
    data["limits"]["min_turn_radius_m"] = 0.25
    assert corner().kind == "pivot"


def test_nontraversable_and_initial_collision():
    data = example()
    data["obstacle"]["x"] = 1
    assert simulate(data).status == "blocked"
    data["obstacle"]["x"] = 2
    data["mission"]["profile"]["radius_m"] = 0.12
    assert simulate(data).status == "blocked"
    data.pop("obstacle")
    data["mission"]["grid"][3] = ".........?."
    assert simulate(data).status == "blocked"


def test_search_keeps_selected_view_and_supports_no_route():
    data = example()
    data["mission"] = example("search")
    data["obstacle"] = {"x": 2, "y": 2, "clear_s": 200}
    result = simulate(data)
    assert result.view_id == "v1" and result.strategy == "detour"
    assert result.segments[-1].end_m == (0.875, 0.625)
    data["mission"]["search"]["views"] = []
    assert simulate(data).status == "no_route"


@pytest.mark.parametrize("change", [{"x": 12}, {"y": 33}, {"clear_s": 0}])
def test_bad_obstacle(change):
    data = example()
    data["obstacle"].update(change)
    with pytest.raises(ValidationError):
        simulate(data)


@pytest.mark.parametrize(
    "change",
    [
        {"brake_m_s2": 0},
        {"latency_s": float("inf")},
        {"allow_arcs": 1},
        {"min_turn_radius_m": -1},
    ],
)
def test_bad_profile(change):
    data = example()
    data["limits"].update(change)
    with pytest.raises(ValidationError):
        simulate(data)


def test_far_obstacle_outside_sweep_and_boundary_contact():
    data = example()
    data["mission"]["goal"]["x"] = 2
    result = simulate(data)
    assert result.start.xy == (1, 3)
    assert result.effective_radius_m == pytest.approx(0.1)
    assert result.strategy == "direct"
    assert not _disk_clear(complex(0.1, 0.4), 0.1, data["mission"]["grid"], 0.25)


@pytest.mark.parametrize(
    "obstacle,timeout",
    [
        (None, 3600),
        ({"x": 3, "y": 2, "clear_s": 20}, 6000),
        ({"x": 2, "y": 2, "clear_s": 20}, 6000),
    ],
)
def test_search_deadline_includes_acceleration_wait_and_detour(obstacle, timeout):
    data = example()
    data["mission"] = example("search")
    data["obstacle"] = obstacle
    full = simulate(data)
    assert full.strategy == (
        "direct" if obstacle is None else "wait" if obstacle["x"] == 3 else "detour"
    )
    assert full.metrics.total_s * 1000 > timeout - 1500
    data["mission"]["search"]["timeout_ms"] = timeout
    result = simulate(data)
    assert result.status == "no_route"
    assert result.reason == "travel_time_exceeds_budget"
    assert result.strategy is result.view_id is result.metrics is None
    assert result.segments == ()


def test_pivot_free_start_replans_with_verified_first_step():
    data = example()
    data["obstacle"] = None
    data["limits"]["allow_pivot"] = False
    data["mission"]["goal"] = {"x": 3, "y": 5}
    result = simulate(data)
    assert result.status == "route" and result.strategy == "direct"
    assert result.segments[0].heading_deg == 0
    assert result.segments[-1].end_m == (0.875, 1.375)
    assert result.metrics.arcs == 2 and result.metrics.pivots == 0
    data["mission"]["grid"][3] = "..?........"
    blocked = simulate(data)
    assert blocked.status == "blocked" and blocked.reason == "no_motion_candidate"


def test_pivot_free_first_step_cannot_cut_a_blocked_corner():
    data = example()
    data["obstacle"] = None
    data["limits"]["allow_pivot"] = False
    data["mission"]["start"]["heading"] = 1
    data["mission"]["grid"][4] = ".#........."
    result = simulate(data)
    assert result.status == "blocked" and result.reason == "no_motion_candidate"


@pytest.mark.parametrize("robot", ["rider-pi", "loona"])
@pytest.mark.parametrize("arcs", [False, True])
def test_side_obstacle_preserves_existing_branch_of_symmetric_detour(robot, arcs):
    data = example()
    data["mission"]["robot"] = robot
    data["limits"]["allow_arcs"] = arcs
    data["mission"]["grid"][3] = ".....#....."
    original = simulate(data | {"obstacle": None})
    assert min(s.end_m[1] for s in original.segments) == pytest.approx(0.625)
    # The upper branch clears this extra cell by 25 mm even with the
    # footprint margin. A fresh grid search would prefer the lower branch.
    data["obstacle"] = {"x": 4, "y": 1, "clear_s": 20}
    result = simulate(data)
    assert result.strategy == "direct"
    assert result.segments == original.segments
    assert result.metrics == original.metrics
    # Closing the actual upper branch must still force a change.
    data["obstacle"]["y"] = 2
    blocked = simulate(data)
    assert blocked.strategy == "detour"
    assert blocked.segments != original.segments
