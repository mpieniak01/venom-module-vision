"""Offline routes. The independent graph folds each turn into a translation."""

from dataclasses import replace
from heapq import heappop, heappush
from itertools import product
from math import hypot, sqrt

import pytest

from venom_module_vision.mission_route import MotionProfile, Route, plan_route

SMALL = MotionProfile(cell_m=1, radius_m=0.2, margin_m=0.1, speed_m_s=1, turn_s_45=0.25)


def test_orientation_at_start_and_destination_counts_in_time_not_distance():
    plan = plan_route(["..."], (0, 0), (2, 0), 7, SMALL, goal_heading=3)
    assert plan == Route(((0, 0), (1, 0), (2, 0)), 3.0, 2.0, 3)
    assert plan_route(["."], (0, 0), (0, 0), 4, SMALL) == Route(((0, 0),), 0, 0, 4)
    assert plan_route(["."], (0, 0), (0, 0), 4, SMALL, goal_heading=0) == Route(
        ((0, 0),), 1.0, 0, 0
    )


def test_replan_from_current_cell_after_obstruction_or_loss_of_visibility():
    initial = plan_route(["....."] * 3, (0, 1), (4, 1), 0, SMALL)
    assert initial.cells == tuple((x, 1) for x in range(5))
    next_grid = [".....", "..#..", "..?.."]
    new = plan_route(next_grid, (1, 1), (4, 1), 0, SMALL)
    assert new.cells[0] == (1, 1) and new.cells[-1] == (4, 1)
    assert (2, 0) in new.cells
    assert all(next_grid[y][x] == "." for x, y in new.cells)
    next_grid[0] = "..?.."
    assert plan_route(next_grid, (1, 1), (4, 1), 0, SMALL) is None


def test_cannot_cut_a_blocked_corner_or_squeeze_through_a_diagonal_gap():
    path = plan_route([".#", ".."], (0, 0), (1, 1), 1, SMALL)
    assert path.cells == ((0, 0), (0, 1), (1, 1))
    assert plan_route([".?", "#."], (0, 0), (1, 1), 1, SMALL) is None


def test_swept_disk_checks_diagonal_interior_even_if_both_endpoints_fit():
    # The obstacle corner is sqrt(2.5) from each endpoint but only sqrt(2)
    # from the midpoint of the diagonal. Both adjacent cells are visible.
    grid = ["........."] * 9
    grid[2] = ".....#..."
    for radius, distance in ((1.40, sqrt(2)), (sqrt(2), 2), (1.49, 2)):
        profile = replace(SMALL, radius_m=radius, margin_m=0)
        plan = plan_route(grid, (3, 3), (4, 4), 1, profile)
        assert plan.distance_m == pytest.approx(distance)


def test_robot_specific_margin_excludes_wall_contact_and_footprint_leaving_patch():
    grid = [".......", "...#...", ".......", "...?...", "......."]
    wide = replace(SMALL, margin_m=0.3)
    assert plan_route(grid, (1, 2), (5, 2), 0, SMALL)
    assert plan_route(grid, (1, 2), (5, 2), 0, wide) is None
    assert plan_route(["..."] * 3, (1, 1), (2, 1), 0, wide) is None
    assert plan_route(["..."] * 3, (1, 1), (1, 1), 0, wide)


def test_equal_time_routes_favor_clearance_on_either_side_and_repeat_exactly():
    grid = [".......", "..#....", ".......", "...#...", ".......", ".......", "......."]
    for patch, expected in ((grid, (3, 4)), (grid[::-1], (3, 2))):
        args = (patch, (0, 3), (6, 3), 0, SMALL)
        plan = plan_route(*args, goal_heading=0)
        assert expected in plan.cells
        assert plan == plan_route(*args, goal_heading=0)


def test_costly_turns_can_make_a_longer_route_faster():
    grid = [
        "...#.....",
        ".#.......",
        ".#...#..#",
        "...#.....",
        "....##..#",
        ".#......#",
        ".........",
    ]
    args = (grid, (0, 3), (8, 3), 0)
    shortest = plan_route(*args, replace(SMALL, turn_s_45=0))
    fastest = plan_route(*args, replace(SMALL, turn_s_45=1.8))
    assert fastest.distance_m > shortest.distance_m
    # Short detour north has four 90-degree turns. South requires six 45s.
    assert fastest.cost_s == pytest.approx(fastest.distance_m + 6 * 1.8)
    assert fastest.cost_s < shortest.distance_m + 8 * 1.8


def _reference_time(grid, start, goal, heading, target, profile):
    """Dijkstra for a disk smaller than half a cell, no separate turn states."""

    def turn_cost(h1, h2):
        return min(abs(h2 - h1), 8 - abs(h2 - h1)) * profile.turn_s_45

    queue = [(0.0, start, heading)]
    seen = set()
    best = float("inf")
    while queue:
        time, cell, direction = heappop(queue)
        if (cell, direction) in seen:
            continue
        seen.add((cell, direction))
        if cell == goal:
            best = min(best, time + turn_cost(direction, target))
            continue
        x, y = cell
        for h, (dx, dy) in enumerate(
            ((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1))
        ):
            nx, ny = x + dx, y + dy
            if not (0 <= nx < len(grid[0]) and 0 <= ny < len(grid)):
                continue
            if grid[y][nx] != "." or grid[ny][x] != "." or grid[ny][nx] != ".":
                continue
            dt = (
                turn_cost(direction, h)
                + hypot(dx, dy) * profile.cell_m / profile.speed_m_s
            )
            heappush(queue, (time + dt, (nx, ny), h))
    return best


def test_minimum_time_against_independent_oracle_for_every_3x3_obstacle_layout():
    profile = replace(SMALL, cell_m=0.8, speed_m_s=0.37)
    for bits in product(".#", repeat=7):
        chars = "." + "".join(bits) + "."
        grid = [chars[i : i + 3] for i in range(0, 9, 3)]
        expected = _reference_time(grid, (0, 0), (2, 2), 6, 3, profile)
        result = plan_route(grid, (0, 0), (2, 2), 6, profile, goal_heading=3)
        if expected == float("inf"):
            assert result is None
        else:
            assert result.cost_s == pytest.approx(expected)


@pytest.mark.parametrize(
    "patch", [[], [""], [".", ".."], ["X"], ["#"], ["?"], ["." * 129], ["."] * 129]
)
def test_bad_unobserved_or_oversized_map_is_not_traversable(patch):
    assert plan_route(patch, (0, 0), (0, 0), 0, SMALL) is None


@pytest.mark.parametrize("bad", [(-1, 0), (1, 0), (0, 0.1), (False, 0), (0,)])
def test_bad_coordinates(bad):
    assert plan_route(["."], (0, 0), bad, 0, SMALL) is None


@pytest.mark.parametrize("heading", [True, -1, 8, 1.0])
def test_bad_headings(heading):
    assert plan_route(["."], (0, 0), (0, 0), heading, SMALL) is None
    assert plan_route(["."], (0, 0), (0, 0), 0, SMALL, goal_heading=heading) is None


@pytest.mark.parametrize(
    "profile",
    [
        None,
        replace(SMALL, radius_m=0),
        replace(SMALL, margin_m=-1),
        replace(SMALL, cell_m=float("inf")),
        replace(SMALL, speed_m_s=0),
        replace(SMALL, turn_s_45=float("nan")),
        replace(SMALL, cell_m=1e306, speed_m_s=1e-10),
    ],
)
def test_bad_metric_profile(profile):
    assert plan_route([".."], (0, 0), (1, 0), 0, profile) is None
