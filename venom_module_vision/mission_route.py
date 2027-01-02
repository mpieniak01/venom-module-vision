"""Non-actuating, minimum-time search on one bounded floor patch.

Cell centres have integer (x, y) coordinates. Headings increase clockwise from
east in 45 degree steps. The model permits forward steps and in-place turns.
The profile must bound the entire rotating body, including its stopping margin.
"""

from dataclasses import dataclass
from heapq import heappop, heappush
from math import isfinite, sqrt

import cv2
import numpy as np

type Cell = tuple[int, int]
type State = tuple[int, int, int]
type Cost = tuple[float, float, int, float]

_DIRECTIONS = ((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1))
_DIAGONAL = sqrt(2)
MAX_GRID_SIDE = 128


@dataclass(frozen=True, slots=True)
class MotionProfile:
    cell_m: float
    radius_m: float
    margin_m: float
    speed_m_s: float
    turn_s_45: float


@dataclass(frozen=True, slots=True)
class Route:
    cells: tuple[Cell, ...]
    cost_s: float
    distance_m: float
    final_heading: int


def _valid_profile(profile: MotionProfile) -> bool:
    if not isinstance(profile, MotionProfile):
        return False
    values = (
        profile.cell_m,
        profile.radius_m,
        profile.margin_m,
        profile.speed_m_s,
        profile.turn_s_45,
    )
    return (
        all(type(v) in (float, int) and 0 <= v < float("inf") for v in values)
        and min(profile.cell_m, profile.radius_m, profile.speed_m_s) > 0
    )


def _valid_map(grid: list[str], start: Cell, goal: Cell) -> bool:
    if not isinstance(grid, list) or not 1 <= len(grid) <= MAX_GRID_SIDE:
        return False
    for row in grid:
        if not isinstance(row, str) or not 1 <= len(row) <= MAX_GRID_SIDE:
            return False
        if len(row) != len(grid[0]) or set(row) - {".", "#", "?"}:
            return False
    for cell in (start, goal):
        if not isinstance(cell, tuple) or len(cell) != 2:
            return False
        x, y = cell
        if type(x) is not int or type(y) is not int:
            return False
        if not (0 <= x < len(grid[0]) and 0 <= y < len(grid)):
            return False
    return True


def _clearance(grid: list[str], profile: MotionProfile) -> list[list[float]]:
    """Distance to closed obstacles in half-cell units, zero if impassable.

    Odd lattice coordinates are centres. Dilation adds all corners and sides
    of blocked cells. For a one-cell axial or diagonal segment the minimum
    distance to an axis-aligned cell occurs at an endpoint or the midpoint:
    projection of a cell corner onto the segment is a multiple of half a step.
    This includes exact corner contact when passing between diagonal cells.
    """
    occupied = np.zeros((2 * len(grid) + 1, 2 * len(grid[0]) + 1), np.uint8)
    occupied[1::2, 1::2] = [[char != "." for char in row] for row in grid]
    free = 1 - cv2.dilate(occupied, np.ones((3, 3), np.uint8))
    free[[0, -1], :] = 0
    free[:, [0, -1]] = 0
    distances = cv2.distanceTransform(free, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    # Restore integral squared distances before comparing with the radius.
    clearance = np.sqrt(np.rint(distances.astype(np.float64) ** 2))
    radius = 2 * (profile.radius_m + profile.margin_m) / profile.cell_m
    clearance[clearance <= radius + 1e-12] = 0
    return clearance.tolist()


def _edges(state: State, space: list[list[float]], profile: MotionProfile):
    x, y, h = state
    for turn in (-1, 1):
        yield (x, y, (h + turn) % 8), (profile.turn_s_45, 0.0, 1, 0.0)

    dx, dy = _DIRECTIONS[h]
    col, row = 2 * x + 1, 2 * y + 1
    mid = space[row + dy][col + dx]
    if not mid:  # Includes the map boundary. Never index a cell outside it.
        return
    gap = min(space[row][col], mid, space[row + 2 * dy][col + 2 * dx])
    if gap:
        length = profile.cell_m * (_DIAGONAL if dx and dy else 1)
        # For equal times prefer less travel near obstacles, then fewer
        # turning steps and a shorter path. Only time affects the heuristic.
        yield (x + dx, y + dy, h), (length / profile.speed_m_s, length / gap, 0, length)


def _lower_bound(state: State, goal: Cell, seconds_per_cell: float) -> float:
    dx = abs(state[0] - goal[0])
    dy = abs(state[1] - goal[1])
    return (max(dx, dy) + (_DIAGONAL - 1) * min(dx, dy)) * seconds_per_cell


def _route(state: State, previous: dict[State, State], cost: Cost) -> Route:
    cells = [state[:2]]
    final_heading = state[2]
    while state in previous:
        state = previous[state]
        if cells[-1] != state[:2]:
            cells.append(state[:2])
    return Route(tuple(reversed(cells)), cost[0], cost[3], final_heading)


def plan_route(
    grid: list[str],
    start: Cell,
    goal: Cell,
    heading: int,
    profile: MotionProfile,
    *,
    goal_heading: int | None = None,
) -> Route | None:
    """A* on (column, row, heading). Return None for invalid or blocked plans."""
    if not _valid_map(grid, start, goal) or not _valid_profile(profile):
        return None
    if type(heading) is not int or not 0 <= heading < 8:
        return None
    if goal_heading is not None and (
        type(goal_heading) is not int or not 0 <= goal_heading < 8
    ):
        return None

    seconds_per_cell = profile.cell_m / profile.speed_m_s
    if not isfinite(seconds_per_cell) or seconds_per_cell <= 0:
        return None
    space = _clearance(grid, profile)
    if any(not space[2 * y + 1][2 * x + 1] for x, y in (start, goal)):
        return None

    origin = (*start, heading)
    zero: Cost = (0.0, 0.0, 0, 0.0)
    best = {origin: zero}
    previous: dict[State, State] = {}
    queue = [(0.0, zero, origin)]
    while queue:
        _, cost, state = heappop(queue)
        if cost != best[state]:
            continue
        if state[:2] == goal and (goal_heading is None or state[2] == goal_heading):
            return _route(state, previous, cost)
        for neighbor, edge in _edges(state, space, profile):
            candidate = (
                cost[0] + edge[0],
                cost[1] + edge[1],
                cost[2] + edge[2],
                cost[3] + edge[3],
            )
            if not isfinite(candidate[0]) or not isfinite(candidate[3]):
                continue
            if neighbor in best and candidate >= best[neighbor]:
                continue
            best[neighbor] = candidate
            previous[neighbor] = state
            estimate = candidate[0] + _lower_bound(neighbor, goal, seconds_per_cell)
            heappush(queue, (estimate, candidate, neighbor))
    return None
