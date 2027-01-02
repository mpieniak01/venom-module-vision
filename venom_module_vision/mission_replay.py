"""Audit an ordered A-to-B observation log. No clock, device or actuator I/O."""

from math import hypot
from typing import Literal

from pydantic import Field, model_validator

from .mission import Index, Mission, Robot, Row, Start, _locate
from .mission_pose import MAX_AGE_MS, TagId, View
from .mission_route import MAX_GRID_SIDE, Route, plan_route
from .sources import Contract, Id, Millis


class Reachable(Contract):
    """Outer bounds in cell units at the latest possible exposure time."""

    upper_ms: Millis
    left: float
    top: float
    right: float
    bottom: float
    # Latest lower exposure bound per observed cell. An earlier visit
    # to the same cell always permits at least as much travel.
    history: list[tuple[Index, Index, float]] = Field(
        default_factory=list, max_length=MAX_GRID_SIDE * MAX_GRID_SIDE
    )


def reachable(
    previous: Reachable | None,
    pose: Start,
    lower: float,
    upper: float,
    cells_per_ms: float,
) -> Reachable | None:
    """Reject impossible progress without assuming exact cell centres.

    Expand the old bounds once per elapsed interval. Each new observation
    constrains the position at its latest possible time, including motion
    since its earliest possible time. This avoids granting an extra cell
    of localization error on every update.
    """
    pad = (upper - lower) * cells_per_ms
    x, y = pose.xy
    left, top = x - 0.5 - pad, y - 0.5 - pad
    right, bottom = x + 0.5 + pad, y + 0.5 + pad
    history = [(x, y, lower)]
    if previous:
        # A rectangle expanded along both axes overestimates diagonal
        # reach. Check the minimum Euclidean distance between whole cells
        # using the longest possible interval for each observation pair.
        for px, py, earliest in previous.history:
            if (px, py) == (x, y):
                continue
            distance = hypot(max(0, abs(x - px) - 1), max(0, abs(y - py) - 1))
            if distance > (upper - earliest) * cells_per_ms + 1e-10:
                return None
            history.append((px, py, earliest))
        travel = (upper - previous.upper_ms) * cells_per_ms
        dx = max(0, previous.left - x - 0.5, x - 0.5 - previous.right)
        dy = max(0, previous.top - y - 0.5, y - 0.5 - previous.bottom)
        if hypot(dx, dy) > travel + 1e-10:
            return None
        left, top = max(left, previous.left - travel), max(top, previous.top - travel)
        right, bottom = (
            min(right, previous.right + travel),
            min(bottom, previous.bottom + travel),
        )
    return Reachable(
        upper_ms=upper, left=left, top=top, right=right, bottom=bottom, history=history
    )


class Observation(Contract):
    robot: Robot
    generation: Id
    view: View | None = None
    tag_id: TagId | None = None
    captured_ms: Millis
    now_ms: Millis
    uncertainty_ms: Millis
    observed: Start | None = None
    stopped: bool
    local: Literal["clear", "stop", "manual", "disconnected", "unknown"]
    grid: list[Row] | None = Field(default=None, min_length=1, max_length=MAX_GRID_SIDE)


class ReplayRequest(Contract):
    mission: Mission
    generation: Id
    max_stall_ms: int = Field(default=5000, ge=1, le=60_000)
    observations: list[Observation] = Field(min_length=1, max_length=512)
    max_gap_ms: int = Field(default=250, ge=1, le=1000)

    @model_validator(mode="after")
    def check_log(self):
        if not self.mission.goal:
            raise ValueError("replay_goal_required")
        grid = self.mission.grid
        width, height = len(grid[0]), len(grid)
        now = self.mission.pose.now_ms if self.mission.pose else -1
        capture = self.mission.pose.captured_ms if self.mission.pose else -1
        revisions = 0
        for obs in self.observations:
            if obs.now_ms <= now or not capture < obs.captured_ms <= obs.now_ms:
                raise ValueError("invalid_timeline")
            now, capture = obs.now_ms, obs.captured_ms
            if obs.observed and (obs.observed.x >= width or obs.observed.y >= height):
                raise ValueError("outside_patch")
            if obs.grid and obs.grid != grid:
                if len(obs.grid) != height or any(
                    len(row) != width for row in obs.grid
                ):
                    raise ValueError("patch_size_changed")
                grid = obs.grid
                revisions += 1
        if revisions > 12:
            raise ValueError("too_many_revisions")
        return self


class PlanSample(Contract):
    # Index -1 denotes the plan before the first observation.
    index: int
    route: Route


class ReplayResult(Contract):
    mode: Literal["offline"] = "offline"
    robot: Robot
    status: Literal["arrived", "incomplete", "halted"]
    reason: str
    start: Start
    effective_radius_m: float
    last_index: int
    plans: list[PlanSample]


def replay(request: ReplayRequest) -> ReplayResult:
    """Check cell-by-cell progress. Never infer completion from a planned path."""
    task = request.mission
    goal = task.goal
    assert goal is not None
    initial, profile = _locate(task)
    current = initial
    grid = task.grid
    plans: list[PlanSample] = []
    index = -1

    def result(reason, status="halted"):
        return ReplayResult(
            robot=task.robot,
            status=status,
            reason=reason,
            start=initial,
            effective_radius_m=profile.radius_m + profile.margin_m,
            last_index=index,
            plans=plans,
        )

    def update():
        route = plan_route(
            grid,
            current.xy,
            goal.xy,
            current.heading,
            profile,
            goal_heading=goal.heading,
        )
        if route:
            plans.append(PlanSample(index=index, route=route))
        return route

    def blocked():
        return result("goal_occupied" if grid[goal.y][goal.x] == "#" else "no_corridor")

    route = update()
    if not route:
        return blocked()
    step = 0
    stopped_at: Start | None = None
    previous_interval = (
        (
            task.pose.captured_ms - task.pose.uncertainty_ms,
            task.pose.captured_ms + task.pose.uncertainty_ms,
        )
        if task.pose
        else None
    )
    rate = profile.speed_m_s / (1000 * profile.cell_m)
    bounds = (
        reachable(None, initial, *previous_interval, rate)
        if previous_interval
        else None
    )
    previous = task.pose.now_ms if task.pose else None
    last_progress = previous if previous is not None else request.observations[0].now_ms
    max_gap = min(request.max_gap_ms, MAX_AGE_MS) if task.pose else request.max_gap_ms
    for index, obs in enumerate(request.observations):
        if obs.local != "clear":
            return result(obs.local)
        if obs.generation != request.generation:
            return result("generation_changed")
        if task.pose and (
            obs.view != task.pose.frame or obs.tag_id != task.pose.mount.tag_id
        ):
            return result("lost_pose")
        if obs.robot != task.robot or obs.observed is None:
            return result("lost_pose")
        # Delivery order alone cannot establish successive observations
        # or bound the gap between the true exposure times.
        lower = obs.captured_ms - obs.uncertainty_ms
        upper = obs.captured_ms + obs.uncertainty_ms
        if (
            obs.now_ms < upper
            or obs.now_ms - lower > max_gap
            or (previous is not None and obs.now_ms - previous > max_gap)
            or (
                previous_interval is not None
                and (
                    lower <= previous_interval[1]
                    or upper - previous_interval[0] > max_gap
                )
            )
        ):
            return result("stale")
        previous, previous_interval = obs.now_ms, (lower, upper)
        if obs.now_ms - last_progress > request.max_stall_ms:
            return result("no_progress")
        if obs.observed.xy != current.xy:
            if step + 1 >= len(route.cells) or obs.observed.xy != route.cells[step + 1]:
                return result("outside_corridor")
            step += 1
            last_progress = obs.now_ms
        bounds = reachable(bounds, obs.observed, lower, upper, rate)
        if bounds is None:
            return result("impossible_displacement")
        current = obs.observed
        # A replacement map takes effect at this observed pose. Keep the
        # existing path on unchanged frames to avoid oscillating on ties.
        if obs.grid and obs.grid != grid:
            grid = obs.grid
            route = update()
            if not route:
                return blocked()
            step = 0
        at_goal = current.xy == goal.xy and goal.heading in (None, current.heading)
        # A free final heading permits any orientation, but two conflicting
        # orientations cannot corroborate a stationary pose.
        if at_goal and obs.stopped:
            if stopped_at == current:
                return result("observed_stop", "arrived")
            stopped_at = current
        else:
            stopped_at = None
    return result("awaiting_observation", "incomplete")
