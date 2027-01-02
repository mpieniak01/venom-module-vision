"""One offline decision on a room patch. Never owns a robot or grants motion."""

from math import floor, hypot
from typing import Annotated, Literal

import cv2
import numpy as np
from pydantic import Field, model_validator

from .mission_pose import PoseRequest, Robot, estimate_pose
from .mission_route import MAX_GRID_SIDE, MotionProfile, Route, plan_route
from .mission_search import (
    SearchRequest,
    SearchResult,
    decide_search,
    search_source_allowed,
)
from .sources import Contract, Id

Index = Annotated[int, Field(ge=0, le=MAX_GRID_SIDE - 1)]
Heading = Annotated[int, Field(ge=0, le=7)]
Row = Annotated[str, Field(pattern=rf"^[.#?]{{1,{MAX_GRID_SIDE}}}$")]


class Cell(Contract):
    x: Index
    y: Index

    @property
    def xy(self):
        return self.x, self.y


class Start(Cell):
    heading: Heading


class Goal(Cell):
    heading: Heading | None = None


class Footprint(Contract):
    radius_m: float = Field(gt=0, le=2)
    margin_m: float = Field(ge=0, le=2)
    speed_m_s: float = Field(ge=0.001, le=10)
    turn_s_45: float = Field(gt=0, le=60)


class Mission(Contract):
    robot: Robot
    profile: Footprint
    cell_m: float = Field(ge=0.01, le=2)
    grid: list[Row] = Field(min_length=1, max_length=MAX_GRID_SIDE)
    start: Start | None = None
    pose: PoseRequest | None = None
    goal: Goal | None = None
    search: SearchRequest | None = None

    @model_validator(mode="after")
    def consistent(self):
        if (self.start is None) == (self.pose is None):
            raise ValueError("one_start_required")
        if (self.goal is None) == (self.search is None):
            raise ValueError("one_task_required")
        if self.pose and self.pose.robot != self.robot:
            raise ValueError("robot_mismatch")
        if self.pose and self.search and self.pose.now_ms != self.search.now_ms:
            raise ValueError("clock_mismatch")
        if self.search and any(
            not search_source_allowed(self.robot, f.frame_ref.source_id)
            for f in self.search.frames
        ):
            raise ValueError("search_source_mismatch")
        if len(set(map(len, self.grid))) != 1:
            raise ValueError("ragged_grid")
        targets = self.search.views if self.search else [self.goal]
        for p in (self.start, *targets):
            if p is not None and (p.x >= len(self.grid[0]) or p.y >= len(self.grid)):
                raise ValueError("outside_patch")
        return self


class Preview(Contract):
    mode: Literal["offline"] = "offline"
    robot: Robot
    status: Literal["blocked", "route", "search", "observe_here"]
    start: Start
    effective_radius_m: float
    reason: Literal["goal_occupied", "no_corridor"] | None = None
    route: Route | None = None
    search: SearchResult | None = None


def _locate(task: Mission) -> tuple[Start, MotionProfile]:
    size = task.cell_m
    data = task.profile.model_dump()
    if task.start is not None:
        return task.start, MotionProfile(cell_m=size, **data)
    request = task.pose
    assert request is not None
    pose = estimate_pose(request)
    width, height = len(task.grid[0]) * size, len(task.grid) * size
    hull = cv2.convexHull(np.float32([p[:2] for p in request.fit]))
    for corner in ((0, 0), (width, 0), (width, height), (0, height)):
        if cv2.pointPolygonTest(hull, corner, True) < -1e-6:
            raise ValueError("outside_calibration")
    if not (0 <= pose.x_m < width and 0 <= pose.y_m < height):
        raise ValueError("outside_patch")
    x, y = floor(pose.x_m / size), floor(pose.y_m / size)
    # Cover displacement to the snapped cell centre and measured control error.
    # This is not a bound on all physical pose or tracking errors.
    data["margin_m"] += pose.max_error_m + hypot(
        pose.x_m - (x + 0.5) * size, pose.y_m - (y + 0.5) * size
    )
    start = Start(x=x, y=y, heading=floor(pose.yaw_deg / 45 + 0.5) % 8)
    return start, MotionProfile(cell_m=size, **data)


def preview(task: Mission) -> Preview:
    start, profile = _locate(task)
    effective_radius = profile.radius_m + profile.margin_m

    def plan(target):
        return plan_route(
            task.grid,
            start.xy,
            (target.x, target.y),
            start.heading,
            profile,
            goal_heading=target.heading,
        )

    if task.goal:
        route = plan(task.goal)
        return Preview(
            robot=task.robot,
            effective_radius_m=effective_radius,
            status="route" if route else "blocked",
            reason=None
            if route
            else (
                "goal_occupied"
                if task.grid[task.goal.y][task.goal.x] == "#"
                else "no_corridor"
            ),
            start=start,
            route=route,
        )

    search = task.search
    assert search is not None
    decision = decide_search(search, {})
    routes = {}
    if decision.status not in {"found", "not_found", "limit"}:
        routes = {v.id: r for v in search.views if (r := plan(v)) is not None}
        decision = decide_search(search, {key: r.cost_s for key, r in routes.items()})
    route = routes.get(decision.view_id) if decision.view_id else None
    return Preview(
        robot=task.robot,
        effective_radius_m=effective_radius,
        start=start,
        search=decision,
        route=route,
        status=(
            "search"
            if route is None
            else "observe_here"
            if route.cost_s == 0
            else "route"
        ),
    )


class FleetMember(Contract):
    robot: Robot
    start: Start
    profile: Footprint
    battery_pct: int = Field(ge=0, le=100)
    ready: bool
    pose_confirmed: bool


class Dispatch(Contract):
    """What-if allocation for a single task. The other robot stays stationary."""

    patch_id: Id
    revision: Id
    grid: list[Row] = Field(min_length=1, max_length=MAX_GRID_SIDE)
    cell_m: float = Field(ge=0.01, le=2)
    members: list[FleetMember] = Field(min_length=2, max_length=2)
    goal: Goal
    passage: list[Cell] = Field(default_factory=list, max_length=256)
    passage_state: Literal["free", "unknown", "loona", "rider-pi"] = "unknown"

    @model_validator(mode="after")
    def validate_scene(self):
        if self.members[0].robot == self.members[1].robot:
            raise ValueError("duplicate_robot")
        if len(set(map(len, self.grid))) != 1:
            raise ValueError("ragged_grid")
        for p in [self.goal, *self.passage, *(m.start for m in self.members)]:
            if p.x >= len(self.grid[0]) or p.y >= len(self.grid):
                raise ValueError("outside_patch")
        return self


class Allocation(Contract):
    mode: Literal["offline"] = "offline"
    patch_id: Id
    revision: Id
    status: Literal["unknown_position", "blocked", "selected"]
    selected: Preview | None = None


def allocate(scene: Dispatch) -> Allocation:
    meta = dict(patch_id=scene.patch_id, revision=scene.revision)
    if not all(m.pose_confirmed for m in scene.members):
        return Allocation(**meta, status="unknown_position")
    options = []
    for member, other in (scene.members, scene.members[::-1]):
        if not member.ready or not member.battery_pct:
            continue
        grid = [list(row) for row in scene.grid]
        if scene.passage_state not in ("free", member.robot):
            for p in scene.passage:
                grid[p.y][p.x] = "#"
        clearance = other.profile.radius_m + other.profile.margin_m
        for y, row in enumerate(grid):
            for x in range(len(row)):
                # Any square touched by the stationary footprint is unavailable.
                dx, dy = (
                    max(abs(x - other.start.x) - 0.5, 0),
                    max(abs(y - other.start.y) - 0.5, 0),
                )
                if hypot(dx, dy) * scene.cell_m <= clearance:
                    row[x] = "#"
        result = preview(
            Mission(
                robot=member.robot,
                start=member.start,
                profile=member.profile,
                goal=scene.goal,
                grid=["".join(row) for row in grid],
                cell_m=scene.cell_m,
            )
        )
        if result.route:
            options.append(
                (result.route.cost_s, -member.battery_pct, member.robot, result)
            )
    if not options:
        return Allocation(**meta, status="blocked")
    return Allocation(**meta, status="selected", selected=min(options)[-1])
