"""Offline A-to-B comparison on one synchronized, registered patch.

All variants use the same local observations, goal, and robot profile.
Differences reflect model inputs and plans, never measured drive performance.
"""

from pydantic import Field, model_validator

from .mission import Mission, Preview, Row, preview
from .mission_pose import PoseRequest
from .mission_route import MAX_GRID_SIDE
from .sources import Contract


class CompareRequest(Contract):
    """xiaomi_grid is caller-supplied evidence from the pose frame.

    It must share the local grid's origin, scale, and axes. Only '.' confirms
    clearance. '#' is occupied and '?' includes unseen or uncertain cells.
    """

    mission: Mission
    pose: PoseRequest
    xiaomi_grid: list[Row] = Field(min_length=1, max_length=MAX_GRID_SIDE)

    @model_validator(mode="after")
    def consistent(self):
        if self.mission.start is None or self.mission.goal is None:
            raise ValueError("comparison_requires_start_and_goal")
        if self.mission.robot != self.pose.robot:
            raise ValueError("robot_mismatch")
        if list(map(len, self.xiaomi_grid)) != list(map(len, self.mission.grid)):
            raise ValueError("comparison_grid_mismatch")
        return self


class PlanDelta(Contract):
    """Later variant minus previous variant. No numeric delta for blocked plans."""

    start_changed: bool
    status_changed: bool
    route_changed: bool
    cost_s: float | None
    distance_m: float | None


class Comparison(Contract):
    local: Preview
    pose_only: Preview
    pose_and_obstacles: Preview
    pose_delta: PlanDelta
    obstacles_delta: PlanDelta
    newly_blocked_cells: int


def _delta(before: Preview, after: Preview) -> PlanDelta:
    a, b = before.route, after.route
    return PlanDelta(
        start_changed=before.start != after.start,
        status_changed=before.status != after.status,
        route_changed=(
            (a.cells, a.final_heading) != (b.cells, b.final_heading)
            if a and b
            else a != b
        ),
        cost_s=b.cost_s - a.cost_s if a and b else None,
        distance_m=b.distance_m - a.distance_m if a and b else None,
    )


def _combine(local: str, external: str) -> str:
    if "#" in (local, external):
        return "#"
    return "." if local == external == "." else "?"


def compare(request: CompareRequest) -> Comparison:
    local = request.mission
    localized = local.model_copy(update={"start": None, "pose": request.pose})
    grid = [
        "".join(_combine(a, b) for a, b in zip(row, external, strict=True))
        for row, external in zip(local.grid, request.xiaomi_grid, strict=True)
    ]
    baseline = preview(local)
    pose_only = preview(localized)
    combined = preview(localized.model_copy(update={"grid": grid}))
    return Comparison(
        local=baseline,
        pose_only=pose_only,
        pose_and_obstacles=combined,
        pose_delta=_delta(baseline, pose_only),
        obstacles_delta=_delta(pose_only, combined),
        newly_blocked_cells=sum(row.count(".") for row in local.grid)
        - sum(row.count(".") for row in grid),
    )
