"""Offline corridor evaluation against independently annotated A-to-B scenes."""

from collections import defaultdict
from itertools import pairwise
from typing import Annotated, Literal

from pydantic import Field, model_validator

from .mission import Mission, Robot
from .mission_route import MAX_GRID_SIDE, MotionProfile, Route, _clearance, plan_route
from .sources import Contract, Id

# Unknown cells can occur in predictions. A reference requires complete labels.
LabelRow = Annotated[str, Field(pattern=rf"^[.#]{{1,{MAX_GRID_SIDE}}}$")]
Verdict = Literal["valid_route", "valid_block", "false_admission", "false_block"]


class BenchmarkScene(Contract):
    id: Id
    variant: Id
    mission: Mission
    reference_grid: list[LabelRow] = Field(min_length=1, max_length=MAX_GRID_SIDE)

    @model_validator(mode="after")
    def consistent(self):
        if self.mission.start is None or self.mission.goal is None:
            raise ValueError("benchmark_requires_start_and_goal")
        if list(map(len, self.mission.grid)) != list(map(len, self.reference_grid)):
            raise ValueError("reference_size_mismatch")
        return self


class BenchmarkRequest(Contract):
    scenes: list[BenchmarkScene] = Field(min_length=1, max_length=32)

    @model_validator(mode="after")
    def comparable(self):
        seen = set()
        setups = {}
        for case in self.scenes:
            key = (case.id, case.mission.robot)
            if (key, case.variant) in seen:
                raise ValueError("duplicate_benchmark_case")
            seen.add((key, case.variant))
            setup = (case.mission.model_dump(exclude={"grid"}), case.reference_grid)
            if setups.setdefault(key, setup) != setup:
                raise ValueError("inconsistent_benchmark_setup")
        return self


class Trial(Contract):
    id: Id
    robot: Robot
    variant: Id
    route: Route | None
    reference_cost_s: float | None
    unsafe_segments: list[int]
    verdict: Verdict


class Summary(Contract):
    robot: Robot
    variant: Id
    count: int
    false_admissions: int
    false_blocks: int
    disqualified: bool


class BenchmarkResult(Contract):
    mode: Literal["offline"] = "offline"
    trials: list[Trial]
    summaries: list[Summary]


def _unsafe_segments(
    route: Route, grid: list[str], profile: MotionProfile
) -> list[int]:
    """Check the proposed path itself on the reference half-cell lattice.

    Test disk clearance at both ends and midpoint of *every* one-cell edge.
    The disk encloses in-place rotations. A stationary plan has segment 0.
    """
    space = _clearance(grid, profile)
    cells = route.cells
    unsafe = []
    for i, ((x, y), (u, v)) in enumerate(
        pairwise(cells if len(cells) > 1 else cells * 2)
    ):
        if not (
            space[2 * y + 1][2 * x + 1]
            and space[y + v + 1][x + u + 1]
            and space[2 * v + 1][2 * u + 1]
        ):
            unsafe.append(i)
    return unsafe


def _trial(case: BenchmarkScene) -> Trial:
    mission = case.mission
    start, goal = mission.start, mission.goal
    assert start is not None and goal is not None
    profile = MotionProfile(cell_m=mission.cell_m, **mission.profile.model_dump())

    def plan(grid):
        return plan_route(
            grid, start.xy, goal.xy, start.heading, profile, goal_heading=goal.heading
        )

    route = plan(mission.grid)
    reference = plan(case.reference_grid)
    unsafe = _unsafe_segments(route, case.reference_grid, profile) if route else []
    if route is None:
        verdict = "false_block" if reference else "valid_block"
    else:
        verdict = "false_admission" if unsafe or reference is None else "valid_route"
    return Trial(
        id=case.id,
        robot=mission.robot,
        variant=case.variant,
        route=route,
        reference_cost_s=reference.cost_s if reference else None,
        unsafe_segments=unsafe,
        verdict=verdict,
    )


def benchmark(request: BenchmarkRequest) -> BenchmarkResult:
    """One false admission disqualifies its robot/variant on this set."""
    trials = [_trial(scene) for scene in request.scenes]
    grouped = defaultdict(list)
    for trial in trials:
        grouped[trial.robot, trial.variant].append(trial.verdict)
    return BenchmarkResult(
        trials=trials,
        summaries=[
            Summary(
                robot=robot,
                variant=variant,
                count=len(results),
                false_admissions=results.count("false_admission"),
                false_blocks=results.count("false_block"),
                disqualified="false_admission" in results,
            )
            for (robot, variant), results in sorted(grouped.items())
        ],
    )
