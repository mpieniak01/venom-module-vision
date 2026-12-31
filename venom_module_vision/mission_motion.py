"""Offline time profiles for one planned route and one temporary obstruction.

The disk containing the rotating robot follows lines, tangent circular fillets
and, only if permitted, stationary pivots. The grid planner certifies all lines
and pivots. New arcs require an independent swept-volume check. This is a
kinematic comparison, without localization feedback or actuator commands.
"""

from cmath import exp, phase
from dataclasses import dataclass
from math import floor, pi, sqrt, tan
from typing import Literal

from pydantic import Field, model_validator

from .mission import Cell, Mission, Robot, Start, preview
from .mission_route import MotionProfile, Route, plan_route
from .sources import Contract


class MotionLimits(Contract):
    """Scenario inputs for the selected robot, not hardware defaults."""

    accel_m_s2: float = Field(ge=0.001, le=50)
    brake_m_s2: float = Field(ge=0.001, le=50)
    lateral_m_s2: float = Field(ge=0.001, le=50)
    latency_s: float = Field(ge=0, le=10)
    min_turn_radius_m: float = Field(ge=0.001, le=10)
    allow_arcs: bool
    allow_pivot: bool


class TemporaryObstacle(Cell):
    """One additional closed cell occupied from t=0 until clear_s."""

    clear_s: float = Field(gt=0, le=3600)


class MotionRequest(Contract):
    mission: Mission
    limits: MotionLimits
    obstacle: TemporaryObstacle | None = None

    @model_validator(mode="after")
    def check_obstacle(self):
        grid, obj = self.mission.grid, self.obstacle
        if obj and (
            obj.y >= len(grid) or obj.x >= len(grid[0]) or grid[obj.y][obj.x] != "."
        ):
            raise ValueError("temporary_obstacle_requires_free_cell")
        return self


class MotionSegment(Contract):
    kind: Literal["line", "arc", "pivot"]
    start_m: tuple[float, float]
    end_m: tuple[float, float]
    heading_deg: float
    turn_deg: float
    radius_m: float
    length_m: float
    entry_m_s: float
    peak_m_s: float
    exit_m_s: float
    duration_s: float


class MotionMetrics(Contract):
    total_s: float
    wait_s: float
    distance_m: float
    moving_fraction: float
    arcs: int
    pivots: int
    intermediate_stops: int
    peak_m_s: float
    max_stop_distance_m: float


class MotionResult(Contract):
    mode: Literal["offline"] = "offline"
    robot: Robot
    start: Start
    effective_radius_m: float
    status: Literal["route", "blocked", "no_route"]
    reason: Literal["travel_time_exceeds_budget", "no_motion_candidate"] | None = None
    strategy: Literal["direct", "wait", "detour"] | None = None
    view_id: str | None = None
    wait_total_s: float | None = None
    detour_total_s: float | None = None
    metrics: MotionMetrics | None = None
    segments: tuple[MotionSegment, ...] = ()


@dataclass(frozen=True)
class _Piece:
    kind: Literal["line", "arc", "pivot"]
    start: complex
    end: complex
    heading: int
    length: float = 0.0
    turn: int = 0
    radius: float = 0.0


def _distance(point: complex, x: int, y: int, cell: float) -> float:
    """Distance to a closed cell, including corners."""
    offset = point - complex(x + 0.5, y + 0.5) * cell
    return abs(
        complex(
            max(0, abs(offset.real) - cell / 2), max(0, abs(offset.imag) - cell / 2)
        )
    )


def _disk_clear(point: complex, radius: float, grid: list[str], cell: float) -> bool:
    x, y = point.real, point.imag
    radius += 1e-10
    if min(x, y, len(grid[0]) * cell - x, len(grid) * cell - y) <= radius:
        return False
    for row in range(floor((y - radius) / cell), floor((y + radius) / cell) + 1):
        for col in range(floor((x - radius) / cell), floor((x + radius) / cell) + 1):
            if grid[row][col] != "." and _distance(point, col, row, cell) <= radius:
                return False
    return True


def _arc_disks(piece: _Piece, envelope: float):
    # Each subarc lies in a disk of half its length around its midpoint.
    # Inflating by that amount covers the entire sweep between samples.
    n = 16
    direction = exp(1j * piece.heading * pi / 4)
    center = piece.start + direction * (1j if piece.turn > 0 else -1j) * piece.radius
    sweep = piece.turn * pi / 4
    for i in range(n):
        point = center + (piece.start - center) * exp(1j * sweep * (i + 0.5) / n)
        yield point, envelope + piece.length / (2 * n)


def _arc_clear(piece: _Piece, grid: list[str], cell: float, envelope: float) -> bool:
    return all(
        _disk_clear(point, radius, grid, cell)
        for point, radius in _arc_disks(piece, envelope)
    )


def _corner(
    request: MotionRequest,
    grid: list[str],
    envelope: float,
    previous: complex,
    point: complex,
    following: complex,
    heading: int,
    turn: int,
) -> _Piece:
    """Trim at most 45% of either leg, leaving space for its other corner."""
    limits = request.limits
    if limits.allow_arcs and abs(turn) < 4:
        incoming, outgoing = point - previous, following - point
        angle = abs(turn) * pi / 4
        max_trim = min(abs(incoming), abs(outgoing)) * 0.45
        minimum = limits.min_turn_radius_m * tan(angle / 2)
        for trim in (max_trim, minimum):
            if not minimum <= trim <= max_trim:
                continue
            radius = trim / tan(angle / 2)
            arc = _Piece(
                "arc",
                point - incoming / abs(incoming) * trim,
                point + outgoing / abs(outgoing) * trim,
                heading,
                radius * angle,
                turn,
                radius,
            )
            if _arc_clear(arc, grid, request.mission.cell_m, envelope):
                return arc
    return _Piece("pivot", point, point, heading, turn=turn)


def _turn(before: int, after: int) -> int:
    return (after - before + 4) % 8 - 4


def _profile(mission: Mission, radius: float) -> MotionProfile:
    return MotionProfile(
        mission.cell_m, radius, 0, mission.profile.speed_m_s, mission.profile.turn_s_45
    )


def _forward_candidate(
    mission: Mission, grid: list[str], radius: float, route: Route, heading: int
) -> Route | None:
    """Constrain the departure tangent instead of excluding other free cells."""
    x, y = route.cells[0]
    unit = exp(1j * heading * pi / 4)
    first = (x + round(unit.real), y + round(unit.imag))
    if first == route.cells[1]:
        return route
    profile = _profile(mission, radius)
    # Both the step and its diagonal clearance must be certified by the planner.
    step = plan_route(grid, (x, y), first, heading, profile)
    if step is None or len(step.cells) != 2:
        return None
    tail = plan_route(
        grid,
        first,
        route.cells[-1],
        heading,
        profile,
        goal_heading=mission.goal.heading if mission.goal else route.final_heading,
    )
    if tail is None:
        return None
    return Route(
        ((x, y), *tail.cells),
        step.cost_s + tail.cost_s,
        step.distance_m + tail.distance_m,
        tail.final_heading,
    )


def _geometry(
    request: MotionRequest, grid: list[str], envelope: float, route: Route, heading: int
) -> list[_Piece] | None:
    if not request.limits.allow_pivot and len(route.cells) > 1:
        route = _forward_candidate(request.mission, grid, envelope, route, heading)
        if route is None:
            return None
    # Keep only vertices where direction changes. All shortened original
    # segments remain subsets of the path certified by plan_route.
    points: list[complex] = []
    directions: list[int] = []
    for x, y in route.cells:
        point = complex(x + 0.5, y + 0.5) * request.mission.cell_m
        if points:
            direction = round(phase(point - points[-1]) * 4 / pi) % 8
            if directions and direction == directions[-1]:
                points[-1] = point
                continue
            directions.append(direction)
        points.append(point)
    pieces = []
    cursor = points[0]
    if directions and heading != directions[0]:
        pieces.append(
            _Piece("pivot", cursor, cursor, heading, turn=_turn(heading, directions[0]))
        )
    for i, heading in enumerate(directions):
        corner = None
        if i + 1 < len(directions):
            corner = _corner(
                request,
                grid,
                envelope,
                points[i],
                points[i + 1],
                points[i + 2],
                heading,
                _turn(heading, directions[i + 1]),
            )
        end = corner.start if corner else points[i + 1]
        pieces.append(_Piece("line", cursor, end, heading, abs(end - cursor)))
        cursor = end
        if corner:
            pieces.append(corner)
            cursor = corner.end
    if heading != route.final_heading:
        pieces.append(
            _Piece(
                "pivot",
                cursor,
                cursor,
                heading,
                turn=_turn(heading, route.final_heading),
            )
        )
    if not request.limits.allow_pivot and any(p.kind == "pivot" for p in pieces):
        return None
    return pieces


def _cap(request: MotionRequest, piece: _Piece) -> float:
    profile = request.mission.profile
    if piece.kind == "pivot":
        return 0
    if piece.kind == "arc":
        return min(
            profile.speed_m_s,
            sqrt(request.limits.lateral_m_s2 * piece.radius),
            piece.radius * (pi / 4) / profile.turn_s_45,
        )
    return profile.speed_m_s


def _root(a: float, b: float, c: float) -> float:
    """Stable positive root of a*v^2 + b*v = c."""
    return 2 * c / (b + sqrt(b * b + 4 * a * c))


def _timed(request: MotionRequest, pieces: list[_Piece]) -> tuple[MotionSegment, ...]:
    """Reverse braking bounds followed by forward acceleration bounds.

    Each deceleration reserves a coast of v*latency before braking. Additional
    cruise can absorb that delay. Speed stays continuous across fillets, and
    falls to zero before every pivot and at the final destination.
    """
    limits = request.limits
    a, b = 1 / (2 * limits.accel_m_s2), 1 / (2 * limits.brake_m_s2)
    caps = [_cap(request, p) for p in pieces]
    speeds = [0.0] * (len(pieces) + 1)
    for i in reversed(range(len(pieces))):
        if caps[i]:
            end = speeds[i + 1]
            brake = _root(b, limits.latency_s, pieces[i].length + b * end**2)
            speeds[i] = min(caps[i], max(end, brake))

    result = []
    entry = 0.0
    for i, piece in enumerate(pieces):
        length = piece.length
        end = peak = 0.0
        if piece.kind == "pivot":
            duration = abs(piece.turn) * request.mission.profile.turn_s_45
        else:
            end = min(caps[i], speeds[i + 1], sqrt(entry**2 + length / a))
            limit = _root(a + b, limits.latency_s, length + a * entry**2 + b * end**2)
            peak = min(caps[i], max(entry, end, limit))
            coast = max(0.0, length - a * (peak**2 - entry**2) - b * (peak**2 - end**2))
            duration = 2 * a * (peak - entry) + coast / peak + 2 * b * (peak - end)
        result.append(
            MotionSegment(
                kind=piece.kind,
                start_m=(piece.start.real, piece.start.imag),
                end_m=(piece.end.real, piece.end.imag),
                heading_deg=piece.heading * 45,
                turn_deg=piece.turn * 45,
                radius_m=piece.radius,
                length_m=length,
                entry_m_s=entry,
                peak_m_s=peak,
                exit_m_s=end,
                duration_s=duration,
            )
        )
        entry = end
    return tuple(result)


def _separated(
    piece: _Piece, obj: TemporaryObstacle, cell: float, envelope: float
) -> bool:
    """Prove the swept disk misses a closed cell, independent of timing."""
    if piece.kind == "arc":
        return all(
            _distance(point, obj.x, obj.y, cell) > radius + 1e-10
            for point, radius in _arc_disks(piece, envelope)
        )

    # Check separation on the cell axes and the segment normal. If none
    # separates the shapes, retain the conservative timing or replanning check.
    center = complex(obj.x + 0.5, obj.y + 0.5) * cell
    offset = center - (piece.start + piece.end) / 2
    delta = piece.end - piece.start
    dx, dy = delta.real, delta.imag
    radius = envelope + 1e-10
    return (
        abs(offset.real) > (abs(dx) + cell) / 2 + radius
        or abs(offset.imag) > (abs(dy) + cell) / 2 + radius
        or abs(offset.real * dy - offset.imag * dx)
        > cell / 2 * (abs(dx) + abs(dy)) + radius * abs(delta)
    )


def _wait(
    request: MotionRequest,
    envelope: float,
    pieces: list[_Piece],
    segments: tuple[MotionSegment, ...],
) -> float:
    """Delay departure until the earliest possible contact is after removal.

    Straight segments and arcs are covered by travel distance. This lower
    bound on contact time may overestimate waiting, never assume early removal.
    """
    obj = request.obstacle
    if obj is None:
        return 0.0
    elapsed = 0.0
    for piece, segment in zip(pieces, segments, strict=True):
        gap = (
            _distance(complex(*segment.start_m), obj.x, obj.y, request.mission.cell_m)
            - envelope
        )
        if gap <= segment.length_m + 1e-10 and not _separated(
            piece, obj, request.mission.cell_m, envelope
        ):
            earliest = max(0.0, gap) / segment.peak_m_s if segment.peak_m_s else 0
            return max(0.0, obj.clear_s - elapsed - earliest)
        elapsed += segment.duration_s
    return 0.0


def _metrics(
    limits: MotionLimits, segments: tuple[MotionSegment, ...], wait: float
) -> MotionMetrics:
    total = wait + sum(p.duration_s for p in segments)
    peak = max((p.peak_m_s for p in segments), default=0.0)
    moving = sum(p.duration_s for p in segments if p.length_m)
    return MotionMetrics(
        total_s=total,
        wait_s=wait,
        distance_m=sum(p.length_m for p in segments),
        moving_fraction=moving / total if total else 0.0,
        arcs=sum(p.kind == "arc" for p in segments),
        pivots=sum(p.kind == "pivot" for p in segments),
        intermediate_stops=sum(p.kind == "pivot" for p in segments[1:-1]),
        peak_m_s=peak,
        max_stop_distance_m=peak * limits.latency_s + peak**2 / (2 * limits.brake_m_s2),
    )


def _choose_motion(request: MotionRequest) -> MotionResult:
    mission = request.mission
    initial = preview(mission)
    meta = dict(
        robot=mission.robot,
        start=initial.start,
        effective_radius_m=initial.effective_radius_m,
        view_id=initial.search.view_id if initial.search else None,
    )
    if initial.route is None:
        return MotionResult(**meta, status="no_route" if initial.search else "blocked")
    origin, radius, route = initial.start, initial.effective_radius_m, initial.route
    obj = request.obstacle
    start = complex(origin.x + 0.5, origin.y + 0.5) * mission.cell_m
    if obj and _distance(start, obj.x, obj.y, mission.cell_m) <= radius + 1e-10:
        return MotionResult(**meta, status="blocked")

    direct = _geometry(request, mission.grid, radius, route, origin.heading)
    selected = None
    if direct is not None:
        segments = _timed(request, direct)
        wait = _wait(request, radius, direct, segments)
        metrics = _metrics(request.limits, segments, wait)
        selected = MotionResult(
            **meta,
            status="route",
            strategy="wait" if wait else "direct",
            metrics=metrics,
            segments=segments,
            wait_total_s=metrics.total_s if obj else None,
        )
        if not wait:
            return selected

    if obj:
        # Keep the same destination and any required heading for a fair comparison.
        grid = mission.grid.copy()
        row = grid[obj.y]
        grid[obj.y] = row[: obj.x] + "#" + row[obj.x + 1 :]
        profile = _profile(mission, radius)
        detour = plan_route(
            grid,
            origin.xy,
            route.cells[-1],
            origin.heading,
            profile,
            goal_heading=mission.goal.heading if mission.goal else route.final_heading,
        )
        if detour:
            pieces = _geometry(request, grid, radius, detour, origin.heading)
            if pieces is not None:
                segments = _timed(request, pieces)
                metrics = _metrics(request.limits, segments, 0.0)
                if pieces == direct:
                    # Independent static validation proves the identical sweep
                    # never touches the temporary cell, even if it stays occupied.
                    return MotionResult(
                        **meta,
                        status="route",
                        strategy="direct",
                        metrics=metrics,
                        segments=segments,
                    )
                if selected is None or metrics.total_s < selected.wait_total_s:
                    return MotionResult(
                        **meta,
                        status="route",
                        strategy="detour",
                        metrics=metrics,
                        segments=segments,
                        detour_total_s=metrics.total_s,
                        wait_total_s=selected.wait_total_s if selected else None,
                    )
                selected = selected.model_copy(
                    update={"detour_total_s": metrics.total_s}
                )
    return selected or MotionResult(
        **meta, status="blocked", reason="no_motion_candidate"
    )


def simulate_motion(request: MotionRequest) -> MotionResult:
    """Apply the search deadline to the fastest complete kinematic candidate."""
    result = _choose_motion(request)
    search = request.mission.search
    if search is not None and result.metrics is not None:
        remaining_ms = search.timeout_ms - (search.now_ms - search.started_ms)
        # Reaching the viewpoint at expiry leaves no time for an observation.
        if result.metrics.total_s * 1000 >= remaining_ms:
            return MotionResult(
                robot=result.robot,
                start=result.start,
                effective_radius_m=result.effective_radius_m,
                status="no_route",
                reason="travel_time_exceeds_budget",
            )
    return result
