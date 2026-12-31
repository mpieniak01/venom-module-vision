"""One local replay ledger for the entire fleet. No device or network access."""

import sqlite3
from contextlib import closing
from math import hypot
from pathlib import Path
from typing import Literal

from pydantic import Field

from .mission import Dispatch, Preview, Robot, allocate, Goal, Mission, preview
from .mission_pose import MAX_AGE_MS
from .mission_replay import Reachable, reachable
from .sources import Contract, Id, Millis


class FleetEvent(Contract):
    action: Literal["reserve", "observe", "lost", "release"]
    session_id: Id
    clock_id: Id
    expected_version: int = Field(ge=0)
    now_ms: Millis
    captured_ms: Millis | None = None
    uncertainty_ms: Millis | None = None
    scene: Dispatch | None = None
    stopped: list[Robot] = Field(default_factory=list, max_length=2)


class FleetState(Contract):
    mode: Literal["offline"] = "offline"
    version: int = 0
    status: Literal["free", "reserved", "held", "verifying"] = "free"
    reason: str | None = None
    clock_id: Id | None = None
    session_id: Id | None = None
    now_ms: Millis | None = None
    earliest_ms: Millis | None = None
    scene: Dispatch | None = None
    owner: Robot | None = None
    selection: Preview | None = None
    bounds: Reachable | None = None


def _outside_passage(scene: Dispatch) -> bool:
    for m in scene.members:
        for cell in scene.passage:
            dx = max(0, abs(m.start.x - cell.x) - 0.5)
            dy = max(0, abs(m.start.y - cell.y) - 0.5)
            if hypot(dx, dy) * scene.cell_m <= m.profile.radius_m + m.profile.margin_m:
                return False
    return True


def _positions_clear(scene: Dispatch) -> bool:
    first, second = scene.members
    gap = (
        hypot(first.start.x - second.start.x, first.start.y - second.start.y)
        * scene.cell_m
    )
    if gap <= sum(m.profile.radius_m + m.profile.margin_m for m in scene.members):
        return False
    return all(
        preview(
            Mission(
                robot=m.robot,
                start=m.start,
                profile=m.profile,
                cell_m=scene.cell_m,
                grid=scene.grid,
                goal=Goal(x=m.start.x, y=m.start.y),
            )
        ).route
        is not None
        for m in scene.members
    )


def _consistent(previous: Dispatch, scene: Dispatch, owner: Robot) -> bool:
    if (
        previous.patch_id,
        previous.revision,
        previous.cell_m,
        previous.grid,
        previous.passage,
        previous.goal,
    ) != (
        scene.patch_id,
        scene.revision,
        scene.cell_m,
        scene.grid,
        scene.passage,
        scene.goal,
    ):
        return False
    members = {m.robot: m for m in scene.members}
    return all(
        m.profile == members[m.robot].profile
        and (m.robot == owner or m.start == members[m.robot].start)
        for m in previous.members
    )


def _advance(state: FleetState, event: FleetEvent) -> FleetState:
    if event.expected_version != state.version:
        raise ValueError("version_conflict")
    if state.clock_id is not None and state.clock_id != event.clock_id:
        raise ValueError("clock_conflict")
    if state.now_ms is not None and event.now_ms <= state.now_ms:
        raise ValueError("time_conflict")
    if (state.status == "free") != (event.action == "reserve"):
        raise ValueError("reservation_conflict")
    if state.session_id and state.session_id != event.session_id:
        raise ValueError("session_conflict")

    base = dict(version=state.version + 1, now_ms=event.now_ms, clock_id=event.clock_id)
    scene = event.scene
    stopped = set(event.stopped)

    def hold(reason):
        if state.status == "free":
            raise ValueError(reason)
        return FleetState(
            **base,
            status="held",
            owner=state.owner,
            session_id=state.session_id,
            scene=state.scene,
            reason=reason,
        )

    if event.action == "lost":
        return hold("tracking_lost")
    if (
        scene is None
        or event.captured_ms is None
        or event.uncertainty_ms is None
        or event.captured_ms + event.uncertainty_ms > event.now_ms
        or event.now_ms - event.captured_ms + event.uncertainty_ms > MAX_AGE_MS
        or (
            state.now_ms is not None
            and event.captured_ms - event.uncertainty_ms <= state.now_ms
        )
        or not all(m.pose_confirmed for m in scene.members)
        or not _positions_clear(scene)
    ):
        return hold("unverified_scene")

    lower = event.captured_ms - event.uncertainty_ms
    upper = event.captured_ms + event.uncertainty_ms
    if event.action == "reserve":
        if (
            len(stopped) != 2
            or scene.passage_state != "free"
            or not _outside_passage(scene)
        ):
            raise ValueError("unverified_clearance")
        plan = allocate(scene).selected
        if plan is None:
            raise ValueError("no_route")
        owner = next(m for m in scene.members if m.robot == plan.robot)
        return FleetState(
            **base,
            status="reserved",
            bounds=reachable(
                None,
                owner.start,
                lower,
                upper,
                owner.profile.speed_m_s / (1000 * scene.cell_m),
            ),
            owner=plan.robot,
            session_id=event.session_id,
            scene=scene,
            selection=plan,
            earliest_ms=lower,
        )

    assert state.owner and state.scene and state.now_ms is not None
    if not _consistent(state.scene, scene, state.owner):
        return hold("scene_changed")
    if any(m.robot != state.owner and m.robot not in stopped for m in scene.members):
        return hold("peer_stop_unconfirmed")
    common = dict(
        **base,
        owner=state.owner,
        session_id=state.session_id,
        scene=scene,
        earliest_ms=lower,
    )
    gap = upper - state.earliest_ms if state.earliest_ms is not None else None
    continuous = (
        gap is not None
        and gap <= MAX_AGE_MS
        and event.now_ms - state.now_ms <= MAX_AGE_MS
    )
    owner = next(m for m in scene.members if m.robot == state.owner)
    rate = owner.profile.speed_m_s / (1000 * scene.cell_m)
    previous = None
    if state.status in ("reserved", "verifying") and continuous:
        previous = state.bounds
        if previous is None or not previous.history:
            # Seed both legacy ledger formats from the last observed cell.
            # Preserve the running rectangle if it was already recorded.
            before = next(m for m in state.scene.members if m.robot == state.owner)
            if previous is None:
                previous = reachable(
                    None, before.start, state.earliest_ms, state.earliest_ms, rate
                )
            else:
                previous = previous.model_copy(
                    update={"history": [(*before.start.xy, state.earliest_ms)]}
                )
    bounds = reachable(previous, owner.start, lower, upper, rate)
    if bounds is None:
        return hold("impossible_displacement")
    common["bounds"] = bounds
    if event.action == "release":
        if (
            len(stopped) != 2
            or scene.passage_state != "free"
            or not _outside_passage(scene)
        ):
            return hold("release_unconfirmed")
        if (
            state.status == "verifying"
            and continuous
            and {m.robot: m.start for m in state.scene.members}
            == {m.robot: m.start for m in scene.members}
        ):
            return FleetState(**base)
        return FleetState(**common, status="verifying")

    if state.status != "reserved" or not continuous:
        return hold("continuity_lost")
    if scene.passage_state not in ("free", state.owner) or (
        scene.passage_state == "free" and not _outside_passage(scene)
    ):
        return hold("passage_conflict")
    if not owner.ready or not owner.battery_pct:
        return hold("owner_unavailable")
    return FleetState(**common, status="reserved")


def read_state(database: Path) -> FleetState:
    """Read the latest replay state without advancing time or refreshing a lease."""
    with closing(
        sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        row = db.execute("SELECT state FROM mission_fleet WHERE id=1").fetchone()
        if row is None:
            raise ValueError("empty_ledger")
        return FleetState.model_validate_json(row[0])


def coordinate(database: Path, event: FleetEvent) -> FleetState:
    """Serialize competing replay clients. Expiry never clears a reservation."""
    with closing(sqlite3.connect(database, timeout=5)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute(
            "CREATE TABLE IF NOT EXISTS mission_fleet (id INTEGER PRIMARY KEY CHECK(id=1), state TEXT NOT NULL)"
        )
        row = db.execute("SELECT state FROM mission_fleet WHERE id=1").fetchone()
        state = FleetState.model_validate_json(row[0]) if row else FleetState()
        result = _advance(state, event)
        db.execute(
            "INSERT OR REPLACE INTO mission_fleet VALUES (1, ?)",
            (result.model_dump_json(),),
        )
        return result
