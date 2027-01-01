"""Dry-run requests for missing observations. No device or catalogue access.

now_ms and deadline_ms belong to one caller clock. age_ms is an independently
established upper bound on the age of usable evidence in that clock. A session
timestamp, operator confirmation or prediction cannot supply this bound.
Views describe caller-nominated candidates and their estimated total cost in
milliseconds, including transfer and processing. The estimate is also reserved
as serial latency. A previous plane reference never qualifies a new capture.
"""

from itertools import pairwise
from typing import Annotated, Literal

from pydantic import Field, model_validator

from .sources import SOURCES, Contract, Id, Millis
from .spatial_capture import Modality
from .spatial_map import Digest, Identifier

PositiveMs = Annotated[Millis, Field(gt=0)]
Priority = Annotated[int, Field(ge=0, le=100)]
Need = Literal["conflict", "missing", "changed", "uncertain", "stale"]


class PreviousPlane(Contract):
    """Caller-supplied provenance only, scoped to one historical frame."""

    profile_id: Id
    revision: int = Field(ge=1, le=2**53 - 1)
    capture_id: Id
    plane_id: Literal["floor", "cabinet"]
    source_id: Id
    frame_sha256: Digest


class AttentionView(Contract):
    source_id: Id
    device_id: Id | None = None
    modality: Modality = "rgb"
    enabled: bool
    available: bool
    cost_ms: PositiveMs

    @model_validator(mode="after")
    def check_capability(self):
        source = SOURCES.get(self.source_id)
        if source is None or self.modality not in source.streams:
            raise ValueError("unsupported_observation_view")
        return self


class _Context(Contract):
    object_id: Identifier
    priority: Priority
    now_ms: Millis
    deadline_ms: Millis
    max_age_ms: PositiveMs
    age_ms: Millis | None = None
    clock_id: Identifier | None = None
    observation_sha256: Digest | None = None
    scope: PreviousPlane | None = None


class AttentionRequest(_Context):
    budget_ms: Millis
    views: list[AttentionView] = Field(max_length=32)
    changed: bool = False
    uncertain: bool = False
    conflict: bool = False

    @model_validator(mode="after")
    def distinct_views(self):
        if len({(v.source_id, v.device_id, v.modality) for v in self.views}) != len(
            self.views
        ):
            raise ValueError("duplicate_observation_view")
        return self

    @classmethod
    def from_memory(cls, row: dict, **kwargs):
        """Use I10's current read, not a possibly revoked history entry."""
        if row.get("memory_version") != 2 or row.get("status") not in (
            "catalog_only",
            "recent",
            "confirmed",
            "conflict",
        ):
            raise ValueError("invalid_room_memory")
        digest = row.get("observation_id")
        if not digest or row["status"] == "catalog_only":
            digest = None
        if digest is None or not kwargs.get("clock_id"):
            kwargs["age_ms"] = None
        return cls(
            object_id=row["object_id"],
            observation_sha256=digest,
            conflict=bool(row.get("room_conflict") or row["status"] == "conflict"),
            **kwargs,
        )


class AttentionPlan(_Context):
    dry_run: Literal[True] = True
    action: Literal["request", "wait", "abstain"]
    missing: Need | None
    reason: Need | Literal["fresh", "deadline", "budget", "unavailable"]
    source_id: Id | None = None
    device_id: Id | None = None
    modality: Modality | None = None
    cost_ms: Millis = 0
    remaining_ms: Millis


def _need(request: AttentionRequest) -> Need | None:
    if request.conflict:
        return "conflict"
    if request.age_ms is None:
        return "missing"
    if request.changed:
        return "changed"
    if request.uncertain:
        return "uncertain"
    if request.age_ms >= request.max_age_ms:
        return "stale"
    return None


def plan_attention(request: AttentionRequest) -> AttentionPlan:
    """Select the least expensive available view, ties in supplied order."""
    need = _need(request)
    context = request.model_dump(include=set(_Context.model_fields))
    context.update(missing=need, remaining_ms=request.budget_ms)
    if request.now_ms >= request.deadline_ms:
        return AttentionPlan(**context, action="abstain", reason="deadline")
    if need is None:
        return AttentionPlan(**context, action="wait", reason="fresh")
    view = min(
        (v for v in request.views if v.enabled and v.available),
        key=lambda v: v.cost_ms,
        default=None,
    )
    if view is None:
        return AttentionPlan(**context, action="abstain", reason="unavailable")
    if view.cost_ms > request.deadline_ms - request.now_ms:
        return AttentionPlan(**context, action="abstain", reason="deadline")
    if view.cost_ms > request.budget_ms:
        return AttentionPlan(**context, action="abstain", reason="budget")
    context["remaining_ms"] -= view.cost_ms
    return AttentionPlan(
        **context,
        action="request",
        reason=need,
        source_id=view.source_id,
        modality=view.modality,
        device_id=view.device_id,
        cost_ms=view.cost_ms,
    )


def next_attention(requests: list[AttentionRequest]) -> AttentionPlan | None:
    """Dispatch at most one proposal for a clock tick. Caller owns the budget."""
    if not requests:
        return None
    if (
        len(requests) > 128
        or len({(r.clock_id, r.now_ms, r.budget_ms) for r in requests}) != 1
    ):
        raise ValueError("inconsistent_attention_queue")
    if len(requests) > 1 and requests[0].clock_id is None:
        raise ValueError("shared_clock_required")
    for item in sorted(requests, key=lambda r: (-r.priority, r.deadline_ms)):
        plan = plan_attention(item)
        if plan.action == "request":
            return plan
    return None


class ReplayTick(Contract):
    """The signal is available before selection. Outcomes are for scoring only."""

    now_ms: Millis
    changed: bool
    uncertain: bool
    available: bool
    reference: bool | None
    observed: bool | None
    elapsed_ms: PositiveMs | None
    monitor_ms: Millis

    @model_validator(mode="after")
    def check_outcome(self):
        if self.available != (self.elapsed_ms is not None) or (
            not self.available and self.observed is not None
        ):
            raise ValueError("invalid_replay_outcome")
        return self


def _replay(
    request: AttentionRequest, ticks: list[ReplayTick], period_ms: float | None
) -> dict:
    """Serial acquisitions. Evaluate each state at the tick before a new request."""
    view = request.views[0]
    cost = 0.0
    received: bool | None = None
    previous_reference: bool | None = None
    capture_ms: float | None = None
    pending: tuple[float, float, bool | None] | None = None
    selected = []
    changes = misses = unknown = errors = late = 0
    pending_change = None
    delays = []
    ages = []
    last_period = -1
    for i, tick in enumerate(ticks):
        now = tick.now_ms
        if pending is not None and pending[0] <= now:
            _, capture_ms, received = pending
            pending = None
        age = (
            now - capture_ms
            if capture_ms is not None and received is not None
            else None
        )
        if age is not None:
            ages.append(age)
        current = received if age is not None and age < request.max_age_ms else None
        if tick.reference is not None:
            if current is None:
                unknown += 1
            elif current != tick.reference:
                errors += 1
            if previous_reference is not None and tick.reference != previous_reference:
                misses += int(pending_change is not None)
                pending_change = now
                changes += 1
            if (
                pending_change is not None
                and current == tick.reference
                and capture_ms is not None
                and capture_ms >= pending_change
            ):
                delays.append(now - pending_change)
                pending_change = None
        elif pending_change is not None:
            misses += 1
            pending_change = None
        previous_reference = tick.reference

        if period_ms is not None:
            period = int((now - request.now_ms) // period_ms)
            if period == last_period:
                continue
            last_period = period
        if pending is not None:
            continue
        candidate = request.model_copy(
            update={
                "views": [
                    view.model_copy(
                        update={"available": view.available and tick.available}
                    )
                ],
                "now_ms": now,
                "budget_ms": max(0.0, request.budget_ms - cost),
                "age_ms": age if period_ms is None else None,
                "changed": tick.changed,
                "uncertain": tick.uncertain,
            }
        )
        if plan_attention(candidate).action == "request":
            assert tick.elapsed_ms is not None
            selected.append(i)
            cost += tick.elapsed_ms
            finish = now + tick.elapsed_ms
            if finish > request.deadline_ms:
                late += 1
            pending = (finish, now, tick.observed)
    return {
        "selected": selected,
        "requests": len(selected),
        "elapsed_ms": cost,
        "budget_overrun_ms": max(0.0, cost - request.budget_ms),
        "deadline_overruns": late,
        "unknown_ticks": unknown,
        "wrong_ticks": errors,
        "peak_age_ms": max(ages, default=None),
        "changes": changes,
        "missed_changes": misses + int(pending_change is not None),
        "detection_delays_ms": delays,
    }


def compare_attention(
    request: AttentionRequest, ticks: list[ReplayTick], *, period_ms: float
) -> dict:
    """One initially unobserved target and one view per DEV window.

    A missed transition has no fresh, correct post-change sample by the last
    scored tick of that state. Unknown reference intervals interrupt scoring.
    Acquisition budget is charged against historical actual durations. The
    common external monitor cost is reported separately for both policies.
    """
    if (
        len(request.views) != 1
        or request.age_ms is not None
        or request.conflict
        or request.changed
        or request.uncertain
        or not 1 <= len(ticks) <= 100000
        or ticks[0].now_ms != request.now_ms
        or ticks[-1].now_ms > request.deadline_ms
        or any(a.now_ms >= b.now_ms for a, b in pairwise(ticks))
        or type(period_ms) not in (int, float)
        or not 1 <= period_ms <= 2**53 - 1
    ):
        raise ValueError("invalid_attention_replay")
    return {
        "scored_ticks": sum(t.reference is not None for t in ticks),
        "monitor_ms": sum(t.monitor_ms for t in ticks),
        "fixed": _replay(request, ticks, period_ms),
        "selective": _replay(request, ticks, None),
    }
