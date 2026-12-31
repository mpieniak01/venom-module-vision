"""Analyze one offline run, with all timestamps aligned to one clock in ms.

Spans carry observed movement, not intended movement. A missing observation
is an explicit unknown span, never a successful stop. Decision timestamps
describe past events only. No driver, live data source or commands here.
"""

from bisect import bisect_right
from itertools import groupby, pairwise
from typing import Literal

from pydantic import Field, model_validator

from .sources import Contract, Id, Millis

Mode = Literal["rider_journey", "rider_recon", "loona_supervised"]
Reason = Literal[
    "scan",
    "stabilization",
    "obstacle",
    "no_fresh_decision",
    "session_lost",
    "takeover",
    "goal",
    "unknown",
]
PLANNED = {"scan", "stabilization", "goal"}


class MotionSpan(Contract):
    """Half-open interval. Distance is measured path length, zero for pivots."""

    start_ms: Millis
    end_ms: Millis
    state: Literal["moving", "stopped", "unknown"]
    clear: bool = False  # True only for independently verified clear segments.
    reason: Reason | None = None
    distance_m: float | None = Field(default=None, ge=0, le=100_000)

    @model_validator(mode="after")
    def check_span(self):
        if self.end_ms <= self.start_ms:
            raise ValueError("trace_empty_span")
        if (self.state == "stopped") != (self.reason is not None):
            raise ValueError("trace_stop_reason_required_only_when_stopped")
        if (self.state == "moving") != (self.distance_m is not None):
            raise ValueError("trace_distance_required_only_when_moving")
        if self.distance_m and self.distance_m < 1e-6:
            raise ValueError("trace_distance_below_resolution")
        return self

    @property
    def duration(self) -> float:
        return self.end_ms - self.start_ms


class Decision(Contract):
    """A frame's pipeline. Inference time is its completion timestamp."""

    source_id: Literal["xiaomi", "rider", "loona"]
    exposure_ms: Millis
    received_ms: Millis
    inference_ms: Millis
    decision_ms: Millis
    observed_ms: Millis | None = None
    valid_until_ms: Millis | None = None

    @model_validator(mode="after")
    def check_pipeline(self):
        if not (
            self.exposure_ms
            <= self.received_ms
            <= self.inference_ms
            <= self.decision_ms
        ) or (self.observed_ms is not None and self.observed_ms < self.decision_ms):
            raise ValueError("trace_pipeline_order")
        if self.valid_until_ms is not None and self.valid_until_ms < self.exposure_ms:
            raise ValueError("trace_invalid_expiry")
        return self


class TraceRequest(Contract):
    mode: Mode
    session_id: Id
    clock_id: Id
    started_ms: Millis
    ended_ms: Millis
    spans: list[MotionSpan] = Field(min_length=1, max_length=4096)
    decisions: list[Decision] = Field(default_factory=list, max_length=4096)
    stop_requests_ms: list[Millis] = Field(default_factory=list, max_length=4096)

    @model_validator(mode="after")
    def check_clock(self):
        cursor = self.started_ms
        for span in self.spans:
            if span.start_ms != cursor:
                raise ValueError("trace_gap_or_overlap")
            cursor = span.end_ms
        if cursor != self.ended_ms:
            raise ValueError("trace_end_mismatch")
        boundaries = [span.end_ms for span in self.spans]
        previous = -1
        for d in self.decisions:
            if (
                d.exposure_ms < self.started_ms
                or not previous < d.decision_ms < self.ended_ms
            ):
                raise ValueError("trace_decision_order_or_bounds")
            previous = d.decision_ms
            if d.observed_ms is not None:
                i = bisect_right(boundaries, d.observed_ms)
                if i == len(self.spans) or self.spans[i].state == "unknown":
                    raise ValueError("trace_unobserved_interval")
        previous = self.started_ms
        for t in self.stop_requests_ms:
            if not previous <= t < self.ended_ms:
                raise ValueError("trace_stop_order_or_bounds")
            previous = t
        return self


class Distribution(Contract):
    count: int
    p50: float | None = None
    p95: float | None = None
    p99: float | None = None
    maximum: float | None = None


def _stats(values: list[float]) -> Distribution:
    """Nearest-rank empirical percentiles. Missing data has no quantile."""
    ordered = sorted(values)
    n = len(ordered)
    if not n:
        return Distribution(count=0)

    def percentile(p):
        return ordered[(n * p - 1) // 100]

    return Distribution(
        count=n,
        p50=percentile(50),
        p95=percentile(95),
        p99=percentile(99),
        maximum=ordered[-1],
    )


class TraceResult(TraceRequest):
    """The original timeline plus derived metrics. All ratios use [0,1]."""

    distance_m: float
    moving_ms: float
    stopped_ms: float
    unobserved_ms: float
    moving_fraction: float
    unobserved_fraction: float
    clear_moving_fraction: float | None
    stop_ms_by_reason: dict[Reason, float]
    unknown_stop_fraction: float | None
    stop_count: int
    unplanned_stop_count: int
    stops_per_m: float | None
    unplanned_stops_per_m: float | None
    pause_ms: Distribution
    decision_age_ms: Distribution
    decision_interval_ms: Distribution
    exposure_to_observation_ms: Distribution
    lease_margin_ms: Distribution


def analyze_trace(request: TraceRequest) -> TraceResult:
    """Count runs of stopped spans once, even across a reason change.

    A stop containing any unplanned or unexplained portion is unplanned.
    Unknown motion separates runs and is excluded from known distance.
    """
    moving = unobserved = distance = clear = clear_moving = 0.0
    by_reason: dict[Reason, float] = {}
    for span in request.spans:
        if span.clear:
            clear += span.duration
        if span.state == "moving":
            moving += span.duration
            distance += span.distance_m or 0
            if span.clear:
                clear_moving += span.duration
        elif span.state == "unknown":
            unobserved += span.duration
        else:
            assert span.reason is not None
            by_reason[span.reason] = by_reason.get(span.reason, 0) + span.duration

    pauses = []
    unplanned = 0
    for state, group in groupby(request.spans, key=lambda span: span.state):
        if state == "stopped":
            run = list(group)
            pauses.append(run[-1].end_ms - run[0].start_ms)
            unplanned += int(any(s.reason not in PLANNED for s in run))
    total = request.ended_ms - request.started_ms
    stopped = sum(by_reason.values())
    decisions = request.decisions
    return TraceResult(
        **request.model_dump(),
        distance_m=distance,
        moving_ms=moving,
        stopped_ms=stopped,
        unobserved_ms=unobserved,
        moving_fraction=moving / total,
        unobserved_fraction=unobserved / total,
        clear_moving_fraction=clear_moving / clear if clear else None,
        stop_ms_by_reason=by_reason,
        unknown_stop_fraction=by_reason.get("unknown", 0) / stopped
        if stopped
        else None,
        stop_count=len(pauses),
        unplanned_stop_count=unplanned,
        stops_per_m=len(pauses) / distance if distance else None,
        unplanned_stops_per_m=unplanned / distance if distance else None,
        pause_ms=_stats(pauses),
        decision_age_ms=_stats([d.decision_ms - d.exposure_ms for d in decisions]),
        decision_interval_ms=_stats(
            [b.decision_ms - a.decision_ms for a, b in pairwise(decisions)]
        ),
        exposure_to_observation_ms=_stats(
            [
                d.observed_ms - d.exposure_ms
                for d in decisions
                if d.observed_ms is not None
            ]
        ),
        lease_margin_ms=_stats(
            [
                d.valid_until_ms - d.decision_ms
                for d in decisions
                if d.valid_until_ms is not None
            ]
        ),
    )
