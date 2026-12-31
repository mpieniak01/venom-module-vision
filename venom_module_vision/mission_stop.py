"""Audit one terminal stop trial against independent interval observations."""

from typing import Literal

from pydantic import Field, model_validator

from .mission_trace import TraceRequest, analyze_trace
from .sources import Contract, Id, Millis


class StopRequest(Contract):
    trace: TraceRequest
    trigger: Literal["operator", "obstacle", "host_loss", "session_loss"]
    observer: Literal["independent", "executor", "unknown"]
    uncertainty_ms: Millis | None
    max_latency_ms: float = Field(gt=0, le=60000)
    max_travel_m: float = Field(ge=0, le=100)
    hold_ms: float = Field(gt=0, le=60000)
    protection: Literal["local", "host", "unknown"]
    pilot_session: Id | None = None
    pilot_stop_ms: Millis | None = None
    pilot_held_until_ms: Millis | None = None

    @model_validator(mode="after")
    def check_trial(self):
        if len(self.trace.stop_requests_ms) != 1:
            raise ValueError("one_terminal_stop_required")
        if any(
            d.source_id
            == ("rider" if self.trace.mode == "loona_supervised" else "loona")
            for d in self.trace.decisions
        ):
            raise ValueError("foreign_robot_decision")
        return self


class StopResult(Contract):
    mode: Literal["offline"] = "offline"
    status: Literal["within_limits", "incomplete", "violation"]
    reasons: list[str]
    latency_upper_ms: float | None = None
    travel_upper_m: float | None = None
    observed_hold_ms: float | None = None
    expired_decisions: int
    unobserved_ms: float


def audit_stop(request: StopRequest) -> StopResult:
    """A span crossing the trigger contributes its full measured distance.

    The clock bound is the total relative error between trigger and observer.
    A trajectory gap invalidates both bounds. Never interpolate a missing stop.
    """
    t = request.trace
    trigger = t.stop_requests_ms[0]
    uncertainty = request.uncertainty_ms
    trace = analyze_trace(t)
    missing = []
    failures = []
    if request.observer != "independent":
        missing.append("independent_observer_required")
    if uncertainty is None:
        missing.append("clock_unbounded")
    if request.protection != "local":
        missing.append("local_protection_unverified")
    if t.mode == "loona_supervised":
        end = (
            trigger + (uncertainty or 0)
            if request.trigger in ("host_loss", "session_loss")
            else t.ended_ms
        )
        if not (
            request.pilot_session == t.session_id
            and request.pilot_stop_ms is not None
            and request.pilot_stop_ms <= t.started_ms
            and request.pilot_held_until_ms is not None
            and request.pilot_held_until_ms >= end
        ):
            missing.append("pilot_unverified")
    late = sum(
        d.valid_until_ms is not None and d.decision_ms >= d.valid_until_ms
        for d in t.decisions
    )
    if late:
        missing.append("expired_decision")
    latency = travel = hold = None
    if uncertainty is not None and request.observer == "independent":
        earliest = trigger - uncertainty
        latest = trigger + uncertainty
        relevant = [s for s in t.spans if s.end_ms > earliest]
        if (
            earliest <= t.started_ms
            or latest >= t.ended_ms
            or any(s.state == "unknown" for s in relevant)
        ):
            missing.append("observation_gap")
        if not any(
            s.state == "moving" and s.start_ms < earliest and s.end_ms >= earliest
            for s in t.spans
        ):
            missing.append("no_approach")
        stopped = next((s for s in relevant if s.state == "stopped"), None)
        # An already stationary robot cannot demonstrate a reaction.
        # Motion must precede every possible trigger time.
        if stopped and stopped.start_ms < latest:
            missing.append("stop_order_uncertain")
        if stopped and any(
            s.state == "moving" and s.start_ms >= stopped.end_ms for s in relevant
        ):
            failures.append("resumed")
        if not stopped:
            if (
                "observation_gap" not in missing
                and t.ended_ms - latest > request.max_latency_ms
            ):
                failures.append("still_moving")
            missing.append("stop_unobserved")
        elif "observation_gap" not in missing and stopped.start_ms >= latest:
            latency = max(0.0, stopped.start_ms - earliest)
            travel = sum(
                s.distance_m or 0 for s in relevant if s.start_ms < stopped.start_ms
            )
            cursor = stopped.end_ms
            for s in relevant:
                if s.start_ms == cursor and s.state == "stopped":
                    cursor = s.end_ms
            hold = max(0, cursor - max(stopped.start_ms, latest))
            if hold < request.hold_ms:
                missing.append("short_observation")
            if latency > request.max_latency_ms:
                failures.append("latency_bound_exceeded")
            if travel > request.max_travel_m:
                failures.append("travel_bound_exceeded")
    return StopResult(
        status="violation"
        if failures
        else "incomplete"
        if missing
        else "within_limits",
        reasons=failures + missing,
        latency_upper_ms=latency,
        travel_upper_m=travel,
        observed_hold_ms=hold,
        expired_decisions=late,
        unobserved_ms=trace.unobserved_ms,
    )
