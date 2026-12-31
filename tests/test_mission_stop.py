import pytest
from pydantic import ValidationError

from venom_module_vision.mission_stop import StopRequest, audit_stop
from test_mission import example


def trial(**changes):
    return audit_stop(StopRequest.model_validate(example("stop") | changes))


def test_upper_bounds_include_crossing_span_and_relative_error():
    result = trial()
    assert result.status == "within_limits" and result.reasons == []
    assert result.latency_upper_ms == 105 and result.travel_upper_m == 0.02
    assert result.observed_hold_ms == 900
    assert trial(max_latency_ms=104, max_travel_m=0.01).reasons == [
        "latency_bound_exceeded",
        "travel_bound_exceeded",
    ]


@pytest.mark.parametrize(
    "changes,reason",
    [
        (dict(observer="executor"), "independent_observer_required"),
        (dict(protection="host"), "local_protection_unverified"),
        (dict(uncertainty_ms=None), "clock_unbounded"),
        (dict(uncertainty_ms=500), "observation_gap"),
        (dict(hold_ms=901), "short_observation"),
        (dict(pilot_held_until_ms=499), "pilot_unverified"),
        (dict(pilot_stop_ms=110), "pilot_unverified"),
        (dict(pilot_session="other"), "pilot_unverified"),
        (dict(trigger="operator"), "pilot_unverified"),
    ],
)
def test_unqualified_evidence(changes, reason):
    result = trial(**changes)
    assert result.status == "incomplete" and reason in result.reasons


def test_no_interpolation_after_disconnect_and_no_restart():
    t = example("stop")["trace"]
    t["spans"][-1]["end_ms"] = 1200
    t["spans"].append(dict(start_ms=1200, end_ms=1500, state="unknown"))
    result = trial(trace=t)
    assert result.latency_upper_ms is None and result.unobserved_ms == 300
    t["spans"][-1].update(state="moving", distance_m=0.1)
    assert trial(trace=t).reasons == ["resumed"]
    del t["spans"][-2]
    t["spans"][-1]["start_ms"] = 600
    assert trial(trace=t).reasons == ["still_moving", "stop_unobserved"]
    assert trial(trace=t, max_latency_ms=2000).status == "incomplete"


def test_rider_lease_and_single_trigger():
    t = example("stop")["trace"]
    t["mode"] = "rider_journey"
    assert trial(trace=t, pilot_session=None).status == "within_limits"
    d = example("trace")["decisions"][-1]
    t["decisions"] = [d]
    assert trial(trace=t).expired_decisions == 1
    d["source_id"] = "loona"
    with pytest.raises(ValidationError):
        trial(trace=t)
    t["decisions"] = []
    t["stop_requests_ms"] = []
    with pytest.raises(ValidationError):
        trial(trace=t)


@pytest.mark.parametrize("stopped_ms", [495, 499, 504])
def test_stop_must_not_precede_any_possible_trigger(stopped_ms):
    trace = example("stop")["trace"]
    trace["spans"][1]["end_ms"] = trace["spans"][2]["start_ms"] = stopped_ms
    result = trial(trace=trace)
    assert result.status == "incomplete" and "stop_order_uncertain" in result.reasons
    assert result.latency_upper_ms is result.travel_upper_m is None


def test_pilot_must_cover_latest_possible_session_loss():
    assert trial(pilot_held_until_ms=504).reasons == ["pilot_unverified"]
    assert trial(pilot_held_until_ms=505).status == "within_limits"
