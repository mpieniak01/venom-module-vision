"""One session per offline trace. No credentials, hardware or current clock."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from venom_module_vision.mission_trace import TraceRequest, analyze_trace

EXAMPLE = Path(__file__).parents[1] / "docs/examples/mission-trace.json"


def request(**changes):
    return TraceRequest.model_validate(json.loads(EXAMPLE.read_text()) | changes)


@pytest.mark.parametrize("mode", ["rider_journey", "rider_recon", "loona_supervised"])
def test_example_keeps_timeline_and_measures_observations_by_mode(mode):
    source = "loona" if mode == "loona_supervised" else "rider"
    decisions = [
        d | {"source_id": source} for d in json.loads(EXAMPLE.read_text())["decisions"]
    ]
    req = request(mode=mode, decisions=decisions)
    result = analyze_trace(req)
    assert result.mode == mode and result.session_id == "synthetic-01"
    assert result.decisions == req.decisions
    assert result.spans == req.spans
    assert result.stop_requests_ms == [490, 1400, 1700]
    assert result.moving_ms == 1000 and result.moving_fraction == 0.5
    assert result.clear_moving_fraction == pytest.approx(2 / 3)
    assert result.unobserved_ms == 400 and result.unobserved_fraction == 0.2
    assert result.stopped_ms == 600
    assert result.stop_ms_by_reason == {
        "scan": 300,
        "stabilization": 100,
        "no_fresh_decision": 100,
        "unknown": 100,
    }
    assert result.unknown_stop_fraction == pytest.approx(1 / 6)
    assert result.stop_count == 2 and result.unplanned_stop_count == 1
    assert result.distance_m == 0.25
    assert result.stops_per_m == 8 and result.unplanned_stops_per_m == 4
    assert result.pause_ms.model_dump() == {
        "count": 2,
        "p50": 200,
        "p95": 400,
        "p99": 400,
        "maximum": 400,
    }
    assert result.decision_age_ms.p50 == 140
    assert result.decision_age_ms.p95 == 145
    assert result.decision_interval_ms.p99 == 850
    assert result.exposure_to_observation_ms.count == 2
    assert result.exposure_to_observation_ms.maximum == 170
    assert result.lease_margin_ms.count == 2
    assert result.lease_margin_ms.p50 == -10


def test_percentiles_use_nearest_rank_for_large_sample():
    decisions = [
        {
            "source_id": "rider",
            "exposure_ms": i * 10,
            "received_ms": i * 10,
            "inference_ms": i * 10,
            "decision_ms": 11 * i,
        }
        for i in range(1, 101)
    ]
    result = analyze_trace(request(decisions=decisions))
    assert result.decision_age_ms.model_dump() == {
        "count": 100,
        "p50": 50,
        "p95": 95,
        "p99": 99,
        "maximum": 100,
    }


@pytest.mark.parametrize(
    "span",
    [
        {"state": "moving", "distance_m": 0},
        {"state": "unknown"},
    ],
)
def test_stop_request_does_not_establish_a_stop_no_invented_rates(span):
    req = request(spans=[span | {"start_ms": 0, "end_ms": 2000}], decisions=[])
    result = analyze_trace(req)
    assert result.stop_requests_ms and result.stop_count == result.stopped_ms == 0
    assert result.unknown_stop_fraction is result.clear_moving_fraction is None
    assert result.stops_per_m is result.unplanned_stops_per_m is None
    assert result.pause_ms.p50 is result.decision_age_ms.p95 is None
    assert result.exposure_to_observation_ms.count == result.lease_margin_ms.count == 0


def test_unknown_motion_splits_observed_stops_and_does_not_add_stop_time():
    spans = [
        {"start_ms": 0, "end_ms": 200, "state": "stopped", "reason": "obstacle"},
        {"start_ms": 200, "end_ms": 700, "state": "unknown"},
        {"start_ms": 700, "end_ms": 800, "state": "stopped", "reason": "session_lost"},
        {"start_ms": 800, "end_ms": 900, "state": "stopped", "reason": "takeover"},
        {"start_ms": 900, "end_ms": 2000, "state": "stopped", "reason": "goal"},
    ]
    result = analyze_trace(request(spans=spans, decisions=[]))
    assert result.stop_count == result.unplanned_stop_count == 2
    assert result.stopped_ms == 1500 and result.unobserved_ms == 500
    assert result.unknown_stop_fraction == 0
    assert result.pause_ms.maximum == 1300


@pytest.mark.parametrize(
    "changes",
    [
        {"mode": "mixed"},
        {"started_ms": 1},
        {"ended_ms": 1999},
        {"clock_id": ""},
        {"spans": []},
        {"stop_requests_ms": [1800, 1200]},
        {"stop_requests_ms": [2000]},
        {"commands": ["go"]},
    ],
)
def test_request_validation(changes):
    with pytest.raises(ValidationError):
        request(**changes)


@pytest.mark.parametrize(
    "index,change",
    [
        (0, {"distance_m": None}),
        (0, {"distance_m": float("inf")}),
        (0, {"distance_m": 1e-310}),
        (0, {"end_ms": 0}),
        (0, {"end_ms": 499}),
        (0, {"end_ms": 501}),
        (0, {"reason": "unknown"}),
        (1, {"distance_m": 1}),
        (1, {"reason": None}),
        (1, {"reason": "unsupported"}),
        (1, {"start_ms": -1}),
        (1, {"start_ms": "500"}),
        (1, {"end_ms": float("nan")}),
    ],
)
def test_reject_implicit_gaps_overlaps_and_inconsistent_states(index, change):
    spans = json.loads(EXAMPLE.read_text())["spans"]
    spans[index].update(change)
    with pytest.raises(ValidationError):
        request(spans=spans)


@pytest.mark.parametrize(
    "change",
    [
        {"received_ms": 4},
        {"inference_ms": 80},
        {"observed_ms": 74},
        {"observed_ms": 1600},
        {"observed_ms": 2000},
        {"valid_until_ms": 4},
        {"decision_ms": 2000, "observed_ms": None},
        {"decision_ms": 925, "observed_ms": None},
    ],
)
def test_reject_impossible_decision_timeline(change):
    decisions = json.loads(EXAMPLE.read_text())["decisions"]
    decisions[0].update(change)
    with pytest.raises(ValidationError):
        request(decisions=decisions)
