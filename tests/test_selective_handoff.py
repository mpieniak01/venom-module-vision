import pytest

from venom_module_vision.research_handoff import Evidence, Exposure, Loss, Target
from venom_module_vision.selective_handoff import (
    Header,
    SelectiveHandoff,
    Stream,
    Window,
)

RIDER = Stream(session_id="r", epoch="rs", pipeline_revision="1")
SECONDARY = Stream(session_id="s", epoch="ss", pipeline_revision="2")


def policy(kind="target_unobserved", **changes):
    loss = Loss(
        target=Target(
            instance_id="object",
            epoch="memory",
            session_id="r",
            track_id="7",
            zone="A",
            last_seen_ms=900,
        ),
        lost_ms=1000,
        kind=kind,
    )
    return SelectiveHandoff(
        loss,
        Window.model_validate(
            {
                "episode_id": "ep",
                "request_id": "q",
                "rider": RIDER,
                "secondary": SECONDARY,
                "partner": "xiaomi",
                "deadline_ms": 3000,
                "response_ms": 400,
                "max_frames": 20,
                "max_cost": 20,
                "probe_cost": 0.125,
                "ask_cost": 0.25,
            }
            | changes
        ),
    )


def header(source="xiaomi", at=1400, seq=1, **changes):
    return Header.model_validate(
        {
            "episode_id": "ep",
            "request_id": "q",
            "source": source,
            "stream": RIDER if source == "rider" else SECONDARY,
            "sequence": seq,
            "origin_id": f"{source}-{seq}",
            "received_ms": at,
        }
        | changes
    )


def evidence(h, **features):
    return Evidence(
        source=h.source,
        origin_id=h.origin_id,
        received_ms=h.received_ms,
        age_floor_ms=None,
        exposure=Exposure(
            min_ms=h.received_ms - 50,
            max_ms=h.received_ms - 20,
            method="optical",
            uncertainty_ms=5,
        ),
        quality="good",
        calibrated=True,
        zone="B",
        track_id="8",
        features={
            "candidate_count": 1,
            "appearance_match": 0.95,
            "distinguishing_match": 0.97,
            "competitor_match": 0.15,
            "continuity": 0,
        }
        | features,
    )


def fail_probe():
    raise AssertionError("unexpected probe")


def test_local_return_never_peeks():
    p = policy()
    assert p.tick(1000, fail_probe) is None
    h = header("rider", 1200)
    assert p.begin(1200, h)
    p.finish(1250, h, evidence(h))
    assert p.result.action == "CONFIRM"
    assert p.cost == 1
    assert p.tick(1300, fail_probe) is None


@pytest.mark.parametrize("partner", ["loona", "xiaomi"])
def test_one_request_and_shared_confirmation(partner):
    p = policy(partner=partner)
    assert not p.begin(1200, header(partner, 1200))
    assert p.tick(1299, fail_probe) is None
    ticket = p.tick(1300, lambda: True)
    assert ticket.source == partner and ticket.limit == 3
    assert p.tick(1300, fail_probe) is None
    assert not p.begin(1300, header(partner, 1300))
    h = header(partner)
    assert p.begin(1400, h)
    p.finish(1420, h, evidence(h, candidate_count=2))
    assert p.history[-1].reason == "ambiguous_or_missing_candidate"
    assert not p.begin(1421, h)
    assert not p.begin(1421, header(partner, 1420, 2, origin_id=h.origin_id))
    h = header(partner, 1500, 2)
    assert p.begin(1500, h)
    p.finish(1520, h, evidence(h))
    assert p.result.action == "CONFIRM" and p.result.zone == "B"
    assert p.pending is None and p.cost == 2.375


@pytest.mark.parametrize(
    "bad",
    [
        header("loona"),
        header(episode_id="other"),
        header(request_id="old"),
        header(at=1410),
        header("rider", 990),
        *[
            header(stream=SECONDARY.model_copy(update={field: "new"}))
            for field in Stream.model_fields
        ],
        header("rider", stream=SECONDARY),
    ],
)
def test_foreign_or_invalid_data_never_spends_slot(bad):
    p = policy()
    p.tick(1300, lambda: True)
    assert not p.begin(1400, bad)
    assert p.partner_frames == 0 and p.cost == 0.375


def test_slow_device_cannot_queue_or_confirm_late():
    p = policy()
    p.tick(1300, lambda: True)
    h = header()
    assert p.begin(1400, h)
    for i in range(2, 1002):
        assert not p.begin(1400 + i, header(at=1400 + i, seq=i))
    assert p.partner_frames == 1 and len(p.history) == 3
    p.finish(2500, h.model_copy(), evidence(h))
    assert p.active is h
    p.finish(3001, h, evidence(h))
    assert p.result.reason == "deadline" and p.cost == 1.375
    assert p.active is p.pending is None


def test_disconnect_and_restart_isolate_inflight_jobs():
    p = policy()
    p.tick(1300, lambda: True)
    h = header()
    assert p.begin(1400, h)
    p.cancel(1410)
    before = p.history
    p.finish(1420, h, evidence(h))
    assert p.history == before and p.result.reason == "cancelled"
    fresh = policy(secondary=SECONDARY.model_copy(update={"epoch": "new"}))
    fresh.tick(1300, lambda: True)
    assert not fresh.begin(1430, h)
    assert fresh.begin(1431, header(stream=fresh.window.secondary))


def test_cap_failures_and_rider_fallback():
    p = policy()
    p.tick(1300, lambda: True)
    for i in range(1, 4):
        h = header(seq=i)
        assert p.begin(1400, h)
        p.finish(1400, h, None if i == 1 else evidence(header("loona")))
        assert p.history[-1].reason == "analysis_failed"
    assert p.pending is None and p.cost == 3.375
    assert not p.begin(1400, header(seq=4))
    h = header("rider", 1600)
    assert p.begin(1600, h)
    p.finish(1700, h, evidence(h))
    assert p.result.action == "CONFIRM"


def test_recheck_age_at_completion_and_deadline():
    p = policy()
    p.tick(1300, lambda: True)
    h = header()
    assert p.begin(1400, h)
    p.finish(1860, h, evidence(h))
    assert p.history[-1].reason == "stale_or_inconsistent_exposure"
    h = header(at=2960, seq=2)
    assert p.begin(2960, h)
    p.finish(3000, h, evidence(h))
    assert p.result.action == "CONFIRM"


@pytest.mark.parametrize("ms,expected", [(2000, 1000), (1900, 1100), (300, 1300)])
def test_reserve_time_and_ask_once(ms, expected):
    p = policy(response_ms=ms)
    assert p.ask_at == expected
    assert p.tick(expected, lambda: True).after_ms == expected
    assert p.tick(3000, fail_probe) is None and p.result.reason == "deadline"


def test_insufficient_time_and_clock():
    p = policy(response_ms=2001)
    assert p.tick(1000, fail_probe) is None and p.result.reason == "insufficient_time"
    p = policy()
    with pytest.raises(ValueError):
        p.tick(999)
    with pytest.raises(ValueError):
        p.tick(float("nan"))
    with pytest.raises(ValueError):
        policy(rider=SECONDARY)
    with pytest.raises(ValueError):
        policy(partner_limit=4)
    assert policy(kind="camera_unavailable").result.reason == "camera_unavailable"
    assert policy(max_frames=0).result.reason == "budget"


def disconnected():
    raise ConnectionError


@pytest.mark.parametrize(
    "probe,cost,reason",
    [
        (None, 0, "no_provider"),
        (disconnected, 0.125, "unavailable"),
        (lambda: False, 0.125, "unavailable"),
    ],
)
def test_unavailable_still_allows_rider(probe, cost, reason):
    p = policy()
    assert p.tick(1300, probe) is None
    assert p.history[-1].reason == reason and p.cost == cost
    assert p.begin(1400, header("rider"))


def test_budget_boundary():
    p = policy(max_cost=1.375)
    assert p.tick(1300, lambda: True).limit == 1
    h = header()
    assert p.begin(1400, h)
    p.finish(1500, h, None)
    assert p.result.reason == "budget" and p.cost == 1.375
    p = policy(max_cost=1.25)
    assert p.tick(1300, lambda: True) is None
    assert p.history[-1].reason == "no_request_budget"
    assert p.begin(1400, header("rider"))


def test_failed_analysis_at_deadline():
    p = policy()
    h = header("rider")
    assert p.begin(1400, h)
    p.finish(3000, h, None)
    assert p.result.reason == "deadline"


def test_probe_cancellation_is_terminal():
    p = policy()

    def cancel():
        p.cancel(1300)
        return True

    assert p.tick(1300, cancel) is None
    assert p.result.reason == "cancelled" and p.pending is None
    assert p.history[-1] is p.result and p.cost == 0.125


def test_reversed_time_and_dropped_frame_do_not_reenter():
    p = policy()
    p.tick(1300, lambda: True)
    h = header(at=1500)
    assert p.begin(1500, h)
    dropped = header(at=1510, seq=2)
    assert not p.begin(1510, dropped)
    p.finish(1520, h, None)
    assert not p.begin(1520, dropped)
    assert not p.begin(1520, header(at=1400, seq=3))
    assert p.begin(1520, header(at=1520, seq=4))


def test_keep_last_slot_for_rider():
    p = policy(max_cost=1)
    assert p.tick(1300, fail_probe) is None and p.cost == 0
    assert p.begin(1400, header("rider"))
    p = policy(max_frames=1)
    h = header("rider", 1200)
    assert p.begin(1200, h)
    assert p.tick(1300, fail_probe) is None
    p.finish(1310, h, evidence(h))
    assert p.result.action == "CONFIRM"


def test_float_budget_cannot_overspend_or_lose_a_slot():
    p = policy(max_cost=0.3, analysis_cost=0.1, probe_cost=0, ask_cost=0)
    assert p.tick(1300, lambda: True).limit == 3
    for i in range(1, 4):
        h = header(seq=i)
        assert p.begin(1400, h)
        p.finish(1400, h, None)
    assert p.cost == 0.3 and p.result.reason == "budget"
    p = policy(max_cost=1, analysis_cost=1e-17, probe_cost=1, ask_cost=0)
    assert p.tick(1300, fail_probe) is None


def test_empty_completion_and_reentrant_clock():
    p = policy()
    p.finish(1200, p.active, None)
    assert not p.history

    def stale():
        p.tick(2800)
        return True

    assert p.tick(1300, stale) is None
    assert not p.pending and p.cost == 0.125
