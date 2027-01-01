"""Offline proposals and causal comparison. No device setup required."""

import pytest

from venom_module_vision.observation_attention import (
    AttentionRequest,
    AttentionView,
    ReplayTick,
    compare_attention,
    next_attention,
    plan_attention,
)


def view(source="xiaomi", cost=10, **updates):
    return AttentionView.model_validate(
        {"source_id": source, "cost_ms": cost, "enabled": True, "available": True}
        | updates
    )


def params(**updates):
    return {
        "now_ms": 0,
        "clock_id": "host:session.2",
        "deadline_ms": 1000,
        "max_age_ms": 350,
        "priority": 2,
        "budget_ms": 100,
        "views": [view()],
    } | updates


def request(target="chair", **updates):
    return AttentionRequest(object_id=target, **params(**updates))


def test_dry_run_scope_and_cheapest_enabled_supported_view():
    scope = {
        "profile_id": "p",
        "revision": 1,
        "capture_id": "a",
        "source_id": "xiaomi",
        "plane_id": "floor",
        "frame_sha256": "b" * 64,
    }
    result = plan_attention(
        request(
            views=[
                view("loona", 1, enabled=False),
                view("usb", 2, available=False),
                view(),
                view("rgbd", 5, modality="ir", device_id="sensor"),
            ],
            scope=scope,
            budget_ms=5,
            deadline_ms=5,
        )
    )
    assert result.dry_run and result.action == "request" and result.reason == "missing"
    assert result.scope.model_dump() == scope
    assert (result.source_id, result.device_id, result.modality) == (
        "rgbd",
        "sensor",
        "ir",
    )
    assert result.remaining_ms == 0 and result.cost_ms == 5
    with pytest.raises(ValueError, match="unsupported"):
        view("rider", modality="depth")
    with pytest.raises(ValueError, match="duplicate"):
        request(views=[view(), view(enabled=False)])


@pytest.mark.parametrize(
    ("updates", "reason"),
    [
        ({"views": []}, "unavailable"),
        ({"budget_ms": 9}, "budget"),
        ({"deadline_ms": 9}, "deadline"),
        ({"deadline_ms": 0}, "deadline"),
    ],
)
def test_abstain_has_no_charge_or_source(updates, reason):
    req = request(**updates)
    result = plan_attention(req)
    assert (
        result.action == "abstain"
        and result.reason == reason
        and result.missing == "missing"
    )
    assert result.remaining_ms == req.budget_ms and result.cost_ms == 0
    assert result.source_id is None


@pytest.mark.parametrize(
    ("updates", "reason"),
    [
        ({}, "fresh"),
        ({"changed": True}, "changed"),
        ({"uncertain": True}, "uncertain"),
        ({"age_ms": 350}, "stale"),
        ({"conflict": True}, "conflict"),
    ],
)
def test_needs(updates, reason):
    result = plan_attention(request(**({"age_ms": 349} | updates)))
    assert result.reason == reason
    assert (result.action == "wait") == (reason == "fresh")


def test_memory_confirmation_clock_cannot_supply_age():
    row = {
        "memory_version": 2,
        "status": "recent",
        "object_id": "lamp",
        "captured_ms": 123,
        "confirmed_at": 25,
        "observation_id": "e" * 64,
    }
    from_memory = AttentionRequest.from_memory
    assert from_memory(row, **params()).age_ms is None
    assert from_memory(row, **params(clock_id=None, age_ms=1)).age_ms is None
    assert (
        from_memory(row, **params(age_ms=10)).observation_sha256
        == row["observation_id"]
    )
    assert from_memory(row | {"room_conflict": True}, **params()).conflict
    assert (
        from_memory(row | {"status": "catalog_only"}, **params(age_ms=1)).age_ms is None
    )
    with pytest.raises(ValueError, match="invalid_room_memory"):
        from_memory({}, **params())


def test_priority_deadline_and_single_shared_budget():
    items = [
        request("a"),
        request("b", priority=5),
        request("c", priority=5, deadline_ms=10),
        request("d", priority=6, views=[]),
    ]
    assert next_attention(items).object_id == "c"
    assert next_attention([]) is None
    assert next_attention([request(age_ms=0)]) is None
    with pytest.raises(ValueError, match="queue"):
        next_attention([request(), request(now_ms=1)])
    with pytest.raises(ValueError, match="clock"):
        next_attention([request(clock_id=None)] * 2)


def tick(index, value=False, **kwargs):
    return ReplayTick.model_validate(
        {
            "now_ms": index * 100,
            "available": True,
            "reference": value,
            "observed": value,
            "changed": False,
            "uncertain": False,
            "elapsed_ms": 10,
            "monitor_ms": 2,
        }
        | kwargs
    )


def test_selective_saves_work_on_stable_stream():
    result = compare_attention(request(), [tick(i) for i in range(10)], period_ms=200)
    assert result["monitor_ms"] == 20
    fixed, select = result["fixed"], result["selective"]
    assert fixed["selected"] == [0, 2, 4, 6, 8]
    assert select["selected"] == [0, 4, 8] and select["elapsed_ms"] == 30
    assert fixed["unknown_ticks"] == 1 and select["unknown_ticks"] == 3
    assert select["wrong_ticks"] == 0


def test_change_observed_only_after_completion():
    ticks = [
        tick(0),
        tick(1, True, changed=True),
        tick(2, True),
        tick(3),
        tick(4),
        tick(5),
    ]
    result = compare_attention(request(), ticks, period_ms=500)
    assert result["fixed"]["missed_changes"] == 2
    select = result["selective"]
    assert select["selected"] == [0, 1, 5]
    assert select["changes"] == 2 and select["missed_changes"] == 1
    assert select["detection_delays_ms"] == [100]
    assert select["wrong_ticks"] == 3
    assert select["unknown_ticks"] == 2


def test_occlusion_outage_and_no_reference():
    ticks = [
        tick(0, elapsed_ms=120),
        tick(1, True),
        tick(2, None),
        tick(3, True, available=False, observed=None, elapsed_ms=None, uncertain=True),
        tick(4, True, uncertain=True, observed=None),
        tick(5, True),
    ]
    result = compare_attention(request(budget_ms=200), ticks, period_ms=100)
    assert result["scored_ticks"] == 5
    assert result["fixed"]["selected"] == [0, 2, 4, 5]
    assert result["selective"]["selected"] == [0, 4, 5]
    assert result["selective"]["missed_changes"] == 1


def test_overrun_blocks_follow_up_and_charges_actual_cost():
    result = compare_attention(
        request(deadline_ms=200, budget_ms=10),
        [tick(0, elapsed_ms=250), tick(1), tick(2)],
        period_ms=100,
    )
    first = result["fixed"]
    assert first["deadline_overruns"] == 1 and first["budget_overrun_ms"] == 240
    assert first["requests"] == 1 and first["unknown_ticks"] == 3
    with pytest.raises(ValueError, match="invalid_replay_outcome"):
        tick(1, available=False)
    with pytest.raises(ValueError, match="invalid_attention_replay"):
        compare_attention(request(), [tick(0), tick(0)], period_ms=100)


def test_unknown_reference_does_not_count_as_correct():
    result = compare_attention(request(), [tick(0, None)], period_ms=200)
    assert result["scored_ticks"] == 0
