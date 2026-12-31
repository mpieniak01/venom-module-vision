import json

import pytest

from venom_module_vision.mission_posture import associate_posture


def frame(ms):
    return dict(
        source="rider/rgb",
        file=f"{ms}.jpg",
        host_monotonic_ns=(5000 + ms + 50) * 10**6,
        frame_metadata=dict(host_observed_frame_age_ms=50),
    )


def obs(ms, yaw=179.5, ages=(0, 0, 0)):
    server = 1000 + ms / 1000
    sensors = {
        a: dict(
            instance_id="imu",
            source="motion-executor",
            observed_at=round(server - age / 1000, 6),
            unit="sdk_raw",
            value=v,
            ready=True,
            offline=False,
            stale=False,
            simulated=False,
        )
        for a, v, age in zip(("roll", "pitch", "yaw"), (1, 2, yaw), ages, strict=True)
    }
    return dict(
        sent_ns=(5000 + ms - 10) * 10**6,
        received_ns=(5000 + ms + 10) * 10**6,
        server_time=server,
        xgo=dict(
            instance_id="imu",
            source="motion-executor",
            uart_owner="motion-executor",
            fw="R-1.1.6",
            contract_id="rider.telemetry",
            contract_version=1,
            offline=False,
            stale=False,
            sensor_quality=dict(sensors=sensors),
        ),
        safety=dict(
            instance_id="imu",
            moving=False,
            state="DISARMED",
            simulated=False,
            stale=False,
            actuators=dict(height=dict(value=90, physical_completion="unverified")),
        ),
    )


def test_wraparound_and_independent_axes():
    result = associate_posture(
        [frame(t) for t in (0, 100, 200)], [obs(0), obs(100, -179.5), obs(200)]
    )
    json.dumps(result, allow_nan=False)
    assert result["matched_count"] == 3 and result["stable"]
    assert result["spread_deg"]["yaw"] == 1
    assert result["max_gap_ms"] == 10
    assert (
        not result["physical_posture_verified"]
        and not result["exposure_clock_verified"]
    )
    assert result["frames"][1]["yaw_deg"] == -179.5


def test_sequential_sampling_uses_different_snapshots_per_axis():
    rows = [
        obs(0, ages=(0, 300, 200)),
        obs(100, ages=(100, 0, 300)),
        obs(200, ages=(200, 100, 0)),
    ]
    result = associate_posture([frame(100)], rows)
    match = result["frames"][0]
    assert match["matched"]
    assert match["observed_at"] == dict(roll=1000, pitch=1000.1, yaw=1000.2)
    assert match["gaps_ms"] == dict(roll=110, pitch=10, yaw=110)
    assert match["axis_skew_ms"] == pytest.approx(200)
    assert result["unique_samples"] == dict(roll=1, pitch=2, yaw=2)
    assert not result["stable"]


def test_cached_response_does_not_refresh_old_measurements():
    cache = obs(0)
    cache.update(sent_ns=5_290_000_000, received_ns=5_310_000_000)
    result = associate_posture([frame(0), frame(100), frame(300)], [obs(0), cache])
    assert result["observation_errors"] == {"cached_response": 1}
    assert result["matched_count"] == 2
    assert result["frames"][2]["reason"] == "timing_gap"
    assert result["unique_matched_samples"]["yaw"] == 1
    assert not result["stable"]


def test_intervening_motion_is_not_hidden_by_subsampling():
    result = associate_posture(
        [frame(t) for t in (0, 200, 300)], [obs(0), obs(100, 160), obs(200), obs(300)]
    )
    assert result["matched_count"] == 3 and not result["stable"]
    assert result["rejection_reasons"] == ["angle_variation"]


@pytest.mark.parametrize(
    "section,key,value",
    [
        ("xgo", "fw", "other"),
        ("xgo", "contract_version", True),
        ("xgo", "stale", True),
        ("safety", "moving", True),
        ("safety", "instance_id", "alien"),
        ("safety", "simulated", True),
        ("sensor", "value", float("nan")),
        ("sensor", "unit", "legacy_wrapped_degrees"),
        ("sensor", "instance_id", "other"),
        ("sensor", "ready", False),
        ("sensor", "observed_at", 1100),
        ("sensor", "source", None),
    ],
)
def test_bad_provenance_never_matched(section, key, value):
    o = obs(0)
    target = (
        o[section]
        if section != "sensor"
        else o["xgo"]["sensor_quality"]["sensors"]["yaw"]
    )
    target[key] = value
    result = associate_posture([frame(0)], [o])
    assert result["frames"][0]["reason"] == "missing_sensor"
    assert not result["stable"]


@pytest.mark.parametrize(
    "case,error",
    [
        ("time", "invalid_observation_times"),
        ("offset", "inconsistent_clocks"),
        ("repeat", "conflicting_measurement"),
        ("older", "sensor_time_reversed"),
        ("height", "posture_context_changed"),
        ("intervention", "posture_context_changed"),
    ],
)
def test_bad_continuity(case, error):
    a, b = obs(0), obs(100)
    if case == "time":
        b["sent_ns"] = True
    if case == "offset":
        b["server_time"] += 0.1
    if case == "repeat":
        b = obs(100, 30, ages=(100, 100, 100))
    if case == "older":
        b = obs(100, ages=(200, 0, 0))
    if case == "height":
        b["safety"]["actuators"]["height"]["value"] = 85
    if case == "intervention":
        b["safety"]["operator_height_intervention_version"] = 2
    with pytest.raises(ValueError, match=error):
        associate_posture([frame(0)], [a, b])


def test_invalid_or_empty_input():
    assert not associate_posture([], [])["stable"]
    with pytest.raises(ValueError, match="too_many_samples"):
        associate_posture([frame(0)] * 301, [])
    with pytest.raises(ValueError, match="invalid_posture_frames"):
        associate_posture([frame(1), frame(0)], [])
    result = associate_posture([{**frame(0), "frame_metadata": {}}], [obs(0)])
    assert result["frames"][0]["reason"] == "invalid_frame_age"


def test_relative_clock_drift_does_not_accumulate_over_long_recording():
    rows = [obs(t) for t in (0, 5000, 10000)]
    for i, row in enumerate(rows):
        row["sent_ns"] -= 100_000_000 * i
        row["received_ns"] -= 100_000_000 * i
    result = associate_posture([frame(t) for t in (0, 4900, 9800)], rows)
    assert result["stable"]
    assert result["clock"]["host_minus_pi_rate_ms_per_s"] == pytest.approx([-22, -18])


def test_slow_http_read_can_be_bounded_by_neighboring_requests():
    slow = obs(300)
    slow["sent_ns"] -= 260_000_000
    frames = [frame(300)]
    assert not associate_posture(frames, [slow])["matched_count"]
    anchored = associate_posture(frames, [obs(0), slow, obs(600)])
    assert anchored["matched_count"] == 1
    assert anchored["max_gap_ms"] == 19
    assert anchored["unique_matched_samples"]["roll"] == 1


def test_stale_safety_state_is_not_evidence():
    row = obs(0)
    row["safety"]["observed_at"] = 990
    result = associate_posture([frame(0)], [row])
    assert result["observation_errors"] == {"invalid_safety_time": 1}
    assert not result["stable"]


def test_drift_margin_at_500_ms_excludes_boundary_match():
    result = associate_posture([frame(230)], [obs(500, ages=(500, 500, 500))])
    assert result["frames"][0]["max_gap_ms"] == 255
    assert not result["matched_count"]


def test_local_clock_intersection_rejects_even_one_ns_outside_rate_limit():
    # A marginal violation can be smaller than floating point tolerance in
    # the long-range rate diagnostic. Local integer intervals remain strict.
    first, second = obs(0), obs(500)
    first.update(sent_ns=5_000_000_000, received_ns=5_000_000_000)
    second.update(sent_ns=5_515_000_001, received_ns=5_515_000_001)
    with pytest.raises(ValueError, match="inconsistent_clocks"):
        associate_posture([frame(0)], [first, second])
