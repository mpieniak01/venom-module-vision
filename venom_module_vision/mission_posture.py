"""Offline image/IMU association. Neither exposure sync nor a measured chassis pose."""

from collections import Counter
from dataclasses import dataclass
from math import isfinite

_AXES = ("roll", "pitch", "yaw")
# Diagnostic tolerances only. Never use these to enable motion.
_GAP_MS = 250
_SPAN_DEG = 2.0
_MIN_SAMPLES = 3
_MAX_RELATIVE_DRIFT = 0.03
_MAX_AGE_S = 0.5


def _number(x):
    return type(x) in (float, int) and abs(x) < 1e15 and isfinite(x)


def _mapping(x):
    return x if isinstance(x, dict) else {}


@dataclass(frozen=True)
class _Sample:
    observed_at: float
    degrees: float
    earliest: int
    latest: int

    def gap_ms(self, t):
        return max(abs(self.earliest - t), abs(self.latest - t)) / 1e6


def _identity(xgo, safety):
    instance = xgo.get("instance_id")
    if (
        not isinstance(instance, str)
        or not instance
        or safety.get("instance_id") != instance
        or safety.get("stale") is not False
        or safety.get("simulated") is not False
        or safety.get("moving") is not False
        or safety.get("state") not in ("DISARMED", "ARMED", "ESTOP")
    ):
        raise ValueError("unverified_stationary_state")
    if (
        xgo.get("contract_id") != "rider.telemetry"
        or type(xgo.get("contract_version")) is not int
        or xgo["contract_version"] != 1
        or xgo.get("fw") != "R-1.1.6"
        or xgo.get("uart_owner") != "motion-executor"
        or xgo.get("source") != "motion-executor"
        or xgo.get("offline") is not False
        or xgo.get("stale") is not False
        or xgo.get("simulated", False) is not False
        or xgo.get("error")
    ):
        raise ValueError("invalid_telemetry")
    # SDK acknowledgements can invalidate continuity but prove no physical height.
    return (
        instance,
        safety["state"],
        safety.get("actuators"),
        safety.get("operator_posture_intervention_version"),
        safety.get("operator_height_intervention_version"),
    )


def _sample(row, instance, server):
    value, stamp = row.get("value"), row.get("observed_at")
    if (
        row.get("unit") != "sdk_raw"
        or row.get("instance_id") != instance
        or row.get("source") != "motion-executor"
        or row.get("ready") is not True
        or row.get("stale") is not False
        or row.get("offline") is not False
        or row.get("simulated") is not False
        or row.get("error")
        or not _number(value)
        or not _number(stamp)
        or not 0 <= server - stamp <= _MAX_AGE_S
    ):
        raise ValueError("invalid_sensor")
    return stamp, value


def _clock_diagnostic(anchors):
    # For i < j the elapsed time between server replies in host coordinates
    # is bounded by sent[j]-received[i] and received[j]-sent[i]. Check every
    # pair, so an intermediate slow response cannot hide a clock step.
    lower, upper = -float("inf"), float("inf")
    for j, (sent, received, server) in enumerate(anchors):
        for start, end, previous in anchors[:j]:
            elapsed = (server - previous) * 1e9
            lower = max(lower, (sent - end) / elapsed - 1)
            upper = min(upper, (received - start) / elapsed - 1)
    if max(lower, -_MAX_RELATIVE_DRIFT) > min(upper, _MAX_RELATIVE_DRIFT) + 1e-8:
        raise ValueError("inconsistent_clocks")
    return {
        "anchors": len(anchors),
        "relative_rate_limit_ms_per_s": 1000 * _MAX_RELATIVE_DRIFT,
        "host_minus_pi_rate_ms_per_s": [1000 * lower, 1000 * upper]
        if len(anchors) > 1
        else None,
        "max_sensor_age_ms": 1000 * _MAX_AGE_S,
    }


def _bounded_sample(at, degrees, anchors):
    # A slow response can contain a valid historical sample. Intersect the
    # local bounds from nearby requests instead of treating its entire RTT
    # as irreducible. Clock rate uncertainty grows with anchor distance.
    lo, hi = -float("inf"), float("inf")
    for sent, received, server in anchors:
        age = server - at
        if abs(age) <= _MAX_AGE_S:
            delta = round(age * 1e9)
            margin = round(_MAX_RELATIVE_DRIFT * abs(delta))
            lo = max(lo, sent - delta - margin)
            hi = min(hi, received - delta + margin)
    if lo > hi:
        raise ValueError("inconsistent_clocks")
    return _Sample(at, degrees, lo, hi)


def _collect(observations):
    axes = {a: {} for a in _AXES}
    errors = Counter()
    identity = None
    last_received = last_server = -1
    anchors = []
    for obs in observations:
        sent, received, server = (
            obs.get(k) for k in ("sent_ns", "received_ns", "server_time")
        )
        if (
            type(sent) is not int
            or type(received) is not int
            or not 0 <= sent <= received
            or received <= last_received
            or not _number(server)
            or server <= 0
            or server < last_server
        ):
            raise ValueError("invalid_observation_times")
        last_received = received
        xgo, safety = _mapping(obs.get("xgo")), _mapping(obs.get("safety"))
        try:
            if "observed_at" in safety:
                stamp = safety["observed_at"]
                # Control and telemetry are independent bounded reads.
                if not _number(stamp) or not -_MAX_AGE_S <= server - stamp <= 3:
                    raise ValueError("invalid_safety_time")
            current = _identity(xgo, safety)
        except ValueError as exc:
            errors[str(exc)] += 1
            continue
        if identity is not None and current != identity:
            raise ValueError("posture_context_changed")
        identity = current
        if server == last_server:
            errors["cached_response"] += 1
            continue
        last_server = server
        anchors.append((sent, received, server))
        sensors = _mapping(_mapping(xgo.get("sensor_quality")).get("sensors"))
        for axis, history in axes.items():
            try:
                at, value = _sample(_mapping(sensors.get(axis)), current[0], server)
            except ValueError as exc:
                errors[str(exc)] += 1
                continue
            if history and at < next(reversed(history)):
                raise ValueError("sensor_time_reversed")
            if at in history:
                if value != history[at]:
                    raise ValueError("conflicting_measurement")
                continue
            history[at] = value
    clock = _clock_diagnostic(anchors)
    bounded = {
        a: [_bounded_sample(at, value, anchors) for at, value in history.items()]
        for a, history in axes.items()
    }
    return bounded, errors, clock


def _associate(frame, axes):
    t = frame["host_monotonic_ns"]
    age = _mapping(frame.get("frame_metadata")).get("host_observed_frame_age_ms")
    result = {"file": frame["file"], "matched": False}
    if not _number(age) or not 0 <= age < 300:
        return {**result, "reason": "invalid_frame_age"}
    proxy = t - round(age * 1e6)
    if not all(axes.values()):
        return {**result, "reason": "missing_sensor"}
    selected = {
        a: min(samples, key=lambda s: s.gap_ms(proxy)) for a, samples in axes.items()
    }
    gaps = {a: s.gap_ms(proxy) for a, s in selected.items()}
    times = {a: s.observed_at for a, s in selected.items()}
    skew = (max(times.values()) - min(times.values())) * 1000
    result.update(gaps_ms=gaps, max_gap_ms=max(gaps.values()), axis_skew_ms=skew)
    if max(result["max_gap_ms"], skew) > _GAP_MS:
        return {**result, "reason": "timing_gap"}
    return {
        **result,
        "matched": True,
        "observed_at": times,
        **{a + "_deg": s.degrees for a, s in selected.items()},
    }


def _spread(samples):
    angles = sorted(s.degrees % 360 for s in samples)
    if not angles:
        return None
    angles.append(angles[0] + 360)
    return max(0.0, 360 - max(b - a for a, b in zip(angles, angles[1:], strict=False)))


def associate_posture(frames: list[dict], observations: list[dict]) -> dict:
    """Compare paired Rider frames and read-only snapshots from one host.

    Frame time is a proxy, not sensor exposure. Several frames may refer to
    one measurement. Only distinct per-axis Pi timestamps count as evidence.
    """
    if len(frames) > 300 or len(observations) > 600:
        raise ValueError("too_many_samples")
    last = -1
    seen = set()
    for f in frames:
        t = f.get("host_monotonic_ns")
        if (
            f.get("source") != "rider/rgb"
            or type(t) is not int
            or t <= last
            or not isinstance(f.get("file"), str)
            or not f["file"]
            or f["file"] in seen
        ):
            raise ValueError("invalid_posture_frames")
        seen.add(f["file"])
        last = t
    axes, errors, clock = _collect(observations)
    results = [_associate(f, axes) for f in frames]
    matched = [r for r in results if r["matched"]]
    counts = {a: len({r["observed_at"][a] for r in matched}) for a in _AXES}
    # Include intervening samples, even if they were never nearest a frame.
    spread = {a: _spread(rows) for a, rows in axes.items()}
    reasons = []
    if not frames or len(matched) != len(frames):
        reasons.append("incomplete_coverage")
    if min(counts.values()) < _MIN_SAMPLES:
        reasons.append("insufficient_independent_samples")
    if any(v is not None and v > _SPAN_DEG for v in spread.values()):
        reasons.append("angle_variation")
    if any(k != "cached_response" for k in errors):
        reasons.append("invalid_observations")
    return {
        "mode": "offline",
        "diagnostic_only": True,
        "physical_posture_verified": False,
        "exposure_clock_verified": False,
        "time_basis": "host_receipt_minus_reported_age",
        "angle_profile": "rider-r1.1.6-angle-registers-v1",
        "frames": results,
        "matched_count": len(matched),
        "stable": not reasons,
        "rejection_reasons": reasons,
        "observation_errors": dict(errors),
        "clock": clock,
        "observation_count": len(observations),
        "frame_count": len(frames),
        "unique_samples": {a: len(rows) for a, rows in axes.items()},
        "unique_matched_samples": counts,
        "spread_deg": spread,
        "max_gap_ms": max((r["max_gap_ms"] for r in matched), default=None),
        "max_axis_skew_ms": max((r["axis_skew_ms"] for r in matched), default=None),
        "limits": {
            "gap_ms": _GAP_MS,
            "spread_deg": _SPAN_DEG,
            "min_samples": _MIN_SAMPLES,
        },
    }
