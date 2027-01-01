import pytest
from test_voyager_geometry import setup_export

from venom_module_vision.temporal_prediction import (
    PositionSample,
    PredictionRequest,
    PredictionScope,
    from_geometry,
    predict,
)


def sample(captured_ms=1000, sequence=2, x=2.0, **updates):
    values = {
        "scope": PredictionScope(
            track_id="object",
            source_id="camera",
            session_id="run",
            capture_clock_id="clock",
            frame_id="local",
            unit="local",
            origin="fixture",
        ),
        "evidence_sha256": str(sequence) * 64,
        "sequence": sequence,
        "captured_ms": captured_ms,
        "status": "qualified",
        "position": (x, 0.0, 0.0),
        "measurement_error": 0.1,
    }
    values.update(updates)
    return PositionSample(**values)


def request(**updates):
    values = {
        "latest": sample(),
        "previous": sample(500, 1, 1.0),
        "as_of_ms": 1500,
        "max_age_ms": 1000,
        "min_interval_ms": 1,
        "max_interval_ms": 1000,
    }
    values.update(updates)
    return PredictionRequest(**values)


def test_horizon_and_age_uncertainty():
    query = request()
    before = query.model_dump_json()
    result = predict(query)
    assert result.status == result.velocity_reason == "available"
    assert result.kind == "hypothesis"
    assert result.latest_evidence_sha256 == query.latest.evidence_sha256
    assert result.previous_evidence_sha256 == query.previous.evidence_sha256
    hold = [h for h in result.hypotheses if h.method == "hold"]
    cv = [h for h in result.hypotheses if h.method == "constant_velocity"]
    assert [h.horizon_s for h in hold] == [0.5, 1.0, 2.0]
    assert [h.target_ms for h in cv] == [2000, 2500, 3500]
    assert [h.position[0] for h in cv] == [4.0, 5.0, 7.0]
    assert [h.measurement_error for h in cv] == pytest.approx([0.5, 0.7, 1.1])
    assert [h.position[0] for h in hold] == [2.0] * 3
    assert [h.measurement_error for h in hold] == [0.1] * 3
    assert result.disagreement == (2.0, 3.0, 5.0)
    assert query.model_dump_json() == before


@pytest.mark.parametrize(
    "field,value",
    [
        ("track_id", "other"),
        ("source_id", "other"),
        ("session_id", "other"),
        ("capture_clock_id", "other"),
        ("frame_id", "other"),
        ("origin", "measured"),
        ("position_reference", "visible_region_median"),
        ("map_sha256", "a" * 64),
        ("calibration_sha256", "a" * 64),
    ],
)
def test_incompatible_scope(field, value):
    old = sample(500, 1, 1.0)
    old = sample(500, 1, 1.0, scope=old.scope.model_copy(update={field: value}))
    result = predict(request(previous=old))
    assert result.velocity_reason == "scope_mismatch"
    assert len(result.hypotheses) == 3
    assert not result.disagreement


@pytest.mark.parametrize(
    "previous,reason",
    [
        (None, "missing_previous"),
        (sample(1000, 1), "noncausal_previous"),
        (sample(500, 2), "noncausal_previous"),
        (sample(1001, 1), "noncausal_previous"),
        (sample(999.5, 1), "interval_out_of_policy"),
        (
            sample(500, 1, status="unknown", position=None, measurement_error=None),
            "previous_unknown",
        ),
        (sample(500, 1, evidence_sha256="2" * 64), "noncausal_previous"),
    ],
)
def test_previous_refusal(previous, reason):
    result = predict(request(previous=previous))
    assert result.velocity_reason == reason
    assert len(result.hypotheses) == 3


@pytest.mark.parametrize(
    "changes,reason",
    [
        ({"as_of_ms": 999}, "future_observation"),
        ({"as_of_ms": 2001}, "stale_observation"),
        (
            {"latest": sample(status="unknown", position=None, measurement_error=None)},
            "latest_unknown",
        ),
        (
            {"as_of_ms": 2**53 - 1000, "latest": sample(2**53 - 1000)},
            "target_time_out_of_range",
        ),
    ],
)
def test_unknown(changes, reason):
    result = predict(request(**changes))
    assert result.status == "unknown"
    assert result.reason == reason
    assert not result.hypotheses


def test_overflow_is_hold_only():
    result = predict(request(latest=sample(x=1e9), previous=sample(500, 1, -1e9)))
    assert result.velocity_reason == "projection_out_of_range"
    assert len(result.hypotheses) == 3


def test_receipt_adapter(tmp_path):
    req, catalog = setup_export(tmp_path)
    document = catalog.get(req.map.map_id, req.map.revision).document
    receipt = from_geometry("object", req.sample, document)
    assert receipt.scope.unit == "m"
    assert receipt.scope.position_reference == "visible_region_median"
    with pytest.raises(ValueError, match="metric_spatial_geometry_required"):
        from_geometry(
            "object",
            req.sample,
            document.model_copy(
                update={"frame": document.frame.model_copy(update={"unit": "unknown"})}
            ),
        )
    assert receipt.status == "qualified"
    assert receipt.position == tuple(req.sample.observation.region.median_m)
    assert (
        receipt.measurement_error
        == req.sample.observation.region.position_error_bound_m
    )
    assert receipt.evidence_sha256 == req.sample.observation.digest()
    lost = from_geometry(
        "object", req.sample.model_copy(update={"tracking": "lost"}), document
    )
    assert lost.status == "unknown"
    assert lost.position is lost.measurement_error is None
    with pytest.raises(ValueError, match="binding_mismatch"):
        from_geometry(
            "object",
            req.sample.model_copy(
                update={
                    "observation": req.sample.observation.model_copy(
                        update={"map_revision": "old"}
                    )
                },
            ),
            document,
        )


def test_scale_propagation_and_no_winner():
    query = request()
    baseline = predict(query)
    latest = query.latest.model_copy(
        update={
            "position": (6.0, 0.0, 0.0),
            "measurement_error": 0.3,
        }
    )
    previous = query.previous.model_copy(
        update={
            "position": (3.0, 0.0, 0.0),
            "measurement_error": 0.3,
        }
    )
    scaled = predict(request(latest=latest, previous=previous))
    assert scaled.scope.unit == "local"
    assert scaled.disagreement == pytest.approx(
        [3 * value for value in baseline.disagreement]
    )
    for before, after in zip(baseline.hypotheses, scaled.hypotheses, strict=True):
        assert after.position == pytest.approx([3 * value for value in before.position])
        assert after.measurement_error == pytest.approx(3 * before.measurement_error)


def test_input_validation():
    from pydantic import ValidationError

    with pytest.raises(ValidationError, match="metric_binding_required"):
        PredictionScope(**sample().scope.model_dump(exclude={"unit"}), unit="m")
    with pytest.raises(ValidationError, match="qualified_position_required"):
        sample(position=None)
    with pytest.raises(ValidationError, match="unknown_position_contains_assertion"):
        sample(status="unknown")
    with pytest.raises(ValidationError, match="invalid_interval_policy"):
        request(min_interval_ms=2000)
    with pytest.raises(ValidationError):
        request(min_interval_ms=0)
