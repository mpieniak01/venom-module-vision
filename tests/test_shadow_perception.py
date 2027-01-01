import pytest
from pydantic import ValidationError

from venom_module_vision.object_observations import FrameRef, _identity
from venom_module_vision.shadow_perception import (
    ManualDecision,
    ObservationRef,
    ShadowApproval,
    ShadowRequest,
    ShadowScope,
    ShadowSuggestion,
    SourceBinding,
    compare_shadow,
)


def scope(**changes):
    values = {
        "report_sha256": "a" * 64,
        "baseline_sha256": "b" * 64,
        "policy_sha256": "c" * 64,
        "model_sha256": "d" * 64,
        "profile": "profile",
        "mapping_version": "v1",
        "map_id": "salon",
        "map_revision": "r1",
        "map_sha256": "e" * 64,
        "catalog_sha256": "f" * 64,
        "pair": (
            SourceBinding(
                source_id="loona", device_id="loona-device", calibration_sha256="1" * 64
            ),
            SourceBinding(
                source_id="xiaomi",
                device_id="xiaomi-device",
                calibration_sha256="2" * 64,
            ),
        ),
        "modality": "rgb",
        "variant": "C",
        "max_age_ms": 1000,
    }
    values.update(changes)
    return ShadowScope(**values)


def query(**changes):
    binding = scope()
    ref = ObservationRef(
        observation_id="3" * 64,
        capture_sha256="4" * 64,
        source_id="loona",
        device_id="loona-device",
        session_id="session",
        capture_clock_id="clock",
        sequence=1,
        captured_ms=100,
    )
    manual = ManualDecision(
        ref=ref,
        status="confirmed",
        object_id="a",
        catalog_revision=1,
        confirmation_id="decision",
    )
    suggestion = ShadowSuggestion(
        ref=ref,
        status="proposed",
        object_id="b",
        catalog_revision=1,
        reason="m09_rank",
        scope=binding,
        observed_ms=150,
        geometry_status="qualified",
    )
    values = {
        "scope": binding,
        "manual": manual,
        "suggestion": suggestion,
        "as_of_ms": 200,
        "capture_clock_id": "clock",
        **changes,
    }
    return ShadowRequest(**values)


def approval(binding):
    return ShadowApproval(
        scope=binding, m09="GO", f1=True, w1=True, f2=True, operator_approved=True
    )


def test_default_and_blocked_diagnostic():
    item = query()
    before = item.model_dump_json()
    disabled = compare_shadow(item)
    assert disabled.status == "disabled"
    assert disabled.suggestion is None
    blocked = compare_shadow(item.model_copy(update={"mode": "shadow"}))
    assert blocked.status == "blocked" and blocked.reason == "m09_go_required"
    assert blocked.suggestion is None
    replay = compare_shadow(item.model_copy(update={"mode": "replay"}))
    assert replay.status == "blocked" and replay.reason == "m09_go_required"
    assert replay.comparison == "different"
    assert replay.effects == "none"
    assert replay.manual == item.manual
    assert replay.suggestion == item.suggestion
    assert item.model_dump_json() == before


def test_trusted_approval_and_scope_change():
    item = query(mode="shadow")
    assert compare_shadow(item, approval(item.scope)).status == "active"
    mismatched = compare_shadow(item, approval(scope(map_revision="r2")))
    assert mismatched.status == "blocked"
    assert mismatched.reason == "approval_scope_mismatch"
    assert mismatched.suggestion is None
    no_geometry = item.model_copy(
        update={
            "suggestion": item.suggestion.model_copy(
                update={"geometry_status": "unknown"}
            )
        }
    )
    result = compare_shadow(no_geometry, approval(item.scope))
    assert result.status == "blocked" and result.reason == "geometry_not_qualified"
    with pytest.raises(ValidationError, match="qualified_device_scope_required"):
        approval(
            scope(
                pair=(
                    SourceBinding(source_id="loona", calibration_sha256="1" * 64),
                    item.scope.pair[1],
                )
            )
        )
    replay = item.model_copy(update={"mode": "replay"})
    assert (
        compare_shadow(replay, approval(item.scope)).reason == "diagnostic_replay_only"
    )
    with pytest.raises(ValidationError):
        ShadowRequest.model_validate(
            {**item.model_dump(), "approval": approval(item.scope)}
        )


@pytest.mark.parametrize(
    "change,value",
    [
        ("map_revision", "r2"),
        ("model_sha256", "9" * 64),
        ("policy_sha256", "9" * 64),
        ("mapping_version", "v2"),
        ("catalog_sha256", "9" * 64),
        (
            "pair",
            (
                SourceBinding(
                    source_id="loona",
                    device_id="loona-device",
                    calibration_sha256="9" * 64,
                ),
                SourceBinding(
                    source_id="xiaomi",
                    device_id="xiaomi-device",
                    calibration_sha256="2" * 64,
                ),
            ),
        ),
    ],
)
def test_exact_scope_required(change, value):
    item = query(mode="shadow")
    modified = item.model_copy(
        update={
            "suggestion": item.suggestion.model_copy(
                update={"scope": scope(**{change: value})}
            )
        }
    )
    result = compare_shadow(modified, approval(item.scope))
    assert result.status == "blocked"
    assert result.reason == "scope_mismatch"
    assert result.suggestion is None
    assert result.manual == item.manual


@pytest.mark.parametrize(
    "manual_status,suggest_status,object_id,rev,result",
    [
        ("confirmed", "proposed", "a", 1, "agreement"),
        ("confirmed", "proposed", "a", 2, "revision_mismatch"),
        ("confirmed", "proposed", "b", 1, "different"),
        ("confirmed", "abstained", None, None, "manual_only"),
        ("unknown", "proposed", "b", 1, "suggestion_only"),
        ("unknown", "abstained", None, None, "both_unresolved"),
    ],
)
def test_comparison(manual_status, suggest_status, object_id, rev, result):
    item = query(mode="replay")
    manual = (
        item.manual
        if manual_status == "confirmed"
        else ManualDecision(ref=item.manual.ref, status=manual_status)
    )
    proposal = ShadowSuggestion(
        ref=item.manual.ref,
        status=suggest_status,
        object_id=object_id,
        catalog_revision=rev,
        reason="m09_rank",
        scope=item.scope,
        observed_ms=150,
    )
    comparison = compare_shadow(
        item.model_copy(update={"manual": manual, "suggestion": proposal})
    )
    assert comparison.comparison == result
    assert comparison.status == "blocked"


def test_invalid_provenance_and_fallback():
    item = query(mode="replay")
    cases = [
        ({"suggestion": None}, "missing_suggestion"),
        ({"capture_clock_id": "other"}, "clock_mismatch"),
        ({"as_of_ms": 149}, "noncausal_suggestion"),
        ({"as_of_ms": 1101}, "stale_observation"),
    ]
    ref = item.manual.ref.model_copy(update={"source_id": "rider"})
    cases.append(
        (
            {
                "manual": item.manual.model_copy(update={"ref": ref}),
                "suggestion": item.suggestion.model_copy(update={"ref": ref}),
            },
            "source_outside_pair",
        )
    )
    cases.append(
        (
            {
                "suggestion": item.suggestion.model_copy(update={"ref": ref}),
            },
            "observation_mismatch",
        )
    )
    wrong_device = item.manual.ref.model_copy(update={"device_id": "other"})
    cases.append(
        (
            {
                "manual": item.manual.model_copy(update={"ref": wrong_device}),
                "suggestion": item.suggestion.model_copy(update={"ref": wrong_device}),
            },
            "device_outside_pair",
        )
    )
    for status in ("revoked", "conflict"):
        cases.append(
            (
                {"manual": ManualDecision(ref=item.manual.ref, status=status)},
                "manual_" + status,
            )
        )
    for changes, reason in cases:
        request = item.model_copy(update=changes)
        result = compare_shadow(request)
        assert result.status == "blocked" and result.reason == "m09_go_required"
        assert result.comparison_reason == reason
        assert result.manual == request.manual
        assert result.suggestion is None


def test_invalid_contracts():
    item = query()
    with pytest.raises(ValidationError, match="distinct_ordered_source_pair_required"):
        scope(pair=(item.scope.pair[0], item.scope.pair[0]))
    with pytest.raises(ValidationError, match="manual_decision_binding_mismatch"):
        ManualDecision(ref=item.manual.ref, status="confirmed")
    with pytest.raises(ValidationError, match="manual_decision_binding_mismatch"):
        ManualDecision(ref=item.manual.ref, status="unknown", object_id="a")
    with pytest.raises(ValidationError, match="suggestion_decision_binding_mismatch"):
        ShadowSuggestion(
            ref=item.manual.ref,
            status="proposed",
            reason="test",
            scope=item.scope,
            observed_ms=100,
        )
    with pytest.raises(ValidationError, match="suggestion_decision_binding_mismatch"):
        ShadowSuggestion(
            ref=item.manual.ref,
            status="abstained",
            object_id="a",
            reason="test",
            scope=item.scope,
            observed_ms=100,
        )


def test_i10_memory_adapter():
    frame = FrameRef(
        source_id="loona",
        device_id="camera",
        session_id="session",
        epoch="epoch",
        sequence=1,
        captured_ms=100,
        sha256="4" * 64,
        width=100,
        height=100,
    )
    evidence = {"frame_ref": frame.model_dump(mode="json"), "bbox": [1, 2, 3, 4]}
    row = {
        "memory_version": 2,
        "basis": "operator_observation",
        "object_id": "a",
        "source_id": "loona",
        "captured_ms": 100,
        "status": "confirmed",
        "observation_id": _identity(evidence),
        "confirmation_catalog_revision": 1,
        "confirmation_id": "decision",
    }
    manual = ManualDecision.from_memory(row, evidence)
    assert manual.status == "confirmed"
    assert manual.ref.capture_sha256 == frame.sha256
    assert manual.ref.capture_clock_id != frame.session_id
    assert manual.confirmation_id == "decision"
    assert (
        ManualDecision.from_memory({**row, "status": "conflict"}, evidence).status
        == "conflict"
    )
    with pytest.raises(ValueError, match="manual_memory_binding_mismatch"):
        ManualDecision.from_memory({**row, "observation_id": "9" * 64}, evidence)
    with pytest.raises(ValueError, match="manual_memory_frame_mismatch"):
        ManualDecision.from_memory({**row, "captured_ms": 999}, evidence)
