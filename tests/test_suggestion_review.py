"""Deterministic I12 dry-run behaviour, no state writes or identity promotion."""

import pytest
from test_shadow_perception import query, scope

from venom_module_vision.shadow_perception import ManualDecision
from venom_module_vision.suggestion_review import (
    ReviewContext,
    SourceAvailability,
    SuggestionReviewRequest,
    review_suggestion,
)


def review_request(**changes):
    shadow = query(mode="replay")
    manual = ManualDecision(ref=shadow.manual.ref, status="unknown")
    shadow = shadow.model_copy(update={"manual": manual})
    context = ReviewContext(
        scope=shadow.scope,
        ref=shadow.manual.ref,
        manual=manual,
        as_of_ms=250,
        capture_clock_id=shadow.capture_clock_id,
        source_availability=tuple(
            SourceAvailability(
                source_id=binding.source_id,
                device_id=binding.device_id,
                status="available",
            )
            for binding in shadow.scope.pair
        ),
        catalog_revision=1,
    )
    return SuggestionReviewRequest(**{"shadow": shadow, "current": context, **changes})


def update_context(request, **changes):
    return request.model_copy(
        update={"current": request.current.model_copy(update=changes)}
    )


def update_shadow(request, **changes):
    return request.model_copy(
        update={"shadow": request.shadow.model_copy(update=changes)}
    )


def test_off_and_blocked_shadow_do_not_expose_proposal():
    request = review_request()
    for mode, status, reason in (
        ("off", "disabled", "disabled_by_default"),
        ("shadow", "blocked", "diagnostic_replay_only"),
    ):
        result = review_suggestion(update_shadow(request, mode=mode))
        assert (result.status, result.reason) == (status, reason)
        assert result.suggestion is None and result.proposal_id is None
        assert result.effects == "none" and result.evidence_basis == "submitted"
    defaults = SuggestionReviewRequest(shadow=query())
    assert review_suggestion(defaults).status == "disabled"
    with pytest.raises(ValueError):
        SuggestionReviewRequest.model_validate(
            {**request.model_dump(), "approval": True}
        )


def test_eligible_dry_run_and_deterministic_receipts():
    request = review_request()
    snapshot = request.model_dump_json()
    result = review_suggestion(request)
    assert result.status == "eligible"
    assert result.suggestion == request.shadow.suggestion
    assert result.effects == "none" and result.evidence_basis == "submitted"
    assert result.receipt_id == review_suggestion(request).receipt_id
    assert (
        review_suggestion(SuggestionReviewRequest.model_validate_json(snapshot))
        == result
    )
    reordered = update_context(
        request, source_availability=request.current.source_availability[::-1]
    )
    assert review_suggestion(reordered).receipt_id == result.receipt_id
    assert (
        review_suggestion(update_context(request, as_of_ms=251)).receipt_id
        != result.receipt_id
    )
    assert request.model_dump_json() == snapshot
    fields = result.model_dump()
    for forbidden in (
        "effective_object_id",
        "position",
        "world_pose",
        "fusion_allowed",
        "approval",
    ):
        assert forbidden not in fields


def test_current_scope_reference_clock_and_revision_degradation():
    request = review_request()
    context = request.current
    for changes, reason in (
        ({"scope": scope(map_revision="r2")}, "current_scope_mismatch"),
        ({"scope": scope(catalog_sha256="1" * 64)}, "current_scope_mismatch"),
        ({"scope": scope(model_sha256="2" * 64)}, "current_scope_mismatch"),
        (
            {"ref": context.ref.model_copy(update={"capture_sha256": "1" * 64})},
            "current_observation_mismatch",
        ),
        (
            {
                "manual": context.manual.model_copy(
                    update={"ref": context.ref.model_copy(update={"sequence": 2})}
                )
            },
            "current_observation_mismatch",
        ),
        ({"capture_clock_id": "other"}, "current_clock_mismatch"),
        ({"as_of_ms": 199}, "current_context_noncausal"),
        ({"as_of_ms": 1101}, "stale_observation"),
        ({"catalog_revision": None}, "current_catalog_revision_missing"),
        ({"catalog_revision": 2}, "current_catalog_revision_mismatch"),
    ):
        result = review_suggestion(update_context(request, **changes))
        assert result.status == "blocked" and result.reason == reason
        assert result.suggestion is None and result.proposal_id is None
    assert (
        review_suggestion(update_context(request, as_of_ms=1100)).status == "eligible"
    )
    assert (
        review_suggestion(request.model_copy(update={"current": None})).reason
        == "current_context_missing"
    )


def test_loss_or_substitution_of_either_source():
    request = review_request()
    availability = request.current.source_availability
    for changes, reason in (
        (availability[1:], "source_availability_missing"),
        (
            (
                availability[0],
                availability[1].model_copy(update={"status": "unavailable"}),
            ),
            "source_unavailable",
        ),
        (
            (availability[0].model_copy(update={"status": "unknown"}), availability[1]),
            "source_availability_unknown",
        ),
        (
            (
                availability[0].model_copy(update={"device_id": "wrong"}),
                availability[1],
            ),
            "source_availability_device_mismatch",
        ),
        (
            (
                availability[0].model_copy(update={"source_id": "rider"}),
                availability[1],
            ),
            "source_availability_scope_mismatch",
        ),
    ):
        result = review_suggestion(update_context(request, source_availability=changes))
        assert result.status == "blocked" and result.reason == reason
        assert result.suggestion is None
    with pytest.raises(ValueError, match="duplicate_source_availability"):
        ReviewContext.model_validate(
            {
                **request.current.model_dump(),
                "source_availability": (availability[0], availability[0]),
            }
        )


def test_original_suggestion_provenance_and_abstention():
    request = review_request()
    suggestion = request.shadow.suggestion
    assert (
        review_suggestion(update_shadow(request, suggestion=None)).reason
        == "missing_suggestion"
    )
    for changes, reason in (
        (
            {"ref": suggestion.ref.model_copy(update={"session_id": "other"})},
            "observation_mismatch",
        ),
        ({"scope": scope(map_revision="r2")}, "scope_mismatch"),
        ({"observed_ms": 99}, "noncausal_suggestion"),
        ({"geometry_status": "conflict"}, "geometry_conflict"),
        (
            {"status": "abstained", "object_id": None, "catalog_revision": None},
            "suggestion_abstained",
        ),
    ):
        result = review_suggestion(
            update_shadow(request, suggestion=suggestion.model_copy(update=changes))
        )
        assert result.status == "blocked" and result.reason == reason
    # A missing device binding is distinct from a concrete device identifier.
    binding = request.shadow.scope.pair[0].model_copy(update={"device_id": None})
    new_scope = scope(pair=(binding, request.shadow.scope.pair[1]))
    changed = update_shadow(
        request,
        scope=new_scope,
        suggestion=suggestion.model_copy(update={"scope": new_scope}),
    )
    changed = update_context(changed, scope=new_scope)
    assert review_suggestion(changed).reason == "device_outside_pair"


@pytest.mark.parametrize(
    "status,identity,revision,expected,reason",
    [
        ("confirmed", "b", 1, "manual_priority", "manual_agreement"),
        ("confirmed", "a", 1, "manual_priority", "manual_identity_conflict"),
        ("confirmed", "b", 2, "manual_priority", "manual_revision_conflict"),
        ("conflict", None, None, "conflict", "manual_conflict"),
        ("revoked", None, None, "revoked", "manual_revoked"),
    ],
)
def test_manual_priority_conflict_revocation(
    status, identity, revision, expected, reason
):
    request = review_request()
    decision = ManualDecision(
        ref=request.current.ref,
        status=status,
        object_id=identity,
        catalog_revision=revision,
        confirmation_id="confirmation" if status == "confirmed" else None,
    )
    for changed in (
        update_context(request, manual=decision),
        update_shadow(request, manual=decision),
    ):
        result = review_suggestion(changed)
        assert (result.status, result.reason) == (expected, reason)
        assert result.suggestion is None and result.effects == "none"


def test_reject_and_withdraw_require_exact_prior_diagnostic_receipt():
    request = review_request()
    result = review_suggestion(request)
    rejection = request.model_copy(
        update={"action": "reject", "prior_receipt_id": result.receipt_id}
    )
    rejected = review_suggestion(rejection)
    assert rejected.status == "rejected" and rejected.proposal_id == result.proposal_id
    assert (
        rejected.prior_receipt_id == result.receipt_id and rejected.suggestion is None
    )
    assert rejected.receipt_id != result.receipt_id
    assert review_suggestion(rejection) == rejected
    withdrawal = update_context(request, as_of_ms=2000).model_copy(
        update={
            "action": "withdraw",
            "prior_receipt_id": result.receipt_id,
            "prior_context": request.current,
        }
    )
    withdrawn = review_suggestion(withdrawal)
    assert withdrawn.status == "withdrawn" and withdrawn.suggestion is None
    assert withdrawn.proposal_id == result.proposal_id
    assert withdrawn.receipt_id not in (result.receipt_id, rejected.receipt_id)
    for wrong in (
        rejection.model_copy(update={"prior_receipt_id": None}),
        rejection.model_copy(update={"prior_receipt_id": "0" * 64}),
        withdrawal.model_copy(update={"prior_context": None}),
        update_shadow(
            rejection,
            suggestion=request.shadow.suggestion.model_copy(
                update={"object_id": "other"}
            ),
        ),
    ):
        denied = review_suggestion(wrong)
        assert (
            denied.status == "blocked"
            and denied.reason == "prior_review_receipt_mismatch"
        )
        assert denied.suggestion is None and denied.proposal_id is None
    for mode in ("off", "shadow"):
        blocked = review_suggestion(update_shadow(rejection, mode=mode))
        assert blocked.status in ("disabled", "blocked") and blocked.suggestion is None
    with pytest.raises(ValueError, match="review_prior_receipt_not_allowed"):
        SuggestionReviewRequest(
            shadow=request.shadow,
            current=request.current,
            prior_receipt_id=result.receipt_id,
        )
