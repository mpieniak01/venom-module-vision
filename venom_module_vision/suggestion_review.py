"""I12 submitted-state proposal review and deterministic dry-run receipts."""

from hashlib import sha256
from typing import Literal

from pydantic import Field, model_validator

from .shadow_perception import (
    ManualDecision,
    ObservationRef,
    Revision,
    ShadowRequest,
    ShadowScope,
    ShadowSuggestion,
    compare_shadow,
)
from .sources import Contract, Id, Millis
from .spatial_map import Digest, Identifier, canonical_json

ReviewAction = Literal["review", "reject", "withdraw"]
ReviewStatus = Literal[
    "disabled",
    "blocked",
    "eligible",
    "manual_priority",
    "conflict",
    "revoked",
    "rejected",
    "withdrawn",
]


class SourceAvailability(Contract):
    source_id: Id
    device_id: Id | None = None
    status: Literal["available", "unavailable", "unknown"]


class ReviewContext(Contract):
    """Current submitted snapshot; it does not attest physical availability."""

    scope: ShadowScope
    ref: ObservationRef
    manual: ManualDecision
    as_of_ms: Millis
    capture_clock_id: Identifier
    source_availability: tuple[SourceAvailability, ...] = Field(max_length=2)
    catalog_revision: Revision | None = None

    @model_validator(mode="after")
    def distinct_sources(self):
        if len({item.source_id for item in self.source_availability}) != len(
            self.source_availability
        ):
            raise ValueError("duplicate_source_availability")
        return self


class SuggestionReviewRequest(Contract):
    schema_version: Literal[1] = 1
    shadow: ShadowRequest
    current: ReviewContext | None = None
    action: ReviewAction = "review"
    prior_receipt_id: Digest | None = None
    prior_context: ReviewContext | None = None

    @model_validator(mode="after")
    def action_binding(self):
        if self.action == "review" and (
            self.prior_receipt_id is not None or self.prior_context is not None
        ):
            raise ValueError("review_prior_receipt_not_allowed")
        return self


class SuggestionReviewResult(Contract):
    schema_version: Literal[1] = 1
    kind: Literal["suggestion_review"] = "suggestion_review"
    evidence_basis: Literal["submitted"] = "submitted"
    effects: Literal["none"] = "none"
    action: ReviewAction
    status: ReviewStatus
    reason: str
    receipt_id: Digest
    prior_receipt_id: Digest | None = None
    proposal_id: Digest | None = None
    suggestion: ShadowSuggestion | None = None


def _receipt_id(request: SuggestionReviewRequest) -> str:
    payload = request.model_dump(mode="json")
    for key in ("current", "prior_context"):
        context = payload[key]
        if context is not None:
            context["source_availability"].sort(key=lambda source: source["source_id"])
    return sha256(canonical_json(payload)).hexdigest()


def _manual_status(
    manual: ManualDecision, suggestion: ShadowSuggestion
) -> tuple[ReviewStatus, str] | None:
    if manual.status == "conflict":
        return "conflict", "manual_conflict"
    if manual.status == "revoked":
        return "revoked", "manual_revoked"
    if manual.status == "confirmed":
        if manual.object_id != suggestion.object_id:
            return "manual_priority", "manual_identity_conflict"
        if manual.catalog_revision != suggestion.catalog_revision:
            return "manual_priority", "manual_revision_conflict"
        return "manual_priority", "manual_agreement"
    return None


def _source_issue(current: ReviewContext) -> str | None:
    submitted = {item.source_id: item for item in current.source_availability}
    if submitted.keys() - {binding.source_id for binding in current.scope.pair}:
        return "source_availability_scope_mismatch"
    for binding in current.scope.pair:
        availability = submitted.get(binding.source_id)
        if availability is None:
            return "source_availability_missing"
        if availability.device_id != binding.device_id:
            return "source_availability_device_mismatch"
        if availability.status != "available":
            return (
                "source_unavailable"
                if availability.status == "unavailable"
                else "source_availability_unknown"
            )
    return None


def _review_status(
    shadow: ShadowRequest, current: ReviewContext | None
) -> tuple[ReviewStatus, str]:
    if shadow.mode == "off":
        return "disabled", "disabled_by_default"
    if shadow.mode != "replay":
        return "blocked", "diagnostic_replay_only"
    proposal = shadow.suggestion
    if proposal is None:
        return "blocked", "missing_suggestion"
    comparison = compare_shadow(shadow)
    if comparison.comparison_reason not in (
        "comparable",
        "manual_revoked",
        "manual_conflict",
    ):
        return "blocked", comparison.comparison_reason
    if proposal.status != "proposed":
        return "blocked", "suggestion_abstained"
    if current is None:
        return "blocked", "current_context_missing"
    if current.scope != shadow.scope:
        return "blocked", "current_scope_mismatch"
    if current.ref != proposal.ref or current.manual.ref != current.ref:
        return "blocked", "current_observation_mismatch"
    if current.capture_clock_id != shadow.capture_clock_id:
        return "blocked", "current_clock_mismatch"
    if current.as_of_ms < shadow.as_of_ms:
        return "blocked", "current_context_noncausal"
    # Revoked or conflicting submitted decisions suppress suggestions even
    # when other data has since degraded. Confirmation cannot be overridden
    # by a submitted lower-priority hypothesis or by omitting its identity.
    current_manual = _manual_status(current.manual, proposal)
    historical_manual = _manual_status(shadow.manual, proposal)
    for manual in (current_manual, historical_manual):
        if manual is not None:
            return manual
    if current.as_of_ms - proposal.ref.captured_ms > shadow.scope.max_age_ms:
        return "blocked", "stale_observation"
    binding = next(
        item for item in shadow.scope.pair if item.source_id == proposal.ref.source_id
    )
    if binding.device_id != proposal.ref.device_id:
        return "blocked", "device_outside_pair"
    issue = _source_issue(current)
    if issue is not None:
        return "blocked", issue
    if current.catalog_revision is None:
        return "blocked", "current_catalog_revision_missing"
    if current.catalog_revision != proposal.catalog_revision:
        return "blocked", "current_catalog_revision_mismatch"
    if proposal.geometry_status == "conflict":
        return "blocked", "geometry_conflict"
    return "eligible", "diagnostic_proposal_only"


def review_suggestion(request: SuggestionReviewRequest) -> SuggestionReviewResult:
    """Replay review only; repeated inputs produce the same receipt and no effects."""
    status, reason = _review_status(request.shadow, request.current)
    proposal = request.shadow.suggestion
    if request.action != "review" and request.shadow.mode == "replay":
        previous = SuggestionReviewRequest(
            shadow=request.shadow,
            current=request.prior_context or request.current,
        )
        previous_status, _ = _review_status(previous.shadow, previous.current)
        if previous_status != "eligible" or request.prior_receipt_id != _receipt_id(
            previous
        ):
            status, reason = "blocked", "prior_review_receipt_mismatch"
        elif request.action == "reject":
            status, reason = "rejected", "diagnostic_rejection"
        else:
            status, reason = "withdrawn", "diagnostic_withdrawal"
    # Only an eligible replay exposes a suggestion, and no response exposes an
    # effective association. Rejection/withdrawal reference the receipt and
    # original proposal digest without returning the identity hypothesis.
    proposal_id = None
    suggestion = None
    if proposal is not None and status in ("eligible", "rejected", "withdrawn"):
        proposal_id = sha256(
            canonical_json(proposal.model_dump(mode="json"))
        ).hexdigest()
        if status == "eligible":
            suggestion = proposal
    return SuggestionReviewResult(
        action=request.action,
        status=status,
        reason=reason,
        receipt_id=_receipt_id(request),
        prior_receipt_id=request.prior_receipt_id,
        proposal_id=proposal_id,
        suggestion=suggestion,
    )
