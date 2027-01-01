"""I11 read-only comparison of submitted M09 hypotheses and operator decisions."""

from typing import Annotated, Literal, TypedDict

from pydantic import Field, model_validator

from .object_observations import FrameRef, ObservationBuffer, _identity
from .sources import SOURCES, Contract, Id, Millis
from .spatial_map import Digest, Identifier

Revision = Annotated[int, Field(ge=1, le=2**53 - 1)]
Mode = Literal["off", "replay", "shadow"]
ShadowStatus = Literal["disabled", "blocked", "active"]
Comparison = Literal[
    "unavailable",
    "agreement",
    "different",
    "manual_only",
    "suggestion_only",
    "both_unresolved",
    "revision_mismatch",
]


class SourceBinding(Contract):
    source_id: Id
    device_id: Id | None = None
    calibration_sha256: Digest


class ShadowScope(Contract):
    report_sha256: Digest
    baseline_sha256: Digest
    policy_sha256: Digest
    model_sha256: Digest
    profile: Identifier
    mapping_version: Identifier
    map_id: Identifier
    map_revision: Identifier
    map_sha256: Digest
    catalog_sha256: Digest
    pair: tuple[SourceBinding, SourceBinding]
    modality: Literal["rgb", "ir", "rgb_ir"]
    variant: Literal["B", "C", "D"]
    max_age_ms: Annotated[Millis, Field(gt=0)]

    @model_validator(mode="after")
    def check_pair(self):
        names = tuple(item.source_id for item in self.pair)
        if names[0] >= names[1] or any(name not in SOURCES for name in names):
            raise ValueError("distinct_ordered_source_pair_required")
        return self


class ObservationRef(Contract):
    observation_id: Digest
    capture_sha256: Digest
    source_id: Id
    device_id: Id | None = None
    session_id: Id
    capture_clock_id: Identifier
    sequence: Revision
    captured_ms: Millis


class ManualDecision(Contract):
    ref: ObservationRef
    status: Literal["confirmed", "unknown", "conflict", "revoked"]
    object_id: Identifier | None = None
    catalog_revision: Revision | None = None
    confirmation_id: Identifier | None = None

    @model_validator(mode="after")
    def check_decision(self):
        values = (self.object_id, self.catalog_revision, self.confirmation_id)
        if (self.status == "confirmed" and any(v is None for v in values)) or (
            self.status != "confirmed" and any(v is not None for v in values)
        ):
            raise ValueError("manual_decision_binding_mismatch")
        return self

    @classmethod
    def from_memory(cls, row: dict, evidence: dict) -> "ManualDecision":
        """I10 confirmed memory row + immutable read_evidence receipt."""
        if (
            row.get("memory_version") != 2
            or row.get("observation_id") != _identity(evidence)
            or row.get("basis") != "operator_observation"
            or row.get("status") not in ("recent", "confirmed", "conflict")
        ):
            raise ValueError("manual_memory_binding_mismatch")
        frame = FrameRef.model_validate(evidence.get("frame_ref"))
        if (
            row.get("source_id") != frame.source_id
            or row.get("captured_ms") != frame.captured_ms
        ):
            raise ValueError("manual_memory_frame_mismatch")
        ref = ObservationRef(
            observation_id=row["observation_id"],
            capture_sha256=frame.sha256,
            source_id=frame.source_id,
            device_id=frame.device_id,
            session_id=frame.session_id,
            capture_clock_id=_identity(ObservationBuffer._stream(frame)),
            sequence=frame.sequence,
            captured_ms=frame.captured_ms,
        )
        if row["status"] == "conflict" or row.get("room_conflict"):
            return cls(ref=ref, status="conflict")
        return cls(
            ref=ref,
            status="confirmed",
            object_id=row["object_id"],
            catalog_revision=row["confirmation_catalog_revision"],
            confirmation_id=row["confirmation_id"],
        )


class ShadowSuggestion(Contract):
    ref: ObservationRef
    status: Literal["proposed", "abstained"]
    object_id: Identifier | None = None
    catalog_revision: Revision | None = None
    reason: Identifier
    # Binding the evaluated inputs prevents a new map/calibration/model from
    # inheriting an old qualification.
    scope: ShadowScope
    observed_ms: Millis
    geometry_status: Literal["qualified", "unknown", "conflict"] = "unknown"

    @model_validator(mode="after")
    def check_decision(self):
        if (
            self.status == "proposed"
            and (self.object_id is None or self.catalog_revision is None)
        ) or (
            self.status == "abstained"
            and (self.object_id is not None or self.catalog_revision is not None)
        ):
            raise ValueError("suggestion_decision_binding_mismatch")
        return self


class ShadowApproval(Contract):
    """Trusted configuration only. A request can never supply an approval."""

    scope: ShadowScope
    m09: Literal["GO"]
    f1: Literal[True]
    w1: Literal[True]
    f2: Literal[True]
    operator_approved: Literal[True]

    @model_validator(mode="after")
    def check_devices(self):
        if any(binding.device_id is None for binding in self.scope.pair):
            raise ValueError("qualified_device_scope_required")
        return self


class ShadowRequest(Contract):
    mode: Mode = "off"
    scope: ShadowScope
    manual: ManualDecision
    suggestion: ShadowSuggestion | None = None
    as_of_ms: Millis
    capture_clock_id: Identifier


class ShadowResult(Contract):
    schema_version: Literal[1] = 1
    kind: Literal["shadow_comparison"] = "shadow_comparison"
    mode: Mode
    status: ShadowStatus
    reason: str
    scope: ShadowScope
    manual: ManualDecision
    suggestion: ShadowSuggestion | None = None
    comparison: Comparison = "unavailable"
    comparison_reason: str
    as_of_ms: Millis
    capture_clock_id: Identifier
    # A comparison is not an output for an identity association or position.
    effects: Literal["none"] = "none"


def _comparison_reason(request: ShadowRequest) -> str:
    manual, proposal = request.manual, request.suggestion
    if proposal is None:
        return "missing_suggestion"
    if manual.ref != proposal.ref:
        return "observation_mismatch"
    if request.scope != proposal.scope:
        return "scope_mismatch"
    binding = next(
        (item for item in request.scope.pair if item.source_id == manual.ref.source_id),
        None,
    )
    if binding is None:
        return "source_outside_pair"
    if binding.device_id is not None and manual.ref.device_id != binding.device_id:
        return "device_outside_pair"
    if request.mode == "shadow" and proposal.geometry_status != "qualified":
        return "geometry_not_qualified"
    if manual.ref.capture_clock_id != request.capture_clock_id:
        return "clock_mismatch"
    if not manual.ref.captured_ms <= proposal.observed_ms <= request.as_of_ms:
        return "noncausal_suggestion"
    if request.as_of_ms - manual.ref.captured_ms > request.scope.max_age_ms:
        return "stale_observation"
    if manual.status in ("revoked", "conflict"):
        return "manual_" + manual.status
    return "comparable"


class _ResultFields(TypedDict):
    mode: Mode
    status: ShadowStatus
    reason: str
    scope: ShadowScope
    manual: ManualDecision
    as_of_ms: float
    capture_clock_id: str


def compare_shadow(
    request: ShadowRequest, approval: ShadowApproval | None = None
) -> ShadowResult:
    """Compare the two submitted paths without selecting an effective ID."""
    status: ShadowStatus
    if request.mode == "off":
        status, reason = "disabled", "disabled_by_default"
    elif approval is None:
        status, reason = "blocked", "m09_go_required"
    elif approval.scope != request.scope:
        status, reason = "blocked", "approval_scope_mismatch"
    elif request.mode == "replay":
        status, reason = "blocked", "diagnostic_replay_only"
    else:
        status, reason = "active", "qualified_shadow"
    fields: _ResultFields = {
        "mode": request.mode,
        "status": status,
        "reason": reason,
        "scope": request.scope,
        "manual": request.manual,
        "as_of_ms": request.as_of_ms,
        "capture_clock_id": request.capture_clock_id,
    }
    # BLOCKED shadow cannot expose a proposed identity. Explicit offline replay
    # can show a diagnostic comparison while remaining BLOCKED.
    if request.mode == "off" or (request.mode == "shadow" and status == "blocked"):
        return ShadowResult(**fields, comparison_reason=reason)
    issue = _comparison_reason(request)
    if issue != "comparable":
        fields["status"] = "blocked"
        fields["reason"] = reason if status == "blocked" else issue
        return ShadowResult(**fields, comparison_reason=issue)
    manual, proposal = request.manual, request.suggestion
    assert proposal is not None
    comparison: Comparison
    if manual.object_id is None and proposal.object_id is None:
        comparison = "both_unresolved"
    elif manual.object_id is None:
        comparison = "suggestion_only"
    elif proposal.object_id is None:
        comparison = "manual_only"
    elif manual.object_id != proposal.object_id:
        comparison = "different"
    elif manual.catalog_revision != proposal.catalog_revision:
        comparison = "revision_mismatch"
    else:
        comparison = "agreement"
    return ShadowResult(
        **fields,
        suggestion=proposal,
        comparison=comparison,
        comparison_reason=issue,
    )
