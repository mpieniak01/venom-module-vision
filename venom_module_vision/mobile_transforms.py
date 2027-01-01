"""Read-only qualification of independently reviewed mobile frame transforms.

Registration is recomputed from separate fit and check controls. The local
catalogue is a trust boundary maintained by an offline qualification process.
An observation or a candidate cannot publish or activate a transform here.
"""

from hashlib import sha256
from math import isfinite
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from .map_catalog import CatalogError, MapCatalog, MapRef
from .sources import Contract, Millis
from .spatial_map import Digest, Identifier, canonical_json
from .spatial_registration import (
    MAX_CONTROLS,
    Control,
    MapBasis,
    PlanarRegistration,
    RegistrationRequest,
    register_planar,
)

_MAX_RECORD_BYTES = 1024 * 1024
TransformStatus = Literal[
    "qualified",
    "synthetic",
    "pending",
    "invalidated",
    "stale",
    "expired",
    "missing",
    "mismatch",
    "unavailable",
]


class TransformRef(Contract):
    transform_id: Identifier
    revision: Identifier
    sha256: Digest
    source_frame_id: Identifier
    target_frame_id: Identifier


class MobileControl(Control):
    evidence_sha256: Digest


class MobileTransformRequest(Contract):
    version: Literal[1] = 1
    transform_id: Identifier
    revision: Identifier
    previous: TransformRef | None = None
    source_id: Literal["rider", "loona"]
    session_sha256: Digest
    source_frame_id: Identifier
    source_basis_sha256: Digest | None = None
    target_map: MapRef
    target_frame_id: Identifier
    capture_clock_id: Identifier
    valid_from_ms: Millis
    valid_until_ms: Millis
    basis: Literal["synthetic", "measured"]
    qualification_sha256: Digest | None = None
    fit: tuple[MobileControl, ...] = Field(min_length=4, max_length=MAX_CONTROLS)
    check: tuple[MobileControl, ...] = Field(min_length=3, max_length=MAX_CONTROLS)
    max_fit_error_m: float = Field(gt=0, le=10)
    max_check_error_m: float = Field(gt=0, le=10)

    @model_validator(mode="after")
    def validate_scope(self):
        if self.valid_from_ms >= self.valid_until_ms:
            raise ValueError("invalid_transform_validity_window")
        if self.source_frame_id == self.target_frame_id:
            raise ValueError("distinct_transform_frames_required")
        if self.previous is not None and (
            self.previous.transform_id != self.transform_id
            or self.previous.revision == self.revision
        ):
            raise ValueError("invalid_previous_transform_reference")
        if {control.evidence_sha256 for control in self.fit} & {
            control.evidence_sha256 for control in self.check
        }:
            raise ValueError("independent_control_evidence_required")
        return self


class MobileTransformRecord(Contract):
    request: MobileTransformRequest
    registration: PlanarRegistration

    def digest(self) -> str:
        return sha256(canonical_json(self.model_dump(mode="json"))).hexdigest()

    def control_digest(self) -> str:
        request = self.request.model_dump(mode="json")
        return sha256(
            canonical_json(
                {
                    key: request[key]
                    for key in ("fit", "check", "max_fit_error_m", "max_check_error_m")
                }
            )
        ).hexdigest()

    def reference(self) -> TransformRef:
        return TransformRef(
            transform_id=self.request.transform_id,
            revision=self.request.revision,
            sha256=self.digest(),
            source_frame_id=self.request.source_frame_id,
            target_frame_id=self.request.target_frame_id,
        )

    def encoded(self) -> bytes:
        return canonical_json(
            {"sha256": self.digest(), "record": self.model_dump(mode="json")}
        )


class _Envelope(Contract):
    sha256: Digest
    record: MobileTransformRecord


class TransformHead(Contract):
    reference: TransformRef
    status: Literal["active", "invalidated"]


class TransformAssessment(Contract):
    status: TransformStatus
    reason: str
    record: MobileTransformRecord | None = None


def make_transform_record(
    request: MobileTransformRequest, maps: MapCatalog
) -> MobileTransformRecord:
    """Compute registration against a qualified map; no data is published."""
    target = maps.get(request.target_map.map_id, request.target_map.revision)
    if (
        target.reference() != request.target_map
        or target.document.frame.id != request.target_frame_id
    ):
        raise ValueError("transform_map_reference_mismatch")
    if (
        target.document.status != "validated"
        or target.document.frame.unit != "m"
        or target.document.frame.handedness != "right"
    ):
        raise ValueError("transform_metric_target_required")
    source_basis = MapBasis(
        map_id=request.source_id,
        revision=request.session_sha256,
        frame_id=request.source_frame_id,
        sha256=request.source_basis_sha256 or request.session_sha256,
        unit="m",
        metric_verified=request.source_basis_sha256 is not None,
    )
    target_basis = MapBasis(
        map_id=request.target_map.map_id,
        revision=request.target_map.revision,
        frame_id=request.target_frame_id,
        sha256=request.target_map.sha256,
        unit="m",
        metric_verified=True,
    )
    controls = RegistrationRequest(
        version=1,
        source=source_basis,
        target=target_basis,
        fit=tuple(
            Control(point_id=c.point_id, source_xy=c.source_xy, target_xy=c.target_xy)
            for c in request.fit
        ),
        check=tuple(
            Control(point_id=c.point_id, source_xy=c.source_xy, target_xy=c.target_xy)
            for c in request.check
        ),
        max_fit_error_m=request.max_fit_error_m,
        max_check_error_m=request.max_check_error_m,
    )
    return MobileTransformRecord(
        request=request, registration=register_planar(controls)
    )


class TransformCatalog:
    def __init__(self, root: Path, maps: MapCatalog):
        self.root = root.resolve()
        self.maps = maps

    def _read(self, path: Path, limit: int) -> bytes:
        if not path.resolve().is_relative_to(self.root):
            raise ValueError("transform_path_outside_catalog")
        with path.open("rb") as stream:
            data = stream.read(limit + 1)
        if len(data) > limit:
            raise ValueError("transform_storage_too_large")
        return data

    def _version(self, reference: TransformRef) -> MobileTransformRecord:
        path = (
            self.root
            / "versions"
            / reference.transform_id
            / f"{reference.revision}.json"
        )
        envelope = _Envelope.model_validate_json(self._read(path, _MAX_RECORD_BYTES))
        record = envelope.record
        if envelope.sha256 != record.digest() or (
            record.request.transform_id,
            record.request.revision,
        ) != (reference.transform_id, reference.revision):
            raise ValueError("invalid_transform_envelope")
        return record

    def _head(self, reference: TransformRef) -> TransformHead:
        path = self.root / "heads" / f"{reference.transform_id}.json"
        head = TransformHead.model_validate_json(self._read(path, 4096))
        if head.reference.transform_id != reference.transform_id:
            raise ValueError("invalid_transform_head")
        return head

    def records_current(
        self, records: dict[TransformRef, MobileTransformRecord]
    ) -> bool:
        try:
            return all(
                self._head(ref) == TransformHead(reference=ref, status="active")
                and self._version(ref) == record
                for ref, record in records.items()
            )
        except (OSError, ValueError, RuntimeError):
            return False

    def assess(
        self,
        reference: TransformRef,
        *,
        map_ref: MapRef,
        source_id: str,
        session_sha256: str | None,
        capture_clock_id: str | None,
        captured_ms: float | None,
        uncertainty_ms: float | None,
        verified_records: dict[TransformRef, MobileTransformRecord] | None = None,
    ) -> TransformAssessment:
        try:
            record = self._version(reference)
        except FileNotFoundError:
            return TransformAssessment(
                status="missing", reason="transform_revision_missing"
            )
        except (OSError, ValueError, RuntimeError):
            return TransformAssessment(
                status="unavailable", reason="transform_storage_unavailable"
            )
        if record.reference() != reference:
            return TransformAssessment(
                status="mismatch", reason="transform_reference_mismatch"
            )

        try:
            head = self._head(reference)
        except FileNotFoundError:
            return TransformAssessment(
                status="pending", reason="transform_head_missing"
            )
        except (OSError, ValueError, RuntimeError):
            return TransformAssessment(
                status="unavailable", reason="transform_head_unavailable"
            )
        if head.reference.revision != reference.revision:
            return TransformAssessment(
                status="stale", reason="transform_revision_superseded"
            )
        if head.reference != reference:
            return TransformAssessment(
                status="mismatch", reason="transform_head_mismatch"
            )
        if head.status == "invalidated":
            return TransformAssessment(status="invalidated", reason="transform_revoked")

        request = record.request
        if request.target_map != map_ref or request.source_id != source_id:
            return TransformAssessment(
                status="mismatch", reason="transform_scope_mismatch"
            )
        if session_sha256 is None:
            return TransformAssessment(
                status="pending", reason="transform_session_missing"
            )
        if request.session_sha256 != session_sha256:
            return TransformAssessment(
                status="mismatch", reason="transform_session_mismatch"
            )
        if capture_clock_id is None or captured_ms is None or uncertainty_ms is None:
            return TransformAssessment(
                status="pending", reason="transform_capture_missing"
            )
        if request.capture_clock_id != capture_clock_id:
            return TransformAssessment(
                status="mismatch", reason="transform_clock_mismatch"
            )
        if (
            not isfinite(captured_ms)
            or not isfinite(uncertainty_ms)
            or captured_ms < 0
            or uncertainty_ms < 0
            or captured_ms - uncertainty_ms < request.valid_from_ms
            or captured_ms + uncertainty_ms > request.valid_until_ms
        ):
            return TransformAssessment(
                status="expired", reason="transform_validity_window_exceeded"
            )
        try:
            if request.previous is not None:
                previous = self._version(request.previous)
                if (
                    previous.reference() != request.previous
                    or previous.request.source_id != source_id
                ):
                    return TransformAssessment(
                        status="mismatch", reason="previous_transform_mismatch"
                    )
            verified = (
                verified_records.get(reference)
                if verified_records is not None
                else None
            )
            if verified is None:
                active = self.maps.active()
                if active is None or active.reference() != map_ref:
                    return TransformAssessment(
                        status="stale", reason="transform_map_no_longer_active"
                    )
                verified = make_transform_record(request, self.maps)
                if verified_records is not None and verified == record:
                    verified_records[reference] = verified
        except FileNotFoundError:
            return TransformAssessment(
                status="unavailable", reason="previous_transform_missing"
            )
        except (CatalogError, OSError, ValueError, RuntimeError):
            return TransformAssessment(
                status="unavailable", reason="transform_revalidation_failed"
            )
        if verified != record:
            return TransformAssessment(
                status="unavailable", reason="transform_registration_mismatch"
            )
        if record.registration.status == "invalid":
            return TransformAssessment(
                status="invalidated", reason=record.registration.reason
            )
        if (
            record.registration.status != "validated"
            or request.source_basis_sha256 is None
            or request.qualification_sha256 is None
        ):
            return TransformAssessment(
                status="pending", reason="independent_qualification_missing"
            )
        if request.basis == "synthetic":
            return TransformAssessment(
                status="synthetic", reason="synthetic_control_validation", record=record
            )
        return TransformAssessment(
            status="qualified", reason="independent_metric_controls", record=record
        )
