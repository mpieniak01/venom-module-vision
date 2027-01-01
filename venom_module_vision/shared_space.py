"""Immutable registrations and shared horizontal reference revisions.

Control coordinates use right/forward metres for qualified frames and native
column/row cells for H40 diagnostic fits. A planar fit cannot establish a
shared vertical datum. Source documents and their geometric layers stay intact.
"""

from collections.abc import Sequence
from hashlib import sha256
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import Field, TypeAdapter, ValidationError, model_validator

from .map_catalog import CatalogError, MapCatalog, MapRef, _read, _write
from .sources import MAX_SKEW_MS, Contract
from .spatial_capture import CaptureEvidence
from .spatial_map import (
    Coordinate,
    Digest,
    Identifier,
    MapDocument,
    Millis,
    canonical_json,
)
from .spatial_observation import MIN_COVERAGE, MIN_SAMPLES, Observation
from .spatial_registration import (
    PlanarRegistration,
    RegistrationRequest,
    register_catalogued,
)

MAX_REQUEST_BYTES = 256 * 1024
MAX_RECORD_BYTES = 2 * MAX_REQUEST_BYTES
MAX_MEMBERS = 32
_id = TypeAdapter(Identifier)
_digest = TypeAdapter(Digest)

HorizontalBasis = Literal["right_forward_up", "right_up_back", "column_row", "unknown"]


def _hash(value: Contract) -> str:
    return sha256(canonical_json(value.model_dump(mode="json"))).hexdigest()


def horizontal_basis(document: MapDocument) -> HorizontalBasis:
    frame = document.frame
    if frame.unit == "cell" and frame.axes == ["column", "row", "plane_normal"]:
        return "column_row"
    if frame.unit == "m" and frame.handedness == "right":
        if frame.axes == ["right", "forward", "up"]:
            return "right_forward_up"
        if frame.axes == ["right", "up", "back"]:
            return "right_up_back"
    return "unknown"


def horizontal_xy(
    point: tuple[Coordinate, Coordinate, Coordinate], basis: HorizontalBasis
):
    if basis in ("right_forward_up", "column_row"):
        return point[0], point[1]
    if basis == "right_up_back":
        return point[0], -point[2]
    raise ValueError("unknown_horizontal_basis")


class SpaceError(ValueError):
    """Stable public code without private paths or supplied observations."""


class HorizontalQualification(Contract):
    # External measurement bound applies only to the explicitly inspected region.
    minimum_xy_m: tuple[Coordinate, Coordinate]
    maximum_xy_m: tuple[Coordinate, Coordinate]
    error_bound_m: float = Field(gt=0, le=10)

    @model_validator(mode="after")
    def check_bounds(self):
        if any(
            a >= b for a, b in zip(self.minimum_xy_m, self.maximum_xy_m, strict=True)
        ):
            raise ValueError("invalid_qualification_bounds")
        return self


class RegistrationSubmission(Contract):
    schema_version: Literal[1] = 1
    building_id: Identifier
    level_id: Identifier
    origin: Literal["fixture", "measured"]
    # External control/scope measurement bundle; identifier, never a path.
    evidence_sha256: Digest
    registration: RegistrationRequest
    qualification: HorizontalQualification | None = None


class RegistrationRecord(Contract):
    submission: RegistrationSubmission
    result: PlanarRegistration
    source_basis: HorizontalBasis
    target_basis: HorizontalBasis
    status: Literal["registered", "pending", "invalid"]
    reason: Literal[
        "metric_controls",
        "solver_pending",
        "solver_invalid",
        "scope_unverified",
        "horizontal_basis_unverified",
        "fixture_only",
        "registration_error_unverified",
    ]

    def reference(self) -> str:
        return _hash(self)


class RegistrationEnvelope(Contract):
    registration_id: Digest
    sha256: Digest
    record: RegistrationRecord


class SpaceRequest(Contract):
    schema_version: Literal[1] = 1
    space_id: Identifier
    revision: Identifier
    previous_revision: Identifier | None = None
    created_ms: Millis
    building_id: Identifier
    level_id: Identifier
    target: MapRef
    registrations: tuple[Digest, ...] = Field(max_length=MAX_MEMBERS)

    @model_validator(mode="after")
    def check_references(self):
        if self.previous_revision == self.revision:
            raise ValueError("self_referencing_space_revision")
        if len(set(self.registrations)) != len(self.registrations):
            raise ValueError("duplicate_registrations")
        return self


class SpaceMember(Contract):
    reference: MapRef
    frame_id: Identifier
    basis: HorizontalBasis
    layer_count: int
    registration_id: Digest | None = None
    registration_sha256: Digest | None = None
    status: Literal["reference", "registered", "pending", "invalid"]
    reason: str
    vertical_reference: Literal["native"] = "native"


class SpaceRecord(Contract):
    request: SpaceRequest
    target_basis: HorizontalBasis
    status: Literal["qualified", "pending"]
    members: tuple[SpaceMember, ...]


class SpaceEnvelope(Contract):
    sha256: Digest
    record: SpaceRecord


class SharedObservation(Contract):
    space_id: Identifier
    space_revision: Identifier
    space_sha256: Digest
    source_map: MapRef
    observation_sha256: Digest
    capture: CaptureEvidence | None = None
    building_id: Identifier | None = None
    level_id: Identifier | None = None
    source_frame_id: Identifier | None = None
    status: Literal["qualified", "unknown"]
    reason: str
    minimum_xy_m: tuple[float, float] | None = None
    maximum_xy_m: tuple[float, float] | None = None
    position_error_bound_m: float | None = None
    registration_sha256: Digest | None = None


def _scope(document: MapDocument, building: str, level: str) -> bool:
    if document.building not in (None, building) or document.level not in (None, level):
        raise SpaceError("space_scope_mismatch")
    return document.building == building and document.level == level


def _inside_bounds(
    points: np.ndarray, low: Sequence[float], high: Sequence[float]
) -> bool:
    return bool(
        np.all(points >= np.asarray(low)) and np.all(points <= np.asarray(high))
    )


def _qualified_area(
    submission: RegistrationSubmission, result: PlanarRegistration
) -> bool:
    qualification = submission.qualification
    if qualification is None or result.fit is None or result.check is None:
        return False
    if qualification.error_bound_m < max(result.fit.max_m, result.check.max_m):
        return False
    # The declared area must be enclosed by the FIT controls. Independent CHECK
    # points must lie in it; the external evidence supplies the error allowance.
    from cv2 import convexHull, pointPolygonTest

    fit = np.asarray([control.source_xy for control in submission.registration.fit])
    # Normalize before converting to the backend geometry's float32 format.
    center = fit.mean(axis=0)
    scale = np.max(np.abs(fit - center))
    if scale <= 0:
        return False
    hull = convexHull(((fit - center) / scale).astype(np.float32))
    low, high = qualification.minimum_xy_m, qualification.maximum_xy_m
    # Keep a small margin around the hull to avoid float32 boundary ambiguity.
    corners = [
        tuple((np.asarray((x, y)) - center) / scale)
        for x in (low[0], high[0])
        for y in (low[1], high[1])
    ]
    if not all(pointPolygonTest(hull, point, True) > 1e-6 for point in corners):
        return False
    check = np.asarray([control.source_xy for control in submission.registration.check])
    return _inside_bounds(check, low, high)


def _reference(basis) -> MapRef:
    return MapRef(map_id=basis.map_id, revision=basis.revision, sha256=basis.sha256)


class SharedSpaceCatalog:
    """Storage namespace scoped to the existing MapCatalog, with exclusive writes."""

    def __init__(self, maps: MapCatalog):
        self.maps = maps
        self.root = maps.root / "shared-spaces"

    def _record_path(self, *parts: str) -> Path:
        path = self.root.joinpath(*parts)
        if not path.resolve().is_relative_to(self.maps.root):
            raise SpaceError("invalid_space_reference")
        return path

    def _registration_path(self, registration_id: str) -> Path:
        try:
            _digest.validate_python(registration_id)
        except ValidationError:
            raise SpaceError("invalid_registration_reference") from None
        return self._record_path("registrations", f"{registration_id}.json")

    def _space_path(self, space_id: str, revision: str) -> Path:
        try:
            _id.validate_python(space_id)
            _id.validate_python(revision)
        except ValidationError:
            raise SpaceError("invalid_space_reference") from None
        return self._record_path("revisions", space_id, f"{revision}.json")

    def _map(self, ref: MapRef) -> MapDocument:
        record = self.maps.get(ref.map_id, ref.revision)
        if record.reference() != ref:
            raise SpaceError("space_map_reference_mismatch")
        return record.document

    def store_registration(
        self, submission: RegistrationSubmission
    ) -> RegistrationEnvelope:
        submission = RegistrationSubmission.model_validate_json(
            submission.model_dump_json()
        )
        source = self._map(_reference(submission.registration.source))
        target = self._map(_reference(submission.registration.target))
        scoped = _scope(source, submission.building_id, submission.level_id)
        scoped &= _scope(target, submission.building_id, submission.level_id)
        result = register_catalogued(submission.registration, self.maps)
        source_basis = horizontal_basis(source)
        target_basis = horizontal_basis(target)
        if result.status == "invalid":
            status, reason = "invalid", "solver_invalid"
        elif result.status == "pending":
            status, reason = "pending", "solver_pending"
        elif not scoped:
            status, reason = "pending", "scope_unverified"
        elif source_basis == "unknown" or target_basis == "unknown":
            status, reason = "pending", "horizontal_basis_unverified"
        elif submission.origin == "fixture":
            status, reason = "pending", "fixture_only"
        elif not _qualified_area(submission, result):
            status, reason = "pending", "registration_error_unverified"
        else:
            status, reason = "registered", "metric_controls"
        record = RegistrationRecord(
            submission=submission,
            result=result,
            source_basis=source_basis,
            target_basis=target_basis,
            status=status,
            reason=reason,
        )
        envelope = RegistrationEnvelope(
            registration_id=_hash(submission), sha256=record.reference(), record=record
        )
        try:
            _write(
                self._registration_path(envelope.registration_id),
                canonical_json(envelope.model_dump(mode="json")),
                replace=False,
            )
        except FileExistsError:
            existing = self.registration(envelope.registration_id)
            if existing.record.submission != submission:
                raise SpaceError("registration_conflict") from None
            return existing
        return envelope

    def registration(self, registration_id: str) -> RegistrationEnvelope:
        try:
            data = _read(self._registration_path(registration_id), MAX_RECORD_BYTES)
        except CatalogError as exc:
            code = (
                "registration_not_found"
                if str(exc) == "map_not_found"
                else "space_storage_corrupt"
            )
            raise SpaceError(code) from None
        try:
            envelope = RegistrationEnvelope.model_validate_json(data)
            record = envelope.record
            if (
                envelope.registration_id != registration_id
                or _hash(record.submission) != registration_id
                or record.reference() != envelope.sha256
            ):
                raise ValueError("digest")
        except ValueError:
            raise SpaceError("space_storage_corrupt") from None
        for basis in (
            record.submission.registration.source,
            record.submission.registration.target,
        ):
            self._map(_reference(basis))
        return envelope

    def registrations(self) -> list[RegistrationEnvelope]:
        return [
            self.registration(path.stem)
            for path in sorted(self._record_path("registrations").glob("*.json"))
        ]

    def _assemble(self, request: SpaceRequest) -> SpaceRecord:
        target = self._map(request.target)
        target_basis = horizontal_basis(target)
        if (
            target.status != "validated"
            or target_basis not in ("right_forward_up", "right_up_back")
            or not _scope(target, request.building_id, request.level_id)
        ):
            raise SpaceError("space_reference_unqualified")
        members = [
            SpaceMember(
                reference=request.target,
                frame_id=target.frame.id,
                basis=target_basis,
                layer_count=len(target.layers),
                status="reference",
                reason="metric_reference",
            )
        ]
        map_ids = {request.target.map_id}
        for registration_id in request.registrations:
            registration = self.registration(registration_id)
            record = registration.record
            submission = record.submission
            if (submission.building_id, submission.level_id) != (
                request.building_id,
                request.level_id,
            ):
                raise SpaceError("space_scope_mismatch")
            if _reference(submission.registration.target) != request.target:
                raise SpaceError("space_target_reference_mismatch")
            reference = _reference(submission.registration.source)
            if reference.map_id in map_ids:
                raise SpaceError("duplicate_space_source")
            map_ids.add(reference.map_id)
            source = self._map(reference)
            members.append(
                SpaceMember(
                    reference=reference,
                    frame_id=source.frame.id,
                    basis=record.source_basis,
                    layer_count=len(source.layers),
                    registration_id=registration_id,
                    registration_sha256=registration.sha256,
                    status=record.status,
                    reason=record.reason,
                )
            )
        return SpaceRecord(
            request=request,
            target_basis=target_basis,
            status="qualified"
            if all(m.status in ("reference", "registered") for m in members)
            else "pending",
            members=tuple(members),
        )

    def store_space(self, request: SpaceRequest) -> SpaceEnvelope:
        request = SpaceRequest.model_validate_json(request.model_dump_json())
        if request.previous_revision is not None:
            previous = self.space(
                request.space_id, request.previous_revision
            ).record.request
            if (previous.building_id, previous.level_id) != (
                request.building_id,
                request.level_id,
            ):
                raise SpaceError("space_scope_mismatch")
        record = self._assemble(request)
        envelope = SpaceEnvelope(sha256=_hash(record), record=record)
        try:
            _write(
                self._space_path(request.space_id, request.revision),
                canonical_json(envelope.model_dump(mode="json")),
                replace=False,
            )
        except FileExistsError:
            existing = self.space(request.space_id, request.revision)
            if existing != envelope:
                raise SpaceError("space_revision_conflict") from None
            return existing
        return envelope

    def space(self, space_id: str, revision: str) -> SpaceEnvelope:
        try:
            data = _read(self._space_path(space_id, revision), MAX_RECORD_BYTES)
        except CatalogError as exc:
            code = (
                "space_not_found"
                if str(exc) == "map_not_found"
                else "space_storage_corrupt"
            )
            raise SpaceError(code) from None
        try:
            envelope = SpaceEnvelope.model_validate_json(data)
            record = envelope.record
            if (
                record.request.space_id != space_id
                or record.request.revision != revision
                or _hash(record) != envelope.sha256
                or self._assemble(record.request) != record
            ):
                raise ValueError("digest")
        except (CatalogError, ValueError):
            raise SpaceError("space_storage_corrupt") from None
        return envelope

    def spaces(self) -> list[SpaceEnvelope]:
        return [
            self.space(path.parent.name, path.stem)
            for path in sorted(self._record_path("revisions").glob("*/*.json"))
        ]

    def project_observation(
        self, observation: Observation, space_id: str, revision: str, space_sha256: str
    ) -> SharedObservation:
        """Map M07 visible bounds into shared horizontal coordinates only.

        This consumes an observation already produced by M07; it does not
        certify submitted detections or associate object identities.
        """
        observation = Observation.model_validate_json(observation.model_dump_json())
        envelope = self.space(space_id, revision)
        if envelope.sha256 != space_sha256:
            raise SpaceError("space_revision_digest_mismatch")
        reference = MapRef(
            map_id=observation.map_id,
            revision=observation.map_revision,
            sha256=observation.map_sha256,
        )
        common = {
            "space_id": space_id,
            "space_revision": revision,
            "space_sha256": space_sha256,
            "source_map": reference,
            "observation_sha256": observation.digest(),
            "capture": observation.capture,
            "source_frame_id": observation.frame_id,
            "building_id": envelope.record.request.building_id,
            "level_id": envelope.record.request.level_id,
        }
        member = next(
            (m for m in envelope.record.members if m.reference == reference), None
        )
        if member is None or member.frame_id != observation.frame_id:
            return SharedObservation(
                **common, status="unknown", reason="observation_map_binding_mismatch"
            )
        if observation.origin != "measured":
            return SharedObservation(**common, status="unknown", reason="fixture_only")
        if (
            observation.status != "qualified"
            or observation.region is None
            or observation.depth_ms is None
            or observation.rgb_sha256 is None
            or observation.depth_sha256 is None
            or observation.valid_depth_pixels < MIN_SAMPLES
            or observation.foreground_pixels < observation.valid_depth_pixels
            or observation.valid_depth_pixels
            < observation.foreground_pixels * MIN_COVERAGE
        ):
            return SharedObservation(
                **common, status="unknown", reason="observation_not_qualified"
            )
        times = [observation.captured_ms, observation.depth_ms, observation.pose_ms]
        if observation.capture:
            times.extend(i.captured_ms for i in observation.capture.images)
        if max(times) - min(times) > MAX_SKEW_MS:
            return SharedObservation(
                **common, status="unknown", reason="pose_timestamp_mismatch"
            )
        if member.status not in ("reference", "registered"):
            return SharedObservation(
                **common, status="unknown", reason="registration_not_qualified"
            )
        region = observation.region
        low, high = region.minimum_m, region.maximum_m
        if any(
            not a <= middle <= b
            for a, middle, b in zip(low, region.median_m, high, strict=True)
        ):
            return SharedObservation(
                **common, status="unknown", reason="invalid_observation_region"
            )
        # AABB corners in the appropriate horizontal basis. The original
        # vertical extent remains in the source Observation.
        corners = np.asarray(
            [
                horizontal_xy((x, y, z), member.basis)
                for x in (low[0], high[0])
                for y in (low[1], high[1])
                for z in (low[2], high[2])
            ]
        )
        error = region.position_error_bound_m
        if member.registration_id is not None:
            record = self.registration(member.registration_id).record
            result = record.result
            qualification = record.submission.qualification
            if (
                result.rotation is None
                or result.translation_m is None
                or result.scale != 1
                or qualification is None
            ):
                return SharedObservation(
                    **common, status="unknown", reason="registration_not_qualified"
                )
            low = np.asarray(qualification.minimum_xy_m) + error
            high = np.asarray(qualification.maximum_xy_m) - error
            if not _inside_bounds(corners, low, high):
                return SharedObservation(
                    **common, status="unknown", reason="outside_registration_coverage"
                )
            corners = corners @ np.asarray(result.rotation).T + np.asarray(
                result.translation_m
            )
            error += qualification.error_bound_m
        return SharedObservation(
            **common,
            status="qualified",
            reason="horizontal_projection",
            minimum_xy_m=tuple(map(float, corners.min(axis=0))),
            maximum_xy_m=tuple(map(float, corners.max(axis=0))),
            position_error_bound_m=error,
            registration_sha256=member.registration_sha256,
        )
