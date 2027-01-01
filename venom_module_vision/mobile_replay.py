"""Historical mobile evidence and fail-closed relocalization diagnostics.

Every input row is submitted archival metadata. Only an exact stored image
and current calibration profile can establish a local plane projection.
Receipt/publication clocks never certify the time of an exposure.
"""

from datetime import datetime, timedelta
from hashlib import sha256
from typing import Annotated, Literal

from pydantic import Field, model_validator

from .map_catalog import CatalogError, MapCatalog, MapRef
from .mobile_transforms import TransformCatalog, TransformRef, TransformStatus
from .room_calibration import RoomCalibrationStore, _array, _image_bytes
from .room_calibration_consumers import (
    PlaneProjection,
    current_profile,
    project_measured_plane,
)
from .sources import Contract, Millis
from .spatial_map import Coordinate, Digest, Identifier, Label

Yaw = Annotated[float, Field(ge=-360, le=360)]
ErrorBound = Annotated[float, Field(gt=0, le=1_000_000)]
Availability = Literal["reported", "missing", "unknown"]
MapStatus = Literal[
    "not_checked",
    "missing",
    "unavailable",
    "mismatch",
    "pending",
    "invalid",
    "nonmetric",
    "inactive",
    "active_metric",
]
ProjectionStatus = Literal["not_requested", "unavailable", "local"]
TelemetryTransition = Literal["unknown", "lost", "resumed", "unchanged"]


class LocalPose(Contract):
    coordinate_frame: Identifier
    x_m: Coordinate
    y_m: Coordinate
    yaw_deg: Yaw | None = None


class RelocalizationCandidate(Contract):
    """Versioned proposal; supplied controls and bounds are not endorsements."""

    map: MapRef
    transform: TransformRef
    method: Literal["visual", "odometry", "hybrid"]
    position_m: tuple[Coordinate, Coordinate, Coordinate]
    yaw_deg: Yaw | None = None
    position_error_bound_m: ErrorBound | None = None
    control_sha256: Digest | None = None


class MobileObservation(Contract):
    source_id: Literal["rider", "loona"]
    evidence_kind: Literal["camera", "imu", "executor", "status"] = "camera"
    evidence_sha256: Digest
    record_ref: Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.:/-]{0,159}$")]
    image_sha256: Digest | None = None
    capture_clock_id: Identifier | None = None
    captured_ms: Millis | None = None
    uncertainty_ms: Millis | None = None
    timestamp_basis: Literal["capture", "presentation", "unknown"] = "unknown"
    received_ms: Millis | None = None
    receipt_clock_id: Identifier | None = None
    source_observed_ms: Millis | None = None
    source_observed_clock_id: Identifier | None = None
    received_utc: Annotated[str, Field(min_length=20, max_length=40)] | None = None
    publication_age_ms: Millis | None = None
    publication_clock_id: Identifier | None = None
    published_ms: Millis | None = None
    transport_session_sha256: Digest | None = None
    telemetry_available: bool | None = None
    odometry_available: bool | None = None
    drive_state: Label | None = None
    head_tilt_deg: float | None = Field(default=None, ge=-180, le=180)
    local_pose: LocalPose | None = None
    zone_hint: Label | None = None
    projection: PlaneProjection | None = None
    candidate: RelocalizationCandidate | None = None

    @model_validator(mode="after")
    def validate_clocks(self):
        if any(part in {".", ".."} for part in self.record_ref.split("/")) or (
            self.record_ref[1:3] == ":/"
        ):
            raise ValueError("relative_archive_record_required")
        for timestamp, clock in (
            (self.captured_ms, self.capture_clock_id),
            (self.received_ms, self.receipt_clock_id),
            (self.source_observed_ms, self.source_observed_clock_id),
            (self.published_ms, self.publication_clock_id),
        ):
            if (timestamp is None) != (clock is None):
                raise ValueError("timestamp_clock_pair_required")
        if self.captured_ms is None and (
            self.uncertainty_ms is not None or self.timestamp_basis != "unknown"
        ):
            raise ValueError("capture_timestamp_required")
        if self.evidence_kind != "camera" and self.captured_ms is not None:
            raise ValueError("noncamera_capture_timestamp")
        if self.received_utc is not None:
            try:
                received = datetime.fromisoformat(self.received_utc)
                if received.utcoffset() != timedelta(0):
                    raise ValueError
            except ValueError:
                raise ValueError("utc_receipt_required") from None
        return self


class ReplayClock(Contract):
    clock_id: Identifier
    now_ms: Millis
    max_age_ms: float = Field(default=250, gt=0, le=1_000_000_000)


class MobileReplayRequest(Contract):
    schema_version: Literal[1] = 1
    observations: list[MobileObservation] = Field(min_length=1, max_length=128)
    as_of: ReplayClock | None = None

    @model_validator(mode="after")
    def validate_batch(self):
        keys = {
            (row.source_id, row.evidence_sha256, row.record_ref)
            for row in self.observations
        }
        if len(keys) != len(self.observations):
            raise ValueError("duplicate_archive_record")
        if (
            sum(
                row.projection is not None or row.candidate is not None
                for row in self.observations
            )
            > 8
        ):
            raise ValueError("too_many_enriched_records")
        return self


class TimeEvaluation(Contract):
    status: Literal[
        "missing_timestamp",
        "evaluation_clock_missing",
        "clock_mismatch",
        "timestamp_not_exposure",
        "uncertainty_unknown",
        "future_or_uncertain",
        "stale_or_uncertain",
        "within_replay_window",
    ]
    nominal_age_ms: float | None = None


def _time_evaluation(
    timestamp: float | None,
    clock_id: str | None,
    as_of: ReplayClock | None,
    *,
    timestamp_admissible: bool = True,
    uncertainty: float | None = 0,
) -> TimeEvaluation:
    if timestamp is None:
        return TimeEvaluation(status="missing_timestamp")
    if as_of is None:
        return TimeEvaluation(status="evaluation_clock_missing")
    if clock_id != as_of.clock_id:
        return TimeEvaluation(status="clock_mismatch")
    if not timestamp_admissible:
        return TimeEvaluation(status="timestamp_not_exposure")
    age = as_of.now_ms - timestamp
    if uncertainty is None:
        return TimeEvaluation(status="uncertainty_unknown", nominal_age_ms=age)
    if age < uncertainty:
        return TimeEvaluation(status="future_or_uncertain", nominal_age_ms=age)
    if age + uncertainty > as_of.max_age_ms:
        return TimeEvaluation(status="stale_or_uncertain", nominal_age_ms=age)
    return TimeEvaluation(status="within_replay_window", nominal_age_ms=age)


class RelocalizationReview(Contract):
    status: Literal["not_requested", "rejected"] = "not_requested"
    reasons: tuple[str, ...] = ()
    map_status: MapStatus = "not_checked"
    transform_status: TransformStatus | Literal["not_checked"] = "not_checked"
    transform_reason: str | None = None


def _candidate_map_status(
    candidate: RelocalizationCandidate, maps: MapCatalog
) -> MapStatus:
    ref = candidate.map
    try:
        record = maps.get(ref.map_id, ref.revision)
        document = record.document
        if (
            record.reference() != ref
            or candidate.transform.target_frame_id != document.frame.id
        ):
            return "mismatch"
        if document.status != "validated":
            return document.status
        if document.frame.unit != "m" or document.frame.handedness != "right":
            return "nonmetric"
        active = maps.active()
        if active is None or active.reference() != ref:
            return "inactive"
    except CatalogError as exc:
        return "missing" if str(exc) == "map_not_found" else "unavailable"
    except OSError:
        return "unavailable"
    return "active_metric"


def _review_relocalization(
    row: MobileObservation,
    capture: TimeEvaluation,
    maps: MapCatalog,
    transforms: TransformCatalog,
) -> RelocalizationReview:
    candidate = row.candidate
    if candidate is None:
        return RelocalizationReview()
    map_status = _candidate_map_status(candidate, maps)
    assessment = transforms.assess(
        candidate.transform,
        map_ref=candidate.map,
        source_id=row.source_id,
        session_sha256=row.transport_session_sha256,
        capture_clock_id=row.capture_clock_id,
        captured_ms=row.captured_ms if row.timestamp_basis == "capture" else None,
        uncertainty_ms=row.uncertainty_ms,
    )
    # Even a qualified transform authenticates neither a submitted observation
    # nor its candidate pose or uncertainty. Replay remains diagnostic only.
    reasons = [
        "independent_mobile_transform_review_only"
        if assessment.status == "qualified"
        else "independent_mobile_transform_unavailable"
    ]
    if map_status != "active_metric":
        reasons.append(f"map_{map_status}")
    if capture.status != "within_replay_window":
        reasons.append(f"capture_{capture.status}")
    if candidate.method != "visual" and row.odometry_available is not True:
        reasons.append("odometry_unavailable")
    if row.local_pose is not None and (
        row.local_pose.coordinate_frame != candidate.transform.source_frame_id
    ):
        reasons.append("source_frame_mismatch")
    if candidate.control_sha256 is None:
        reasons.append("independent_controls_missing")
    elif (
        assessment.record is not None
        and candidate.control_sha256 != assessment.record.control_digest()
    ):
        reasons.append("independent_control_digest_mismatch")
    if candidate.position_error_bound_m is None:
        reasons.append("position_error_bound_missing")
    return RelocalizationReview(
        status="rejected",
        reasons=tuple(reasons),
        map_status=map_status,
        transform_status=assessment.status,
        transform_reason=assessment.reason,
    )


class MobileReplayRow(Contract):
    submitted: MobileObservation
    capture_time: TimeEvaluation
    receipt_time: TimeEvaluation
    source_observed_time: TimeEvaluation
    telemetry_status: Availability
    telemetry_transition: TelemetryTransition
    odometry_status: Availability
    zone_status: Literal["unknown", "hint"]
    local_pose_status: Literal["unknown", "hypothesis"]
    projection_status: ProjectionStatus
    local_projection: dict | None = None
    projection_reason: str | None = None
    relocalization: RelocalizationReview
    world_pose_available: Literal[False] = False
    fusion_allowed: Literal[False] = False


def _availability(value: bool | None) -> Availability:
    if value is None:
        return "unknown"
    return "reported" if value else "missing"


def _telemetry_transition(
    row: MobileObservation,
    prior: dict[tuple[str, ...], tuple[float, bool | None]],
) -> TelemetryTransition:
    """Detect loss in one causally ordered receipt stream, never across devices."""
    if row.received_ms is None or row.receipt_clock_id is None:
        return "unknown"
    stream = (
        row.source_id,
        row.evidence_kind,
        row.receipt_clock_id,
        row.transport_session_sha256 or row.evidence_sha256,
    )
    previous = prior.get(stream)
    if previous is not None and row.received_ms <= previous[0]:
        return "unknown"
    prior[stream] = (row.received_ms, row.telemetry_available)
    if previous is None or previous[1] is None or row.telemetry_available is None:
        return "unknown"
    if previous[1] == row.telemetry_available:
        return "unchanged"
    return "resumed" if row.telemetry_available else "lost"


_PROJECTION_ERRORS = (
    ValueError,
    OSError,
    KeyError,
    TypeError,
    IndexError,
    AttributeError,
    OverflowError,
)


def _local_projection(
    row: MobileObservation, store: RoomCalibrationStore
) -> tuple[ProjectionStatus, dict | None, str | None]:
    reference = row.projection
    if reference is None:
        return "not_requested", None, None
    if (
        row.evidence_kind != "camera"
        or reference.source_id != row.source_id
        or reference.image_sha256 != row.image_sha256
    ):
        return "unavailable", None, "observation_image_mismatch"
    if (
        not (store.path / "state.json").exists()
        or not (store.path / "state.lock").exists()
    ):
        return "unavailable", None, "calibration_store_missing"
    try:
        profile = current_profile(store, reference)
        projection = project_measured_plane(profile, reference)
        image = store.image(profile["session_id"], reference.capture_id)
        if sha256(_image_bytes(image)).hexdigest() != reference.image_sha256 or _array(
            image
        ).shape[:2] != (reference.height, reference.width):
            raise ValueError("capture_identity_mismatch")
        current_profile(store, reference)
    except _PROJECTION_ERRORS as exc:
        reason = str(exc)
        if reason not in {
            "calibration_revision_changed",
            "calibration_frame_unqualified",
            "calibration_geometry_unavailable",
            "outside_calibration_support",
            "capture_identity_mismatch",
            "capture_digest_mismatch",
        }:
            reason = "calibration_projection_unavailable"
        return "unavailable", None, reason
    return "local", projection, None


class MobileReplayResult(Contract):
    schema_version: Literal[1] = 1
    mode: Literal["replay"] = "replay"
    evidence_basis: Literal["submitted"] = "submitted"
    effects: Literal["none"] = "none"
    as_of: ReplayClock | None
    rows: list[MobileReplayRow]
    world_pose_available: Literal[False] = False
    fusion_allowed: Literal[False] = False


def replay_mobile(
    request: MobileReplayRequest,
    maps: MapCatalog,
    store: RoomCalibrationStore,
    transforms: TransformCatalog | None = None,
) -> MobileReplayResult:
    if transforms is None:
        transforms = TransformCatalog(maps.root.parent / "mobile-transforms", maps)
    rows = []
    prior: dict[tuple[str, ...], tuple[float, bool | None]] = {}
    for row in request.observations:
        capture = _time_evaluation(
            row.captured_ms,
            row.capture_clock_id,
            request.as_of,
            timestamp_admissible=row.timestamp_basis == "capture",
            uncertainty=row.uncertainty_ms,
        )
        receipt = _time_evaluation(row.received_ms, row.receipt_clock_id, request.as_of)
        source_observed = _time_evaluation(
            row.source_observed_ms, row.source_observed_clock_id, request.as_of
        )
        projection_status, projection, projection_reason = _local_projection(row, store)
        rows.append(
            MobileReplayRow(
                submitted=row,
                capture_time=capture,
                receipt_time=receipt,
                source_observed_time=source_observed,
                telemetry_status=_availability(row.telemetry_available),
                telemetry_transition=_telemetry_transition(row, prior),
                odometry_status=_availability(row.odometry_available),
                zone_status="hint" if row.zone_hint is not None else "unknown",
                local_pose_status="hypothesis"
                if row.local_pose is not None
                else "unknown",
                projection_status=projection_status,
                local_projection=projection,
                projection_reason=projection_reason,
                relocalization=_review_relocalization(row, capture, maps, transforms),
            )
        )
    return MobileReplayResult(as_of=request.as_of, rows=rows)
