"""Read-only W4 position hypotheses; no identity or world-state updates."""

from math import dist
from typing import Annotated, Literal, TypedDict, cast

from pydantic import Field, model_validator

from .sources import Contract, Millis
from .spatial_map import Coordinate, Digest, Identifier, MapDocument
from .voyager_geometry import Sample, _tracked, _verify

HORIZONS = (0.5, 1.0, 2.0)
Vector = tuple[Coordinate, Coordinate, Coordinate]
Positive = Annotated[float, Field(gt=0, le=1_000_000_000)]


class PredictionScope(Contract):
    track_id: Identifier
    source_id: Identifier
    session_id: Identifier
    capture_clock_id: Identifier
    frame_id: Identifier
    unit: Literal["m", "local"]
    origin: Literal["fixture", "measured"]
    position_reference: Literal["track_point", "visible_region_median"] = "track_point"
    map_sha256: Digest | None = None
    calibration_sha256: Digest | None = None

    @model_validator(mode="after")
    def check_metric_binding(self):
        if self.unit == "m" and (
            self.map_sha256 is None or self.calibration_sha256 is None
        ):
            raise ValueError("metric_binding_required")
        return self


class PositionSample(Contract):
    """Confirmed track position in a single coordinate system and clock."""

    scope: PredictionScope
    evidence_sha256: Digest
    sequence: int = Field(ge=1)
    captured_ms: Millis
    status: Literal["qualified", "unknown"]
    position: Vector | None = None
    measurement_error: Positive | None = None

    @model_validator(mode="after")
    def check_position(self):
        if self.status == "qualified":
            if self.position is None or self.measurement_error is None:
                raise ValueError("qualified_position_required")
        elif self.position is not None or self.measurement_error is not None:
            raise ValueError("unknown_position_contains_assertion")
        return self


class PredictionRequest(Contract):
    latest: PositionSample
    previous: PositionSample | None = None
    as_of_ms: Millis
    # Caller-selected policy limits, not evidence of physical qualification.
    max_age_ms: Positive
    min_interval_ms: float = Field(ge=1, le=1_000_000_000)
    max_interval_ms: Positive

    @model_validator(mode="after")
    def check_interval(self):
        if self.min_interval_ms > self.max_interval_ms:
            raise ValueError("invalid_interval_policy")
        return self


class Hypothesis(Contract):
    method: Literal["hold", "constant_velocity"]
    horizon_s: float = Field(ge=0.5, le=2.0)
    target_ms: Millis
    position: Vector
    measurement_error: float = Field(gt=0)
    # Propagated observation error conditional on the motion model only.
    uncertainty_kind: Literal["conditional_measurement_error"] = (
        "conditional_measurement_error"
    )


class _PredictionFields(TypedDict):
    scope: PredictionScope
    as_of_ms: float
    latest_evidence_sha256: str
    previous_evidence_sha256: str | None
    latest_captured_ms: float
    previous_captured_ms: float | None


class PredictionResult(Contract):
    schema_version: Literal[1] = 1
    kind: Literal["hypothesis"] = "hypothesis"
    scope: PredictionScope
    as_of_ms: Millis
    latest_evidence_sha256: Digest
    previous_evidence_sha256: Digest | None = None
    latest_captured_ms: Millis
    previous_captured_ms: Millis | None = None
    status: Literal["available", "unknown"]
    reason: str
    velocity_reason: str
    hypotheses: tuple[Hypothesis, ...] = ()
    # Separation of the two models by horizon. Not a calibrated error bound.
    disagreement: tuple[float, ...] = ()


def from_geometry(
    track_id: str, sample: Sample, document: MapDocument
) -> PositionSample:
    """Adapt a qualified geometry receipt; reject incompatible map/calibration."""
    if document.frame.unit != "m" or document.frame.handedness != "right":
        raise ValueError("metric_spatial_geometry_required")
    _verify(sample, document)
    observation = sample.observation
    region = (
        observation.region
        if (
            _tracked(sample, document)
            and observation.status == "qualified"
            and sample.projection.camera_model == "undistorted_pinhole_axial_z"
            and sample.projection.pose.position_m is not None
            and sample.projection.pose.orientation is not None
        )
        else None
    )
    return PositionSample(
        scope=PredictionScope(
            track_id=track_id,
            source_id=observation.source_id,
            session_id=observation.session_id,
            capture_clock_id=sample.capture_clock_id,
            frame_id=observation.frame_id,
            unit="m",
            origin=observation.origin,
            position_reference="visible_region_median",
            map_sha256=observation.map_sha256,
            calibration_sha256=observation.calibration_sha256,
        ),
        evidence_sha256=observation.digest(),
        sequence=observation.sequence,
        captured_ms=observation.captured_ms,
        status="qualified" if region else "unknown",
        position=cast(Vector, tuple(region.median_m)) if region else None,
        measurement_error=region.position_error_bound_m if region else None,
    )


def _velocity_reason(request: PredictionRequest) -> str:
    previous, latest = request.previous, request.latest
    if previous is None:
        return "missing_previous"
    if previous.scope != latest.scope:
        return "scope_mismatch"
    if previous.status != "qualified":
        return "previous_unknown"
    if (
        previous.sequence >= latest.sequence
        or previous.captured_ms >= latest.captured_ms
        or previous.evidence_sha256 == latest.evidence_sha256
    ):
        return "noncausal_previous"
    elapsed = latest.captured_ms - previous.captured_ms
    if not request.min_interval_ms <= elapsed <= request.max_interval_ms:
        return "interval_out_of_policy"
    return "available"


def predict(request: PredictionRequest) -> PredictionResult:
    """Compare hold and constant velocity without assuming either is true."""
    latest, previous = request.latest, request.previous
    fields: _PredictionFields = {
        "scope": latest.scope,
        "as_of_ms": request.as_of_ms,
        "latest_evidence_sha256": latest.evidence_sha256,
        "previous_evidence_sha256": previous.evidence_sha256 if previous else None,
        "latest_captured_ms": latest.captured_ms,
        "previous_captured_ms": previous.captured_ms if previous else None,
    }
    age = request.as_of_ms - latest.captured_ms
    if latest.status != "qualified":
        reason = "latest_unknown"
    elif age < 0:
        reason = "future_observation"
    elif age > request.max_age_ms:
        reason = "stale_observation"
    elif request.as_of_ms + HORIZONS[-1] * 1000 > 2**53 - 1:
        reason = "target_time_out_of_range"
    else:
        reason = "available"
    if reason != "available":
        return PredictionResult(
            **fields, status="unknown", reason=reason, velocity_reason=reason
        )

    position, error = latest.position, latest.measurement_error
    assert position is not None and error is not None
    velocity_reason = _velocity_reason(request)
    hypotheses: list[Hypothesis] = []
    disagreement: list[float] = []
    for horizon in HORIZONS:
        target = request.as_of_ms + horizon * 1000
        hypotheses.append(
            Hypothesis(
                method="hold",
                horizon_s=horizon,
                target_ms=target,
                position=position,
                measurement_error=error,
            )
        )
        if velocity_reason != "available":
            continue
        assert previous is not None
        assert previous.position is not None and previous.measurement_error is not None
        ratio = (target - latest.captured_ms) / (
            latest.captured_ms - previous.captured_ms
        )
        projected = cast(
            Vector,
            tuple(
                current + ratio * (current - prior)
                for current, prior in zip(position, previous.position, strict=True)
            ),
        )
        # Component magnitudes beyond contract range are unrepresentable, not clipped.
        if any(abs(value) > 1_000_000_000 for value in projected):
            velocity_reason = "projection_out_of_range"
            break
        hypotheses.append(
            Hypothesis(
                method="constant_velocity",
                horizon_s=horizon,
                target_ms=target,
                position=projected,
                measurement_error=(1 + ratio) * error
                + ratio * previous.measurement_error,
            )
        )
        disagreement.append(dist(position, projected))
    if velocity_reason == "projection_out_of_range":
        # All three hold hypotheses remain usable; never publish partial CV curves.
        hypotheses = [
            Hypothesis(
                method="hold",
                horizon_s=horizon,
                target_ms=request.as_of_ms + horizon * 1000,
                position=position,
                measurement_error=error,
            )
            for horizon in HORIZONS
        ]
        disagreement = []
    return PredictionResult(
        **fields,
        status="available",
        reason=reason,
        velocity_reason=velocity_reason,
        hypotheses=tuple(hypotheses),
        disagreement=tuple(disagreement),
    )
