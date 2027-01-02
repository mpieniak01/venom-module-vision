"""Registration of two planar map coordinate frames using independent controls.

The coordinates are already expressed in planar right-handed basis conventions.
A cell-to-metre similarity is returned for diagnosis only. A rigid registration
can qualify only when both metric bases have been independently established.
"""

import argparse
import hashlib
import sys
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from pydantic import Field, FiniteFloat, model_validator

from .map_catalog import MapCatalog
from .sources import Contract

Coordinate = Annotated[float, Field(ge=-1_000_000_000, le=1_000_000_000)]
Point = tuple[Coordinate, Coordinate]
MapId = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.:-]{0,127}$")]
Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
MAX_CONTROLS = 128
MIN_CONDITION = 0.02


class MapBasis(Contract):
    map_id: MapId
    revision: MapId
    frame_id: MapId
    sha256: Digest
    unit: Literal["m", "cell"]
    metric_verified: bool

    @model_validator(mode="after")
    def verify_unit(self):
        if self.metric_verified and self.unit != "m":
            raise ValueError("metric_verification_requires_metres")
        return self


class Control(Contract):
    point_id: MapId
    source_xy: Point
    target_xy: Point


class RegistrationRequest(Contract):
    version: Literal[1]
    source: MapBasis
    target: MapBasis
    fit: tuple[Control, ...] = Field(min_length=4, max_length=MAX_CONTROLS)
    check: tuple[Control, ...] = Field(min_length=3, max_length=MAX_CONTROLS)
    max_fit_error_m: float = Field(gt=0, le=10)
    max_check_error_m: float = Field(gt=0, le=10)

    @model_validator(mode="after")
    def validate_controls(self):
        if self.target.unit != "m" or not self.target.metric_verified:
            raise ValueError("qualified_metric_target_required")
        if (self.source.map_id, self.source.revision) == (
            self.target.map_id,
            self.target.revision,
        ):
            raise ValueError("source_and_target_must_be_distinct")
        controls = self.fit + self.check
        for keys in (
            [item.point_id for item in controls],
            [item.source_xy for item in controls],
            [item.target_xy for item in controls],
        ):
            if len(set(keys)) != len(controls):
                raise ValueError("repeated_or_nonindependent_controls")
        return self


class ControlErrors(Contract):
    residuals_m: tuple[float, ...]
    median_m: float
    max_m: float


class PlanarRegistration(Contract):
    version: Literal[1] = 1
    request_sha256: Digest
    source: MapBasis
    target: MapBasis
    status: Literal["validated", "pending", "invalid"]
    reason: Literal[
        "independent_metric_controls",
        "metric_basis_unverified",
        "residual_threshold_exceeded",
        "degenerate_controls",
        "reflection_detected",
    ]
    method: Literal["se2", "sim2_diagnostic"]
    rotation: tuple[tuple[float, float], tuple[float, float]] | None = None
    translation_m: tuple[float, float] | None = None
    scale: float | None = None
    fit: ControlErrors | None = None
    check: ControlErrors | None = None


def _coordinates(controls: tuple[Control, ...]) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.asarray([control.source_xy for control in controls], dtype=np.float64),
        np.asarray([control.target_xy for control in controls], dtype=np.float64),
    )


def _spread(points: np.ndarray) -> bool:
    values = np.linalg.svd(points - points.mean(axis=0), compute_uv=False)
    return bool(values[0] > 1e-8 and values[1] / values[0] >= MIN_CONDITION)


def _errors(source, target, rotation, translation, scale) -> ControlErrors:
    distance = np.linalg.norm(
        scale * (source @ rotation.T) + translation - target, axis=1
    )
    return ControlErrors(
        residuals_m=tuple(float(value) for value in distance),
        median_m=float(np.median(distance)),
        max_m=float(np.max(distance)),
    )


def register_planar(request: RegistrationRequest) -> PlanarRegistration:
    """Fit spatial controls; check held-out controls without updating the fit."""
    metric = request.source.unit == "m" and request.source.metric_verified
    method = "se2" if request.source.unit == "m" else "sim2_diagnostic"
    common = {
        "request_sha256": hashlib.sha256(
            request.model_dump_json().encode("utf-8")
        ).hexdigest(),
        "source": request.source,
        "target": request.target,
        "method": method,
    }
    source, target = _coordinates(request.fit)
    check_source, check_target = _coordinates(request.check)
    if not all(
        _spread(points) for points in (source, target, check_source, check_target)
    ):
        return PlanarRegistration(
            **common,
            status="invalid",
            reason="degenerate_controls",
        )
    source_mean, target_mean = source.mean(axis=0), target.mean(axis=0)
    centered_source = source - source_mean
    centered_target = target - target_mean
    u, singular, vt = np.linalg.svd(centered_source.T @ centered_target)
    rotation = vt.T @ u.T
    if np.linalg.det(rotation) <= 0:
        return PlanarRegistration(
            **common,
            status="invalid",
            reason="reflection_detected",
        )
    scale = 1.0
    if method == "sim2_diagnostic":
        scale = float(singular.sum() / np.square(centered_source).sum())
    translation = target_mean - scale * (rotation @ source_mean)
    fit = _errors(source, target, rotation, translation, scale)
    check = _errors(check_source, check_target, rotation, translation, scale)
    if fit.max_m > request.max_fit_error_m or check.max_m > request.max_check_error_m:
        status, reason = "invalid", "residual_threshold_exceeded"
    elif not metric:
        status, reason = "pending", "metric_basis_unverified"
    else:
        status, reason = "validated", "independent_metric_controls"
    return PlanarRegistration(
        **common,
        status=status,
        reason=reason,
        rotation=(
            (float(rotation[0, 0]), float(rotation[0, 1])),
            (float(rotation[1, 0]), float(rotation[1, 1])),
        ),
        translation_m=(float(translation[0]), float(translation[1])),
        scale=scale,
        fit=fit,
        check=check,
    )


def register_catalogued(
    request: RegistrationRequest, catalog: MapCatalog
) -> PlanarRegistration:
    """Bind the fit to exact immutable catalog revisions and qualified frames."""
    documents = []
    for basis in (request.source, request.target):
        record = catalog.get(basis.map_id, basis.revision)
        document = record.document
        if (
            record.sha256 != basis.sha256
            or document.frame.id != basis.frame_id
            or document.frame.unit != basis.unit
            or document.status == "invalid"
        ):
            raise ValueError("registration_map_reference_mismatch")
        documents.append(document)
        if basis.metric_verified and (
            document.status != "validated" or document.frame.handedness != "right"
        ):
            raise ValueError("registration_metric_basis_unverified")
    source, target = documents
    if any(
        getattr(source, field) is not None
        and getattr(target, field) is not None
        and getattr(source, field) != getattr(target, field)
        for field in ("building", "level")
    ):
        raise ValueError("registration_map_scope_mismatch")
    return register_planar(request)


Point3 = tuple[Coordinate, Coordinate, Coordinate]


class SpatialControl(Contract):
    point_id: MapId
    source_xyz: Point3
    target_xyz: Point3
    measurement_sha256: Digest


class SpatialRegistrationRequest(Contract):
    version: Literal[1]
    source: MapBasis
    target: MapBasis
    fit: tuple[SpatialControl, ...] = Field(min_length=4, max_length=MAX_CONTROLS)
    check: tuple[SpatialControl, ...] = Field(min_length=4, max_length=MAX_CONTROLS)
    max_fit_error_m: float = Field(gt=0, le=10)
    max_check_error_m: float = Field(gt=0, le=10)

    @model_validator(mode="after")
    def validate_controls(self):
        if self.target.unit != "m" or not self.target.metric_verified:
            raise ValueError("qualified_metric_target_required")
        if self.source.unit != "m":
            raise ValueError("spatial_registration_requires_metres")
        if (self.source.map_id, self.source.revision) == (
            self.target.map_id,
            self.target.revision,
        ):
            raise ValueError("source_and_target_must_be_distinct")
        controls = self.fit + self.check
        for values in (
            [item.point_id for item in controls],
            [item.source_xyz for item in controls],
            [item.target_xyz for item in controls],
        ):
            if len(set(values)) != len(controls):
                raise ValueError("repeated_or_nonindependent_controls")
        return self


class SpatialRegistration(Contract):
    version: Literal[1] = 1
    request_sha256: Digest
    source: MapBasis
    target: MapBasis
    status: Literal["validated", "pending", "invalid"]
    reason: Literal[
        "independent_metric_controls",
        "metric_basis_unverified",
        "residual_threshold_exceeded",
        "degenerate_controls",
        "reflection_detected",
    ]
    method: Literal["se3"] = "se3"
    rotation: tuple[Point3, Point3, Point3] | None = None
    translation_m: tuple[FiniteFloat, FiniteFloat, FiniteFloat] | None = None
    fit: ControlErrors | None = None
    check: ControlErrors | None = None


def register_spatial(request: SpatialRegistrationRequest) -> SpatialRegistration:
    """Fit a proper 3D rigid transform, keeping held-out controls independent."""
    common = {
        "request_sha256": hashlib.sha256(
            request.model_dump_json().encode("utf-8")
        ).hexdigest(),
        "source": request.source,
        "target": request.target,
    }

    def coordinates(controls):
        return (
            np.asarray([control.source_xyz for control in controls], dtype=np.float64),
            np.asarray([control.target_xyz for control in controls], dtype=np.float64),
        )

    def volume(points):
        singular = np.linalg.svd(points - points.mean(axis=0), compute_uv=False)
        return singular[0] > 1e-8 and singular[2] / singular[0] >= MIN_CONDITION

    source, target = coordinates(request.fit)
    source_check, target_check = coordinates(request.check)
    if not all(
        volume(points) for points in (source, target, source_check, target_check)
    ):
        return SpatialRegistration(
            **common, status="invalid", reason="degenerate_controls"
        )
    source_mean, target_mean = source.mean(axis=0), target.mean(axis=0)
    u, _, vt = np.linalg.svd((source - source_mean).T @ (target - target_mean))
    rotation = vt.T @ u.T
    if np.linalg.det(rotation) <= 0:
        return SpatialRegistration(
            **common, status="invalid", reason="reflection_detected"
        )
    translation = target_mean - rotation @ source_mean
    fit = _errors(source, target, rotation, translation, 1)
    check = _errors(source_check, target_check, rotation, translation, 1)
    if fit.max_m > request.max_fit_error_m or check.max_m > request.max_check_error_m:
        status, reason = "invalid", "residual_threshold_exceeded"
    elif not request.source.metric_verified:
        status, reason = "pending", "metric_basis_unverified"
    else:
        status, reason = "validated", "independent_metric_controls"
    return SpatialRegistration.model_validate(
        {
            **common,
            "status": status,
            "reason": reason,
            "rotation": tuple(tuple(float(value) for value in row) for row in rotation),
            "translation_m": tuple(float(value) for value in translation),
            "fit": fit,
            "check": check,
        }
    )


def verify_spatial_basis(basis: MapBasis, document, digest: str):
    if (
        document.map_id != basis.map_id
        or document.revision != basis.revision
        or digest != basis.sha256
        or document.frame.id != basis.frame_id
        or document.frame.unit != basis.unit
        or document.frame.handedness != "right"
        or document.status == "invalid"
    ):
        raise ValueError("registration_map_reference_mismatch")
    if basis.metric_verified and document.status != "validated":
        raise ValueError("registration_metric_basis_unverified")


def register_spatial_catalogued(
    request: SpatialRegistrationRequest, catalog: MapCatalog
) -> SpatialRegistration:
    documents = []
    for basis in (request.source, request.target):
        record = catalog.get(basis.map_id, basis.revision)
        verify_spatial_basis(basis, record.document, record.sha256)
        documents.append(record.document)
    source, target = documents
    if any(
        getattr(source, field) is not None
        and getattr(target, field) is not None
        and getattr(source, field) != getattr(target, field)
        for field in ("building", "level", "room")
    ):
        raise ValueError("registration_map_scope_mismatch")
    return register_spatial(request)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("--catalog", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        with args.request.open("rb") as stream:
            data = stream.read(1024 * 1024 + 1)
        if len(data) > 1024 * 1024:
            raise ValueError("registration_request_too_large")
        request = RegistrationRequest.model_validate_json(data)
        print(
            register_catalogued(request, MapCatalog(args.catalog)).model_dump_json(
                indent=2
            )
        )
    except (OSError, ValueError) as error:
        print(str(error), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
