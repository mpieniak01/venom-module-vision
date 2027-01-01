"""Read-only consumers of measured room calibration profiles.

The local reference plane is a separate coordinate frame. A pixel projection
does not establish camera pose, object depth, clearance, or map qualification.
"""

from hashlib import sha256
from typing import Annotated, Literal

import cv2
import numpy as np
from pydantic import Field

from .map_catalog import MapCatalog, MapRef
from .object_observations import FrameRef
from .room_map_bindings import BindingSnapshot, Revision, RoomRef
from .sources import Contract, Id
from .spatial_map import Identifier, canonical_json
from .spatial_registration import (
    Control,
    MapBasis,
    RegistrationRequest,
    register_planar,
)

Pixel = tuple[
    Annotated[float, Field(ge=0, le=8192)], Annotated[float, Field(ge=0, le=8192)]
]
MapCoordinate = Annotated[float, Field(ge=-1e9, le=1e9)]


class CalibrationRef(Contract):
    profile_id: Id
    revision: int = Field(ge=1)


class FloorProjection(CalibrationRef):
    capture_id: Id
    frame_ref: FrameRef
    pixels: list[Pixel] = Field(min_length=1, max_length=128)


class MapPoint(Contract):
    point_id: Identifier
    xy: tuple[MapCoordinate, MapCoordinate]


class CalibrationMapRegistration(CalibrationRef):
    room: RoomRef
    binding_revision: Revision
    map: MapRef
    source_axes: Literal["column_row", "quest_x_minus_z"]
    fit: list[MapPoint] = Field(min_length=4, max_length=32)
    check: list[MapPoint] = Field(min_length=3, max_length=32)
    cell_m: float | None = Field(default=None, gt=0, le=1)


def _scope(profile):
    return profile.get("room") or {"room_id": profile["room_id"]}


def current_profile(store, reference: CalibrationRef) -> dict:
    profile = store.get_profile(reference.profile_id)
    if profile["revision"] != reference.revision:
        raise ValueError("calibration_revision_changed")
    if any(
        _scope(other) == _scope(profile)
        and other["template_id"] == profile["template_id"]
        and other["revision"] > profile["revision"]
        for other in store.profiles()
    ):
        raise ValueError("calibration_revision_changed")
    return profile


def _plane(profile, plane_id):
    return profile.get("geometry", {}).get("planes", {}).get(plane_id, {})


def _map_controls_available(profile):
    return set("ABCDEFGH") <= _plane(profile, "floor").get("points", {}).keys()


def _valid_frame(result, reference):
    usable = result.get("status") == "validated" or (
        result.get("status") == "calibrated"
        and result.get("validation_kind") == "rectangle_dimensions"
    )
    if (
        not usable
        or result.get("plane_id") != "floor"
        or result.get("modality", "rgb") != "rgb"
        or result.get("capture_id") != reference.capture_id
        or result.get("source_id") != reference.frame_ref.source_id
        or result.get("width") != reference.frame_ref.width
        or result.get("height") != reference.frame_ref.height
    ):
        return False
    try:
        return FrameRef.model_validate(result["frame_ref"]) == reference.frame_ref
    except (ValueError, KeyError):
        return False


def project_measured_floor(profile: dict, reference: FloorProjection) -> dict:
    matches = [
        result for result in profile["results"] if _valid_frame(result, reference)
    ]
    if len(matches) != 1:
        raise ValueError("calibration_frame_unqualified")
    result = matches[0]
    pixels = np.asarray(reference.pixels, dtype=np.float64)
    support = np.asarray(result["support_px"], dtype=np.float32)
    matrix = np.asarray(result["homography"], dtype=np.float64)
    if (
        matrix.shape != (3, 3)
        or support.ndim != 2
        or support.shape[1] != 2
        or len(support) < 3
        or not np.isfinite(matrix).all()
        or not np.isfinite(support).all()
        or cv2.contourArea(support) <= 0
    ):
        raise ValueError("calibration_geometry_unavailable")
    if any(
        x >= result["width"]
        or y >= result["height"]
        or cv2.pointPolygonTest(support, (float(x), float(y)), False) < 0
        for x, y in pixels
    ):
        raise ValueError("outside_calibration_support")
    homogeneous = np.column_stack((pixels, np.ones(len(pixels)))) @ matrix.T
    if np.any(np.abs(homogeneous[:, 2]) < 1e-8):
        raise ValueError("outside_calibration_support")
    points_m = homogeneous[:, :2] / homogeneous[:, 2:] / 100
    if not np.isfinite(points_m).all():
        raise ValueError("outside_calibration_support")
    return {
        "profile_id": profile["id"],
        "revision": profile["revision"],
        "room": _scope(profile),
        "coordinate_frame": f"natural-{profile['id']}-floor",
        "unit": "m",
        "plane_id": "floor",
        "frame_ref": reference.frame_ref.model_dump(mode="json"),
        "points": [
            {"pixel": pixel, "plane_xy_m": xy}
            for pixel, xy in zip(reference.pixels, points_m.tolist(), strict=True)
        ],
        "validation_kind": result.get("validation_kind", "landmark_holdout"),
        "calibration_status": result["status"],
        "measured_max_residual_cm": result.get("max_error_cm"),
        "tape_error_cm": result.get("tape_error_cm"),
        "natural_error_cm": result.get("natural_error_cm"),
        "natural_check_status": result.get("natural_check_status"),
        "natural_check_count": result.get("natural_check_count"),
        "position_error_bound_m": None,
        "map_position_available": False,
        "traversability_confirmed": False,
    }


def export_measurements(profile: dict) -> dict:
    """Preserve the measured identifiers for reuse in I08/Spatial Memory."""
    return {
        "profile_id": profile["id"],
        "revision": profile["revision"],
        "room": _scope(profile),
        "template_id": profile["template_id"],
        "unit": "cm",
        "measurements": profile["measurements"],
        "geometry": profile["geometry"],
        "floor_points_m": {
            name: [x / 100, y / 100]
            for name, (x, y) in _plane(profile, "floor").get("points", {}).items()
        },
        "map_qualification": False,
        "note": "Reuse measurements only for the same physical endpoints and room revision.",
    }


def map_registration(
    profile: dict,
    request: CalibrationMapRegistration,
    snapshot: BindingSnapshot,
    catalog: MapCatalog,
) -> dict:
    if (
        profile.get("room") != request.room.model_dump(mode="json")
        or snapshot.revision != request.binding_revision
        or not any(
            binding.room == request.room and binding.map == request.map
            for binding in snapshot.bindings
        )
    ):
        raise ValueError("calibration_map_room_mismatch")
    if not any(
        result["status"] == "validated" and result["plane_id"] == "floor"
        for result in profile["results"]
    ):
        raise ValueError("calibration_floor_unqualified")
    points = _plane(profile, "floor").get("points", {})
    if len(set("EFGH") & points.keys()) < 3:
        raise ValueError("calibration_map_independent_controls_missing")
    record = catalog.get(request.map.map_id, request.map.revision)
    document = record.document
    frame = document.frame
    if record.reference() != request.map or document.status == "invalid":
        raise ValueError("calibration_map_reference_mismatch")
    if request.source_axes == "column_row":
        supported = frame.unit == "cell" and frame.axes == [
            "column",
            "row",
            "plane_normal",
        ]
    else:
        supported = (
            frame.unit == "m"
            and frame.axes == ["right", "up", "back"]
            and frame.handedness == "right"
        )
    if not supported:
        raise ValueError("calibration_map_frame_unsupported")
    # The fit and check groups were measured separately in the template. Do not
    # permit a caller to repurpose a fitting landmark as a control.
    fit_names = {item.point_id for item in request.fit}
    check_names = {item.point_id for item in request.check}
    if not (
        fit_names <= {"A", "B", "C", "D"}
        and check_names <= {"E", "F", "G", "H"}
        and (fit_names | check_names) <= points.keys()
    ):
        raise ValueError("calibration_map_control_roles")

    # The rug coordinates increase toward the camera. Quest's X, -Z
    # coordinates increase forward; convert to X, Z before the SE2 fit.
    axis_sign = -1 if request.source_axes == "quest_x_minus_z" else 1

    def controls(items):
        return tuple(
            Control(
                point_id=item.point_id,
                source_xy=(item.xy[0], axis_sign * item.xy[1]),
                target_xy=tuple(value / 100 for value in points[item.point_id]),
            )
            for item in items
        )

    target_id = f"natural-{profile['id']}-floor"
    digest = sha256(canonical_json(export_measurements(profile))).hexdigest()
    fit = controls(request.fit)
    check = controls(request.check)
    # I08 controls and two-session metric qualification are independent of this
    # local projection. Unverified cell frames can only produce a SIM2 diagnosis.
    limit = (
        max(0.15, 2 * request.cell_m)
        if frame.unit == "cell" and request.cell_m
        else 0.15
    )
    registration = register_planar(
        RegistrationRequest(
            version=1,
            source=MapBasis(
                **request.map.model_dump(),
                frame_id=frame.id,
                unit=frame.unit,
                metric_verified=(
                    frame.unit == "m"
                    and document.status == "validated"
                    and frame.handedness == "right"
                ),
            ),
            target=MapBasis(
                map_id=target_id,
                revision=str(profile["revision"]),
                frame_id=target_id,
                sha256=digest,
                unit="m",
                metric_verified=True,
            ),
            fit=fit,
            check=check,
            max_fit_error_m=limit,
            max_check_error_m=limit,
        )
    )
    # Preserve the proper rotation in the solver's converted basis and
    # expose the complete linear map from the original source coordinates.
    linear = (
        [
            [
                registration.scale * row[0],
                registration.scale * axis_sign * row[1],
            ]
            for row in registration.rotation
        ]
        if registration.rotation is not None and registration.scale is not None
        else None
    )
    return {
        **registration.model_dump(mode="json"),
        "source_axis_transform": [[1, 0], [0, axis_sign]],
        "source_to_target_linear": linear,
        "room": request.room.model_dump(),
        "binding_revision": snapshot.revision,
        "profile_id": profile["id"],
        "profile_revision": profile["revision"],
        "source_axes": request.source_axes,
        "map_qualification": False,
        "fusion_allowed": False,
        "traversability_confirmed": False,
    }


def room_calibration_summary(profiles: list[dict], room: RoomRef) -> list[dict]:
    latest = {}
    for profile in profiles:
        if profile.get("room") != room.model_dump(mode="json"):
            continue
        key = profile["template_id"]
        if key not in latest or profile["revision"] > latest[key]["revision"]:
            latest[key] = profile
    return [
        {
            "profile_id": profile["id"],
            "revision": profile["revision"],
            "template_id": profile["template_id"],
            "map_controls_available": _map_controls_available(profile),
            "sources": [
                {
                    "source_id": result["source_id"],
                    "plane_id": result["plane_id"],
                    "modality": result.get("modality", "rgb"),
                    "status": result["status"],
                    "capture_id": result.get("capture_id"),
                    "max_error_cm": result.get("max_error_cm"),
                    "validation_kind": result.get(
                        "validation_kind", "landmark_holdout"
                    ),
                    "tape_error_cm": result.get("tape_error_cm"),
                    "natural_error_cm": result.get("natural_error_cm"),
                    "natural_check_status": result.get("natural_check_status"),
                    "natural_check_count": result.get("natural_check_count"),
                }
                for result in profile["results"]
            ],
            "map_position_available": False,
        }
        for profile in latest.values()
    ]
