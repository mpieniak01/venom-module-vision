"""Natural room reference, metric planar calibration and versioned evidence.

Every homography relates a single captured image to one measured plane in cm.
It is not a camera intrinsic, a depth calibration or a navigation permit.
"""

from __future__ import annotations

import base64
import json
import math
from collections import OrderedDict
from contextlib import contextmanager
from copy import deepcopy
from datetime import UTC, datetime
from fcntl import LOCK_EX, LOCK_SH, LOCK_UN, flock
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from secrets import token_hex
from threading import Lock
from time import monotonic
from typing import Literal

import cv2
import numpy as np
from PIL import Image
from pydantic import Field, model_validator

from .frames import encoded
from .map_catalog import _write
from .object_observations import FrameRef
from .room_map_bindings import RoomRef
from .sources import SOURCES, Contract, Id
from .spatial_map import Digest, Identifier

TEMPLATE_ID = "salon-natural-v1"
PLANE_POINTS = {
    "floor": (tuple("ABCD"), tuple("EFGH")),
    "cabinet": (("CA", "CB", "CC", "CD"), ("CE", "CF", "CG", "CH")),
}
Plane = Literal["floor", "cabinet"]
Role = Literal["fit", "check"]
CabinetRegion = Literal["drawers", "right_door"]
Modality = Literal["rgb", "ir"]
Point = tuple[float, float]
MAX_CAPTURES = 120
MAX_STATIONS = 120
MAX_SESSIONS = 128
MAX_PROFILES = 128
MAX_STATE_BYTES = 16 * 1024 * 1024
MAX_IMAGE_BYTES = 4 * 1024 * 1024
MAX_REFERENCE_BYTES = 512 * 1024


class CalibrationError(ValueError):
    """Safe API error code."""


def _stamp():
    return datetime.now(UTC).isoformat()


def room_calibration_path() -> Path:
    from venom_core.core.module_data_policy import resolve_module_state_path

    return resolve_module_state_path(module_id="vision", file_name="room-calibration")


def _field(key, label, plane, help_text, *, required=True, signed=False):
    return {
        "id": key,
        "label": label,
        "plane_id": plane,
        "help": help_text,
        "required": required,
        "signed": signed,
    }


def _measurement_fields():
    rows = [
        _field(
            "precision_cm",
            "Dokładność miarki",
            "floor",
            "Dokładność odczytu w cm (np. 0,2 cm).",
        ),
    ]
    for pair in ("AB", "AD", "CD", "BC", "AC", "BD"):
        rows.append(
            _field(
                pair,
                f"Odcinek {pair[0]}–{pair[1]}",
                "floor",
                "Zmierz odcinek między wskazanymi wewnętrznymi narożnikami pasa.",
                required=pair != "BD",
            )
        )
    for plane, ids in (("floor", "E F G H"), ("cabinet", "CE CF CG CH")):
        if plane == "cabinet":
            rows.extend(
                [
                    _field(
                        "cabinet_width",
                        "Szerokość CA–CB",
                        plane,
                        "Szerokość jednej płaszczyzny frontu.",
                    ),
                    _field(
                        "cabinet_height",
                        "Wysokość CA–CD",
                        plane,
                        "Wysokość płaszczyzny frontu.",
                    ),
                    _field(
                        "cabinet_diagonal",
                        "Przekątna CA–CC",
                        plane,
                        "Niezależna kontrola prostokąta.",
                    ),
                    _field(
                        "cabinet_base_height",
                        "Wysokość CA od podłogi",
                        plane,
                        "Zmierz pionowo od podłogi do dolnej krawędzi.",
                        required=False,
                    ),
                ]
            )
        origin = "A" if plane == "floor" else "CA"
        for mark in ids.split():
            for axis in ("x", "y"):
                rows.append(
                    _field(
                        f"{mark}_{axis}",
                        f"{mark} · {axis.upper()}",
                        plane,
                        f"Położenie punktu od osi początku {origin} w kierunku {axis.upper()}. Podaj znak, gdy leży za początkiem.",
                        signed=True,
                    )
                )
    for index in (1, 2):
        for axis in ("x", "y"):
            rows.append(
                _field(
                    f"anchor_{axis}{index}",
                    f"Kotwa {index} · {axis.upper()}",
                    "cabinet",
                    f"Położenie na podłodze pod punktem {'CA' if index == 1 else 'CB'} względem osi dywanu.",
                    required=False,
                    signed=True,
                )
            )
    rows.extend(
        [
            _field(
                "EG",
                "Kontrola E–G",
                "floor",
                "Zmierz prosty odcinek między końcami krótkich pasów E i G.",
                required=False,
            ),
            _field(
                "cabinet_seam_height",
                "Wysokość szczeliny CE–CF",
                "cabinet",
                "Zmierz pionowo od dolnej krawędzi frontu do wskazanej szczeliny szuflad.",
                required=False,
            ),
        ]
    )
    rows.append(
        _field(
            "cabinet_door_width",
            "Szerokość prawych drzwiczek",
            "cabinet",
            "Zmierz szerokość prawego frontu o tej samej wysokości co szuflady.",
            required=False,
        )
    )
    return rows


MEASUREMENTS = _measurement_fields()
FIELD_SPECS = {row["id"]: row for row in MEASUREMENTS}
RECTANGLE_FIELDS = {
    "floor": ("AB", "AD"),
    "cabinet": ("cabinet_width", "cabinet_height"),
}
NATURAL_FIELDS = {
    "floor": ("EG", ("E", "G")),
    "cabinet": ("cabinet_seam_height", ("CE", "CF")),
}
RECTANGLE_VALIDATION = "rectangle_dimensions"
RECTANGLE_TAPE_VALIDATION = "rectangle_tape"
RECTANGLE_NATURAL_VALIDATION = "rectangle_natural"
RECTANGLE_COMBINED_VALIDATION = "rectangle_natural_tape"
HOLDOUT_VALIDATION = "landmark_holdout"


def template(references=None):
    plane_help = {
        "floor": (
            "Dywan",
            "Zmierz raz szerokość A–B i długość A–D prostokątnego jasnego pola. Odcinek E–G to zalecana kontrola.",
        ),
        "cabinet": (
            "Szafka",
            "Zmierz szerokość i wysokość płaskiego prostokątnego frontu szafki. Wysokość szczeliny CE–CF to zalecana kontrola.",
        ),
    }
    landmarks = {
        "A": "Daleki lewy róg jasnego pola (przy nodze stolika)",
        "B": "Daleki prawy róg jasnego pola",
        "C": "Bliski prawy róg jasnego pola",
        "D": "Bliski lewy róg jasnego pola",
        "E": "Koniec krótkiego pasa po lewej",
        "F": "Koniec krótkiego pasa w głębi",
        "G": "Koniec krótkiego pasa po prawej",
        "H": "Koniec pasa w sąsiednim szarym polu",
        "CA": "Dolny lewy róg frontu",
        "CB": "Dolny prawy róg frontu",
        "CC": "Górny prawy róg frontu",
        "CD": "Górny lewy róg frontu",
        "CE": "Styk szuflad 2/3 po lewej",
        "CF": "Styk szuflad 2/3 po prawej",
        "CG": "Styk szuflad 4/5 po lewej",
        "CH": "Styk szuflad 4/5 po prawej",
    }
    planes = []
    for plane, (fit, _) in PLANE_POINTS.items():
        label, help_text = plane_help[plane]
        planes.append(
            {
                "id": plane,
                "label": label,
                "help": help_text,
                "landmarks": [
                    {"id": p, "label": landmarks[p], "role": "fit"} for p in fit
                ]
                + [
                    {"id": p, "label": landmarks[p], "role": "check"}
                    for p in NATURAL_FIELDS[plane][1]
                ],
            }
        )
    return {
        "id": TEMPLATE_ID,
        "label": "Salon · dywan i szafka",
        "description": "Podaj dwa wymiary prostokąta i zaznacz cztery narożniki. Zalecany trzeci pomiar lub miarka w kadrze pozwalają sprawdzić wynik.",
        "rectangle_mode": True,
        "planes": planes,
        "measurements": deepcopy(
            [
                FIELD_SPECS[key]
                for plane, keys in RECTANGLE_FIELDS.items()
                for key in (*keys, NATURAL_FIELDS[plane][0])
            ]
            + [FIELD_SPECS["cabinet_door_width"]]
        ),
        "references": references or [],
    }


class Begin(Contract):
    room_id: Identifier
    template_id: Literal["salon-natural-v1"]
    room: RoomRef | None = None
    rectangle_mode: bool = False

    @model_validator(mode="after")
    def room_consistency(self):
        if self.room is not None and self.room.room_id != self.room_id:
            raise ValueError("room_identity_mismatch")
        return self


class Measurements(Contract):
    values: dict[str, float] = Field(default_factory=dict, max_length=64)
    remove: list[str] = Field(default_factory=list, max_length=64)
    cabinet_flush_confirmed: bool | None = None
    rectangle_mode: bool | None = None

    @model_validator(mode="after")
    def check_fields(self):
        if any(key not in FIELD_SPECS or key in self.values for key in self.remove):
            raise ValueError("invalid_measurement")
        for key, value in self.values.items():
            spec = FIELD_SPECS.get(key)
            if spec is None or not -10000 <= value <= 10000:
                raise ValueError("invalid_measurement")
            if not spec["signed"] and (
                value < 0 or value == 0 and key != "cabinet_base_height"
            ):
                raise ValueError("invalid_measurement")
            if key == "precision_cm" and not 0.01 <= value <= 5:
                raise ValueError("invalid_measurement_precision")
        return self


class XiaomiView(Contract):
    """Operator description, stored separately from reported packet pose."""

    preset_id: int | None = Field(default=None, ge=0)
    preset_name: str | None = Field(default=None, max_length=128)
    pan_deg: float | None = Field(default=None, ge=-360, le=360)
    tilt_deg: float | None = Field(default=None, ge=-360, le=360)
    zoom: float | None = Field(default=None, ge=0, le=1000)
    orientation_confirmed: bool = False
    notes: str | None = Field(default=None, max_length=512)


class StationRequest(Contract):
    id: Id | None = None
    source_id: Literal["rider", "loona"]
    scene_capture_id: Id
    position: Point
    heading: Point
    cabinet_distance_cm: float | None = Field(default=None, gt=0, le=10000)

    @model_validator(mode="after")
    def distinct(self):
        if math.dist(self.position, self.heading) < 3:
            raise ValueError("station_heading_not_resolved")
        return self


class StationHeadingCorrection(Contract):
    base_profile_id: Id
    scene_capture_id: Id
    scene_image_sha256: Digest
    expected_heading: Point
    heading: Point
    reason: str = Field(min_length=1, max_length=512)

    @model_validator(mode="after")
    def correction(self):
        if not self.reason.strip():
            raise ValueError("station_heading_reason_required")
        if self.expected_heading == self.heading:
            raise ValueError("station_heading_unchanged")
        return self


class CaptureRequest(Contract):
    source_id: Id
    frame_ref: FrameRef | None = None
    plane_id: Plane
    role: Role
    modality: Modality = "rgb"
    station_id: Id | None = None
    xiaomi_view: XiaomiView | None = None
    native_resolution: bool = False

    @model_validator(mode="after")
    def source_consistency(self):
        if (
            self.source_id not in SOURCES
            or self.source_id == "recording"
            or (
                self.frame_ref is not None
                and self.frame_ref.source_id != self.source_id
            )
            or (self.modality == "ir" and self.source_id != "rgbd")
        ):
            raise ValueError("invalid_capture_source")
        if self.station_id is not None and (
            self.source_id not in ("rider", "loona") or self.plane_id != "cabinet"
        ):
            raise ValueError("invalid_station_capture")
        if self.xiaomi_view is not None and self.source_id != "xiaomi":
            raise ValueError("invalid_xiaomi_view")
        if self.native_resolution and (
            self.source_id != "xiaomi" or self.modality != "rgb"
        ):
            raise ValueError("native_resolution_unsupported")
        return self


class Tape(Contract):
    start: Point
    end: Point
    length_cm: float = Field(ge=5, le=1000)

    @model_validator(mode="after")
    def distinct(self):
        if math.dist(self.start, self.end) < 8:
            raise ValueError("tape_not_resolved")
        return self


class Correspondences(Contract):
    capture_id: Id
    points: dict[str, Point] = Field(max_length=8)
    tape: Tape | None = None
    confirmed: bool = True
    cabinet_region: CabinetRegion | None = None


class VerifyRequest(Contract):
    source_id: Id
    frame_ref: FrameRef | None = None
    plane_id: Plane
    modality: Modality = "rgb"
    points: dict[str, Point] = Field(max_length=8)
    tape: Tape | None = None
    cabinet_region: CabinetRegion | None = None


class VerifyStored(Contract):
    session_id: Id
    capture_id: Id


def _triangulate_floor(m, precision):
    a, d, b, cd, bc, ac = np.zeros(2), m["AD"], m["AB"], m["CD"], m["BC"], m["AC"]

    # A and B establish the positive X axis. C lies on the positive Y side.
    def intersection(distance, first, second):
        x = (first**2 + distance**2 - second**2) / (2 * distance)
        y2 = first**2 - x**2
        if y2 <= precision**2:
            raise CalibrationError("inconsistent_floor_lengths")
        return x, math.sqrt(y2)

    c = np.array(intersection(b, ac, bc))
    along = c / ac
    orthogonal = np.array([-along[1], along[0]])
    dx, dy = intersection(ac, d, cd)
    last = along * dx + orthogonal * dy
    p = np.vstack((a, [b, 0], c, last))
    if (
        not cv2.isContourConvex(p.astype(np.float32))
        or cv2.contourArea(p.astype(np.float32)) < 100
    ):
        raise CalibrationError("degenerate_floor_geometry")
    tolerance = max(precision * 3, 0.3)
    rectangular = (
        abs(b - cd) <= tolerance
        and abs(d - bc) <= tolerance
        and abs(math.hypot(b, d) - ac) <= tolerance
    )
    if not rectangular and "BD" not in m:
        raise CalibrationError("nonrectangular_floor_requires_BD")
    if "BD" in m and abs(math.dist(p[1], p[3]) - m["BD"]) > tolerance:
        raise CalibrationError("inconsistent_floor_diagonal")
    return {key: value.tolist() for key, value in zip("ABCD", p, strict=True)}


def build_geometry(measurements, cabinet_flush_confirmed=False, rectangle_mode=False):
    """Build measured planes separately. Check points never enter fit geometry."""
    precision = measurements.get("precision_cm", 0.5 if rectangle_mode else None)
    geometry = {
        "unit": "cm",
        "precision_cm": precision,
        "validation_kind": RECTANGLE_VALIDATION
        if rectangle_mode
        else HOLDOUT_VALIDATION,
        "rectangle_mode": rectangle_mode,
        "planes": {},
        "anchor": {"status": "unmeasured"},
    }
    for plane, (fit, check) in PLANE_POINTS.items():
        required = (
            RECTANGLE_FIELDS[plane]
            if rectangle_mode
            else [
                row["id"]
                for row in MEASUREMENTS
                if row["plane_id"] == plane and row["required"]
            ]
        )
        missing = [key for key in required if key not in measurements]
        record = {"status": "missing_measurements", "missing": missing, "points": {}}
        geometry["planes"][plane] = record
        if rectangle_mode:
            measurement_id, landmarks = NATURAL_FIELDS[plane]
            record["natural_check"] = {
                "measurement_id": measurement_id,
                "landmark_ids": list(landmarks),
                "value_cm": measurements.get(measurement_id),
            }
        if missing or precision is None:
            continue
        try:
            if rectangle_mode:
                w, h = (measurements[key] for key in RECTANGLE_FIELDS[plane])
                if min(w, h) <= 0:
                    raise CalibrationError("degenerate_rectangle_geometry")
                points = dict(
                    zip(fit, [[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]], strict=True)
                )
            elif plane == "floor":
                points = _triangulate_floor(measurements, precision)
            else:
                w, h = measurements["cabinet_width"], measurements["cabinet_height"]
                if abs(math.hypot(w, h) - measurements["cabinet_diagonal"]) > max(
                    0.3, precision * 3
                ):
                    raise CalibrationError("inconsistent_cabinet_diagonal")
                if w * h < 100:
                    raise CalibrationError("degenerate_cabinet_geometry")
                points = dict(
                    zip(fit, [[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]], strict=True)
                )
            if not rectangle_mode:
                points.update(
                    {p: [measurements[f"{p}_x"], measurements[f"{p}_y"]] for p in check}
                )
            if not rectangle_mode:
                v = np.array(list(points.values()))
                if min(
                    math.dist(first, second)
                    for i, first in enumerate(v)
                    for second in v[i + 1 :]
                ) < max(precision * 2, 0.5):
                    raise CalibrationError("nonindependent_landmarks")
            record.update(status="measured", points=points)
            if (
                plane == "cabinet"
                and not rectangle_mode
                and not cabinet_flush_confirmed
            ):
                record["status"] = "cabinet_coplanarity_unconfirmed"
        except CalibrationError as exc:
            record["status"] = str(exc)
    if rectangle_mode:
        cabinet = geometry["planes"]["cabinet"]
        door_width = measurements.get("cabinet_door_width")
        if cabinet["status"] == "measured" and door_width is not None:
            width, height = cabinet["points"]["CC"]
            cabinet["right_door"] = {
                "status": "measured",
                "points": dict(
                    zip(
                        PLANE_POINTS["cabinet"][0],
                        [
                            [width, 0.0],
                            [width + door_width, 0.0],
                            [width + door_width, height],
                            [width, height],
                        ],
                        strict=True,
                    )
                ),
                "natural_check": {
                    "measurement_id": "cabinet_seam_height",
                    "landmark_ids": ["CE"],
                    "value_cm": measurements.get("cabinet_seam_height"),
                },
            }
    anchor_fields = (
        "anchor_x1",
        "anchor_y1",
        "anchor_x2",
        "anchor_y2",
        "cabinet_base_height",
    )
    if (
        not rectangle_mode
        and all(key in measurements for key in anchor_fields)
        and all(geometry["planes"][p]["status"] == "measured" for p in PLANE_POINTS)
    ):
        x1, y1, x2, y2, z = (measurements[key] for key in anchor_fields)
        distance = math.hypot(x2 - x1, y2 - y1)
        w = measurements["cabinet_width"]
        if abs(distance - w) <= max(0.3, precision * 3) and distance > 0:
            # This is a geometric link in the local floor frame, not an accepted room-map registration.
            geometry["anchor"] = {
                "status": "measured",
                "origin_cm": [x1, y1, z],
                "axis_x": [(x2 - x1) / distance, (y2 - y1) / distance, 0.0],
                "axis_y": [0.0, 0.0, 1.0],
            }
        else:
            geometry["anchor"] = {"status": "inconsistent_anchor_width"}
    return geometry


def _project(matrix, points):
    p = np.asarray(points, dtype=np.float64)
    homogeneous = np.column_stack((p, np.ones(len(p)))) @ matrix.T
    denominator = homogeneous[:, 2]
    if np.any(np.abs(denominator) < 1e-10) or not np.isfinite(homogeneous).all():
        raise CalibrationError("invalid_projection")
    return homogeneous[:, :2] / denominator[:, None]


def _hull(points):
    return cv2.convexHull(np.float32(points)).reshape(-1, 2)


def _contains(hull, point):
    return (
        cv2.pointPolygonTest(hull.astype(np.float32), tuple(map(float, point)), False)
        >= 0
    )


def _xiaomi_reported_unstable(view):
    return view.get("status") == "reported" and (
        view.get("camera_on") is False
        or view.get("patrol") is True
        or view.get("human_tracking") is True
    )


def _station_scene_bounds(scene, position, heading):
    if scene["source_id"] != "xiaomi" or scene["plane_id"] != "floor":
        raise CalibrationError("invalid_station_scene")
    if not (scene.get("xiaomi_view") or {}).get("orientation_confirmed"):
        raise CalibrationError("station_scene_orientation_unconfirmed")
    if _xiaomi_reported_unstable(
        scene.get("capture_metadata", {}).get("xiaomi_control", {})
    ):
        raise CalibrationError("station_scene_unstable")
    if not scene.get("confirmed") or not all(
        key in scene["points"] for key in PLANE_POINTS["floor"][0]
    ):
        raise CalibrationError("station_scene_unconfirmed")
    fit = np.float32([scene["points"][key] for key in PLANE_POINTS["floor"][0]])
    hull = _hull(fit)
    if (
        len(hull) != 4
        or not cv2.isContourConvex(fit)
        or cv2.contourArea(hull) < scene["width"] * scene["height"] * 0.01
    ):
        raise CalibrationError("invalid_station_scene")
    if not all(
        0 <= point[0] < scene["width"]
        and 0 <= point[1] < scene["height"]
        and _contains(hull, point)
        for point in (position, heading)
    ):
        raise CalibrationError("station_outside_floor_surface")


def _validate_point_bounds(capture, points, tape=None):
    fit, check = PLANE_POINTS[capture["plane_id"]]
    if capture.get("cabinet_region") == "right_door":
        if capture["plane_id"] != "cabinet":
            raise CalibrationError("invalid_cabinet_region")
        check = ("CE",)
    if not set(points).issubset(set(fit + check)):
        raise CalibrationError("unknown_landmark")
    coordinates = list(points.values())
    if tape:
        coordinates.extend((tape["start"], tape["end"]))
    for x, y in coordinates:
        if (
            not math.isfinite(x)
            or not math.isfinite(y)
            or not (0 <= x < capture["width"] and 0 <= y < capture["height"])
        ):
            raise CalibrationError("landmark_outside_image")
    if any(
        math.dist(a, b) < 2
        for i, a in enumerate(points.values())
        for b in list(points.values())[i + 1 :]
    ):
        raise CalibrationError("nonindependent_image_landmarks")


def _plane_pose(capture, source, target, check_px, check_cm):
    """Optional local extrinsic from exact packet pixels and rectified intrinsics."""
    metadata = capture.get("capture_metadata", {})
    calibration = metadata.get("calibration") or {}
    intrinsics = calibration.get("intrinsics") or {}
    if (
        capture["modality"] != "rgb"
        or not capture.get("frame_ref")
        or metadata.get("geometry") != "packet_pixels"
        or not calibration.get("rectified")
        or not all(key in intrinsics for key in ("fx", "fy", "cx", "cy"))
    ):
        return {"status": "rectified_intrinsics_unavailable"}
    fx, fy, cx, cy = (intrinsics[k] for k in ("fx", "fy", "cx", "cy"))
    if not (
        fx > 0 and fy > 0 and 0 <= cx < capture["width"] and 0 <= cy < capture["height"]
    ):
        return {"status": "invalid_intrinsics"}
    k = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])
    fit_3d = np.column_stack((target, np.zeros(len(target))))
    check_3d = np.column_stack((check_cm, np.zeros(len(check_cm))))
    try:
        _, rotations, translations, _ = cv2.solvePnPGeneric(
            fit_3d, source, k, None, flags=cv2.SOLVEPNP_IPPE
        )
        candidates = []
        for rvec, tvec in zip(rotations, translations, strict=True):
            rotation = cv2.Rodrigues(rvec)[0]
            depths = (np.vstack((fit_3d, check_3d)) @ rotation.T + tvec.ravel())[:, 2]
            if not np.all(depths > 0):
                continue
            pixels = cv2.projectPoints(check_3d, rvec, tvec, k, None)[0].reshape(-1, 2)
            errors = np.linalg.norm(pixels - check_px, axis=1)
            if np.isfinite(errors).all():
                candidates.append(
                    (
                        float(np.median(errors)),
                        float(np.max(errors)),
                        rotation,
                        tvec.ravel(),
                    )
                )
        candidates.sort(key=lambda item: item[0])
        if not candidates or candidates[0][0] > 3 or candidates[0][1] > 6:
            return {"status": "pose_holdout_failed"}
        median, maximum, rotation, translation = candidates[0]
        if (
            len(candidates) > 1
            and candidates[1][0] < median + 1
            and candidates[1][1] <= 6
        ):
            return {"status": "ambiguous_planar_pose"}
        return {
            "status": "provisional_local_pose",
            "unit": "cm",
            "plane_to_camera_rotation": rotation.tolist(),
            "plane_to_camera_translation": translation.tolist(),
            "camera_center_cm": (-rotation.T @ translation).tolist(),
            "median_error_px": median,
            "max_error_px": maximum,
        }
    except (cv2.error, ValueError, np.linalg.LinAlgError):
        return {"status": "pose_unavailable"}


def _rectangle_tolerance(precision, distance):
    return min(3.0, max(precision * 2, distance * 0.05))


def _natural_rectangle_check(
    capture, plane, points, matrix, hull, denom, precision, result
):
    specification = plane.get("natural_check", {})
    measured = specification.get("value_cm")
    if measured is None:
        result["natural_check_status"] = "not_configured"
        return None
    landmarks = specification["landmark_ids"]
    if not all(key in points for key in landmarks):
        result["natural_check_status"] = "missing_points"
        return None

    result["natural_check_status"] = "failed"
    result["validation_kind"] = (
        RECTANGLE_COMBINED_VALIDATION
        if capture.get("tape")
        else RECTANGLE_NATURAL_VALIDATION
    )
    pixels = np.float64([points[key] for key in landmarks])
    if np.any((pixels @ matrix[2, :2] + matrix[2, 2]) * denom[0] <= 0):
        return "natural_points_outside_fit_surface"
    projected = _project(matrix, pixels)
    if capture["plane_id"] == "floor":
        if any(cv2.pointPolygonTest(hull, tuple(point), True) < -2 for point in pixels):
            return "natural_points_outside_fit_surface"
        error = abs(math.dist(*projected) - measured)
    else:
        left = plane["points"]["CA"][0]
        width, height = plane["points"]["CC"]
        if measured >= height:
            return "natural_measurement_inconsistent"
        expected = np.float64(
            [[left, measured]]
            if capture.get("cabinet_region") == "right_door"
            else [[left, measured], [width, measured]]
        )
        error = float(np.max(np.linalg.norm(projected - expected, axis=1)))
    result["natural_error_cm"] = error
    tolerance = _rectangle_tolerance(precision, measured)
    if capture["plane_id"] == "floor":
        # Natural rug landmarks have less sharply defined edges than a tape.
        tolerance = min(4.0, max(precision * 2, measured * 0.065))
    if error > tolerance:
        return "natural_error_exceeded"
    result["natural_check_status"] = "passed"
    return None


def _result(capture, geometry):
    validation_kind = geometry.get("validation_kind", HOLDOUT_VALIDATION)
    rectangle_mode = geometry.get("rectangle_mode", False) or validation_kind in (
        RECTANGLE_VALIDATION,
        RECTANGLE_TAPE_VALIDATION,
        RECTANGLE_NATURAL_VALIDATION,
        RECTANGLE_COMBINED_VALIDATION,
    )
    if rectangle_mode:
        validation_kind = RECTANGLE_VALIDATION
    result = {
        key: capture.get(key)
        for key in (
            "source_id",
            "device_id",
            "plane_id",
            "modality",
            "width",
            "height",
            "frame_ref",
            "image_sha256",
            "capture_metadata",
            "xiaomi_view",
            "xiaomi_view_origin",
            "station_id",
            "role",
            "cabinet_region",
        )
    }
    result.update(
        capture_id=capture["id"],
        status="provisional",
        reason="unconfirmed_points",
        fit_count=0,
        check_count=0,
        median_error_cm=None,
        max_error_cm=None,
        fit_median_error_cm=None,
        fit_max_error_cm=None,
        median_error_px=None,
        max_error_px=None,
        tape_error_cm=None,
        natural_error_cm=None,
        natural_check_status="not_evaluated" if rectangle_mode else "not_applicable",
        natural_check_count=0,
        homography=None,
        support_px=[],
        independent_check=False,
        validation_kind=validation_kind,
        point_errors=[],
        plane_pose={"status": "not_estimated"},
    )
    plane = geometry["planes"][capture["plane_id"]]
    if capture.get("cabinet_region") == "right_door":
        plane = plane.get("right_door", {"status": "missing_measurements"})
    if not capture.get("confirmed"):
        return result
    if plane["status"] != "measured":
        result["reason"] = plane["status"]
        return result
    points = capture["points"]
    fit, check = PLANE_POINTS[capture["plane_id"]]
    if rectangle_mode:
        natural = plane.get("natural_check", {}).get(
            "landmark_ids", NATURAL_FIELDS[capture["plane_id"]][1]
        )
        result["natural_check_count"] = sum(key in points for key in natural)
        allowed = (
            (*fit, *natural)
            if plane.get("natural_check", {}).get("value_cm") is not None
            else fit
        )
        points = {key: value for key, value in points.items() if key in allowed}
    result.update(
        fit_count=sum(key in points for key in fit),
        check_count=0 if rectangle_mode else sum(key in points for key in check),
    )
    if result["fit_count"] != 4:
        result["reason"] = "missing_fit_points"
        return result
    try:
        _validate_point_bounds(capture, points, capture.get("tape"))
        physical = plane["points"]
        source = np.float64([points[k] for k in fit])
        target = np.float64([physical[k] for k in fit])
        hull = _hull(source)
        area = cv2.contourArea(hull)
        if len(hull) != 4 or area < capture["width"] * capture["height"] * 0.01:
            raise CalibrationError("insufficient_fit_coverage")
        if not cv2.isContourConvex(source.astype(np.float32)):
            raise CalibrationError("invalid_landmark_order")
        matrix, _ = cv2.findHomography(source, target, 0)
        if (
            matrix is None
            or not np.isfinite(matrix).all()
            or abs(np.linalg.det(matrix)) < 1e-12
        ):
            raise CalibrationError("invalid_homography")
        # A pole inside the measured surface makes projection singular.
        denom = hull @ matrix[2, :2] + matrix[2, 2]
        if np.any(denom * denom[0] <= 0):
            raise CalibrationError("invalid_projection")
        result["homography"] = matrix.tolist()
        natural_failure = None
        if rectangle_mode:
            result["support_px"] = hull.tolist()
            natural_failure = _natural_rectangle_check(
                capture,
                plane,
                points,
                matrix,
                hull,
                denom,
                geometry["precision_cm"],
                result,
            )
        else:
            inverse = np.linalg.inv(matrix)
            fit_errors = np.linalg.norm(_project(matrix, source) - target, axis=1)
            result.update(
                fit_median_error_cm=float(np.median(fit_errors)),
                fit_max_error_cm=float(np.max(fit_errors)),
            )
            if result["check_count"] != 4:
                result["reason"] = "missing_check_points"
                return result
            check_px = np.float64([points[k] for k in check])
            check_cm = np.float64([physical[k] for k in check])
            if np.any((check_px @ matrix[2, :2] + matrix[2, 2]) * denom[0] <= 0):
                raise CalibrationError("invalid_projection")
            control_hull = _hull(check_px)
            overlap, support = cv2.intersectConvexConvex(hull, control_hull)
            if support is None or len(support) < 3 or overlap < area * 0.15:
                raise CalibrationError("insufficient_check_coverage")
            result["support_px"] = support.reshape(-1, 2).tolist()
            cm_errors = np.linalg.norm(_project(matrix, check_px) - check_cm, axis=1)
            px_errors = np.linalg.norm(_project(inverse, check_cm) - check_px, axis=1)
            result.update(
                median_error_cm=float(np.median(cm_errors)),
                max_error_cm=float(np.max(cm_errors)),
                median_error_px=float(np.median(px_errors)),
                max_error_px=float(np.max(px_errors)),
                point_errors=[
                    {"id": key, "cm": float(cm_error), "px": float(px_error)}
                    for key, cm_error, px_error in zip(
                        check, cm_errors, px_errors, strict=True
                    )
                ],
            )
            if result["median_error_cm"] > 2 or result["max_error_cm"] > 5:
                result.update(status="invalid", reason="check_error_exceeded")
                return result
        if not rectangle_mode and geometry["precision_cm"] > 1:
            result["reason"] = "measurement_precision_insufficient"
            return result
        tape = capture.get("tape")
        if tape:
            if rectangle_mode and result["validation_kind"] == RECTANGLE_VALIDATION:
                result["validation_kind"] = RECTANGLE_TAPE_VALIDATION
            if not all(_contains(hull, end) for end in (tape["start"], tape["end"])):
                result.update(
                    status="invalid" if rectangle_mode else "provisional",
                    reason="tape_outside_fit_surface",
                )
                return result
            if any(
                math.dist(end, mark) < 3
                for end in (tape["start"], tape["end"])
                for mark in source
            ):
                result.update(
                    status="invalid" if rectangle_mode else "provisional",
                    reason="tape_not_independent",
                )
                return result
            endpoints = _project(matrix, [tape["start"], tape["end"]])
            result["tape_error_cm"] = abs(math.dist(*endpoints) - tape["length_cm"])
            tolerance = (
                _rectangle_tolerance(geometry["precision_cm"], tape["length_cm"])
                if rectangle_mode
                else 3.0
            )
            if result["tape_error_cm"] > tolerance:
                result.update(status="invalid", reason="tape_error_exceeded")
                return result
        if rectangle_mode:
            if natural_failure:
                result.update(status="invalid", reason=natural_failure)
            elif tape or result["natural_check_status"] == "passed":
                result.update(
                    status="validated",
                    reason="local_plane_validated",
                    independent_check=True,
                    check_capture_id=capture["id"],
                    check_frame_ref=capture.get("frame_ref"),
                )
            else:
                result.update(status="calibrated", reason="local_plane_calibrated")
            return result
        if capture["role"] == "check" and tape is None:
            result["reason"] = "missing_independent_tape"
            return result
        if not rectangle_mode:
            result["plane_pose"] = _plane_pose(
                capture, source, target, check_px, check_cm
            )
        result["reason"] = "points_passed_awaiting_independent_capture"
    except (CalibrationError, cv2.error, np.linalg.LinAlgError) as exc:
        result.update(
            status="invalid",
            reason=str(exc)
            if isinstance(exc, CalibrationError)
            else "invalid_homography",
            homography=None,
            support_px=[],
        )
    return result


def _same_configuration(a, b):
    keys = ("source_id", "device_id", "plane_id", "modality", "width", "height")
    first, second = a.get("capture_metadata", {}), b.get("capture_metadata", {})
    if not all(a.get(key) == b.get(key) for key in keys) or first.get(
        "calibration"
    ) != second.get("calibration"):
        return False
    if a["source_id"] == "xiaomi":
        views = [metadata.get("xiaomi_control", {}) for metadata in (first, second)]
        if any(_xiaomi_reported_unstable(view) for view in views):
            return False
        if all(
            view.get("status") == "reported" and view.get("active_preset") is not None
            for view in views
        ):
            return views[0]["active_preset"] == views[1]["active_preset"]
    return True


def _distinct_capture(a, b):
    if a["image_sha256"] == b["image_sha256"]:
        return False
    if a.get("frame_ref") and b.get("frame_ref"):
        r, s = a["frame_ref"], b["frame_ref"]
        if r["session_id"] == s["session_id"] and r["sequence"] == s["sequence"]:
            return False
    m, n = a.get("capture_metadata", {}), b.get("capture_metadata", {})
    if (
        m.get("session_id")
        and m.get("session_id") == n.get("session_id")
        and any(
            m.get(key) is not None and m.get(key) == n.get(key)
            for key in ("sequence", "captured_ms")
        )
    ):
        return False
    if a["source_id"] in ("rider", "loona", "quest"):
        fit = PLANE_POINTS[a["plane_id"]][0]
        # An independently measured mobile view needs a distinct camera viewpoint.
        if np.median([math.dist(a["points"][p], b["points"][p]) for p in fit]) < 3:
            return False
    return True


def solve_session(session):
    rectangle_mode = session.get("rectangle_mode", False)
    geometry = build_geometry(
        session["measurements"],
        session.get("cabinet_flush_confirmed", False),
        rectangle_mode,
    )
    captures = session["captures"]
    results = [_result(c, geometry) for c in captures]
    if rectangle_mode:
        return geometry, results
    candidates = [
        i
        for i, r in enumerate(results)
        if r["reason"] == "points_passed_awaiting_independent_capture"
    ]
    for i in candidates:
        a = captures[i]
        corresponding = next(
            (
                j
                for j in candidates
                if i != j
                and a["role"] != captures[j]["role"]
                and _same_configuration(a, captures[j])
                and _distinct_capture(a, captures[j])
            ),
            None,
        )
        if corresponding is None:
            continue
        b = captures[corresponding]
        result = results[i]
        result.update(
            status="validated",
            reason="local_plane_validated",
            independent_check=True,
            check_capture_id=b["id"] if a["role"] == "fit" else a["id"],
            check_frame_ref=b.get("frame_ref")
            if a["role"] == "fit"
            else a.get("frame_ref"),
            paired_capture_id=b["id"],
            paired_frame_ref=b.get("frame_ref"),
        )
    return geometry, results


def _read_bounded(path, maximum):
    with path.open("rb") as stream:
        value = stream.read(maximum + 1)
    if len(value) > maximum:
        raise CalibrationError("calibration_storage_limit")
    return value


def _read_image(path):
    data = _read_bounded(path, MAX_IMAGE_BYTES)
    mime = "image/png" if data.startswith(b"\x89PNG\r\n\x1a\n") else "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(data).decode("ascii")


def _image_bytes(image):
    if not isinstance(image, str) or not image.startswith(
        ("data:image/jpeg;base64,", "data:image/png;base64,")
    ):
        raise CalibrationError("invalid_capture_image")
    try:
        raw = base64.b64decode(image.split(",", 1)[1], validate=True)
    except ValueError:
        raise CalibrationError("invalid_capture_image") from None
    if not raw or len(raw) > MAX_IMAGE_BYTES:
        raise CalibrationError("invalid_capture_image")
    return raw


def _array(image):
    # Calibration snapshots can be larger than analysis packets. Keep the
    # general perception decoder and its bounds independent of this workflow.
    try:
        with Image.open(
            BytesIO(_image_bytes(image)), formats=("JPEG", "PNG")
        ) as decoded:
            w, h = decoded.size
            if (
                min(w, h) < 64
                or max(w, h) > 3840
                or w * h > 3840 * 2160
                or getattr(decoded, "is_animated", False)
            ):
                raise ValueError("unsupported_calibration_image_size")
            return np.array(decoded.convert("RGB"))
    except (
        OSError,
        ValueError,
        SyntaxError,
        Image.DecompressionBombError,
        OverflowError,
    ) as exc:
        raise CalibrationError("invalid_capture_image") from exc


class References:
    """Only a local operator-installed, bounded manifest may provide private images."""

    def __init__(self, path):
        self.path = Path(path).resolve()

    def records(self):
        try:
            data = json.loads(
                _read_bounded(self.path / "manifest.json", MAX_REFERENCE_BYTES)
            )
        except FileNotFoundError:
            return []
        if not isinstance(data, dict) or data.get("template_id") != TEMPLATE_ID:
            raise CalibrationError("invalid_reference_manifest")
        raw_records = data.get("references", [])
        if not isinstance(raw_records, list) or len(raw_records) > 60:
            raise CalibrationError("invalid_reference_manifest")
        rows = []
        seen = set()
        for raw in raw_records:
            if not isinstance(raw, dict):
                raise CalibrationError("invalid_reference_manifest")
            ref, filename = raw.get("id"), raw.get("image_file")
            if (
                not isinstance(ref, str)
                or not 1 <= len(ref) <= 64
                or not all(c.isascii() and (c.isalnum() or c in "-_") for c in ref)
                or ref in seen
                or not isinstance(filename, str)
                or Path(filename).name != filename
                or Path(filename).suffix.lower() not in (".png", ".jpg", ".jpeg")
                or raw.get("plane_id") not in PLANE_POINTS
                or raw.get("source_id") not in SOURCES
                or raw.get("stream", "rgb") not in ("rgb", "ir")
            ):
                raise CalibrationError("invalid_reference_manifest")
            path = (self.path / filename).resolve()
            if path.parent != self.path or not path.is_file():
                raise CalibrationError("invalid_reference_manifest")
            try:
                if not all(
                    isinstance(raw.get(side), int) and 64 <= raw[side] <= 3840
                    for side in ("width", "height")
                ):
                    raise ValueError
                _validate_point_bounds(raw, raw.get("points", {}))
            except (TypeError, ValueError, KeyError):
                raise CalibrationError("invalid_reference_manifest") from None
            seen.add(ref)
            record = {
                key: raw[key]
                for key in (
                    "id",
                    "source_id",
                    "plane_id",
                    "image_file",
                    "width",
                    "height",
                    "points",
                )
            }
            record.update(
                description=str(raw.get("description", ""))[:500],
                stream=raw.get("stream", "rgb"),
                point_quality=raw.get("point_quality", {}),
                sha256=raw.get("sha256"),
                label=str(raw.get("label", ""))[:160],
                capture_guidance=str(raw.get("capture_guidance", ""))[:500],
                coverage=raw.get("coverage"),
            )
            rows.append(record)
        return rows

    def public(self):
        return [
            {key: value for key, value in row.items() if key != "image_file"}
            for row in self.records()
        ]

    def image(self, reference_id):
        row = next((r for r in self.records() if r["id"] == reference_id), None)
        if row is None:
            raise CalibrationError("reference_not_found")
        image = _read_image(self.path / row["image_file"])
        if row["sha256"] and sha256(_image_bytes(image)).hexdigest() != row["sha256"]:
            raise CalibrationError("reference_digest_mismatch")
        return image

    def propose(self, capture, image):
        """Match natural image features. Transferred points remain unconfirmed proposals."""
        try:
            references = [
                row
                for row in self.records()
                if row["source_id"] == capture["source_id"]
                and row["plane_id"] == capture["plane_id"]
                and row["stream"] == capture["modality"]
            ]
            if not references:
                return {}, None
            detector = cv2.SIFT_create(nfeatures=1200)
            target = cv2.cvtColor(_array(image), cv2.COLOR_RGB2GRAY)
            target_keys, target_desc = detector.detectAndCompute(target, None)
            if target_desc is None or len(target_keys) < 10:
                return {}, None
            matcher = cv2.BFMatcher(cv2.NORM_L2)
            best_points, best_score, best_id = {}, 0, None
            for record in references[:8]:
                ref_image = self.image(record["id"])
                source = cv2.cvtColor(_array(ref_image), cv2.COLOR_RGB2GRAY)
                if (source.shape[1], source.shape[0]) != (
                    record["width"],
                    record["height"],
                ):
                    continue
                usable = {
                    key: point
                    for key, point in record["points"].items()
                    if record.get("point_quality", {}).get(key)
                    in (None, "visible", "confirmed")
                }
                if len(usable) < 3:
                    continue
                roi = _hull(list(usable.values()))
                roi_area = cv2.contourArea(roi)
                if len(roi) < 3 or roi_area < source.size * 0.01:
                    continue
                mask = np.zeros_like(source)
                cv2.fillConvexPoly(mask, np.int32(roi), 255)
                source_keys, source_desc = detector.detectAndCompute(source, mask)
                if source_desc is None or len(source_keys) < 10:
                    continue

                def ratio_matches(first, second):
                    return {
                        m.queryIdx: m.trainIdx
                        for group in matcher.knnMatch(first, second, k=2)
                        if len(group) == 2
                        for m, n in [group]
                        if m.distance < 0.72 * n.distance
                    }

                forward = ratio_matches(source_desc, target_desc)
                backward = ratio_matches(target_desc, source_desc)
                pairs = [(i, j) for i, j in forward.items() if backward.get(j) == i]
                if len(pairs) < 10:
                    continue
                first = np.float64([source_keys[i].pt for i, _ in pairs])
                second = np.float64([target_keys[j].pt for _, j in pairs])
                matrix, keep = cv2.findHomography(first, second, cv2.RANSAC, 2.5)
                if matrix is None or keep is None:
                    continue
                keep = keep.reshape(-1).astype(bool)
                if keep.sum() < 10 or keep.mean() < 0.6:
                    continue
                hull = _hull(first[keep])
                if cv2.contourArea(hull) < roi_area * 0.35:
                    continue
                keys, values = list(usable), list(usable.values())
                proposals = {}
                if not keys:
                    continue
                translated = _project(matrix, values)
                for key, point, pixel in zip(keys, values, translated, strict=True):
                    if (
                        cv2.pointPolygonTest(hull, tuple(map(float, point)), True)
                        >= -min(20.0, math.sqrt(roi_area) * 0.06)
                        and 0 <= pixel[0] < target.shape[1]
                        and 0 <= pixel[1] < target.shape[0]
                    ):
                        proposals[key] = pixel.tolist()
                score = len(proposals) * 1000 + int(keep.sum())
                if proposals and score > best_score:
                    best_points, best_score, best_id = proposals, score, record["id"]
            return best_points, best_id
        except (CalibrationError, OSError, ValueError, cv2.error):
            return {}, None


class LiveCaptureCache:
    """Bounded copy of existing operator-only published images; no extra camera client."""

    def __init__(self):
        self._lock = Lock()
        self._frames = OrderedDict()

    def remember(self, packet, result):
        if (
            packet.source_id == "recording"
            or not packet.rgb
            or result.get("origin") != "upload"
        ):
            return
        ref = result.get("frame_ref")
        metadata = {
            "pose": result.get("pose"),
            "calibration": packet.calibration.model_dump(mode="json")
            if packet.calibration
            else None,
            "session_id": packet.session_id,
            "sequence": packet.sequence,
            "captured_ms": packet.captured_ms,
            "transport_epoch": packet.transport_epoch,
            "clock": "session_relative",
            "profile": packet.profile,
            "geometry": "packet_pixels",
            "published_preview": True,
            "device_identity": "packet_device" if packet.device_id else "session_only",
        }
        self._remember(
            result,
            packet.device_id or packet.session_id,
            ref if packet.device_id else None,
            metadata,
        )

    def remember_quest_environment(self, item, result):
        if not item.rgb or not item.rgb.valid or "rgb" not in result.get("images", {}):
            return
        metadata = {
            "session_id": item.session_id,
            "sequence": item.sequence,
            "clock": "provider_observation",
            "geometry": "quest_environment_rgb",
            "environment": result.get("environment_observation", {}),
            "calibration": None,
        }
        self._remember(result, "quest-environment", None, metadata)

    def _remember(self, result, device, ref, metadata):
        # Images are already encoded by the ordinary live path. Retain the exact source
        # pixels and prune using time/byte/count bounds, avoiding decode in live path.
        now = monotonic()
        frames = []
        for modality in ("rgb", "ir"):
            image = result.get("images", {}).get(modality)
            if not isinstance(image, str) or len(image) > MAX_IMAGE_BYTES * 4 / 3 + 100:
                continue
            info = {
                "source_id": result["source_id"],
                "device_id": device,
                "modality": modality,
                "width": result["width"],
                "height": result["height"],
                "frame_ref": ref if modality == "rgb" else None,
                "capture_metadata": metadata,
            }
            key = (
                info["source_id"],
                device,
                metadata["session_id"],
                metadata["sequence"],
                modality,
            )
            frames.append((key, now, info, image))
        if not self._lock.acquire(blocking=False):
            return
        try:
            for key, stamp, info, image in frames:
                self._frames[key] = (stamp, info, image)
                self._frames.move_to_end(key)
            stale = [k for k, (stamp, _, _) in self._frames.items() if now - stamp > 12]
            for k in stale:
                del self._frames[k]
            total = sum(len(item[2]) for item in self._frames.values())
            while len(self._frames) > 60 or total > 32 * 1024 * 1024:
                _, removed = self._frames.popitem(last=False)
                total -= len(removed[2])
        finally:
            self._lock.release()

    def get(self, request):
        ref = request.frame_ref.model_dump(mode="json") if request.frame_ref else None
        with self._lock:
            now = monotonic()
            candidates = [
                (info, image, stamp)
                for stamp, info, image in self._frames.values()
                if now - stamp <= (12 if ref else 3)
                and info["source_id"] == request.source_id
                and info["modality"] == request.modality
            ]
            if ref:
                if request.modality == "rgb":
                    candidates = [
                        item for item in candidates if item[0]["frame_ref"] == ref
                    ]
                else:
                    candidates = [
                        item
                        for item in candidates
                        if item[0]["device_id"] == ref["device_id"]
                        and item[0]["capture_metadata"]["session_id"]
                        == ref["session_id"]
                        and item[0]["capture_metadata"]["sequence"] == ref["sequence"]
                    ]
            elif (
                len(
                    {
                        (info["device_id"], info["capture_metadata"]["session_id"])
                        for info, _, _ in candidates
                    }
                )
                > 1
            ):
                raise CalibrationError("ambiguous_live_capture")
            if not candidates:
                raise CalibrationError("live_capture_unavailable")
            info, image, stamp = candidates[-1]
            selected = deepcopy(info)
        selected["capture_metadata"]["frame_selected_age_ms"] = (now - stamp) * 1000
        return selected, image


live_captures = LiveCaptureCache()


def _usb_capture(request):
    from .usb_provider import BridgeError, provider

    info = provider.status()
    session = info.get("session_id")
    if not session:
        raise CalibrationError("live_capture_unavailable")
    if request.source_id == "usb":
        sample = provider.preview_sample()
        if sample is None:
            raise CalibrationError("live_capture_unavailable")
        data, (native_session, sequence), received = sample
        if native_session != session or monotonic() - received > 2.5:
            raise CalibrationError("live_capture_unavailable")
        image = "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii")
        array = _array(image)
        h, w = array.shape[:2]
        meta = {
            "session_id": session,
            "sequence": sequence,
            "clock": "provider_receive_monotonic",
            "received_monotonic": received,
            "geometry": "usb_native_rgb_preview",
            "calibration": None,
            "provider_preview": info.get("preview_rgb"),
        }
        device = session
    else:
        try:
            pair = provider.latest_pair(session)
        except BridgeError:
            raise CalibrationError("live_capture_unavailable") from None
        array = pair.ir if request.modality == "ir" else pair.rgb
        h, w = array.shape[:2]
        image = "data:image/png;base64," + encoded(array)
        source_size = pair.ir_size if request.modality == "ir" else pair.rgb_size
        meta = {
            "session_id": session,
            "sequence": None,
            "captured_ms": pair.ir_ms if request.modality == "ir" else pair.color_ms,
            "clock": "provider_pair",
            "geometry": "usb_pair_letterbox",
            "source_size": source_size,
            "calibration": None,
            "streams": info.get("streams"),
        }
        device = pair.device
    return {
        "source_id": request.source_id,
        "device_id": device,
        "modality": request.modality,
        "width": w,
        "height": h,
        "frame_ref": None,
        "capture_metadata": meta,
    }, image


def capture_live(request):
    try:
        return live_captures.get(request)
    except CalibrationError as exc:
        if (
            str(exc) != "live_capture_unavailable"
            or request.frame_ref is not None
            or request.source_id not in ("usb", "rgbd")
        ):
            raise
    return _usb_capture(request)


def _validate_capture_image(info, image):
    raw = _image_bytes(image)
    digest = sha256(raw).hexdigest()
    if info.get("frame_ref") and info["frame_ref"]["sha256"] != digest:
        raise CalibrationError("capture_digest_mismatch")
    array = _array(image)
    if (array.shape[1], array.shape[0]) != (info["width"], info["height"]):
        raise CalibrationError("capture_size_mismatch")
    return raw, digest


def _scope(record):
    room = record.get("room")
    return (
        record["template_id"],
        room["building_id"] if room else None,
        room["level_id"] if room else None,
        record["room_id"],
    )


class RoomCalibrationStore:
    """Immutable profiles, shared measured geometry and resumable local sessions."""

    def __init__(self, path):
        self.path = Path(path).resolve()
        self.references = References(self.path / "references")

    @staticmethod
    def _retained_digests(state):
        return {
            capture["image_sha256"]
            for session in state["sessions"].values()
            for capture in session["captures"]
        } | {
            result["image_sha256"]
            for profile in state["profiles"].values()
            for result in profile["results"]
        }

    def _remove_unretained(self, digests, retained):
        for digest in digests - retained:
            try:
                self._image_path(digest).unlink(missing_ok=True)
            except OSError:
                continue

    @contextmanager
    def _locked(self, *, write=False, removed_digests=None, added_digests=None):
        if not write and not self.path.exists():
            yield {"schema_version": 1, "sessions": {}, "profiles": {}}
            return
        self.path.mkdir(parents=True, exist_ok=True)
        with (self.path / "state.lock").open("a+b") as lock:
            flock(lock, LOCK_EX if write else LOCK_SH)
            try:
                try:
                    state = json.loads(
                        _read_bounded(self.path / "state.json", MAX_STATE_BYTES)
                    )
                except FileNotFoundError:
                    state = {"schema_version": 1, "sessions": {}, "profiles": {}}
                except ValueError:
                    raise CalibrationError("calibration_storage_corrupt") from None
                if (
                    not isinstance(state, dict)
                    or state.get("schema_version") != 1
                    or not isinstance(state.get("sessions"), dict)
                    or not isinstance(state.get("profiles"), dict)
                ):
                    raise CalibrationError("calibration_storage_corrupt")
                for collection in ("sessions", "profiles"):
                    for record in state[collection].values():
                        record.setdefault("stations", [])
                original_digests = (
                    self._retained_digests(state)
                    if added_digests is not None
                    else set()
                )
                committed = False
                try:
                    yield state
                    if write:
                        data = json.dumps(
                            state,
                            ensure_ascii=False,
                            allow_nan=False,
                            separators=(",", ":"),
                        ).encode()
                        if len(data) > MAX_STATE_BYTES:
                            raise CalibrationError("calibration_storage_limit")
                        _write(self.path / "state.json", data, replace=True)
                        committed = True
                        if removed_digests:
                            self._remove_unretained(
                                removed_digests, self._retained_digests(state)
                            )
                finally:
                    if not committed and added_digests:
                        self._remove_unretained(added_digests, original_digests)
            finally:
                flock(lock, LOCK_UN)

    @staticmethod
    def _session(state, session_id, *, editable=False):
        session = state["sessions"].get(session_id)
        if session is None:
            raise CalibrationError("session_not_found")
        if editable and session["state"] == "committed":
            raise CalibrationError("session_committed")
        return session

    @staticmethod
    def _capture(session, capture_id):
        capture = next((c for c in session["captures"] if c["id"] == capture_id), None)
        if capture is None:
            raise CalibrationError("capture_not_found")
        return capture

    @staticmethod
    def _latest(state, record):
        return max(
            (p for p in state["profiles"].values() if _scope(p) == _scope(record)),
            key=lambda p: p["revision"],
            default=None,
        )

    @staticmethod
    def _station(session, station_id):
        station = next((s for s in session["stations"] if s["id"] == station_id), None)
        if station is None:
            raise CalibrationError("station_not_found")
        return station

    @staticmethod
    def _refresh_stations(session):
        if not session["stations"]:
            return
        geometry = session["geometry"] or build_geometry(
            session["measurements"],
            session["cabinet_flush_confirmed"],
            session.get("rectangle_mode", False),
        )
        by_capture = {r["capture_id"]: r for r in session["results"]}
        for station in session["stations"]:
            scene = RoomCalibrationStore._capture(session, station["scene_capture_id"])
            station.update(
                position_cm=None,
                heading_cm=None,
                heading_deg=None,
                status="awaiting_scene_calibration",
            )
            try:
                _station_scene_bounds(scene, station["position"], station["heading"])
                scene_result = by_capture.get(scene["id"]) or _result(scene, geometry)
                if scene_result["status"] in ("calibrated", "validated"):
                    matrix = np.asarray(scene_result["homography"], dtype=np.float64)
                    position, heading = _project(
                        matrix, [station["position"], station["heading"]]
                    )
                    delta = heading - position
                    if np.linalg.norm(delta) > 1e-8:
                        station.update(
                            position_cm=position.tolist(),
                            heading_cm=heading.tolist(),
                            heading_deg=math.degrees(math.atan2(delta[1], delta[0]))
                            % 360,
                        )
            except (CalibrationError, cv2.error, np.linalg.LinAlgError):
                pass
            linked_captures = [
                capture
                for capture in session["captures"]
                if capture.get("station_id") == station["id"]
            ]
            stable_devices = {
                capture["device_id"]
                for capture in linked_captures
                if capture.get("capture_metadata", {}).get("device_identity")
                == "packet_device"
            }
            station["robot_device_id"] = next(iter(stable_devices), None)
            station["robot_device_identity"] = None
            if stable_devices:
                station["robot_device_identity"] = "packet_device"
            elif linked_captures:
                station["robot_device_identity"] = (
                    "session_only"
                    if all(
                        capture.get("capture_metadata", {}).get("device_identity")
                        == "session_only"
                        for capture in linked_captures
                    )
                    else "unknown"
                )
            qualified = any(
                by_capture.get(capture["id"], {}).get("status")
                in ("calibrated", "validated")
                for capture in linked_captures
            )
            if station["position_cm"] is not None:
                if station["cabinet_distance_cm"] is None:
                    station["status"] = "awaiting_distance"
                elif not linked_captures:
                    station["status"] = "awaiting_cabinet_capture"
                elif qualified:
                    station["status"] = "complete"
                else:
                    station["status"] = "awaiting_cabinet_calibration"
            for capture in linked_captures:
                result = by_capture.get(capture["id"])
                if result:
                    result["guided_station_status"] = (
                        "awaiting_cabinet_calibration"
                        if station["status"] == "complete"
                        and result["status"] not in ("calibrated", "validated")
                        else station["status"]
                    )

    @staticmethod
    def _edited(session):
        session.update(
            state="draft",
            revision=session["revision"] + 1,
            updated_at=_stamp(),
            results=[],
            geometry=None,
        )
        RoomCalibrationStore._refresh_stations(session)

    def sessions(self):
        with self._locked() as state:
            return sorted(
                deepcopy(list(state["sessions"].values())),
                key=lambda s: s["updated_at"],
                reverse=True,
            )

    def get_session(self, session_id):
        with self._locked() as state:
            return deepcopy(self._session(state, session_id))

    def profiles(self):
        with self._locked() as state:
            return sorted(
                deepcopy(list(state["profiles"].values())),
                key=lambda p: p["created_at"],
                reverse=True,
            )

    def get_profile(self, profile_id):
        with self._locked() as state:
            profile = state["profiles"].get(profile_id)
            if profile is None:
                raise CalibrationError("profile_not_found")
            return deepcopy(profile)

    def begin(self, request):
        now = _stamp()
        session = {
            "id": token_hex(16),
            "room_id": request.room_id,
            "template_id": request.template_id,
            "room": request.room.model_dump(mode="json") if request.room else None,
            "created_at": now,
            "updated_at": now,
            "revision": 1,
            "state": "draft",
            "measurements": {},
            "rectangle_mode": request.rectangle_mode,
            "cabinet_flush_confirmed": False,
            "captures": [],
            "stations": [],
            "results": [],
            "geometry": None,
            "profile_id": None,
            "base_profile_id": None,
        }
        with self._locked(write=True) as state:
            if len(state["sessions"]) >= MAX_SESSIONS:
                raise CalibrationError("calibration_session_capacity")
            latest = self._latest(state, session)
            if latest:
                previous = self._session(state, latest["session_id"])
                session.update(
                    base_profile_id=latest["id"],
                    measurements=deepcopy(latest["measurements"]),
                    cabinet_flush_confirmed=latest["cabinet_flush_confirmed"],
                    captures=deepcopy(previous["captures"]),
                    stations=deepcopy(previous["stations"]),
                )
                if "station_heading_corrections" in latest:
                    session["station_heading_corrections"] = deepcopy(
                        latest["station_heading_corrections"]
                    )
                self._refresh_stations(session)
            state["sessions"][session["id"]] = session
            return deepcopy(session)

    def measure(self, session_id, request):
        with self._locked(write=True) as state:
            session = self._session(state, session_id, editable=True)
            for key in request.remove:
                session["measurements"].pop(key, None)
            session["measurements"].update(request.values)
            if request.rectangle_mode is not None:
                session["rectangle_mode"] = request.rectangle_mode
            if request.cabinet_flush_confirmed is not None:
                session["cabinet_flush_confirmed"] = request.cabinet_flush_confirmed
            self._edited(session)
            return deepcopy(session)

    def delete_session(self, session_id):
        removed = set()
        with self._locked(write=True, removed_digests=removed) as state:
            session = self._session(state, session_id, editable=True)
            removed.update(capture["image_sha256"] for capture in session["captures"])
            del state["sessions"][session_id]
            return {"deleted": session_id}

    def delete_capture(self, session_id, capture_id):
        removed = set()
        with self._locked(write=True, removed_digests=removed) as state:
            session = self._session(state, session_id, editable=True)
            capture = self._capture(session, capture_id)
            if any(
                station["scene_capture_id"] == capture_id
                for station in session["stations"]
            ):
                raise CalibrationError("station_scene_in_use")
            removed.add(capture["image_sha256"])
            session["captures"].remove(capture)
            self._edited(session)
            return deepcopy(session)

    def upsert_station(self, session_id, request):
        with self._locked(write=True) as state:
            session = self._session(state, session_id, editable=True)
            scene = self._capture(session, request.scene_capture_id)
            _station_scene_bounds(scene, request.position, request.heading)
            station = request.model_dump(mode="json")
            if request.id is None:
                if len(session["stations"]) >= MAX_STATIONS:
                    raise CalibrationError("calibration_station_capacity")
                station["id"] = token_hex(16)
                session["stations"].append(station)
            else:
                previous = self._station(session, request.id)
                if any(
                    capture.get("station_id") == request.id
                    for capture in session["captures"]
                ) and any(
                    previous[key] != station[key]
                    for key in ("source_id", "scene_capture_id", "position", "heading")
                ):
                    raise CalibrationError("station_in_use")
                previous.update(station)
                station = previous
            station.update(
                scene_frame_ref=deepcopy(scene.get("frame_ref")),
                scene_image_sha256=scene["image_sha256"],
                position_reference="front_center_floor_projection",
                cabinet_distance_reference="perpendicular_to_cabinet_front",
                heading_reference="local_floor_a_to_b_degrees",
            )
            self._edited(session)
            return deepcopy(session)

    def correct_station_heading(self, session_id, station_id, request):
        with self._locked(write=True) as state:
            session = self._session(state, session_id, editable=True)
            base = self._latest(state, session)
            if base is None or session["base_profile_id"] is None:
                raise CalibrationError("station_heading_clone_required")
            if (
                base["id"] != session["base_profile_id"]
                or base["id"] != request.base_profile_id
            ):
                raise CalibrationError("profile_revision_conflict")
            station = self._station(session, station_id)
            previous = self._session(state, base["session_id"])
            original = self._station(previous, station_id)
            scene = self._capture(session, request.scene_capture_id)
            original_scene = self._capture(previous, original["scene_capture_id"])
            identity_fields = (
                "source_id",
                "position",
                "scene_capture_id",
                "scene_frame_ref",
                "scene_image_sha256",
            )
            if (
                any(station.get(key) != original.get(key) for key in identity_fields)
                or scene != original_scene
                or scene["id"] != station["scene_capture_id"]
                or scene["image_sha256"] != request.scene_image_sha256
                or station["scene_image_sha256"] != request.scene_image_sha256
            ):
                raise CalibrationError("station_heading_evidence_changed")
            if not any(c.get("station_id") == station_id for c in previous["captures"]):
                raise CalibrationError("station_heading_evidence_changed")
            if [
                c for c in session["captures"] if c.get("station_id") == station_id
            ] != [c for c in previous["captures"] if c.get("station_id") == station_id]:
                raise CalibrationError("station_heading_evidence_changed")
            if list(request.expected_heading) != station["heading"]:
                raise CalibrationError("station_heading_conflict")
            if math.dist(station["position"], request.heading) < 3:
                raise CalibrationError("station_heading_not_resolved")
            _station_scene_bounds(scene, station["position"], request.heading)
            digest = scene["image_sha256"]
            if (
                sha256(
                    _read_bounded(self._image_path(digest), MAX_IMAGE_BYTES)
                ).hexdigest()
                != digest
            ):
                raise CalibrationError("capture_digest_mismatch")
            station["heading"] = list(request.heading)
            self._edited(session)
            session.setdefault("station_heading_corrections", []).append(
                {
                    "station_id": station_id,
                    "source_id": station["source_id"],
                    "base_profile_id": base["id"],
                    "scene_capture_id": scene["id"],
                    "scene_image_sha256": digest,
                    "previous_heading": list(request.expected_heading),
                    "heading": list(request.heading),
                    "reason": request.reason.strip(),
                    "corrected_at": session["updated_at"],
                    "session_id": session_id,
                    "session_revision": session["revision"],
                }
            )
            return deepcopy(session)

    def delete_station(self, session_id, station_id):
        with self._locked(write=True) as state:
            session = self._session(state, session_id, editable=True)
            station = self._station(session, station_id)
            if any(
                capture.get("station_id") == station_id
                for capture in session["captures"]
            ):
                raise CalibrationError("station_in_use")
            session["stations"].remove(station)
            self._edited(session)
            return deepcopy(session)

    def _image_path(self, digest):
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise CalibrationError("invalid_capture_digest")
        return self.path / "images" / digest

    def _store_image(self, digest, raw):
        path = self._image_path(digest)
        if path.exists():
            if sha256(_read_bounded(path, MAX_IMAGE_BYTES)).hexdigest() != digest:
                raise CalibrationError("capture_digest_mismatch")
            return False
        used = (
            sum(p.stat().st_size for p in path.parent.iterdir() if p.is_file())
            if path.parent.exists()
            else 0
        )
        if used + len(raw) > 512 * 1024 * 1024:
            raise CalibrationError("calibration_image_capacity")
        _write(path, raw, replace=False)
        return True

    def add_capture(self, session_id, request, info, image):
        if (
            info["source_id"] != request.source_id
            or info["modality"] != request.modality
        ):
            raise CalibrationError("capture_source_mismatch")
        if request.native_resolution and (
            info.get("frame_ref") is not None
            or info.get("capture_metadata", {}).get("geometry")
            != "xiaomi_native_snapshot"
        ):
            raise CalibrationError("native_snapshot_identity_mismatch")
        raw, digest = _validate_capture_image(info, image)
        capture = {
            **info,
            "id": token_hex(16),
            "plane_id": request.plane_id,
            "role": request.role,
            "image_sha256": digest,
            "created_at": _stamp(),
            "confirmed": False,
            "points": {},
            "tape": None,
            "reference_id": None,
            "station_id": request.station_id,
            "xiaomi_view": request.xiaomi_view.model_dump(mode="json")
            if request.xiaomi_view
            else None,
            "xiaomi_view_origin": "operator" if request.xiaomi_view else None,
        }
        points, reference_id = self.references.propose(capture, image)
        capture.update(points=points, reference_id=reference_id)
        added_digests = set()
        with self._locked(write=True, added_digests=added_digests) as state:
            session = self._session(state, session_id, editable=True)
            if request.station_id is not None:
                station = self._station(session, request.station_id)
                if station["source_id"] != request.source_id:
                    raise CalibrationError("station_source_mismatch")
                if (
                    station.get("robot_device_id") is not None
                    and info.get("capture_metadata", {}).get("device_identity")
                    == "packet_device"
                    and info["device_id"] != station["robot_device_id"]
                ):
                    raise CalibrationError("station_device_mismatch")
                scene = self._capture(session, station["scene_capture_id"])
                _station_scene_bounds(scene, station["position"], station["heading"])
            if session.get("rectangle_mode"):
                fit = PLANE_POINTS[capture["plane_id"]][0]
                _, natural = NATURAL_FIELDS[capture["plane_id"]]
                capture["points"] = {
                    key: point
                    for key, point in capture["points"].items()
                    if key in (*fit, *natural)
                }
            if len(session["captures"]) >= MAX_CAPTURES:
                raise CalibrationError("calibration_capture_capacity")
            if any(
                row["source_id"] == capture["source_id"]
                and row["plane_id"] == capture["plane_id"]
                and row["modality"] == capture["modality"]
                and row["image_sha256"] == digest
                for row in session["captures"]
            ):
                raise CalibrationError("duplicate_capture")
            if self._store_image(digest, raw):
                added_digests.add(digest)
            session["captures"].append(capture)
            self._edited(session)
            return deepcopy(session)

    def image(self, session_id, capture_id):
        with self._locked() as state:
            session = self._session(state, session_id)
            capture = self._capture(session, capture_id)
            digest = capture["image_sha256"]
            image = _read_image(self._image_path(digest))
            if sha256(_image_bytes(image)).hexdigest() != digest:
                raise CalibrationError("capture_digest_mismatch")
            return image

    def correspond(self, session_id, request):
        with self._locked(write=True) as state:
            session = self._session(state, session_id, editable=True)
            capture = self._capture(session, request.capture_id)
            points = {k: list(v) for k, v in request.points.items()}
            tape = request.tape.model_dump(mode="json") if request.tape else None
            region = request.cabinet_region or capture.get("cabinet_region")
            if region == "right_door" and (
                capture["plane_id"] != "cabinet" or not session.get("rectangle_mode")
            ):
                raise CalibrationError("invalid_cabinet_region")
            _validate_point_bounds({**capture, "cabinet_region": region}, points, tape)
            capture.update(
                points=points,
                tape=tape,
                confirmed=request.confirmed,
                cabinet_region=region,
            )
            self._edited(session)
            return deepcopy(session)

    def solve(self, session_id, *, validate=False):
        with self._locked(write=True) as state:
            session = self._session(state, session_id, editable=True)
            geometry, results = solve_session(session)
            qualified = (
                "validated"
                if any(r["status"] == "validated" for r in results)
                else (
                    "calibrated"
                    if any(r["status"] == "calibrated" for r in results)
                    else "provisional"
                )
            )
            status = qualified if validate else "solved"
            session.update(
                geometry=geometry,
                results=results,
                state=status,
                updated_at=_stamp(),
                revision=session["revision"] + 1,
            )
            self._refresh_stations(session)
            return deepcopy(session)

    def commit(self, session_id):
        with self._locked(write=True) as state:
            session = self._session(state, session_id)
            if session["state"] == "committed":
                return deepcopy(session)
            if session["state"] not in ("calibrated", "validated") or not any(
                r["status"] in ("calibrated", "validated") for r in session["results"]
            ):
                raise CalibrationError("validation_required")
            if any(station["status"] != "complete" for station in session["stations"]):
                raise CalibrationError("station_calibration_incomplete")
            latest = self._latest(state, session)
            if (latest["id"] if latest else None) != session["base_profile_id"]:
                raise CalibrationError("profile_revision_conflict")
            if len(state["profiles"]) >= MAX_PROFILES:
                raise CalibrationError("calibration_profile_capacity")
            profile = {
                key: deepcopy(session[key])
                for key in (
                    "room_id",
                    "room",
                    "template_id",
                    "measurements",
                    "cabinet_flush_confirmed",
                    "geometry",
                    "results",
                    "stations",
                )
            }
            if "station_heading_corrections" in session:
                profile["station_heading_corrections"] = deepcopy(
                    session["station_heading_corrections"]
                )
            profile.update(
                id=token_hex(16),
                revision=latest["revision"] + 1 if latest else 1,
                session_id=session_id,
                status=session["state"],
                created_at=_stamp(),
                previous_profile_id=latest["id"] if latest else None,
                rectangle_mode=session.get("rectangle_mode", False),
            )
            state["profiles"][profile["id"]] = profile
            session.update(
                profile_id=profile["id"],
                state="committed",
                updated_at=_stamp(),
                revision=session["revision"] + 1,
            )
            return deepcopy(session)

    def verify_capture(self, profile_id, capture):
        profile = self.get_profile(profile_id)
        if any(
            capture["image_sha256"] == row.get("image_sha256")
            for row in profile["results"]
        ):
            raise CalibrationError("verification_requires_new_capture")
        result = _result(capture, profile["geometry"])
        result["verification_passed"] = (
            result["reason"] == "points_passed_awaiting_independent_capture"
            or result["status"] == "validated"
            and result["validation_kind"]
            in (
                RECTANGLE_TAPE_VALIDATION,
                RECTANGLE_NATURAL_VALIDATION,
                RECTANGLE_COMBINED_VALIDATION,
            )
        )
        result["verification_scope"] = "single_observed_plane"
        return {
            "profile_id": profile_id,
            "profile_revision": profile["revision"],
            "result": result,
        }
