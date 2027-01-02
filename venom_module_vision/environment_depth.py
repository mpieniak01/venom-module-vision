"""Quest environment depth v1, independent of stereo and room geometry."""

from base64 import b64decode
from math import hypot
from typing import Annotated, Literal

import cv2
import numpy as np
from pydantic import Field, model_validator

from .frames import decode, preview
from .sources import Contract, Id, Image64, Intrinsics

Ns = Annotated[str, Field(pattern=r"^(0|[1-9][0-9]{0,18})$")]
Dimension = Annotated[int, Field(ge=1, le=1920)]
Sequence = Annotated[int, Field(ge=1, le=2**53 - 1)]


class Timestamp(Contract):
    ns: Ns | None = None
    clock_domain: Id
    kind: Literal["exposure", "sample", "predicted", "unknown"]
    uncertainty_ns: Ns | None = None

    @model_validator(mode="after")
    def known_time(self):
        if self.kind != "unknown" and self.ns is None:
            raise ValueError("timestamp_required")
        return self


class CameraCalibration(Intrinsics):
    frame_id: Id | None = None


class ImageRecord(Contract):
    timestamp: Timestamp
    valid: bool
    width: Dimension
    height: Dimension
    calibration: CameraCalibration | None = None
    frame_id: Id | None = None

    @model_validator(mode="after")
    def check_calibration(self):
        if self.width * self.height > 1920 * 1080:
            raise ValueError("image_size")
        if self.calibration and (
            self.calibration.cx >= self.width
            or self.calibration.cy >= self.height
            or (
                self.frame_id
                and self.calibration.frame_id
                and self.frame_id != self.calibration.frame_id
            )
        ):
            raise ValueError("invalid_calibration")
        return self


class Camera2CaptureMetadata(Contract):
    source_width: Dimension
    source_height: Dimension
    sampling_step: Annotated[int, Field(ge=1, le=16)]
    image_crop_region: tuple[int, int, int, int]
    received_elapsed_realtime_ns: Ns
    matched_sensor_timestamp_ns: Ns | None = None
    scaler_crop_region: tuple[int, int, int, int] | None = None
    distortion_correction_mode: int | None = None
    exposure_ns: Ns | None = None
    rolling_shutter_skew_ns: Ns | None = None
    lens_intrinsic_calibration: tuple[float, float, float, float, float] | None = None
    distortion: tuple[float, ...] | None = Field(default=None, max_length=16)


class RGBGeometry(Contract):
    projection_source: Literal["camera2_factory"]
    lens_pose_reference: Literal["gyroscope", "undefined", "primary_camera"]
    lens_pose_rotation_xyzw: tuple[float, float, float, float] | None = None
    lens_pose_translation_m: tuple[float, float, float] | None = None
    distortion: tuple[float, ...] | None = Field(default=None, max_length=16)
    lens_intrinsic_calibration: tuple[float, float, float, float, float] | None = None
    pre_correction_active_array: tuple[int, int, int, int] | None = None
    capture_metadata: Camera2CaptureMetadata | None = None


class PCAGeometry(Contract):
    projection_source: Literal["meta_passthrough_camera_access"]
    tracking_frame_id: Id
    position_m: tuple[float, float, float]
    orientation_xyzw: tuple[float, float, float, float]
    pose_timestamp: Timestamp
    sensor_focal_length: tuple[float, float]
    sensor_principal_point: tuple[float, float]
    sensor_resolution: tuple[Dimension, Dimension]
    lens_position_m: tuple[float, float, float]
    lens_orientation_xyzw: tuple[float, float, float, float]


class DepthGeometry(Contract):
    depth_kind: Literal["axial_z_m"]
    projection_source: Literal["meta_depth_view_projection"]
    tracking_frame_id: Id
    position_m: tuple[float, float, float]
    orientation_xyzw: tuple[float, float, float, float]
    view_projection_row_major: tuple[float, ...] = Field(min_length=16, max_length=16)
    sample_timestamp: Timestamp | None = None
    sample_association: Literal["sdk_texture_view_projection"] | None = None
    source_width: Dimension | None = None
    source_height: Dimension | None = None
    sampling_step: Annotated[int, Field(ge=1, le=16)] | None = None


class RGBRecord(ImageRecord):
    jpeg_base64: Image64 | None = None
    geometry: (
        Annotated[RGBGeometry | PCAGeometry, Field(discriminator="projection_source")]
        | None
    ) = None

    @model_validator(mode="after")
    def payload(self):
        if self.valid != (self.jpeg_base64 is not None):
            raise ValueError("rgb_validity_mismatch")
        return self


class DepthRecord(ImageRecord):
    encoding: Literal["float32-le-meters", "float32-le-relative"]
    data_base64: Annotated[str, Field(max_length=11 * 1024 * 1024)] | None = None
    geometry: DepthGeometry | None = None

    @model_validator(mode="after")
    def payload(self):
        if self.valid != (self.data_base64 is not None):
            raise ValueError("depth_validity_mismatch")
        return self


class PoseRecord(Contract):
    timestamp: Timestamp
    valid: bool
    frame_id: Id | None = None
    optical_frame_id: Id | None = None
    position_m: list[float] | None = Field(default=None, min_length=3, max_length=3)
    orientation_xyzw: list[float] | None = Field(
        default=None, min_length=4, max_length=4
    )

    @model_validator(mode="after")
    def pose_geometry(self):
        if self.valid:
            if (
                not self.frame_id
                or self.position_m is None
                or self.orientation_xyzw is None
            ):
                raise ValueError("incomplete_pose")
            if abs(hypot(*self.orientation_xyzw) - 1) > 1e-3:
                raise ValueError("unit_quaternion_required")
        elif self.position_m is not None or self.orientation_xyzw is not None:
            raise ValueError("invalid_pose_geometry")
        return self


class RigidTransform(Contract):
    translation_m: tuple[float, float, float]
    orientation_xyzw: tuple[float, float, float, float]

    @model_validator(mode="after")
    def rigid(self):
        if (
            abs(hypot(*self.orientation_xyzw) - 1) > 1e-3
            or hypot(*self.translation_m) > 10
        ):
            raise ValueError("invalid_rigid_transform")
        return self


class EnvironmentGeometry(Contract):
    camera_model: Literal["undistorted_pinhole_axial_z"]
    convention: Literal["optical_to_optical_xyzw"]
    rgb_frame_id: Id
    depth_frame_id: Id
    clock_domain: Id
    depth_to_rgb: RigidTransform


class EnvironmentStop(Contract):
    version: Literal[1]
    source_id: Literal["quest"]
    session_id: Id
    scope: Literal["operator"]


class EnvironmentObservation(EnvironmentStop):
    sequence: Sequence
    tracking_epoch: Id
    control_id: Id | None = None
    control_revision: Sequence | None = None
    rgb: RGBRecord | None = None
    depth: DepthRecord | None = None
    pose: PoseRecord | None = None
    geometry: EnvironmentGeometry | None = None

    @model_validator(mode="after")
    def records(self):
        if (self.control_id is None) != (self.control_revision is None):
            raise ValueError("incomplete_control_identity")
        if self.rgb is None and self.depth is None and self.pose is None:
            raise ValueError("empty_observation")
        return self


def _depth_preview(record):
    raw = b64decode(record.data_base64, validate=True)
    if len(raw) != record.width * record.height * 4:
        raise ValueError("depth_payload_size")
    depth = np.frombuffer(raw, dtype="<f4").reshape(record.height, record.width)
    mask = np.isfinite(depth) & (depth > 0) & (depth <= 1000)
    if not mask.any():
        return None, 0.0, None
    if record.encoding == "float32-le-meters":
        near, far = 0.0, 5.0
    else:
        near, far = map(float, np.percentile(depth[mask], [2, 98]))
    scale = np.zeros(depth.shape, dtype=np.uint8)
    scale[mask] = (
        (1 - np.clip((depth[mask] - near) / max(far - near, 1e-6), 0, 1)) * 255
    ).astype(np.uint8)
    rgb = cv2.cvtColor(cv2.applyColorMap(scale, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
    rgb[~mask] = 0
    return preview(rgb), float(mask.mean()), {"near": near, "far": far}


def build_preview(item: EnvironmentObservation, analyze_rgb=None):
    """Build only the current envelope, without carrying samples across epochs."""
    meta = item.model_dump(
        exclude={
            "rgb": {"jpeg_base64"},
            "depth": {"data_base64"},
            "control_id": True,
            "control_revision": True,
        },
        exclude_none=True,
    )
    meta["map_status"] = "unqualified"
    # Native depth and tracking refer to provider coordinates. Qualification,
    # clock mapping and spatial registration evidence must exist independently
    # before spatial_observation may project this packet into a shared map.
    images = {}
    analysis = {}
    if item.rgb and item.rgb.valid:
        rgb = decode(item.rgb.jpeg_base64, "rgb")
        if rgb.shape[:2] != (item.rgb.height, item.rgb.width):
            raise ValueError("rgb_size_mismatch")
        images["rgb"] = preview(rgb, jpeg=True)
        if analyze_rgb is not None:
            analysis = analyze_rgb(rgb) or {}
            images.update(analysis.pop("images", {}))
    if item.depth and item.depth.valid:
        image, coverage, legend = _depth_preview(item.depth)
        meta["depth"].update(valid_fraction=coverage, legend=legend)
        if image:
            images["environment_depth"] = image
    size = item.rgb if "rgb" in images else item.depth
    return {
        "source_id": "quest",
        "session_id": item.session_id,
        "sequence": item.sequence,
        # Individual observations carry timestamp strings in provider clock
        # domains; a common capture timestamp cannot be inferred.
        "captured_ms": None,
        "profile": "raw",
        "quest_profile": "environment",
        "quest_scope": item.scope,
        "origin": "upload",
        "width": size.width if size else 1,
        "height": size.height if size else 1,
        "images": images,
        "environment_observation": meta,
        "objects": [],
        "camera": {"state": "unknown", "dx_px": 0, "dy_px": 0},
        "depth_kind": "none",
        "diagnostics": {
            "elapsed_ms": 0,
            "inference_ms": 0,
            "skew_ms": None,
            "device": "native",
        },
        **analysis,
    }


def invalidate_repeated_samples(result: dict, repeated: set[str]):
    """Keep distinct modalities fresh without renewing a frozen measurement."""
    meta = result["environment_observation"]
    for modality in repeated:
        meta[modality]["fresh"] = False
    if "depth" in repeated:
        result["images"].pop("environment_depth", None)
    if "rgb" in repeated:
        for layer in ("rgb", "segmentation", "depth"):
            result["images"].pop(layer, None)
        result.update(profile="raw", objects=[], depth_kind="none")
        result.pop("quality", None)
        if depth := meta.get("depth"):
            result.update(width=depth["width"], height=depth["height"])
