"""Offline measurement of explicitly recorded, registered sensor depth."""

from typing import Annotated

import numpy as np
from pydantic import Field, model_validator

from .frames import Frame, check_size, unpack
from .sources import MAX_BODY, SOURCES, Calibration, Contract, Id, Packet


class DepthCalibration(Contract):
    """Independently recorded expected calibration and image size."""

    calibration_id: Id
    source_id: Id
    width: int
    height: int
    calibration: Calibration
    invalid_depth_mm: tuple[Annotated[int, Field(ge=1, le=65535)], ...] = ()

    @model_validator(mode="after")
    def check_calibration(self):
        check_size(self.width, self.height)
        lens = self.calibration.intrinsics
        if not self.calibration.depth_aligned or lens is None:
            raise ValueError("registered_depth_with_intrinsics_required")
        if lens.cx >= self.width or lens.cy >= self.height:
            raise ValueError("intrinsics_outside_expected_frame")
        if len(set(self.invalid_depth_mm)) != len(self.invalid_depth_mm):
            raise ValueError("duplicate_invalid_depth_value")
        return self


class DepthReference(Contract):
    """Measured optical z of a flat target within the RGB image ROI."""

    reference_m: float = Field(gt=0, le=65.535)
    roi: tuple[int, int, int, int]

    @model_validator(mode="after")
    def check_roi(self):
        left, top, right, bottom = self.roi
        if left < 0 or top < 0 or right <= left or bottom <= top:
            raise ValueError("invalid_roi")
        return self


def measure_frame(
    frame: Frame, expected: DepthCalibration, reference: DepthReference
) -> dict:
    """Compare only the registered uint16 (mm) depth channel to reference z."""
    if frame.depth is None:
        raise ValueError("sensor_depth_required")
    if frame.calibration != expected.calibration:
        raise ValueError("calibration_metadata_mismatch")

    shape = (expected.height, expected.width)
    if frame.rgb.shape != (*shape, 3) or frame.depth.shape != shape:
        raise ValueError("registered_depth_resolution_mismatch")
    if frame.depth.dtype != np.uint16:
        raise ValueError("sensor_depth_must_be_uint16_mm")

    left, top, right, bottom = reference.roi
    if right > expected.width or bottom > expected.height:
        raise ValueError("roi_outside_frame")
    roi = frame.depth[top:bottom, left:right]
    zero = roi == 0
    device_invalid = np.isin(roi, expected.invalid_depth_mm)
    valid = ~(zero | device_invalid)
    samples = roi[valid]
    mae = p95 = None
    if samples.size:
        error_m = np.abs(samples.astype(np.float64) / 1000 - reference.reference_m)
        mae = float(error_m.mean())
        p95 = float(np.percentile(error_m, 95))

    return {
        "status": "measured" if samples.size else "no_valid_depth",
        "depth_kind": "sensor",
        "physical_qualification": "unverified",
        "expected_calibration_id": expected.calibration_id,
        "calibration_metadata_match": True,
        "width": expected.width,
        "height": expected.height,
        "expected_calibration": expected.calibration.model_dump(mode="json"),
        "reference_m": reference.reference_m,
        "roi": list(reference.roi),
        "roi_pixels": int(roi.size),
        "valid_pixels": int(samples.size),
        "zero_pixels": int(zero.sum()),
        "device_invalid_pixels": int(device_invalid.sum()),
        "invalid_depth_mm": list(expected.invalid_depth_mm),
        "coverage": float(samples.size / roi.size),
        "mae_m": mae,
        "p95_abs_error_m": p95,
    }


def qualify_packet(
    packet: Packet, expected: DepthCalibration, reference: DepthReference
) -> dict:
    """Use the production decoder and disallow inferred or demo-only depth."""
    if len(packet.model_dump_json(exclude_none=True).encode("utf-8")) > MAX_BODY:
        raise ValueError("packet_body_too_large")
    source = packet.validate_source(SOURCES)
    if packet.rgb is None or packet.depth is None:
        raise ValueError("recorded_sensor_depth_packet_required")
    if "metric_depth" not in source.capabilities or source.id != expected.source_id:
        raise ValueError("depth_source_mismatch")
    if packet.calibration != expected.calibration:
        raise ValueError("calibration_metadata_mismatch")

    # unpack validates channel formats, RGB-depth sizes and lens location.
    # No call to depth.resolve(), stereo or a learning-based depth model.
    frame = unpack(packet, source)
    return {
        "schema_version": 1,
        "source_id": packet.source_id,
        "session_id": packet.session_id,
        "sequence": packet.sequence,
        "captured_ms": packet.captured_ms,
        "depth_captured_ms": packet.timestamps["depth"],
        **measure_frame(frame, expected, reference),
    }
