"""Opt-in registration of independently qualified Quest environment samples."""

from base64 import b64decode
from hashlib import sha256
from typing import Annotated, Literal

import numpy as np
from pydantic import Field

from . import sources
from .depth_qualification import DepthCalibration, DepthReference, measure_frame
from .environment_depth import EnvironmentObservation
from .frames import Frame, check_size, decode, encoded
from .geometry import (
    calibration_digest,
    image_digest,
    optical_to_local,
    project_depth_pixels,
)
from .map_catalog import MapCatalog
from .shared_space import SharedSpaceCatalog
from .sources import Calibration, Contract, Id, Intrinsics, Packet, Pose
from .spatial_map import Digest, Identifier, canonical_json
from .spatial_observation import (
    MIN_COVERAGE,
    MIN_SAMPLES,
    MaskEvidence,
    ProjectionEvidence,
    observe_registered_quest,
)


class ReferenceSelection(Contract):
    session_id: Id
    tracking_epoch: Id
    mode: Literal["native", "registered"] = "registered"


class MeasurementRequest(Contract):
    reference_id: Id
    calibration: DepthCalibration
    reference: DepthReference
    geometry_sha256: Digest


class SpaceReference(Contract):
    space_id: Identifier
    revision: Identifier
    sha256: Digest


class ProjectionRequest(Contract):
    reference_id: Id
    geometry_sha256: Digest
    evidence_sha256: Digest
    evidence: ProjectionEvidence
    mask_evidence: MaskEvidence
    mask_base64: Annotated[str, Field(max_length=3 * 1024 * 1024)]
    space: SpaceReference | None = None


def _known_synchronized(records, clock: str) -> str | None:
    timestamps = [record.timestamp for record in records]
    if any(
        stamp.clock_domain != clock
        or stamp.kind not in ("sample", "exposure")
        or stamp.ns is None
        or stamp.uncertainty_ns is None
        for stamp in timestamps
    ):
        return "clock_unverified"
    earliest = min(int(stamp.ns) - int(stamp.uncertainty_ns) for stamp in timestamps)
    latest = max(int(stamp.ns) + int(stamp.uncertainty_ns) for stamp in timestamps)
    if latest - earliest > sources.MAX_SKEW_MS * 1_000_000:
        return "measurement_time_skew"
    return None


def alignment_reasons(item: EnvironmentObservation, repeated: set[str]) -> list[str]:
    rgb, depth, geometry = item.rgb, item.depth, item.geometry
    if not rgb or not rgb.valid or "rgb" in repeated:
        return ["rgb_unavailable"]
    if not depth or not depth.valid or "depth" in repeated:
        return ["depth_unavailable"]
    if depth.encoding != "float32-le-meters":
        return ["depth_model_unverified"]
    if not rgb.calibration or not depth.calibration:
        return ["camera_calibration_unavailable"]
    if not geometry:
        return ["optical_transform_unavailable"]
    if (
        rgb.frame_id,
        rgb.calibration.frame_id,
        depth.frame_id,
        depth.calibration.frame_id,
    ) != (
        geometry.rgb_frame_id,
        geometry.rgb_frame_id,
        geometry.depth_frame_id,
        geometry.depth_frame_id,
    ):
        return ["frame_binding_mismatch"]
    error = _known_synchronized((rgb, depth), geometry.clock_domain)
    return [error] if error else []


def pose_reasons(item: EnvironmentObservation, repeated: set[str]) -> list[str]:
    if not item.pose or not item.pose.valid or "pose" in repeated:
        return ["pose_unavailable"]
    if not item.geometry or item.pose.optical_frame_id != item.geometry.rgb_frame_id:
        return ["pose_frame_unverified"]
    if not item.rgb or not item.depth:
        return ["sample_unavailable"]
    error = _known_synchronized(
        (item.rgb, item.depth, item.pose), item.geometry.clock_domain
    )
    return [error] if error else []


def geometry_digest(item: EnvironmentObservation) -> str:
    rgb, depth = item.rgb, item.depth
    return sha256(
        canonical_json(
            {
                "geometry": item.geometry.model_dump(mode="json"),
                "rgb": [rgb.width, rgb.height, rgb.calibration.model_dump(mode="json")],
                "depth": [
                    depth.width,
                    depth.height,
                    depth.calibration.model_dump(mode="json"),
                ],
            }
        )
    ).hexdigest()


def native_reasons(item: EnvironmentObservation, repeated: set[str]):
    depth = item.depth
    if not depth or not depth.valid or "depth" in repeated:
        return ["depth_unavailable"]
    if depth.encoding != "float32-le-meters" or depth.geometry is None:
        return ["depth_model_unverified"]
    if (
        not depth.calibration
        or not depth.frame_id
        or depth.calibration.frame_id != depth.frame_id
    ):
        return ["camera_calibration_unavailable"]
    try:
        check_size(depth.width, depth.height)
    except ValueError:
        return ["camera_calibration_unavailable"]
    return []


def native_digest(item: EnvironmentObservation) -> str:
    depth = item.depth
    return sha256(
        canonical_json(
            {
                "mode": "native",
                "depth_kind": depth.geometry.depth_kind,
                "dimensions": [depth.width, depth.height],
                "calibration": depth.calibration.model_dump(mode="json"),
            }
        )
    ).hexdigest()


def native_frame(item: EnvironmentObservation, repeated: set[str]) -> Frame:
    if reasons := native_reasons(item, repeated):
        raise ValueError(reasons[0])
    depth = item.depth
    raw = b64decode(depth.data_base64, validate=True)
    if len(raw) != depth.width * depth.height * 4:
        raise ValueError("depth_payload_size")
    native = np.frombuffer(raw, dtype="<f4").reshape(depth.height, depth.width)
    valid = np.isfinite(native) & (native >= 0.001) & (native <= 65.534)
    mm = np.zeros(native.shape, dtype=np.uint16)
    mm[valid] = np.rint(native[valid] * 1000).astype(np.uint16)
    calibration = Calibration(
        intrinsics=Intrinsics(**depth.calibration.model_dump(exclude={"frame_id"})),
        depth_aligned=True,
    )
    # Independent depth pixel grid, no registration to the RGB camera is implied.
    return Frame(np.zeros((*mm.shape, 3), dtype=np.uint8), calibration, depth=mm)


def readiness(
    item: EnvironmentObservation | None,
    repeated=None,
    *,
    native_preview_available: bool,
    measured=False,
) -> dict:
    common = {
        "version": 1,
        "source_id": "quest",
        "session_id": None,
        "tracking_epoch": None,
        "sequence": None,
        "geometry": "pending",
        "qualification": "unverified",
        "map": "unqualified",
        "reasons": ["sample_unavailable"],
        "reference_measurement_available": False,
        "geometry_sha256": None,
        "native_reference_available": False,
        "registered_reference_available": False,
    }
    if item is None:
        return common
    repeated = repeated or set()
    alignment = alignment_reasons(item, repeated)
    native = native_reasons(item, repeated)
    if not native and not native_preview_available:
        native = ["depth_unavailable"]
    pose = pose_reasons(item, repeated)
    return {
        **common,
        "session_id": item.session_id,
        "tracking_epoch": item.tracking_epoch,
        "sequence": item.sequence,
        "geometry": "pending" if alignment else "ready",
        "qualification": "measured" if measured else "unverified",
        "reasons": list(
            dict.fromkeys(
                alignment
                + pose
                + ["external_qualification_required", "map_registration_unverified"]
            )
        ),
        "reference_measurement_available": not alignment or not native,
        "native_reference_available": not native,
        "registered_reference_available": not alignment,
        "native_reasons": native,
        "geometry_sha256": None if alignment else geometry_digest(item),
    }


def align_depth(item: EnvironmentObservation, repeated: set[str]) -> Frame:
    """Project native axial depth through RGB optical coordinates; closest Z wins."""
    if reasons := alignment_reasons(item, repeated):
        raise ValueError(reasons[0])
    rgb, depth, geometry = item.rgb, item.depth, item.geometry
    check_size(rgb.width, rgb.height)
    raw = b64decode(depth.data_base64, validate=True)
    if len(raw) != depth.width * depth.height * 4:
        raise ValueError("depth_payload_size")
    native = np.frombuffer(raw, dtype="<f4").reshape(depth.height, depth.width)
    valid = np.isfinite(native) & (native > 0) & (native <= 65.534)
    rows, columns = np.nonzero(valid)
    points = project_depth_pixels(rows, columns, native[valid], depth.calibration)
    transform = geometry.depth_to_rgb
    target = optical_to_local(
        points,
        Pose(
            frame=geometry.rgb_frame_id,
            position_m=list(transform.translation_m),
            orientation=list(transform.orientation_xyzw),
        ),
    )
    lens = rgb.calibration
    z = target[:, 2]
    front = (z >= 0.001) & (z <= 65.534)
    target, z = target[front], z[front]
    x = np.rint(lens.fx * target[:, 0] / z + lens.cx)
    y = np.rint(lens.fy * target[:, 1] / z + lens.cy)
    inside = (x >= 0) & (x < rgb.width) & (y >= 0) & (y < rgb.height)
    pixel = y[inside].astype(np.int64) * rgb.width + x[inside].astype(np.int64)
    buffer = np.full(rgb.width * rgb.height, np.inf, dtype=np.float64)
    np.minimum.at(buffer, pixel, z[inside])
    aligned = np.zeros(buffer.size, dtype=np.uint16)
    finite = np.isfinite(buffer)
    aligned[finite] = np.rint(buffer[finite] * 1000).astype(np.uint16)
    calibration = Calibration(
        intrinsics=Intrinsics(**lens.model_dump(exclude={"frame_id"})),
        depth_aligned=True,
    )
    image = decode(rgb.jpeg_base64, "rgb")
    if image.shape[:2] != (rgb.height, rgb.width):
        raise ValueError("rgb_size_mismatch")
    return Frame(image, calibration, depth=aligned.reshape(rgb.height, rgb.width))


def _identity(item):
    return {
        "session_id": item.session_id,
        "tracking_epoch": item.tracking_epoch,
        "sequence": item.sequence,
    }


def measure(item, repeated, request: MeasurementRequest, mode="registered"):
    reasons, digest, build = (
        (native_reasons, native_digest, native_frame)
        if mode == "native"
        else (alignment_reasons, geometry_digest, align_depth)
    )
    if (
        reasons(item, repeated)
        or digest(item) != request.geometry_sha256
        or request.calibration.source_id != "quest"
    ):
        raise ValueError("calibration_binding_mismatch")
    frame = build(item, repeated)
    result = measure_frame(frame, request.calibration, request.reference)
    depth_hash = image_digest(encoded(frame.depth))
    calibration_hash = calibration_digest(
        frame.calibration, frame.rgb.shape[1], frame.rgb.shape[0]
    )
    has_pose = mode == "registered" and not pose_reasons(item, repeated)
    return {
        **result,
        **_identity(item),
        "geometry_sha256": request.geometry_sha256,
        "reference_id": request.reference_id,
        "mode": mode,
        "captured_ms": _ms(item.rgb) if mode == "registered" else None,
        "depth_ms": _ms(item.depth) if mode == "registered" else None,
        "pose_ms": _ms(item.pose) if has_pose else None,
        "pose": Pose(
            frame=item.pose.frame_id,
            position_m=item.pose.position_m,
            orientation=item.pose.orientation_xyzw,
        ).model_dump(mode="json")
        if has_pose
        else None,
        "depth_timestamp": item.depth.timestamp.model_dump(mode="json"),
        "native_depth_sha256": depth_hash if mode == "native" else None,
        "native_calibration_sha256": calibration_hash if mode == "native" else None,
        "registered_depth_sha256": depth_hash if mode == "registered" else None,
        "registered_calibration_sha256": calibration_hash
        if mode == "registered"
        else None,
        "rgb_sha256": image_digest(item.rgb.jpeg_base64)
        if mode == "registered"
        else None,
    }


def _ms(record):
    return int(record.timestamp.ns) / 1_000_000


def project(
    item, repeated, request: ProjectionRequest, maps: MapCatalog, measurement: dict
):
    if (
        alignment_reasons(item, repeated)
        or geometry_digest(item) != request.geometry_sha256
    ):
        raise ValueError("calibration_binding_mismatch")
    if reasons := pose_reasons(item, repeated):
        raise ValueError(reasons[0])
    if request.evidence.status != "validated" or request.evidence.origin != "measured":
        raise ValueError("external_qualification_required")
    evidence = request.evidence
    if (
        request.evidence_sha256
        != sha256(canonical_json(evidence.model_dump(mode="json"))).hexdigest()
    ):
        raise ValueError("external_evidence_digest_mismatch")
    if (
        measurement["status"] != "measured"
        or measurement["coverage"] < MIN_COVERAGE
        or measurement["valid_pixels"] < MIN_SAMPLES
        or measurement["p95_abs_error_m"] > evidence.depth_error_m
        or measurement["expected_calibration_id"] != evidence.calibration_id
    ):
        raise ValueError("reference_measurement_insufficient")
    document = maps.get(evidence.map_id, evidence.map_revision)
    if document.sha256 != evidence.map_sha256:
        raise ValueError("map_binding_mismatch")
    if document.document.status != "validated":
        raise ValueError("map_not_qualified")
    frame = align_depth(item, repeated)
    pose = Pose(
        frame=item.pose.frame_id,
        position_m=item.pose.position_m,
        orientation=item.pose.orientation_xyzw,
    )
    sample = Packet(
        source_id="quest",
        session_id=item.session_id,
        sequence=item.sequence,
        captured_ms=_ms(item.rgb),
        rgb=item.rgb.jpeg_base64,
        depth=encoded(frame.depth),
        calibration=frame.calibration,
        pose=pose,
        timestamps={"depth": _ms(item.depth), "pose": _ms(item.pose)},
    )
    raw_mask = b64decode(request.mask_base64, validate=True)
    if len(raw_mask) != item.rgb.width * item.rgb.height:
        raise ValueError("mask_size_mismatch")
    mask = np.frombuffer(raw_mask, dtype=np.uint8).reshape(
        (item.rgb.height, item.rgb.width)
    )
    result = observe_registered_quest(
        sample, mask, request.mask_evidence, document.document, evidence
    )
    observation = result.observation
    if observation.status != "qualified":
        raise ValueError(observation.reason)
    shared = (
        SharedSpaceCatalog(maps).project_observation(
            observation,
            request.space.space_id,
            request.space.revision,
            request.space.sha256,
        )
        if request.space
        else None
    )
    return {
        **_identity(item),
        "geometry_sha256": request.geometry_sha256,
        "external_evidence_sha256": request.evidence_sha256,
        "observation": observation,
        "shared_observation": shared,
    }
