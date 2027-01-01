"""Offline, map-bound evidence from synchronized metric-depth foreground samples."""

from dataclasses import dataclass
from hashlib import sha256
from math import pi, sin
from typing import Literal

import numpy as np
from pydantic import Field, model_validator

from .frames import unpack
from .geometry import (
    MAX_LOCAL_COORDINATE_M,
    calibration_digest,
    image_digest,
    optical_to_local,
    project_depth_pixels,
)
from .sources import (
    MAX_BODY,
    MAX_SKEW_MS,
    SOURCES,
    Contract,
    Millis,
    Packet,
    Pose,
    Source,
)
from .spatial_capture import CaptureEvidence
from .spatial_map import (
    Digest,
    Identifier,
    MapDocument,
    MeshLayer,
    Point,
    PolygonLayer,
    canonical_json,
)

MIN_SAMPLES = 16
MIN_COVERAGE = 0.8
MIN_CONTACT_SAMPLES = 4


class SampleReference(Contract):
    source_id: Identifier
    session_id: Identifier
    sequence: int = Field(ge=1)
    captured_ms: Millis
    rgb_sha256: Digest

    @classmethod
    def from_packet(cls, packet: Packet):
        if packet.rgb is None:
            raise ValueError("rgb_sample_required")
        return cls(
            source_id=packet.source_id,
            session_id=packet.session_id,
            sequence=packet.sequence,
            captured_ms=packet.captured_ms,
            rgb_sha256=image_digest(packet.rgb),
        )


class MaskEvidence(Contract):
    status: Literal["validated", "pending", "invalid"]
    sample: SampleReference
    mask_sha256: Digest


def _binary(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray | None:
    if (
        not isinstance(mask, np.ndarray)
        or mask.shape != shape
        or mask.dtype not in (np.dtype(bool), np.dtype(np.uint8))
    ):
        return None
    if mask.dtype == np.uint8 and not (
        np.all((mask == 0) | (mask == 1)) or np.all((mask == 0) | (mask == 255))
    ):
        return None
    return mask != 0


def mask_digest(binary: np.ndarray) -> str:
    """Digest of the shape and row-major binary foreground mask."""
    if not isinstance(binary, np.ndarray):
        raise TypeError("invalid_mask")
    normalized = _binary(binary, binary.shape)
    if normalized is None or binary.ndim != 2:
        raise ValueError("invalid_mask")
    return sha256(
        canonical_json(list(normalized.shape)) + normalized.astype(np.uint8).tobytes()
    ).hexdigest()


class ProjectionEvidence(Contract):
    status: Literal["validated", "pending", "invalid"]
    origin: Literal["fixture", "measured"]
    depth_kind: Literal["sensor", "stereo", "estimated", "unknown"]
    camera_model: Literal["undistorted_pinhole_axial_z", "unknown"]
    convention: Literal["optical_to_local_xyzw", "unknown"]
    depth_sha256: Digest
    source_id: Identifier
    session_id: Identifier
    map_id: Identifier
    map_revision: Identifier
    map_sha256: Digest
    calibration_id: Identifier
    calibration_sha256: Digest
    width_px: int = Field(ge=64, le=1920)
    height_px: int = Field(ge=64, le=1920)
    valid_from_ms: Millis
    valid_until_ms: Millis
    pose: Pose
    pose_ms: Millis
    # Positive, externally qualified upper bounds, not estimated confidence.
    translation_error_m: float = Field(gt=0, le=10)
    rotation_error_rad: float = Field(gt=0, le=pi)
    # Norm bound on the error of the calibrated optical ray (x/z, y/z, 1).
    ray_error_per_m: float = Field(gt=0, le=10)
    depth_error_m: float = Field(ge=0.0005, le=10)
    min_depth_m: float = Field(gt=0, le=65.535)
    max_depth_m: float = Field(gt=0, le=65.535)
    max_roi_depth_span_m: float = Field(gt=0, le=65.535)

    @model_validator(mode="after")
    def check_ranges(self):
        if self.valid_until_ms < self.valid_from_ms:
            raise ValueError("invalid_calibration_interval")
        if self.max_depth_m <= self.min_depth_m:
            raise ValueError("invalid_depth_interval")
        return self


class VisibleRegion(Contract):
    minimum_m: Point
    maximum_m: Point
    median_m: Point
    position_error_bound_m: float = Field(gt=0)


class RelationRequest(Contract):
    layer_id: Identifier
    relation: Literal["inside", "on", "near"]
    tolerance_m: float = Field(gt=0, le=100)
    geometry_error_m: float = Field(gt=0, le=10)


class RelationEvidence(Contract):
    request: RelationRequest
    status: Literal["supported", "unknown"]
    reason: str


class Observation(Contract):
    schema_version: Literal[1] = 1
    source_id: Identifier
    session_id: Identifier
    sequence: int
    captured_ms: Millis
    depth_ms: Millis | None
    pose_ms: Millis
    map_id: Identifier
    map_revision: Identifier
    map_sha256: Digest
    frame_id: Identifier
    calibration_id: Identifier
    calibration_sha256: Digest
    origin: Literal["fixture", "measured"]
    projection_evidence_sha256: Digest
    mask_sha256: Digest
    rgb_sha256: Digest | None
    depth_sha256: Digest | None
    status: Literal["qualified", "unknown"]
    reason: str
    foreground_pixels: int = 0
    valid_depth_pixels: int = 0
    region: VisibleRegion | None = None
    relations: tuple[RelationEvidence, ...] = ()
    # Existing M07 receipts predate packet lineage.
    capture: CaptureEvidence | None = None

    @model_validator(mode="after")
    def check_capture(self):
        capture = self.capture
        if capture is None:
            return self
        depth_ms = next(
            (i.captured_ms for i in capture.images if i.modality == "depth"), None
        )
        if (
            capture.digest_basis != "packet_encoded_text"
            or capture.source_id != self.source_id
            or capture.session_id != self.session_id
            or capture.sequence != self.sequence
            or capture.captured_ms != self.captured_ms
            or capture.digest("rgb") != self.rgb_sha256
            or capture.digest("depth") != self.depth_sha256
            or depth_ms != self.depth_ms
        ):
            raise ValueError("observation_capture_mismatch")
        return self

    def digest(self) -> str:
        # Keep previous hashes stable for observations with no capture field.
        data = self.model_dump(mode="json")
        if self.capture is None:
            del data["capture"]
        return sha256(canonical_json(data)).hexdigest()


@dataclass(frozen=True)
class ObservationResult:
    observation: Observation
    # All qualified visible points in map space, read-only and kept in memory.
    points_m: np.ndarray | None = None


def _qualification_error(
    packet: Packet,
    document: MapDocument,
    evidence: ProjectionEvidence,
    map_sha256: str,
    registered_source: Source | None = None,
) -> str | None:
    if evidence.status != "validated":
        return "projection_not_validated"
    if (
        document.status != "validated"
        or document.frame.unit != "m"
        or document.frame.handedness != "right"
    ):
        return "map_not_qualified"
    if (document.map_id, document.revision, map_sha256) != (
        evidence.map_id,
        evidence.map_revision,
        evidence.map_sha256,
    ) or evidence.pose.frame != document.frame.id:
        return "map_binding_mismatch"
    if (packet.source_id, packet.session_id) != (
        evidence.source_id,
        evidence.session_id,
    ):
        return "source_binding_mismatch"
    if packet.rgb is None or packet.depth is None or evidence.depth_kind != "sensor":
        return "sensor_depth_required"
    if (
        evidence.camera_model != "undistorted_pinhole_axial_z"
        or evidence.convention != "optical_to_local_xyzw"
    ):
        return "unqualified_camera_model"
    if image_digest(packet.depth) != evidence.depth_sha256:
        return "depth_binding_mismatch"
    if (
        packet.calibration is None
        or packet.calibration.intrinsics is None
        or not packet.calibration.depth_aligned
        or calibration_digest(packet.calibration, evidence.width_px, evidence.height_px)
        != evidence.calibration_sha256
    ):
        return "calibration_binding_mismatch"
    times = (packet.captured_ms, *packet.timestamps.values(), evidence.pose_ms)
    if max(times) - min(times) > MAX_SKEW_MS:
        return "pose_timestamp_mismatch"
    if not (
        evidence.valid_from_ms <= min(times) <= max(times) <= evidence.valid_until_ms
    ):
        return "calibration_out_of_interval"
    pose = evidence.pose
    if pose.position_m is None or pose.orientation is None:
        return "metric_pose_required"
    try:
        registry = (
            SOURCES
            if registered_source is None
            else {registered_source.id: registered_source}
        )
        source = packet.validate_source(registry)
    except ValueError:
        return "unsupported_source"
    if "metric_depth" not in source.capabilities:
        return "sensor_depth_not_supported"
    if packet.pose is not None:
        if packet.pose != pose or packet.timestamps["pose"] != evidence.pose_ms:
            return "packet_pose_mismatch"
    elif source.motion != "fixed":
        return "packet_pose_required"
    return None


def _unknown_relation(request: RelationRequest, reason: str) -> RelationEvidence:
    return RelationEvidence(request=request, status="unknown", reason=reason)


def _box_vertices(low: np.ndarray, high: np.ndarray) -> set[tuple[float, ...]]:
    return {
        (x, y, z)
        for x in (low[0], high[0])
        for y in (low[1], high[1])
        for z in (low[2], high[2])
    }


def _volume(layer, vertices, low, high) -> bool:
    if (
        not isinstance(layer, MeshLayer)
        or layer.semantic != "container_volume"
        or len(vertices) != 8
        or np.any(low >= high)
        or set(map(tuple, vertices)) != _box_vertices(low, high)
        or len(layer.triangles) != 12
    ):
        return False
    # Six complete rectangular faces, each triangulated along a diagonal.
    faces: dict[tuple[int, float], list[set[int]]] = {}
    for triangle in layer.triangles:
        points = vertices[triangle]
        fixed = np.flatnonzero(np.ptp(points, axis=0) == 0)
        if len(fixed) != 1:
            return False
        axis = int(fixed[0])
        faces.setdefault((axis, points[0, axis]), []).append(set(triangle))
    return len(faces) == 6 and all(
        len(pair) == 2
        and len(pair[0] | pair[1]) == 4
        and np.count_nonzero(np.ptp(vertices[list(pair[0] & pair[1])], axis=0)) == 2
        for pair in faces.values()
    )


def _rectangle(layer, vertices, low, high) -> bool:
    if (
        not isinstance(layer, PolygonLayer)
        or layer.semantic != "support_surface"
        or len(vertices) != 4
        or not np.all(low[:2] < high[:2])
        or low[2] != high[2]
        or set(map(tuple, vertices)) != _box_vertices(low, high)
    ):
        return False
    # Adjacent edges traverse the perimeter, never a self-crossing diagonal.
    edges = vertices - np.roll(vertices, 1, axis=0)
    return bool(np.all(np.count_nonzero(edges, axis=1) == 1))


def _relation(
    request: RelationRequest,
    document: MapDocument,
    points: np.ndarray,
    region: VisibleRegion,
) -> RelationEvidence:
    layer = next(
        (layer for layer in document.layers if layer.layer_id == request.layer_id),
        None,
    )
    if (
        layer is None
        or layer.status != "validated"
        or not isinstance(layer, (MeshLayer, PolygonLayer))
    ):
        return _unknown_relation(request, "geometry_not_qualified")
    vertices = np.asarray(layer.vertices)
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    volume = _volume(layer, vertices, low, high)
    rectangle = _rectangle(layer, vertices, low, high)
    if not volume and not rectangle:
        return _unknown_relation(request, "explicit_geometry_required")
    error = region.position_error_bound_m + request.geometry_error_m
    tolerance = request.tolerance_m
    minimum = np.asarray(region.minimum_m)
    maximum = np.asarray(region.maximum_m)
    if request.relation == "inside":
        supported = volume and bool(
            np.all(minimum >= low + error + tolerance)
            and np.all(maximum <= high - error - tolerance)
        )
    elif request.relation == "on":
        if not rectangle or document.frame.axes != ["right", "forward", "up"]:
            return _unknown_relation(request, "horizontal_support_required")
        contacts = np.count_nonzero(np.abs(points[:, 2] - low[2]) + error <= tolerance)
        supported = bool(
            np.all(minimum[:2] - error >= low[:2])
            and np.all(maximum[:2] + error <= high[:2])
            and minimum[2] - error >= low[2] - tolerance
            and contacts >= MIN_CONTACT_SAMPLES
        )
    else:
        delta = np.maximum(np.maximum(low - points, points - high), 0)
        supported = bool(np.max(np.linalg.norm(delta, axis=1)) + error <= tolerance)
    if not supported:
        return _unknown_relation(request, "visible_geometry_inconclusive")
    return RelationEvidence(
        request=request, status="supported", reason="visible_points_within_tolerance"
    )


def observe(
    packet: Packet,
    mask: np.ndarray,
    mask_evidence: MaskEvidence,
    document: MapDocument,
    evidence: ProjectionEvidence,
    relations: tuple[RelationRequest, ...] = (),
    *,
    _registered_source: Source | None = None,
) -> ObservationResult:
    """Summarize measured points; abstain for unqualified or inconsistent evidence."""

    def unknown(reason: str, foreground: int = 0, valid: int = 0):
        return ObservationResult(
            Observation(
                **reference,
                status="unknown",
                reason=reason,
                foreground_pixels=foreground,
                valid_depth_pixels=valid,
                relations=tuple(_unknown_relation(item, reason) for item in relations),
            )
        )

    map_sha256 = document.digest()
    capture = CaptureEvidence.from_packet(packet)
    reference = {
        "capture": capture,
        "source_id": packet.source_id,
        "session_id": packet.session_id,
        "sequence": packet.sequence,
        "captured_ms": packet.captured_ms,
        "depth_ms": packet.timestamps.get("depth") if packet.depth else None,
        "pose_ms": evidence.pose_ms,
        "map_id": document.map_id,
        "map_revision": document.revision,
        "map_sha256": map_sha256,
        "frame_id": document.frame.id,
        "calibration_id": evidence.calibration_id,
        "calibration_sha256": evidence.calibration_sha256,
        "origin": evidence.origin,
        "projection_evidence_sha256": sha256(
            canonical_json(evidence.model_dump(mode="json"))
        ).hexdigest(),
        "mask_sha256": mask_evidence.mask_sha256,
        "rgb_sha256": capture.digest("rgb"),
        "depth_sha256": capture.digest("depth"),
    }
    if len(packet.model_dump_json(exclude_none=True).encode("utf-8")) > MAX_BODY:
        return unknown("packet_body_too_large")
    error = _qualification_error(
        packet, document, evidence, map_sha256, _registered_source
    )
    if error is not None:
        return unknown(error)
    try:
        frame = unpack(packet, _registered_source or SOURCES[packet.source_id])
    except ValueError:
        return unknown("invalid_frame")
    if frame.rgb.shape[:2] != (evidence.height_px, evidence.width_px):
        return unknown("calibration_dimensions_mismatch")
    binary = _binary(mask, frame.rgb.shape[:2])
    if binary is None:
        return unknown("invalid_mask")
    if (
        mask_evidence.status != "validated"
        or mask_evidence.sample != SampleReference.from_packet(packet)
        or mask_evidence.mask_sha256 != mask_digest(binary)
    ):
        return unknown("mask_not_bound_to_sample")
    foreground = int(binary.sum())
    if foreground < MIN_SAMPLES:
        return unknown("insufficient_foreground", foreground)
    rows, columns = np.nonzero(binary)
    raw_depth = frame.depth[rows, columns]
    depths = raw_depth.astype(np.float64) / 1000
    valid = (
        (raw_depth != 0)
        & (raw_depth != 65535)
        & (depths >= evidence.min_depth_m)
        & (depths <= evidence.max_depth_m)
    )
    valid_count = int(valid.sum())
    if (
        valid_count < MIN_SAMPLES
        or valid_count / foreground < MIN_COVERAGE
        or len(np.unique(rows[valid])) < 4
        or len(np.unique(columns[valid])) < 4
    ):
        return unknown("insufficient_valid_depth", foreground, valid_count)
    depths = depths[valid]
    if np.ptp(depths) > evidence.max_roi_depth_span_m:
        return unknown("inconsistent_roi_depth", foreground, valid_count)
    try:
        optical = project_depth_pixels(
            rows[valid], columns[valid], depths, frame.calibration.intrinsics
        )
        points = optical_to_local(optical, evidence.pose)
    except ValueError:
        return unknown("invalid_projected_geometry", foreground, valid_count)
    if np.max(np.abs(points)) > MAX_LOCAL_COORDINATE_M or any(
        abs(v) > MAX_LOCAL_COORDINATE_M for v in evidence.pose.position_m
    ):
        return unknown("invalid_projected_geometry", foreground, valid_count)
    # Radial error includes depth along a non-central ray and independent
    # bounds for ray calibration and camera-to-map rotation.
    radius = np.linalg.norm(optical, axis=1)
    depth_bound = evidence.depth_error_m * float(np.max(radius / depths))
    ray_bound = (
        float(depths.max()) + evidence.depth_error_m
    ) * evidence.ray_error_per_m
    optical_bound = depth_bound + ray_bound
    position_error = (
        evidence.translation_error_m
        + optical_bound
        + 2
        * (float(radius.max()) + optical_bound)
        * sin(evidence.rotation_error_rad / 2)
    )
    region = VisibleRegion(
        minimum_m=points.min(axis=0).tolist(),
        maximum_m=points.max(axis=0).tolist(),
        median_m=np.median(points, axis=0).tolist(),
        position_error_bound_m=position_error,
    )
    points.setflags(write=False)
    return ObservationResult(
        Observation(
            **reference,
            status="qualified",
            reason="visible_metric_depth",
            foreground_pixels=foreground,
            valid_depth_pixels=valid_count,
            region=region,
            relations=tuple(
                _relation(item, document, points, region) for item in relations
            ),
        ),
        points,
    )


def observe_registered_quest(
    packet: Packet,
    mask: np.ndarray,
    mask_evidence: MaskEvidence,
    document: MapDocument,
    evidence: ProjectionEvidence,
) -> ObservationResult:
    """Use only after environment geometry registration, not legacy Quest packets."""
    if packet.source_id != "quest" or evidence.origin != "measured":
        raise ValueError("external_qualification_required")
    quest = SOURCES["quest"]
    registered = quest.model_copy(
        update={
            "streams": ("rgb", "depth"),
            "capabilities": (*quest.capabilities, "metric_depth"),
        }
    )
    return observe(
        packet, mask, mask_evidence, document, evidence, _registered_source=registered
    )
