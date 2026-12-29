"""Bounded offline reconstruction of qualified, registered RGB-D measurements."""

import argparse
import json
import sys
from base64 import b64decode
from copy import deepcopy
from hashlib import sha256
from typing import BinaryIO, Literal

import numpy as np
from pydantic import Field, model_validator

from .frames import decode, unpack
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
    Id,
    Image64,
    Millis,
    Packet,
    Pose,
)

MAX_RECORD_BYTES = MAX_BODY + 6 * 1024 * 1024 + 64 * 1024
MAX_RESULT_BYTES = 64 * 1024 * 1024
MAX_NEUTRAL_MAP_BYTES = 32 * 1024 * 1024
Qualification = Literal["validated", "pending", "invalid"]


class MapIdentity(Contract):
    map_id: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.:-]{0,127}$")
    revision: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.:-]{0,127}$")
    created_ms: int = Field(ge=0, le=2**53 - 1)


class Setup(Contract):
    schema_version: Literal[1] = 1
    frame_id: Id
    frame_revision: Id
    voxel_m: float = Field(default=0.05, ge=0.005, le=0.5)
    min_depth_m: float = Field(default=0.2, gt=0, le=65.534)
    max_depth_m: float = Field(default=6.0, gt=0, le=65.534)
    stride_px: int = Field(default=4, ge=1, le=64)
    max_samples_per_frame: int = Field(default=100000, ge=1, le=250000)
    max_voxels: int = Field(default=200000, ge=1, le=250000)
    max_frames: int = Field(default=64, ge=1, le=256)

    @model_validator(mode="after")
    def check_depth_range(self):
        if self.min_depth_m >= self.max_depth_m:
            raise ValueError("invalid_depth_range")
        return self


class Evidence(Contract):
    """External calibration and pose qualification bound to one exact capture."""

    source_id: Id
    session_id: Id
    sequence: int = Field(ge=1, le=2**53 - 1)
    captured_ms: Millis
    rgb_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    depth_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    static_mask_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    pose_ms: Millis
    pose: Pose
    frame_revision: Id
    tracking: Literal["fixed", "tracked", "lost", "unknown"]
    pose_status: Qualification
    calibration_status: Qualification
    calibration_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    convention: Literal["optical_to_local_xyzw"]
    camera_model: Literal["undistorted_pinhole_axial_z"]
    depth_kind: Literal["sensor", "stereo", "estimated", "unknown"]


class Sample(Contract):
    packet: Packet
    evidence: Evidence
    static_mask: Image64


def qualified_frame(sample: Sample, setup: Setup):
    packet, evidence = sample.packet, sample.evidence
    if len(packet.model_dump_json(exclude_none=True).encode("utf-8")) > MAX_BODY:
        raise ValueError("packet_body_too_large")
    source = packet.validate_source(SOURCES)
    if (
        evidence.depth_kind != "sensor"
        or "metric_depth" not in source.capabilities
        or not packet.rgb
        or not packet.depth
    ):
        raise ValueError("measured_sensor_depth_required")
    if (
        evidence.source_id != packet.source_id
        or evidence.session_id != packet.session_id
        or evidence.sequence != packet.sequence
        or evidence.captured_ms != packet.captured_ms
    ):
        raise ValueError("capture_identity_mismatch")
    if (
        image_digest(packet.rgb) != evidence.rgb_sha256
        or image_digest(packet.depth) != evidence.depth_sha256
    ):
        raise ValueError("capture_digest_mismatch")
    times = [packet.captured_ms, *packet.timestamps.values(), evidence.pose_ms]
    if max(times) - min(times) > MAX_SKEW_MS:
        raise ValueError("pose_time_mismatch")
    if (
        evidence.pose_status != "validated"
        or evidence.tracking not in ("fixed", "tracked")
        or evidence.pose.orientation is None
        or evidence.pose.position_m is None
    ):
        raise ValueError("qualified_6dof_pose_required")
    if packet.pose is not None and (
        packet.pose != evidence.pose or packet.timestamps["pose"] != evidence.pose_ms
    ):
        raise ValueError("packet_pose_mismatch")
    if packet.pose is None and source.motion != "fixed":
        raise ValueError("packet_pose_required")
    if (
        evidence.pose.frame != setup.frame_id
        or evidence.frame_revision != setup.frame_revision
    ):
        raise ValueError("local_frame_mismatch")
    if (
        evidence.calibration_status != "validated"
        or packet.calibration is None
        or packet.calibration.intrinsics is None
        or not packet.calibration.depth_aligned
    ):
        raise ValueError("qualified_calibration_required")
    frame = unpack(packet, source)
    height, width = frame.rgb.shape[:2]
    if (
        calibration_digest(frame.calibration, width, height)
        != evidence.calibration_sha256
    ):
        raise ValueError("calibration_identity_mismatch")
    try:
        raw_mask = b64decode(sample.static_mask, validate=True)
        mask = decode(sample.static_mask, "ir")
    except ValueError:
        raise ValueError("invalid_static_mask") from None
    if (
        not raw_mask.startswith(b"\x89PNG\r\n\x1a\n")
        or mask.dtype != np.uint8
        or mask.shape != (height, width)
        or np.any((mask != 0) & (mask != 255))
    ):
        raise ValueError("invalid_static_mask")
    if sha256(raw_mask).hexdigest() != evidence.static_mask_sha256:
        raise ValueError("static_mask_digest_mismatch")
    return frame, mask


def project_sample(sample: Sample, setup: Setup) -> tuple[np.ndarray, int]:
    frame, mask = qualified_frame(sample, setup)
    return project_mask(frame, mask, sample.evidence.pose, setup, selected_value=255)


def project_mask(frame, mask, pose: Pose, setup: Setup, *, selected_value: int):
    stride = setup.stride_px
    raw_depth = frame.depth[::stride, ::stride]
    depth = raw_depth.astype(np.float64) / 1000
    valid = (
        (mask[::stride, ::stride] == selected_value)
        & (raw_depth != 0)
        & (raw_depth != 65535)
        & (depth >= setup.min_depth_m)
        & (depth <= setup.max_depth_m)
    )
    rows, columns = np.nonzero(valid)
    valid_count = len(rows)
    if valid_count > setup.max_samples_per_frame:
        selected = np.linspace(
            0, valid_count - 1, setup.max_samples_per_frame, dtype=np.int64
        )
        rows, columns = rows[selected], columns[selected]
    optical = project_depth_pixels(
        rows * stride,
        columns * stride,
        depth[rows, columns],
        frame.calibration.intrinsics,
    )
    points = optical_to_local(optical, pose)
    if (
        not np.isfinite(points).all()
        or np.any(np.abs(points) > MAX_LOCAL_COORDINATE_M)
        or any(abs(v) > MAX_LOCAL_COORDINATE_M for v in pose.position_m)
    ):
        raise ValueError("local_coordinate_out_of_bounds")
    return points, valid_count


def voxel_additions(points: np.ndarray, voxel_m: float):
    keys = np.floor(points / voxel_m).astype(np.int64)
    unique, inverse, counts = np.unique(
        keys, axis=0, return_inverse=True, return_counts=True
    )
    sums = np.zeros((len(unique), 3), dtype=np.float64)
    np.add.at(sums, inverse, points)
    return {
        tuple(key.tolist()): (total, int(count))
        for key, total, count in zip(unique, sums, counts, strict=True)
    }


def merge_voxels(voxels: dict, additions: dict, capacity: int):
    if len(voxels.keys() | additions.keys()) > capacity:
        raise ValueError("voxel_capacity_exceeded")
    for key, (total, count) in additions.items():
        previous = voxels.get(key)
        if previous is not None:
            total, count = previous[0] + total, previous[1] + count
        else:
            total = total.copy()
        voxels[key] = total, count


class Reconstruction:
    """Deterministic voxel centroids with atomic rejection on capacity overflow."""

    def __init__(self, setup: Setup):
        self.setup = setup
        self.voxels: dict[tuple[int, int, int], tuple[np.ndarray, int]] = {}
        self.observations: list[dict] = []
        self.seen: set[tuple[str, str, int]] = set()

    def add(self, sample: Sample) -> None:
        packet = sample.packet
        identity = packet.source_id, packet.session_id, packet.sequence
        if identity in self.seen:
            raise ValueError("duplicate_capture")
        if len(self.observations) >= self.setup.max_frames:
            raise ValueError("frame_capacity_exceeded")
        points, valid_count = project_sample(sample, self.setup)
        self._add_projected(sample, points, valid_count)

    def _add_projected(self, sample: Sample, points: np.ndarray, valid_count: int):
        packet = sample.packet
        identity = packet.source_id, packet.session_id, packet.sequence
        merge_voxels(
            self.voxels,
            voxel_additions(points, self.setup.voxel_m),
            self.setup.max_voxels,
        )
        self.seen.add(identity)
        evidence = sample.evidence
        self.observations.append(
            {
                "source_id": packet.source_id,
                "session_id": packet.session_id,
                "sequence": packet.sequence,
                "captured_ms": packet.captured_ms,
                "pose_ms": evidence.pose_ms,
                "pose": evidence.pose.model_dump(exclude_none=True, mode="json"),
                "tracking": evidence.tracking,
                "calibration_status": evidence.calibration_status,
                "pose_status": evidence.pose_status,
                "depth_kind": evidence.depth_kind,
                "camera_model": evidence.camera_model,
                "rgb_sha256": evidence.rgb_sha256,
                "depth_sha256": evidence.depth_sha256,
                "static_mask_sha256": evidence.static_mask_sha256,
                "calibration_sha256": evidence.calibration_sha256,
                "valid_samples": valid_count,
                "merged_samples": len(points),
            }
        )

    def result(self) -> dict:
        return {
            "schema_version": 1,
            "status": "pending",
            "frame": {
                "id": self.setup.frame_id,
                "revision": self.setup.frame_revision,
                "unit": "m",
                "handedness": "right",
                "axes": ["x", "y", "z"],
            },
            "convention": "optical_to_local_xyzw",
            "setup": self.setup.model_dump(mode="json"),
            "observations": deepcopy(self.observations),
            "voxels": [
                {
                    "index": list(key),
                    "point_m": (total / count).tolist(),
                    "samples": count,
                }
                for key, (total, count) in sorted(self.voxels.items())
            ],
        }


def result_digest(result: dict) -> str:
    """Hash the complete canonical reconstruction, bounded without a second copy."""
    digest = sha256()
    size = 0
    encoder = json.JSONEncoder(
        ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    for chunk in encoder.iterencode(result):
        data = chunk.encode("utf-8")
        size += len(data)
        if size > MAX_RESULT_BYTES:
            raise ValueError("reconstruction_result_too_large")
        digest.update(data)
    return digest.hexdigest()


def export_map(
    reconstruction: Reconstruction, *, map_id: str, revision: str, created_ms: int
) -> dict:
    """Export a pending M01 v1 pointcloud without depending on its implementation."""
    identity = MapIdentity(map_id=map_id, revision=revision, created_ms=created_ms)
    if not reconstruction.voxels:
        raise ValueError("no_reconstruction_points")
    result = reconstruction.result()
    digest = result_digest(result)
    frame = result["frame"]
    observations = result["observations"]
    sessions = sorted(
        {(item["source_id"], item["session_id"]) for item in observations}
    )
    source_id = "vision-rgbd-reconstruction"
    document = {
        "schema_version": 1,
        **identity.model_dump(),
        "status": "pending",
        "frame": {
            "id": frame["id"],
            "unit": frame["unit"],
            "handedness": frame["handedness"],
            "axes": frame["axes"],
            "metadata": {"frame_revision": frame["revision"]},
        },
        "sources": [
            {
                "source_id": source_id,
                "revision": digest,
                "sha256": digest,
                "metadata": {
                    "artifact": "offline_rgbd_reconstruction_v1",
                    "digest_format": "canonical_json_utf8_sha256",
                    "source_sessions": [
                        {"source_id": source, "session_id": session}
                        for source, session in sessions
                    ],
                    "observation_count": len(observations),
                    "valid_samples": sum(
                        item["valid_samples"] for item in observations
                    ),
                    "merged_samples": sum(
                        item["merged_samples"] for item in observations
                    ),
                    "convention": result["convention"],
                    "voxel_m": reconstruction.setup.voxel_m,
                },
            }
        ],
        "layers": [
            {
                "kind": "pointcloud",
                "layer_id": "static-depth",
                "source_id": source_id,
                "source_revision": digest,
                "frame_id": frame["id"],
                "status": "pending",
                "semantic": "static_sensor_depth",
                "vertices": [voxel["point_m"] for voxel in result["voxels"]],
            }
        ],
    }
    encoded = json.dumps(document, separators=(",", ":"), allow_nan=False).encode(
        "utf-8"
    )
    if len(encoded) > MAX_NEUTRAL_MAP_BYTES:
        raise ValueError("neutral_map_too_large")
    return document


def read_reconstruction(stream: BinaryIO) -> Reconstruction:
    header = stream.readline(MAX_RECORD_BYTES + 1)
    if not header or len(header) > MAX_RECORD_BYTES:
        raise ValueError("invalid_reconstruction_setup")
    result = Reconstruction(Setup.model_validate_json(header))
    while line := stream.readline(MAX_RECORD_BYTES + 1):
        if len(line) > MAX_RECORD_BYTES:
            raise ValueError("reconstruction_record_too_large")
        result.add(Sample.model_validate_json(line))
    if not result.observations:
        raise ValueError("no_reconstruction_observations")
    return result


def reconstruct(stream: BinaryIO) -> dict:
    return read_reconstruction(stream).result()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map-id")
    parser.add_argument("--revision")
    parser.add_argument("--created-ms", type=int)
    args = parser.parse_args(argv)
    map_args = (args.map_id, args.revision, args.created_ms)
    exporting = any(value is not None for value in map_args)
    if exporting and not all(value is not None for value in map_args):
        parser.error("--map-id, --revision and --created-ms are required together")
    try:
        cloud = read_reconstruction(sys.stdin.buffer)
        result = (
            export_map(
                cloud,
                map_id=args.map_id,
                revision=args.revision,
                created_ms=args.created_ms,
            )
            if exporting
            else cloud.result()
        )
    except ValueError:
        print("reconstruction_failed", file=sys.stderr)
        return 2
    json.dump(result, sys.stdout, separators=(",", ":"), allow_nan=False)
    print()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
