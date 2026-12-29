"""Prepare surveyed fixed-station RGB-D recordings for the scan operator."""

import argparse
import os
import sys
from base64 import b64decode, b64encode
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from pydantic import Field

from .adapters import Capture
from .depth_qualification import DepthCalibration
from .frames import decode, encoded, unpack
from .geometry import calibration_digest, image_digest
from .reconstruction import (
    MAX_RECORD_BYTES,
    Evidence,
    Reconstruction,
    Sample,
    Setup,
    export_map,
    qualified_frame,
)
from .scan_transport import MAX_EVIDENCE_BYTES, EvidenceManifest, ObservationEvidence
from .sources import (
    MAX_BODY,
    SOURCES,
    Calibration,
    Contract,
    Id,
    Intrinsics,
    Packet,
    Pose,
)
from .spatial_map import MapDocument

MAX_INPUT_BYTES = 128 * 1024 * 1024
MAX_MASK_BYTES = 4 * 1024 * 1024


class Station(Contract):
    """The operator attests a stationary, independently surveyed optical pose."""

    pose: Pose
    frame_revision: Id
    calibration: DepthCalibration
    pose_report: Id
    calibration_report: Id
    static_mask_reviewed: bool
    pose_verified: bool
    calibration_verified: bool
    packet: str = Field(min_length=1, max_length=1024)
    static_mask: str = Field(min_length=1, max_length=1024)


class Manifest(Contract):
    setup: Setup
    stations: tuple[Station, ...] = Field(min_length=1, max_length=256)


def read_limited(path: Path, limit: int) -> bytes:
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError("input_file_too_large")
    return data


def prepare_sample(
    packet: Packet, station: Station, mask_png: bytes, setup: Setup
) -> Sample:
    if not (
        station.pose_verified
        and station.calibration_verified
        and station.static_mask_reviewed
    ):
        raise ValueError("independent_station_review_required")
    if packet.source_id != "rgbd" or station.calibration.source_id != "rgbd":
        raise ValueError("usb_rgbd_source_required")
    if not packet.rgb or not packet.depth:
        raise ValueError("recorded_sensor_depth_required")
    if packet.calibration != station.calibration.calibration:
        raise ValueError("calibration_metadata_mismatch")
    frame = unpack(packet, SOURCES["rgbd"])
    shape = (station.calibration.height, station.calibration.width)
    if frame.rgb.shape[:2] != shape or frame.depth.shape != shape:
        raise ValueError("registered_depth_resolution_mismatch")
    if not mask_png.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("static_mask_png_required")
    mask = decode(b64encode(mask_png).decode("ascii"), "ir")
    if (
        mask.dtype != np.uint8
        or mask.shape != shape
        or np.any((mask != 0) & (mask != 255))
    ):
        raise ValueError("invalid_static_mask")
    mask[np.isin(frame.depth, (0, 65535, *station.calibration.invalid_depth_mm))] = 0
    if not np.any(mask):
        raise ValueError("no_static_sensor_measurements")
    mask_payload = encoded(mask)
    evidence = Evidence(
        source_id=packet.source_id,
        session_id=packet.session_id,
        sequence=packet.sequence,
        captured_ms=packet.captured_ms,
        rgb_sha256=image_digest(packet.rgb),
        depth_sha256=image_digest(packet.depth),
        static_mask_sha256=sha256(b64decode(mask_payload)).hexdigest(),
        pose_ms=packet.captured_ms,
        pose=station.pose,
        frame_revision=station.frame_revision,
        tracking="fixed",
        pose_status="validated",
        calibration_status="validated",
        calibration_sha256=calibration_digest(frame.calibration, shape[1], shape[0]),
        convention="optical_to_local_xyzw",
        camera_model="undistorted_pinhole_axial_z",
        depth_kind="sensor",
    )
    sample = Sample(packet=packet, evidence=evidence, static_mask=mask_payload)
    qualified_frame(sample, setup)
    return sample


@contextmanager
def atomic_output(output: Path):
    """Expose the completed file only after a successful close."""
    if output.exists():
        raise FileExistsError(output)
    temporary = None
    try:
        with NamedTemporaryFile(dir=output.parent, delete=False) as stream:
            temporary = Path(stream.name)
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def prepare(manifest_path: Path, output: Path) -> int:
    manifest = Manifest.model_validate_json(read_limited(manifest_path, 1024 * 1024))
    if len(manifest.stations) > manifest.setup.max_frames:
        raise ValueError("frame_capacity_exceeded")
    base = manifest_path.parent
    reconstruction = Reconstruction(manifest.setup)
    with atomic_output(output) as stream:
        setup_line = manifest.setup.model_dump_json().encode("utf-8") + b"\n"
        stream.write(setup_line)
        size = len(setup_line)
        for station in manifest.stations:
            packet = Packet.model_validate_json(
                read_limited(base / station.packet, MAX_BODY)
            )
            sample = prepare_sample(
                packet,
                station,
                read_limited(base / station.static_mask, MAX_MASK_BYTES),
                manifest.setup,
            )
            reconstruction.add(sample)
            line = sample.model_dump_json(exclude_none=True).encode("utf-8") + b"\n"
            size += len(line)
            if len(line) > MAX_RECORD_BYTES or size > MAX_INPUT_BYTES:
                raise ValueError("reconstruction_input_too_large")
            stream.write(line)
        MapDocument.model_validate(
            export_map(
                reconstruction, map_id="scan-preview", revision="r1", created_ms=0
            )
        ).encoded()
    return len(reconstruction.observations)


def raw_depth_to_mm(raw: np.ndarray, scale_m: float) -> np.ndarray:
    if (
        raw.dtype != np.uint16
        or raw.ndim != 2
        or not np.isfinite(scale_m)
        or scale_m <= 0
    ):
        raise ValueError("invalid_sensor_depth_scale")
    mm = np.rint(raw.astype(np.float64) * scale_m * 1000)
    valid = (mm >= 1) & (mm <= 65534)
    return np.where(valid, mm, 0).astype(np.uint16)


def capture_realsense(session: str, sequence: int, serial: str | None) -> Packet:
    """Capture one registered pair on a host with an explicitly supported SDK.

    Colour is aligned to the depth sensor rather than resampling the depth
    values into a different optical origin. The measured depth grid is retained.
    """
    try:
        import pyrealsense2 as rs
    except ImportError:
        raise ValueError("realsense_sdk_unavailable") from None

    configuration = rs.config()
    if serial:
        configuration.enable_device(serial)
    configuration.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    configuration.enable_stream(rs.stream.color, 640, 480, rs.format.rgb8, 30)
    pipeline = rs.pipeline()
    profile = pipeline.start(configuration)
    try:
        alignment = rs.align(rs.stream.depth)
        for _ in range(10):
            pipeline.wait_for_frames(2000)
        frames = pipeline.wait_for_frames(2000)
        raw_depth = frames.get_depth_frame()
        raw_rgb = frames.get_color_frame()
        if not raw_depth or not raw_rgb:
            raise ValueError("sensor_rgbd_pair_unavailable")
        if (
            raw_depth.get_frame_timestamp_domain()
            != raw_rgb.get_frame_timestamp_domain()
        ):
            raise ValueError("sensor_timestamp_domains_mismatch")
        paired = alignment.process(frames)
        color = paired.get_color_frame()
        if not color:
            raise ValueError("registered_color_unavailable")
        lens = raw_depth.profile.as_video_stream_profile().get_intrinsics()
        if lens.model != rs.distortion.none and any(
            abs(coefficient) > 1e-8 for coefficient in lens.coeffs
        ):
            raise ValueError("depth_grid_requires_rectification")
        scale = profile.get_device().first_depth_sensor().get_depth_scale()
        depth = raw_depth_to_mm(np.asanyarray(raw_depth.get_data()), scale)
        rgb = np.asanyarray(color.get_data())
        packet = Capture(session, sequence, raw_rgb.get_timestamp()).usb(
            rgb,
            depth_mm=depth,
            calibration=Calibration(
                intrinsics=Intrinsics(fx=lens.fx, fy=lens.fy, cx=lens.ppx, cy=lens.ppy),
                depth_aligned=True,
                rectified=True,
            ),
            timestamps={"depth": raw_depth.get_timestamp()},
        )
        return packet
    finally:
        pipeline.stop()


def prepare_observations(
    packets: list[Path],
    output: Path,
    *,
    clock_domain: str,
) -> int:
    """Reference actual recorded RGB/IR streams without manufacturing depth."""
    if not packets or len(packets) > 64 or clock_domain not in {"unix", "monotonic"}:
        raise ValueError("invalid_observation_recording")
    evidence = []
    previous = None
    recording = None
    for path in packets:
        raw = read_limited(path, MAX_BODY)
        packet = Packet.model_validate_json(raw)
        if (
            packet.source_id not in {"usb", "rgbd", "recording", "quest"}
            or not packet.rgb
        ):
            raise ValueError("recorded_image_required")
        packet.validate_source(SOURCES)
        identity = (packet.source_id, packet.session_id)
        if recording is not None and recording != identity:
            raise ValueError("observation_recording_changed")
        if previous is not None and previous >= packet.sequence:
            raise ValueError("evidence_sequence_not_increasing")
        recording = identity
        previous = packet.sequence
        for kind in ("rgb", "ir"):
            image = getattr(packet, kind)
            if image is None:
                continue
            # RGB and IR can be independent sensors with different sizes.
            decode(image, kind)
            timestamp = packet.captured_ms if kind == "rgb" else packet.timestamps[kind]
            evidence.append(
                ObservationEvidence(
                    seq=len(evidence),
                    kind=kind,
                    artifact_sha256=sha256(raw).hexdigest(),
                    capture_session_id=packet.session_id,
                    capture_sequence=packet.sequence,
                    captured_ms=timestamp if clock_domain == "unix" else None,
                    monotonic_ms=timestamp if clock_domain == "monotonic" else None,
                    clock_id=packet.session_id if clock_domain == "monotonic" else None,
                )
            )
    manifest = EvidenceManifest(observations=evidence)
    payload = manifest.model_dump_json(exclude_none=True).encode("utf-8")
    if len(payload) > MAX_EVIDENCE_BYTES:
        raise ValueError("evidence_input_too_large")
    with atomic_output(output) as stream:
        stream.write(payload)
    return len(evidence)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    station = commands.add_parser(
        "prepare", help="assemble a reviewed station manifest"
    )
    station.add_argument("manifest", type=Path)
    station.add_argument("output", type=Path)
    capture = commands.add_parser(
        "capture-realsense", help="record one RGB-D pair using an optional native SDK"
    )
    capture.add_argument("output", type=Path)
    capture.add_argument("--session", required=True)
    capture.add_argument("--sequence", required=True, type=int)
    capture.add_argument("--serial")
    observation = commands.add_parser(
        "prepare-observations",
        help="reference saved RGB/IR packets without map geometry",
    )
    observation.add_argument("output", type=Path)
    observation.add_argument("packets", type=Path, nargs="+")
    observation.add_argument(
        "--clock-domain", choices=["unix", "monotonic"], required=True
    )
    args = parser.parse_args(argv)
    try:
        if args.command == "capture-realsense":
            packet = capture_realsense(args.session, args.sequence, args.serial)
            payload = packet.model_dump_json(exclude_none=True).encode("utf-8")
            if len(payload) > MAX_BODY:
                raise ValueError("packet_body_too_large")
            with atomic_output(args.output) as stream:
                stream.write(payload)
            print(
                "Recorded an unqualified RGB-D pair. Survey, calibration and mask review are required."
            )
        elif args.command == "prepare-observations":
            count = prepare_observations(
                args.packets,
                args.output,
                clock_domain=args.clock_domain,
            )
            print(
                f"Prepared {count} image observation reference(s); no metric geometry."
            )
        else:
            count = prepare(args.manifest, args.output)
            print(
                f"Prepared {count} reviewed capture(s). Upload the NDJSON to the Vision scan session."
            )
    except (OSError, ValueError, RuntimeError) as error:
        print(str(error), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
