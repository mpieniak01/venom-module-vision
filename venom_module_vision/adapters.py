"""Translate samples already acquired by their owners. No camera, URL or file access."""

from base64 import b64encode
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from hashlib import sha256
from typing import BinaryIO, Literal

import numpy as np

from .frames import check_size, decode, encoded
from .sources import MAX_BODY, SOURCES, Calibration, NativeSourceFrame, Packet, Pose


def _jpeg(payload: bytes) -> str:
    if len(payload) > 4_718_592 or not payload.startswith(b"\xff\xd8"):
        raise ValueError("invalid_jpeg")
    data = b64encode(payload).decode("ascii")
    decode(data, "rgb")
    return data


def _pack(array: np.ndarray, kind: str) -> str:
    if kind in ("rgb", "right"):
        valid = array.dtype == np.uint8 and array.ndim == 3 and array.shape[2] == 3
    else:
        valid = array.ndim == 2 and (
            array.dtype == np.uint16 or (kind == "ir" and array.dtype == np.uint8)
        )
    if not valid:
        raise ValueError("invalid_" + kind)
    check_size(array.shape[1], array.shape[0])
    return encoded(array)


@dataclass(frozen=True)
class Capture:
    """Capture time and stream identity supplied by the decoding application."""

    session_id: str
    sequence: int
    captured_ms: float
    profile: str = "demo"
    device_id: str | None = None
    transport_epoch: str | None = None

    def _packet(
        self, source_id: str, rgb: str, *, timestamps: dict | None = None, **streams
    ) -> Packet:
        packet = Packet(
            source_id=source_id,
            session_id=self.session_id,
            device_id=self.device_id,
            transport_epoch=self.transport_epoch,
            sequence=self.sequence,
            captured_ms=self.captured_ms,
            profile=self.profile,
            rgb=rgb,
            timestamps=timestamps or {},
            **streams,
        )
        packet.validate_source(SOURCES)
        return packet

    def snapshot(
        self,
        source_id: Literal["xiaomi", "loona"],
        jpeg: bytes,
        *,
        pose: Pose | None = None,
        pose_ms: float | None = None,
        calibration: Calibration | None = None,
    ) -> Packet:
        if source_id not in ("xiaomi", "loona"):
            raise ValueError("unsupported_snapshot_source")
        times = {} if pose_ms is None else {"pose": pose_ms}
        return self._packet(
            source_id, _jpeg(jpeg), timestamps=times, pose=pose, calibration=calibration
        )

    def usb(
        self,
        rgb: np.ndarray,
        *,
        depth_mm: np.ndarray | None = None,
        ir: np.ndarray | None = None,
        calibration: Calibration | None = None,
        timestamps: dict | None = None,
    ) -> Packet:
        samples = {"depth": depth_mm, "ir": ir}
        streams = {
            name: _pack(data, name)
            for name, data in samples.items()
            if data is not None
        }
        if any(
            data is not None and data.shape != rgb.shape[:2]
            for data in samples.values()
        ):
            raise ValueError("stream_size_mismatch")
        return self._packet(
            "rgbd" if streams else "usb",
            _pack(rgb, "rgb"),
            timestamps=timestamps,
            calibration=calibration,
            **streams,
        )

    def rtsp(self, bgr: np.ndarray) -> Packet:
        if bgr.ndim != 3:
            raise ValueError("invalid_bgr")
        return self._packet("rtsp", _pack(bgr[:, :, ::-1], "rgb"))

    def quest(
        self,
        left: np.ndarray,
        *,
        right: np.ndarray | None = None,
        pose: Pose | None = None,
        calibration: Calibration | None = None,
        timestamps: dict | None = None,
    ) -> Packet:
        if right is not None and right.shape != left.shape:
            raise ValueError("stream_size_mismatch")
        return self._packet(
            "quest",
            _pack(left, "rgb"),
            right=_pack(right, "right") if right is not None else None,
            pose=pose,
            calibration=calibration,
            timestamps=timestamps,
        )


def rider(
    native_jpeg: bytes,
    headers: Mapping[str, str],
    *,
    profile: str = "demo",
    pose: Pose | None = None,
    pose_ms: float | None = None,
    calibration: Calibration | None = None,
    device_id: str | None = None,
) -> Packet:
    """Consume native Pi bytes plus the matching source_headers before canonicalization."""
    from venom_module_rider.errors import RiderError
    from venom_module_rider.stream_contract import (
        NativeFrame,
        SourceDescription,
        canonical_jpeg,
    )

    fields = {key.lower(): value for key, value in headers.items()}
    if (
        fields.get("x-rider-stale") != "false"
        or fields.get("x-rider-placeholder") != "false"
    ):
        raise ValueError("invalid_rider_frame")
    source = SourceDescription.model_validate_json(
        fields.get("x-rider-source-json", "")
    )
    expected = {
        "camera-session": source.camera_session,
        "transport-epoch": source.transport_epoch,
        "pipeline-revision": source.pipeline_revision,
        "frame-id": source.frame_id,
        "sequence": source.sequence,
    }
    if any(
        fields.get("x-rider-" + key) != str(value) for key, value in expected.items()
    ):
        raise ValueError("inconsistent_rider_headers")
    frame = NativeFrame(source=source, payload=native_jpeg, received_mono=0.0)
    try:
        frame.validate_payload()
        jpeg = canonical_jpeg(frame)
    except RiderError as exc:
        raise ValueError(exc.code) from exc
    # Distinct pipeline or transport generations may reuse a capture sequence.
    identity = (
        f"{source.camera_session}:{source.transport_epoch}:{source.pipeline_revision}"
    )
    capture = Capture(
        sha256(identity.encode()).hexdigest(),
        source.sequence,
        source.captured_monotonic_ns / 1e6,
        profile,
        device_id=device_id,
        transport_epoch=sha256(str(source.transport_epoch).encode()).hexdigest(),
    )
    return capture._packet(
        "rider",
        _jpeg(jpeg),
        source_frame=NativeSourceFrame(
            **{name: getattr(source, name) for name in NativeSourceFrame.model_fields}
        ),
        pose=pose,
        timestamps={} if pose_ms is None else {"pose": pose_ms},
        calibration=calibration,
    )


def records(stream: BinaryIO) -> Iterator[bytes]:
    """Read bounded JSONL records without accepting paths or network targets."""
    while line := stream.readline(MAX_BODY + 1):
        if len(line) > MAX_BODY:
            raise ValueError("record_too_large")
        yield line


def replay(stream: BinaryIO, *, session_id: str) -> Iterator[Packet]:
    """Stream one recorded sequence. Each line is a Packet with actual image data."""
    previous = None
    for line in records(stream):
        sample = Packet.model_validate_json(line)
        sample.validate_source(SOURCES)
        if not sample.rgb:
            raise ValueError("record_missing_image")
        if previous is not None and (
            (sample.session_id, sample.source_id)
            != (previous.session_id, previous.source_id)
            or sample.sequence <= previous.sequence
            or sample.captured_ms <= previous.captured_ms
        ):
            raise ValueError("record_discontinuity")
        previous = sample
        yield Packet.model_validate(
            {
                **sample.model_dump(),
                "source_id": "recording",
                "session_id": session_id,
                "device_id": None,
                "transport_epoch": None,
                "source_frame": None,
            }
        )
