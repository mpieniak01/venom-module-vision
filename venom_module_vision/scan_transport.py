"""Bounded scan transfer protocol. Progress is descriptive, not qualification."""

from math import hypot
from typing import Annotated, Literal

from pydantic import Field, model_validator

from .sources import Contract, Id, Millis
from .spatial_map import Digest, Identifier

MAX_CHUNK_BYTES = 1024 * 1024
MAX_CHUNKS = 128
MAX_EVIDENCE_BYTES = 128 * 1024
TOKEN_TTL_MS = 15 * 60 * 1000
TRANSFER_TTL_MS = 24 * 60 * 60 * 1000

SourceKind = Literal["h40", "quest", "usb"]
Contribution = Literal["geometry", "observation"]
CaptureStatus = Literal[
    "waiting",
    "ready",
    "capturing",
    "paused",
    "unavailable",
    "transferring",
    "verifying",
    "failed",
]
TransferFormat = Literal["map", "evidence"]
Sequence = Annotated[int, Field(ge=0, le=2**31 - 1)]
Coordinate = Annotated[float, Field(ge=-10000, le=10000)]
Count = Annotated[int, Field(ge=0, le=2**31 - 1)]


class PoseEvidence(Contract):
    kind: Literal["headset", "optical_camera", "sensor", "anchor"]
    tracking: Literal["tracked", "lost", "unknown"]
    position_m: list[Coordinate] | None = Field(
        default=None, min_length=3, max_length=3
    )
    orientation: list[float] | None = Field(default=None, min_length=4, max_length=4)

    @model_validator(mode="after")
    def check_pose(self):
        if self.tracking == "tracked":
            if self.position_m is None or self.orientation is None:
                raise ValueError("incomplete_tracked_pose")
        elif self.position_m is not None or self.orientation is not None:
            raise ValueError("untracked_pose_coordinates")
        if self.orientation is not None and abs(hypot(*self.orientation) - 1) > 1e-3:
            raise ValueError("unit_quaternion_required")
        return self


class TimedEvidence(Contract):
    captured_ms: Millis | None = None
    monotonic_ms: Millis | None = None
    clock_id: Identifier | Id | None = None
    frame_id: Identifier | None = None
    calibration_id: Identifier | None = None
    pose: PoseEvidence | None = None

    @model_validator(mode="after")
    def check_pose_reference(self):
        if self.pose is not None and (
            self.frame_id is None
            or (self.captured_ms is None and self.monotonic_ms is None)
        ):
            raise ValueError("pose_frame_and_time_required")
        return self


class ScanProgress(TimedEvidence):
    seq: Sequence
    status: CaptureStatus
    detected_ms: Millis | None = None
    accepted_count: Count | None = None
    rejected_count: Count | None = None
    reason: Annotated[str, Field(min_length=1, max_length=128)] | None = None


class ReceivedProgress(ScanProgress):
    received_ms: int = Field(ge=0)


class ObservationEvidence(TimedEvidence):
    seq: Sequence
    kind: Literal["rgb", "ir", "pose", "quality"]
    artifact_sha256: Digest
    capture_session_id: Identifier | Id | None = None
    capture_sequence: int | None = Field(default=None, ge=1, le=2**53 - 1)

    @model_validator(mode="after")
    def check_time(self):
        if self.captured_ms is None and self.monotonic_ms is None:
            raise ValueError("evidence_time_required")
        if self.kind == "pose" and self.pose is None:
            raise ValueError("pose_evidence_required")
        return self


class EvidenceManifest(Contract):
    schema_version: Literal[1] = 1
    observations: list[ObservationEvidence] = Field(min_length=1, max_length=64)

    @model_validator(mode="after")
    def check_sequence(self):
        if any(
            previous.seq >= current.seq
            for previous, current in zip(
                self.observations, self.observations[1:], strict=False
            )
        ):
            raise ValueError("evidence_sequence_not_increasing")
        return self


class ReceivedEvidence(EvidenceManifest):
    sha256: Digest
    received_ms: int = Field(ge=0)


class TransferState(Contract):
    next_seq: int = Field(default=0, ge=0, le=MAX_CHUNKS)
    received_bytes: Count = 0
    expires_ms: int | None = Field(default=None, ge=0)
    committed_sha256: Digest | None = None
    chunk_count: int | None = Field(default=None, ge=1, le=MAX_CHUNKS)
    format: TransferFormat | None = None


class TransferCommit(Contract):
    chunk_count: int = Field(ge=1, le=MAX_CHUNKS)
    sha256: Digest
    format: TransferFormat


class TokenRequest(Contract):
    source: SourceKind
    reset: bool = False


class TransferToken(Contract):
    token: str
    expires_ms: int
