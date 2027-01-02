"""Bounded v2 capture manifest shared by Quest network and USB receivers."""

from datetime import datetime
from typing import Annotated, Literal

from pydantic import Field, field_validator, model_validator

from .map_catalog import MapRef
from .sources import Contract
from .spatial_map import MAX_MAP_BYTES, Digest

MAX_MANIFEST_BYTES = 2 * 1024 * 1024
MAX_ARTIFACT_BYTES = 128 * 1024 * 1024
MAX_BUNDLE_BYTES = 512 * 1024 * 1024
MAX_ARCHIVE_BYTES = 4 * 1024 * 1024 * 1024
MAX_ARTIFACTS = 4096

CaptureId = Annotated[str, Field(pattern=r"^capture-[a-f0-9]{32}$")]
ArtifactId = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")]
Modality = Literal["scene", "trajectory", "rgb", "depth", "calibration", "observations"]


class CaptureArtifact(Contract):
    artifact_id: ArtifactId
    modality: Modality
    path: str = Field(min_length=1, max_length=256)
    media_type: str = Field(
        min_length=3, max_length=128, pattern=r"^[a-zA-Z0-9.+-]+/[a-zA-Z0-9.+-]+$"
    )
    size_bytes: int = Field(gt=0, le=MAX_ARTIFACT_BYTES)
    sha256: Digest

    @field_validator("path")
    @classmethod
    def relative_path(cls, value):
        parts = value.split("/")
        if (
            any(not part or part in {".", ".."} for part in parts)
            or any(
                not (
                    character.isascii() and (character.isalnum() or character in "-._/")
                )
                for character in value
            )
            or value == "manifest.json"
        ):
            raise ValueError("invalid_artifact_path")
        return value


class CaptureManifest(Contract):
    schema_version: Literal[2]
    capture_id: CaptureId
    source: Literal["quest-native"]
    scan_id: ArtifactId | None = None
    attempt_id: ArtifactId | None = None
    started_at: str = Field(max_length=64)
    finished_at: str = Field(max_length=64)
    artifacts: list[CaptureArtifact] = Field(min_length=1, max_length=MAX_ARTIFACTS)
    statuses: dict[str, object] = Field(default_factory=dict)
    tracking_epoch: str | int | None = None
    metadata: dict[str, object] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_bundle(self):
        started = datetime.fromisoformat(self.started_at)
        finished = datetime.fromisoformat(self.finished_at)
        if started.tzinfo is None or finished.tzinfo is None or started > finished:
            raise ValueError("invalid_capture_time")
        if len({item.artifact_id for item in self.artifacts}) != len(self.artifacts):
            raise ValueError("duplicate_artifact_id")
        paths = {item.path for item in self.artifacts}
        if len(paths) != len(self.artifacts) or any(
            "/".join(path.split("/")[:index]) in paths
            for path in paths
            for index in range(1, len(path.split("/")))
        ):
            raise ValueError("duplicate_artifact_path")
        if sum(item.size_bytes for item in self.artifacts) > MAX_BUNDLE_BYTES:
            raise ValueError("capture_too_large")
        scene = [item for item in self.artifacts if item.modality == "scene"]
        if (
            len(scene) != 1
            or scene[0].size_bytes > MAX_MAP_BYTES
            or scene[0].media_type != "application/json"
        ):
            raise ValueError("invalid_capture_scene")
        return self


class BundleArtifactView(CaptureArtifact):
    next_seq: int = 0
    received_bytes: int = 0
    verified: bool = False


class BundleSummary(Contract):
    session_id: ArtifactId
    attempt_id: ArtifactId
    capture_id: CaptureId
    status: Literal["uploading", "committed"]
    manifest_sha256: Digest
    artifacts: list[BundleArtifactView]
    statuses: dict[str, object] = Field(default_factory=dict)
    map: MapRef | None = None


class BundleView(BundleSummary):
    manifest: CaptureManifest
