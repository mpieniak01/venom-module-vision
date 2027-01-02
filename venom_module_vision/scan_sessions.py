"""Persistent operator scan sessions and staged pending maps."""

import builtins
import json
import sqlite3
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from secrets import compare_digest, token_urlsafe
from typing import Annotated, BinaryIO, Literal
from uuid import uuid4

import numpy as np
from PIL import Image
from pydantic import Field, TypeAdapter, model_validator

from .map_catalog import CatalogError, MapCatalog, MapRef
from .reconstruction import export_map, read_reconstruction
from .scan_bundle import (
    MAX_ARCHIVE_BYTES,
    MAX_MANIFEST_BYTES,
    BundleArtifactView,
    BundleSummary,
    BundleView,
    CaptureManifest,
)
from .scan_transport import (
    MAX_CHUNK_BYTES,
    MAX_CHUNKS,
    MAX_EVIDENCE_BYTES,
    TOKEN_TTL_MS,
    TRANSFER_TTL_MS,
    CaptureStatus,
    Contribution,
    EvidenceManifest,
    ReceivedEvidence,
    ReceivedProgress,
    ScanProgress,
    SourceKind,
    TransferCommit,
    TransferState,
    TransferToken,
)
from .sources import Contract
from .spatial_map import (
    MAX_MAP_BYTES,
    Digest,
    Identifier,
    MapDocument,
    MapSizeError,
    decode_map,
)

MAX_RECONSTRUCTION_BYTES = 128 * 1024 * 1024
MAX_OPEN_SESSIONS = 8
MAX_OPERATION_CAPTURES = 128
MAX_SESSIONS = 1024
ScanId = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")]
SourceState = Literal["waiting", "unavailable", "failed", "ready", "published"]
SessionState = Literal["open", "finalizing", "finished", "cancelled"]
_label = Annotated[str, Field(min_length=1, max_length=128, pattern=r"\S")]
_id = TypeAdapter(ScanId)
_CAPTURE_MODALITIES = (
    "scene",
    "trajectory",
    "rgb",
    "depth",
    "calibration",
    "observations",
)


class ScanError(ValueError):
    """Stable operator-facing error code."""


class CreateScan(Contract):
    session_id: ScanId | None = None
    label: _label
    sources: list[SourceKind] = Field(min_length=1, max_length=3)
    building_id: Identifier | None = None
    level_id: Identifier | None = None
    room_id: Identifier | None = None
    scan_kind: Literal["scene", "object", "observation"] = "scene"
    scan_profile: Literal["standard", "quest_comprehensive"] = "standard"
    contributions: dict[SourceKind, Contribution] = Field(default_factory=dict)

    @model_validator(mode="after")
    def unique_sources(self):
        if len(set(self.sources)) != len(self.sources):
            raise ValueError("duplicate_scan_source")
        if set(self.contributions) - set(self.sources):
            raise ValueError("unselected_contribution_source")
        if self.scan_profile == "quest_comprehensive" and (
            "quest" not in self.sources
            or self.contribution("quest") != "geometry"
            or not all((self.building_id, self.level_id, self.room_id))
            or self.scan_kind != "scene"
        ):
            raise ValueError("invalid_comprehensive_scan")
        return self

    def contribution(self, source: SourceKind) -> Contribution:
        return self.contributions.get(source, "geometry")


class CaptureRequest(Contract):
    source: SourceKind


class ScanSource(Contract):
    source: SourceKind
    input_kind: Literal["map", "reconstruction", "evidence"]
    contribution: Contribution = "geometry"
    capabilities: list[str] = Field(default_factory=list)
    capture_status: CaptureStatus = "waiting"
    progress: ReceivedProgress | None = None
    transfer: TransferState = Field(default_factory=TransferState)
    evidence: ReceivedEvidence | None = None
    capture_available: Literal[False] = False
    status: SourceState = "waiting"
    error: str | None = None
    map: MapRef | None = None
    input_map: MapRef | None = None
    input_sha256: Digest | None = None
    layer_count: int | None = None
    sample_count: int | None = None
    point_count: int | None = None
    bundle: BundleSummary | None = None

    @model_validator(mode="before")
    @classmethod
    def legacy_capabilities(cls, value):
        if isinstance(value, dict) and "capabilities" not in value:
            kind = value.get("input_kind")
            capabilities = [f"{kind}_upload", "progress"]
            if kind in {"map", "evidence"}:
                capabilities.append("chunk_transfer")
            value = {**value, "capabilities": capabilities}
        return value


class ScanAttemptSummary(Contract):
    session_id: ScanId
    parent_session_id: ScanId | None = None
    status: SessionState
    created_ms: int
    updated_ms: int
    capture_id: str | None = None
    attempt_id: str | None = None
    transfer_status: Literal["waiting", "uploading", "committed", "cancelled"]
    manifest_sha256: Digest | None = None
    started_at: str | None = None
    finished_at: str | None = None
    tracking_epoch: str | int | None = None
    statuses: dict[str, object] = Field(default_factory=dict)
    modality_counts: dict[str, dict[str, int]]
    artifacts_total: int
    artifacts_verified: int
    bytes_total: int
    bytes_received: int
    map: MapRef | None = None
    error: str | None = None
    coverage: dict[str, object] | None = None
    completeness: dict[str, object]


class ScanSession(Contract):
    schema_version: Literal[1] = 1
    session_id: ScanId
    label: _label
    building_id: Identifier | None = None
    level_id: Identifier | None = None
    room_id: Identifier | None = None
    scan_kind: Literal["scene", "object", "observation"] = "scene"
    scan_profile: Literal["standard", "quest_comprehensive"] = "standard"
    parent_session_id: ScanId | None = None
    status: SessionState = "open"
    created_ms: int = Field(ge=0)
    updated_ms: int = Field(ge=0)
    sources: list[ScanSource]
    attempts: list[ScanAttemptSummary] = Field(default_factory=list)


class TransferView(Contract):
    session_id: ScanId
    source: SourceKind
    session_status: SessionState
    status: SourceState
    capture_status: CaptureStatus
    progress: ReceivedProgress | None
    transfer: TransferState
    map: MapRef | None
    input_map: MapRef | None
    evidence: ReceivedEvidence | None


def _now() -> int:
    return time.time_ns() // 1_000_000


def _reference(document: MapDocument) -> MapRef:
    return MapRef(
        map_id=document.map_id, revision=document.revision, sha256=document.digest()
    )


def _map_id(session_id: str, source: SourceKind) -> str:
    return f"scan-{session_id}-{source}"


def _pending_map(document: MapDocument, scan: ScanSession, source: SourceKind):
    # Keep native geometry/axes/sources, but do not claim qualification or
    # depend on an external catalogue's previous-revision chain.
    if document.status == "invalid" or any(
        layer.status == "invalid" for layer in document.layers
    ):
        raise ScanError("invalid_scan_map")
    source_ids = {item.source_id for item in document.sources}
    if source == "h40":
        valid = all(item == "h40" or item.startswith("h40-") for item in source_ids)
        valid = valid and any(layer.kind == "grid" for layer in document.layers)
    else:
        valid = source == "quest" and source_ids == {"quest"}
        valid = valid and any(
            layer.kind in {"mesh", "polygon", "pointcloud", "points"}
            for layer in document.layers
        )
    if not valid:
        raise ScanError("invalid_scan_map")
    if any(
        expected is not None and actual is not None and expected != actual
        for expected, actual in (
            (scan.building_id, document.building),
            (scan.level_id, document.level),
            (scan.room_id, document.room),
        )
    ):
        raise ScanError("invalid_scan_map")
    original = _reference(document)
    value = document.model_dump(mode="json")
    value.update(
        map_id=_map_id(scan.session_id, source),
        revision="r1",
        previous_revision=None,
        created_ms=scan.created_ms,
        status="pending",
        building=scan.building_id or document.building,
        level=scan.level_id or document.level,
        room=scan.room_id or document.room,
        metadata={
            **value["metadata"],
            "scan_session": {
                "session_id": scan.session_id,
                "source": source,
                "input_map": original.model_dump(mode="json"),
            },
        },
    )
    return MapDocument.model_validate(value), original


class ScanStore:
    """SQLite stores session metadata and bounded staged map bytes atomically.

    Catalogue publication is independently atomic. The persisted finalizing
    state allows retry after any interruption between the two stores.
    """

    def __init__(self, path: Path):
        self.path = path

    @contextmanager
    def _connection(self, *, write: bool) -> Iterator[sqlite3.Connection]:
        if write:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            connection = sqlite3.connect(self.path, timeout=30)
        else:
            connection = sqlite3.connect(
                self.path.resolve().as_uri() + "?mode=ro", uri=True, timeout=30
            )
        with closing(connection), connection:
            if write:
                connection.execute("PRAGMA foreign_keys=ON")
                connection.execute("PRAGMA secure_delete=ON")
                connection.execute(
                    "CREATE TABLE IF NOT EXISTS sessions "
                    "(id TEXT PRIMARY KEY, record TEXT NOT NULL)"
                )
                connection.execute(
                    "CREATE TABLE IF NOT EXISTS artifacts (session_id TEXT NOT NULL, "
                    "source TEXT NOT NULL, document BLOB NOT NULL, "
                    "PRIMARY KEY(session_id, source), "
                    "FOREIGN KEY(session_id) REFERENCES sessions(id))"
                )
                connection.execute(
                    "CREATE TABLE IF NOT EXISTS transfer_tokens (session_id TEXT NOT NULL, "
                    "source TEXT NOT NULL, digest TEXT NOT NULL, expires_ms INTEGER NOT NULL, "
                    "PRIMARY KEY(session_id, source), "
                    "FOREIGN KEY(session_id) REFERENCES sessions(id))"
                )
                connection.execute(
                    "CREATE TABLE IF NOT EXISTS transfer_chunks (session_id TEXT NOT NULL, "
                    "source TEXT NOT NULL, seq INTEGER NOT NULL, digest TEXT NOT NULL, "
                    "data BLOB, expires_ms INTEGER NOT NULL, "
                    "PRIMARY KEY(session_id, source, seq), "
                    "FOREIGN KEY(session_id) REFERENCES sessions(id))"
                )
                connection.execute(
                    "CREATE TABLE IF NOT EXISTS capture_bundles (capture_id TEXT PRIMARY KEY, "
                    "session_id TEXT NOT NULL UNIQUE, attempt_id TEXT NOT NULL, "
                    "manifest BLOB NOT NULL, digest TEXT NOT NULL, committed INTEGER NOT NULL, "
                    "total_size INTEGER NOT NULL, "
                    "FOREIGN KEY(session_id) REFERENCES sessions(id))"
                )
                connection.execute(
                    "CREATE TABLE IF NOT EXISTS capture_chunks (capture_id TEXT NOT NULL, "
                    "artifact_id TEXT NOT NULL, seq INTEGER NOT NULL, digest TEXT NOT NULL, "
                    "data BLOB NOT NULL, PRIMARY KEY(capture_id, artifact_id, seq), "
                    "FOREIGN KEY(capture_id) REFERENCES capture_bundles(capture_id) ON DELETE CASCADE)"
                )
                connection.execute(
                    "CREATE TABLE IF NOT EXISTS capture_claims (capture_id TEXT PRIMARY KEY, "
                    "session_id TEXT NOT NULL, FOREIGN KEY(session_id) REFERENCES sessions(id))"
                )
                connection.execute("BEGIN IMMEDIATE")
                self._expire_transfers(connection)
            yield connection

    @staticmethod
    def _read(connection: sqlite3.Connection, session_id: str) -> ScanSession:
        row = connection.execute(
            "SELECT record FROM sessions WHERE id=?", (session_id,)
        ).fetchone()
        if row is None:
            raise ScanError("scan_not_found")
        try:
            scan = ScanSession.model_validate_json(row[0])
            if scan.session_id != session_id:
                raise ValueError("incorrect_session_id")
        except ValueError:
            raise ScanError("scan_storage_corrupt") from None
        return scan

    @staticmethod
    def _save(connection: sqlite3.Connection, scan: ScanSession) -> None:
        connection.execute(
            "INSERT INTO sessions(id, record) VALUES (?, ?) "
            "ON CONFLICT(id) DO UPDATE SET record=excluded.record",
            (scan.session_id, scan.model_dump_json()),
        )

    @staticmethod
    def _list(connection: sqlite3.Connection) -> list[ScanSession]:
        return [
            ScanStore._read(connection, row[0])
            for row in connection.execute("SELECT id FROM sessions")
        ]

    @staticmethod
    def _ensure_session_capacity(
        connection: sqlite3.Connection, sessions: list[ScanSession]
    ) -> None:
        # A committed child is immutable evidence waiting for the operator's
        # publication decision. It does not occupy an active transfer slot.
        committed = {
            row[0]
            for row in connection.execute(
                "SELECT session_id FROM capture_bundles WHERE committed=1"
            )
        }
        active = sum(
            scan.status == "finalizing"
            or (
                scan.status == "open"
                and (scan.parent_session_id is None or scan.session_id not in committed)
            )
            for scan in sessions
        )
        if len(sessions) >= MAX_SESSIONS or active >= MAX_OPEN_SESSIONS:
            raise ScanError("scan_capacity")

    @staticmethod
    def _validate_id(session_id: str) -> None:
        try:
            _id.validate_python(session_id, strict=True)
        except ValueError:
            raise ScanError("invalid_scan") from None

    def list(self) -> list[ScanSession]:
        if not self.path.exists():
            return []
        with self._connection(write=False) as connection:
            return sorted(
                self._list(connection),
                key=lambda scan: (scan.created_ms, scan.session_id),
                reverse=True,
            )

    def get(self, session_id: str) -> ScanSession:
        self._validate_id(session_id)
        if not self.path.exists():
            raise ScanError("scan_not_found")
        with self._connection(write=False) as connection:
            connection.execute("BEGIN")
            scan = self._read(connection, session_id)
            row = self._bundle_row(connection, session_id=session_id)
            if row is not None:
                view = self._bundle_view(connection, row, scan)
                source = next(item for item in scan.sources if item.source == "quest")
                summary = BundleSummary.model_validate(
                    view.model_dump(exclude={"manifest"})
                )
                scan = scan.model_copy(
                    update={
                        "sources": [
                            source.model_copy(update={"bundle": summary})
                            if item.source == "quest"
                            else item
                            for item in scan.sources
                        ]
                    }
                )
            if scan.scan_profile == "quest_comprehensive":
                scan = scan.model_copy(
                    update={
                        "attempts": self._attempts_locked(
                            connection, scan.parent_session_id or scan.session_id
                        )
                    }
                )
            return scan

    def attempts(self, operation_id: str) -> builtins.list[ScanAttemptSummary]:
        self._validate_id(operation_id)
        if not self.path.exists():
            raise ScanError("scan_not_found")
        with self._connection(write=False) as connection:
            connection.execute("BEGIN")
            return self._attempts_locked(connection, operation_id)

    def _attempts_locked(
        self, connection, operation_id: str
    ) -> builtins.list[ScanAttemptSummary]:
        operation = self._read(connection, operation_id)
        if (
            operation.parent_session_id is not None
            or operation.scan_profile != "quest_comprehensive"
        ):
            raise ScanError("invalid_scan")
        children = [
            self._read(connection, row[0])
            for row in connection.execute(
                "SELECT id FROM sessions WHERE json_extract(record, '$.parent_session_id')=?",
                (operation_id,),
            )
        ]
        scans = [
            operation,
            *sorted(children, key=lambda scan: (scan.created_ms, scan.session_id)),
        ]
        return [self._attempt_summary(connection, scan) for scan in scans]

    def _attempt_summary(self, connection, scan):
        row = self._bundle_row(connection, session_id=scan.session_id)
        bundle = self._bundle_view(connection, row, scan) if row is not None else None
        manifest = bundle.manifest if bundle is not None else None
        artifacts = bundle.artifacts if bundle is not None else []
        source = self._transfer_view(scan, "quest")
        counts = {
            modality: {"total": 0, "verified": 0} for modality in _CAPTURE_MODALITIES
        }
        for item in artifacts:
            counts[item.modality]["total"] += 1
            counts[item.modality]["verified"] += int(item.verified)
        modalities = {
            modality: "missing"
            if not value["total"]
            else "present"
            if value["verified"] == value["total"]
            else "receiving"
            for modality, value in counts.items()
        }
        missing = [
            modality for modality, state in modalities.items() if state == "missing"
        ]
        transfer_status = (
            bundle.status
            if bundle
            else "cancelled"
            if scan.status == "cancelled"
            else "waiting"
        )
        if bundle is None:
            completeness_status = "waiting"
        elif bundle.status != "committed":
            completeness_status = "receiving"
        else:
            completeness_status = "partial" if missing else "all_modalities_present"
        coverage = manifest.metadata.get("coverage") if manifest else None
        error = next(item.error for item in scan.sources if item.source == "quest")
        return ScanAttemptSummary(
            session_id=scan.session_id,
            parent_session_id=scan.parent_session_id,
            status=scan.status,
            created_ms=scan.created_ms,
            updated_ms=scan.updated_ms,
            capture_id=bundle.capture_id if bundle else None,
            attempt_id=bundle.attempt_id if bundle else None,
            manifest_sha256=bundle.manifest_sha256 if bundle else None,
            started_at=manifest.started_at if manifest else None,
            finished_at=manifest.finished_at if manifest else None,
            tracking_epoch=manifest.tracking_epoch if manifest else None,
            statuses=manifest.statuses if manifest else {},
            transfer_status=transfer_status,
            modality_counts=counts,
            artifacts_total=len(artifacts),
            artifacts_verified=sum(item.verified for item in artifacts),
            bytes_total=sum(item.size_bytes for item in artifacts),
            bytes_received=sum(item.received_bytes for item in artifacts),
            map=bundle.map if bundle else source.map,
            error=error,
            coverage=coverage if isinstance(coverage, dict) else None,
            completeness={
                **modalities,
                "status": completeness_status,
                "reasons": [f"missing_{modality}" for modality in missing],
            },
        )

    def create(self, request: CreateScan) -> ScanSession:
        session_id = request.session_id or uuid4().hex
        with self._connection(write=True) as connection:
            try:
                existing = self._read(connection, session_id)
            except ScanError as exc:
                if str(exc) != "scan_not_found":
                    raise
            else:
                if (
                    existing.label != request.label
                    or [item.source for item in existing.sources] != request.sources
                    or existing.building_id != request.building_id
                    or existing.level_id != request.level_id
                    or existing.room_id != request.room_id
                    or existing.scan_kind != request.scan_kind
                    or existing.scan_profile != request.scan_profile
                    or any(
                        item.contribution != request.contribution(item.source)
                        for item in existing.sources
                    )
                ):
                    raise ScanError("scan_conflict")
                return existing
            self._ensure_session_capacity(connection, self._list(connection))
            now = _now()
            scan = ScanSession(
                session_id=session_id,
                label=request.label,
                building_id=request.building_id,
                level_id=request.level_id,
                room_id=request.room_id,
                scan_kind=request.scan_kind,
                scan_profile=request.scan_profile,
                created_ms=now,
                updated_ms=now,
                sources=[
                    ScanSource(
                        source=source,
                        contribution=request.contribution(source),
                        input_kind=(
                            "evidence"
                            if request.contribution(source) == "observation"
                            else "reconstruction"
                            if source == "usb"
                            else "map"
                        ),
                    )
                    for source in request.sources
                ],
            )
            self._save(connection, scan)
            return scan

    @staticmethod
    def _source(scan: ScanSession, source: SourceKind) -> ScanSource:
        if scan.status != "open":
            raise ScanError("scan_not_open")
        for item in scan.sources:
            if item.source == source:
                return item
        raise ScanError("source_not_selected")

    @staticmethod
    def _updated(scan: ScanSession, *, source: ScanSource | None = None, **changes):
        if source is not None:
            changes["sources"] = [
                source if item.source == source.source else item
                for item in scan.sources
            ]
        updated = scan.model_copy(update=changes)
        if updated == scan:
            return scan
        return updated.model_copy(update={"updated_ms": max(_now(), scan.updated_ms)})

    def _record_attempt(
        self, session_id: str, source: SourceKind, status: SourceState, error: str
    ) -> ScanSession:
        self._validate_id(session_id)
        with self._connection(write=True) as connection:
            scan = self._read(connection, session_id)
            current = self._source(scan, source)
            if source == "quest" and self._bundle_row(
                connection, session_id=session_id
            ):
                raise ScanError("scan_transfer_conflict")
            # A failed retry must not erase a valid, previously staged capture.
            item = current.model_copy(
                update={
                    "status": current.status if current.status == "ready" else status,
                    "capture_status": current.capture_status
                    if current.status == "ready"
                    else status,
                    "error": error,
                }
            )
            scan = self._updated(scan, source=item)
            self._save(connection, scan)
            return scan

    @staticmethod
    def _bundle_row(connection, *, session_id=None, capture_id=None):
        if (
            connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='capture_bundles'"
            ).fetchone()
            is None
        ):
            return None
        if session_id is not None:
            return connection.execute(
                "SELECT capture_id,session_id,attempt_id,manifest,digest,committed "
                "FROM capture_bundles WHERE session_id=?",
                (session_id,),
            ).fetchone()
        return connection.execute(
            "SELECT capture_id,session_id,attempt_id,manifest,digest,committed "
            "FROM capture_bundles WHERE capture_id=?",
            (capture_id,),
        ).fetchone()

    @staticmethod
    def _bundle_manifest(row):
        try:
            manifest = CaptureManifest.model_validate_json(row[3])
            if manifest.capture_id != row[0] or sha256(row[3]).hexdigest() != row[4]:
                raise ValueError("capture_bundle_corrupt")
            return manifest
        except ValueError:
            raise ScanError("scan_storage_corrupt") from None

    def _bundle_view(self, connection, row, scan):
        manifest = self._bundle_manifest(row)
        counts = {
            artifact_id: (count, size)
            for artifact_id, count, size in connection.execute(
                "SELECT artifact_id,COUNT(*),SUM(LENGTH(data)) FROM capture_chunks "
                "WHERE capture_id=? GROUP BY artifact_id",
                (row[0],),
            )
        }
        source = self._transfer_view(scan, "quest")
        artifacts = []
        for artifact in manifest.artifacts:
            count, size = counts.get(artifact.artifact_id, (0, 0))
            artifacts.append(
                BundleArtifactView(
                    **artifact.model_dump(),
                    next_seq=count,
                    received_bytes=size,
                    verified=bool(row[5]),
                )
            )
        return BundleView(
            session_id=row[1],
            attempt_id=row[2],
            capture_id=row[0],
            status="committed" if row[5] else "uploading",
            manifest_sha256=row[4],
            artifacts=artifacts,
            statuses=manifest.statuses,
            map=source.map if row[5] else None,
            manifest=manifest,
        )

    @staticmethod
    def _check_bundle_row(row, capture_id):
        if row is None:
            raise ScanError("scan_bundle_not_found")
        if capture_id is not None and row[0] != capture_id:
            raise ScanError("scan_transfer_conflict")

    def begin_bundle(
        self, session_id: str, raw: bytes, token: str | None
    ) -> BundleView:
        self._validate_id(session_id)
        if len(raw) > MAX_MANIFEST_BYTES:
            raise ScanError("scan_payload_too_large")
        manifest = CaptureManifest.model_validate_json(raw)
        with self._connection(write=True) as connection:
            self._authorize_transfer(connection, session_id, "quest", token)
            scan = self._read(connection, session_id)
            if manifest.scan_id not in {None, session_id, scan.parent_session_id}:
                raise ScanError("scan_transfer_conflict")
            return self._begin_bundle_locked(connection, scan, manifest, raw)

    def begin_attempt(self, operation_id: str, raw: bytes) -> BundleView:
        """Assign one immutable capture to its operation without mixing scan frames."""
        self._validate_id(operation_id)
        if len(raw) > MAX_MANIFEST_BYTES:
            raise ScanError("scan_payload_too_large")
        manifest = CaptureManifest.model_validate_json(raw)
        if manifest.scan_id not in {None, operation_id}:
            raise ScanError("scan_transfer_conflict")
        with self._connection(write=True) as connection:
            operation = self._read(connection, operation_id)
            if (
                operation.parent_session_id is not None
                or operation.scan_profile != "quest_comprehensive"
            ):
                raise ScanError("invalid_scan")
            row = self._bundle_row(connection, capture_id=manifest.capture_id)
            if row is not None:
                owner = self._read(connection, row[1])
                if (
                    owner.session_id != operation_id
                    and owner.parent_session_id != operation_id
                ):
                    raise ScanError("scan_transfer_conflict")
                if row[3] != raw:
                    raise ScanError("scan_transfer_conflict")
                return self._bundle_view(connection, row, owner)
            self._source(operation, "quest")
            current_bundle = self._bundle_row(connection, session_id=operation_id)
            if current_bundle is None:
                return self._begin_bundle_locked(connection, operation, manifest, raw)
            self._ensure_session_capacity(connection, self._list(connection))
            now = _now()
            child = ScanSession(
                session_id=uuid4().hex,
                parent_session_id=operation_id,
                label=operation.label,
                building_id=operation.building_id,
                level_id=operation.level_id,
                room_id=operation.room_id,
                scan_kind="scene",
                scan_profile="quest_comprehensive",
                created_ms=now,
                updated_ms=now,
                sources=[ScanSource(source="quest", input_kind="map")],
            )
            self._save(connection, child)
            return self._begin_bundle_locked(connection, child, manifest, raw)

    def _begin_bundle_locked(
        self, connection, scan: ScanSession, manifest: CaptureManifest, raw: bytes
    ) -> BundleView:
        session_id = scan.session_id
        row = self._bundle_row(connection, session_id=session_id)
        if row is not None:
            if row[0] != manifest.capture_id or row[3] != raw:
                raise ScanError("scan_transfer_conflict")
            return self._bundle_view(connection, row, scan)
        current = self._source(scan, "quest")
        self._require_geometry(current)
        if current.status == "ready" or current.transfer.next_seq:
            raise ScanError("scan_transfer_conflict")
        if not all((scan.building_id, scan.level_id, scan.room_id)):
            raise ScanError("invalid_scan")
        if (
            scan.scan_profile == "quest_comprehensive"
            and not any(
                artifact.modality == "trajectory" for artifact in manifest.artifacts
            )
            and manifest.statuses.get("trajectory") != "unavailable"
        ):
            raise ScanError("invalid_scan")
        if self._bundle_row(connection, capture_id=manifest.capture_id) is not None:
            raise ScanError("scan_transfer_conflict")
        if connection.execute(
            "SELECT 1 FROM capture_claims WHERE capture_id=?",
            (manifest.capture_id,),
        ).fetchone():
            raise ScanError("scan_transfer_conflict")
        if scan.scan_profile == "quest_comprehensive":
            operation_id = scan.parent_session_id or session_id
            attempts = connection.execute(
                "SELECT COUNT(*) FROM capture_bundles AS bundles "
                "JOIN sessions ON sessions.id = bundles.session_id "
                "WHERE sessions.id=? OR json_extract(sessions.record, '$.parent_session_id')=?",
                (operation_id, operation_id),
            ).fetchone()[0]
            if attempts >= MAX_OPERATION_CAPTURES:
                raise ScanError("scan_capacity")
        total_size = sum(artifact.size_bytes for artifact in manifest.artifacts)
        reserved = connection.execute(
            "SELECT COALESCE(SUM(total_size),0) FROM capture_bundles"
        ).fetchone()[0]
        if reserved + total_size > MAX_ARCHIVE_BYTES:
            raise ScanError("scan_capacity")
        self.path.chmod(0o600)
        connection.execute(
            "INSERT INTO capture_claims(capture_id,session_id) VALUES (?,?)",
            (manifest.capture_id, session_id),
        )
        connection.execute(
            "INSERT INTO capture_bundles(capture_id,session_id,attempt_id,manifest,digest,committed,total_size) "
            "VALUES (?,?,?,?,?,0,?)",
            (
                manifest.capture_id,
                session_id,
                manifest.attempt_id or manifest.capture_id,
                raw,
                sha256(raw).hexdigest(),
                total_size,
            ),
        )
        scan = self._updated(
            scan,
            source=current.model_copy(
                update={"capture_status": "transferring", "error": None}
            ),
        )
        self._save(connection, scan)
        return self._bundle_view(
            connection, self._bundle_row(connection, session_id=session_id), scan
        )

    def bundle_view(
        self, session_id: str, capture_id: str | None, token: str | None
    ) -> BundleView:
        self._validate_id(session_id)
        if not self.path.exists():
            raise ScanError("scan_bundle_not_found")
        with self._connection(write=False) as connection:
            connection.execute("BEGIN")
            self._authorize_transfer(connection, session_id, "quest", token)
            scan = self._read(connection, session_id)
            row = self._bundle_row(connection, session_id=session_id)
            self._check_bundle_row(row, capture_id)
            return self._bundle_view(connection, row, scan)

    def upload_bundle_chunk(
        self,
        session_id: str,
        capture_id: str,
        artifact_id: str,
        seq: int,
        digest: str,
        data: bytes,
        token: str | None,
    ) -> BundleView:
        self._validate_id(session_id)
        if not 0 <= seq < MAX_CHUNKS or not data or len(data) > MAX_CHUNK_BYTES:
            raise ScanError("invalid_scan")
        if sha256(data).hexdigest() != digest:
            raise ScanError("scan_hash_mismatch")
        with self._connection(write=True) as connection:
            self._authorize_transfer(connection, session_id, "quest", token)
            scan = self._read(connection, session_id)
            row = self._bundle_row(connection, session_id=session_id)
            self._check_bundle_row(row, capture_id)
            manifest = self._bundle_manifest(row)
            artifact = next(
                (
                    item
                    for item in manifest.artifacts
                    if item.artifact_id == artifact_id
                ),
                None,
            )
            if artifact is None:
                raise ScanError("scan_bundle_not_found")
            expected_size = min(
                MAX_CHUNK_BYTES, artifact.size_bytes - seq * MAX_CHUNK_BYTES
            )
            if len(data) != expected_size:
                raise ScanError("scan_transfer_conflict")
            previous = connection.execute(
                "SELECT digest FROM capture_chunks WHERE capture_id=? AND artifact_id=? AND seq=?",
                (capture_id, artifact_id, seq),
            ).fetchone()
            if previous is not None:
                if previous[0] != digest:
                    raise ScanError("scan_transfer_conflict")
                return self._bundle_view(connection, row, scan)
            self._source(scan, "quest")
            count = connection.execute(
                "SELECT COUNT(*) FROM capture_chunks WHERE capture_id=? AND artifact_id=?",
                (capture_id, artifact_id),
            ).fetchone()[0]
            if row[5] or count != seq:
                raise ScanError("scan_transfer_conflict")
            connection.execute(
                "INSERT INTO capture_chunks(capture_id,artifact_id,seq,digest,data) VALUES (?,?,?,?,?)",
                (capture_id, artifact_id, seq, digest, data),
            )
            self._save(
                connection,
                scan.model_copy(update={"updated_ms": max(_now(), scan.updated_ms)}),
            )
            return self._bundle_view(connection, row, scan)

    @staticmethod
    def _bundle_artifact_bytes(connection, capture_id, artifact, *, materialize=False):
        size = 0
        digest = sha256()
        collected = bytearray() if materialize else None
        for index, (seq, expected, data) in enumerate(
            connection.execute(
                "SELECT seq,digest,data FROM capture_chunks WHERE capture_id=? AND artifact_id=? ORDER BY seq",
                (capture_id, artifact.artifact_id),
            )
        ):
            if index != seq or sha256(data).hexdigest() != expected:
                raise ScanError("scan_storage_corrupt")
            digest.update(data)
            size += len(data)
            if collected is not None:
                collected.extend(data)
        if size != artifact.size_bytes:
            raise ScanError("scan_not_ready")
        if digest.hexdigest() != artifact.sha256:
            raise ScanError("scan_hash_mismatch")
        return bytes(collected) if collected is not None else None

    def commit_bundle(
        self, session_id: str, capture_id: str, token: str | None
    ) -> BundleView:
        self._validate_id(session_id)
        with self._connection(write=True) as connection:
            self._authorize_transfer(connection, session_id, "quest", token)
            scan = self._read(connection, session_id)
            row = self._bundle_row(connection, session_id=session_id)
            self._check_bundle_row(row, capture_id)
            if row[5]:
                return self._bundle_view(connection, row, scan)
            current = self._source(scan, "quest")
            self._require_geometry(current)
            manifest = self._bundle_manifest(row)
            scene = None
            for artifact in manifest.artifacts:
                data = self._bundle_artifact_bytes(
                    connection,
                    capture_id,
                    artifact,
                    materialize=artifact.modality == "scene",
                )
                if artifact.modality == "scene":
                    scene = data
            try:
                original_document = decode_map(scene)
                if original_document.status != "pending" or any(
                    layer.status != "pending" for layer in original_document.layers
                ):
                    raise ValueError("native_scene_must_be_pending")
                if (
                    original_document.frame.unit != "m"
                    or original_document.frame.handedness != "right"
                    or original_document.frame.axes != ["right", "up", "back"]
                ):
                    raise ValueError("invalid_native_scene_frame")
                document, original = _pending_map(original_document, scan, "quest")
                document = document.model_copy(
                    update={
                        "metadata": {
                            **document.metadata,
                            "scan_capture": {
                                "capture_id": capture_id,
                                "attempt_id": row[2],
                                "manifest_sha256": row[4],
                            },
                        }
                    }
                )
                scan = self._stage_locked(
                    connection,
                    scan,
                    current,
                    document,
                    input_map=original,
                    input_sha256=original.sha256,
                )
            except MapSizeError:
                raise ScanError("scan_payload_too_large") from None
            except ValueError:
                raise ScanError("invalid_scan_map") from None
            connection.execute(
                "UPDATE capture_bundles SET committed=1 WHERE capture_id=?",
                (capture_id,),
            )
            return self._bundle_view(
                connection, self._bundle_row(connection, session_id=session_id), scan
            )

    def read_bundle(self, capture_id: str) -> BundleView:
        """Immutable receipt consumed by offline reconstruction after commit."""
        if not self.path.exists():
            raise ScanError("scan_bundle_not_found")
        with self._connection(write=False) as connection:
            connection.execute("BEGIN")
            row = self._bundle_row(connection, capture_id=capture_id)
            self._check_bundle_row(row, capture_id)
            if not row[5]:
                raise ScanError("scan_not_ready")
            return self._bundle_view(connection, row, self._read(connection, row[1]))

    def read_bundle_artifact(self, capture_id: str, artifact_id: str) -> bytes:
        if not self.path.exists():
            raise ScanError("scan_bundle_not_found")
        with self._connection(write=False) as connection:
            connection.execute("BEGIN")
            row = self._bundle_row(connection, capture_id=capture_id)
            self._check_bundle_row(row, capture_id)
            if not row[5]:
                raise ScanError("scan_not_ready")
            artifact = next(
                (
                    item
                    for item in self._bundle_manifest(row).artifacts
                    if item.artifact_id == artifact_id
                ),
                None,
            )
            if artifact is None:
                raise ScanError("scan_bundle_not_found")
            return self._bundle_artifact_bytes(
                connection, capture_id, artifact, materialize=True
            )

    def verify_bundle_artifact(self, capture_id: str, artifact_id: str):
        """Verify the complete immutable object before starting an HTTP stream."""
        with self._connection(write=False) as connection:
            connection.execute("BEGIN")
            row = self._bundle_row(connection, capture_id=capture_id)
            self._check_bundle_row(row, capture_id)
            if not row[5]:
                raise ScanError("scan_not_ready")
            artifact = next(
                (
                    item
                    for item in self._bundle_manifest(row).artifacts
                    if item.artifact_id == artifact_id
                ),
                None,
            )
            if artifact is None:
                raise ScanError("scan_bundle_not_found")
            self._bundle_artifact_bytes(connection, capture_id, artifact)
            return artifact

    def iter_bundle_artifact(self, capture_id: str, artifact_id: str):
        """Only called after receipt and whole-file verification by operator API."""
        # Starlette may resume a synchronous iterator on a different worker.
        connection = sqlite3.connect(
            self.path.resolve().as_uri() + "?mode=ro",
            uri=True,
            timeout=30,
            check_same_thread=False,
        )
        with closing(connection), connection:
            connection.execute("BEGIN")
            for (data,) in connection.execute(
                "SELECT data FROM capture_chunks WHERE capture_id=? AND artifact_id=? ORDER BY seq",
                (capture_id, artifact_id),
            ):
                yield data

    def depth_bundle_preview(self, capture_id: str, artifact_id: str) -> bytes:
        bundle = self.read_bundle(capture_id)
        artifact = next(
            (item for item in bundle.artifacts if item.artifact_id == artifact_id), None
        )
        if artifact is None:
            raise ScanError("scan_bundle_not_found")
        if artifact.modality != "depth" or artifact.size_bytes > 4 * 1024 * 1024:
            raise ScanError("invalid_scan")
        observations = [
            item for item in bundle.artifacts if item.modality == "observations"
        ]
        if len(observations) != 1 or observations[0].size_bytes > 8 * 1024 * 1024:
            raise ScanError("invalid_scan")
        records = self.read_bundle_artifact(capture_id, observations[0].artifact_id)
        depth_rows = []
        for line in records.splitlines():
            if not line.strip():
                continue
            if len(line) > 64 * 1024:
                raise ScanError("invalid_scan")
            record = json.loads(line)
            depth = record.get("depth") if isinstance(record, dict) else None
            if isinstance(depth, dict) and depth.get("artifact_id") == artifact_id:
                depth_rows.append(depth)
        if len(depth_rows) != 1:
            raise ScanError("invalid_scan")
        depth = depth_rows[0]
        width, height = depth.get("width"), depth.get("height")
        if (
            depth.get("encoding") != "float32-le-meters"
            or depth.get("valid") is not True
            or type(width) is not int
            or type(height) is not int
            or not 1 <= width <= 1024
            or not 1 <= height <= 1024
            or width * height * 4 != artifact.size_bytes
        ):
            raise ScanError("invalid_scan")
        values = np.frombuffer(
            self.read_bundle_artifact(capture_id, artifact_id), dtype="<f4"
        ).reshape(height, width)
        valid = np.isfinite(values) & (values > 0)
        # Fixed 0–6 m diagnostic scale. Invalid samples remain transparent.
        rgba = np.zeros((height, width, 4), dtype=np.uint8)
        grayscale = np.round(255 * (1 - np.clip(values[valid], 0, 6) / 6)).astype(
            np.uint8
        )
        rgba[valid, :3] = grayscale[:, None]
        rgba[valid, 3] = 255
        output = BytesIO()
        Image.fromarray(rgba).save(output, format="PNG")
        return output.getvalue()

    def capture(self, session_id: str, source: SourceKind) -> ScanSession:
        return self._record_attempt(
            session_id, source, "unavailable", "manual_upload_required"
        )

    def _stage(
        self,
        session_id: str,
        source: SourceKind,
        document: MapDocument,
        *,
        input_map: MapRef | None,
        input_sha256: str,
        sample_count: int | None = None,
        point_count: int | None = None,
    ) -> ScanSession:
        with self._connection(write=True) as connection:
            scan = self._read(connection, session_id)
            current = self._source(scan, source)
            self._require_geometry(current)
            if source == "quest" and self._bundle_row(
                connection, session_id=session_id
            ):
                raise ScanError("scan_transfer_conflict")
            # Explicit manual upload replaces any previous transfer. Revoke
            # its credential so an in-flight scanner cannot overwrite it.
            self._clear_transfer(connection, session_id, source, revoke=True)
            current = current.model_copy(update={"transfer": TransferState()})
            return self._stage_locked(
                connection,
                scan,
                current,
                document,
                input_map=input_map,
                input_sha256=input_sha256,
                sample_count=sample_count,
                point_count=point_count,
            )

    def _stage_locked(
        self,
        connection: sqlite3.Connection,
        scan: ScanSession,
        current: ScanSource,
        document: MapDocument,
        *,
        input_map: MapRef | None,
        input_sha256: str,
        sample_count: int | None = None,
        point_count: int | None = None,
        transfer: TransferState | None = None,
    ) -> ScanSession:
        encoded = document.encoded()
        reference = _reference(document)
        item = current.model_copy(
            update={
                "status": "ready",
                "capture_status": "ready",
                "transfer": transfer or current.transfer,
                "error": None,
                "map": reference,
                "input_map": input_map,
                "input_sha256": input_sha256,
                "layer_count": len(document.layers),
                "sample_count": sample_count,
                "point_count": point_count,
            }
        )
        if item != current:
            connection.execute(
                "INSERT INTO artifacts(session_id, source, document) VALUES (?, ?, ?) "
                "ON CONFLICT(session_id, source) DO UPDATE SET document=excluded.document",
                (scan.session_id, current.source, encoded),
            )
        scan = self._updated(scan, source=item)
        self._save(connection, scan)
        return scan

    def upload_map(
        self, session_id: str, source: SourceKind, raw: bytes
    ) -> ScanSession:
        scan = self.get(session_id)
        self._require_geometry(self._source(scan, source))
        try:
            document, original = _pending_map(decode_map(raw), scan, source)
            document.encoded()
        except MapSizeError:
            self._record_attempt(session_id, source, "failed", "scan_payload_too_large")
            raise ScanError("scan_payload_too_large") from None
        except ValueError:
            self._record_attempt(session_id, source, "failed", "invalid_scan_map")
            raise ScanError("invalid_scan_map") from None
        return self._stage(
            session_id,
            source,
            document,
            input_map=original,
            input_sha256=original.sha256,
        )

    def upload_reconstruction(self, session_id: str, stream: BinaryIO) -> ScanSession:
        scan = self.get(session_id)
        self._require_geometry(self._source(scan, "usb"))
        try:
            digest = sha256()
            total = 0
            stream.seek(0)
            while chunk := stream.read(1024 * 1024):
                total += len(chunk)
                if total > MAX_RECONSTRUCTION_BYTES:
                    raise MapSizeError("scan_payload_too_large")
                digest.update(chunk)
            input_sha256 = digest.hexdigest()
            stream.seek(0)
            cloud = read_reconstruction(stream)
            if any(
                item["source_id"] not in {"rgbd", "recording"}
                for item in cloud.observations
            ):
                raise ValueError("invalid_reconstruction_source")
            document = MapDocument.model_validate(
                export_map(
                    cloud,
                    map_id=_map_id(session_id, "usb"),
                    revision="r1",
                    created_ms=scan.created_ms,
                )
            )
            value = document.model_dump(mode="json")
            value["building"] = scan.building_id
            value["level"] = scan.level_id
            value["room"] = scan.room_id
            value["metadata"]["scan_session"] = {
                "session_id": session_id,
                "source": "usb",
                "input_sha256": input_sha256,
            }
            document = MapDocument.model_validate(value)
            document.encoded()
        except MapSizeError:
            self._record_attempt(session_id, "usb", "failed", "scan_payload_too_large")
            raise ScanError("scan_payload_too_large") from None
        except ValueError:
            self._record_attempt(session_id, "usb", "failed", "invalid_reconstruction")
            raise ScanError("invalid_reconstruction") from None
        return self._stage(
            session_id,
            "usb",
            document,
            input_map=None,
            input_sha256=input_sha256,
            sample_count=len(cloud.observations),
            point_count=len(cloud.voxels),
        )

    @staticmethod
    def _require_geometry(item: ScanSource) -> None:
        if item.contribution != "geometry":
            raise ScanError("scan_contribution_mismatch")

    @staticmethod
    def _clear_transfer(
        connection: sqlite3.Connection,
        session_id: str,
        source: SourceKind,
        *,
        revoke: bool = False,
    ) -> None:
        connection.execute(
            "DELETE FROM transfer_chunks WHERE session_id=? AND source=?",
            (session_id, source),
        )
        if revoke:
            connection.execute(
                "DELETE FROM transfer_tokens WHERE session_id=? AND source=?",
                (session_id, source),
            )

    def _expire_transfers(self, connection: sqlite3.Connection) -> None:
        now = _now()
        connection.execute("DELETE FROM transfer_tokens WHERE expires_ms<=?", (now,))
        expired = connection.execute(
            "SELECT DISTINCT session_id, source FROM transfer_chunks "
            "WHERE data IS NOT NULL AND expires_ms<=?",
            (now,),
        ).fetchall()
        for session_id, source in expired:
            scan = self._read(connection, session_id)
            current = next(item for item in scan.sources if item.source == source)
            self._clear_transfer(connection, session_id, source)
            item = current.model_copy(
                update={
                    "transfer": TransferState(),
                    "capture_status": "failed",
                    "error": "scan_transfer_expired",
                }
            )
            self._save(connection, self._updated(scan, source=item))

    @staticmethod
    def _authorize_transfer(
        connection: sqlite3.Connection,
        session_id: str,
        source: SourceKind,
        token: str | None,
    ) -> None:
        if token is None:
            return
        # Legacy databases may not yet have any transfer table.
        table = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='transfer_tokens'"
        ).fetchone()
        if table is None:
            raise ScanError("scan_transfer_denied")
        row = connection.execute(
            "SELECT digest, expires_ms FROM transfer_tokens WHERE session_id=? AND source=?",
            (session_id, source),
        ).fetchone()
        if (
            row is None
            or row[1] <= _now()
            or not compare_digest(row[0], sha256(token.encode()).hexdigest())
        ):
            raise ScanError("scan_transfer_denied")

    @staticmethod
    def _transfer_view(scan: ScanSession, source: SourceKind) -> TransferView:
        item = next((item for item in scan.sources if item.source == source), None)
        if item is None:
            raise ScanError("source_not_selected")
        return TransferView(
            session_id=scan.session_id,
            source=source,
            session_status=scan.status,
            status=item.status,
            capture_status=item.capture_status,
            progress=item.progress,
            transfer=item.transfer,
            map=item.map,
            input_map=item.input_map,
            evidence=item.evidence,
        )

    def issue_token(
        self,
        session_id: str,
        source: SourceKind,
        *,
        reset: bool = False,
        require_empty: bool = False,
    ) -> TransferToken:
        self._validate_id(session_id)
        with self._connection(write=True) as connection:
            scan = self._read(connection, session_id)
            current = self._source(scan, source)
            if "chunk_transfer" not in current.capabilities:
                raise ScanError("scan_contribution_mismatch")
            if require_empty:
                if scan.status != "open" or current.status in {"ready", "published"}:
                    raise ScanError("scan_not_open")
                if current.transfer.next_seq:
                    raise ScanError("scan_transfer_conflict")
            if reset:
                if source == "quest" and self._bundle_row(
                    connection, session_id=session_id
                ):
                    raise ScanError("scan_transfer_conflict")
                self._clear_transfer(connection, session_id, source)
                current = current.model_copy(
                    update={
                        "transfer": TransferState(),
                        "progress": None,
                        "capture_status": "waiting",
                        "error": None,
                    }
                )
                self._save(connection, self._updated(scan, source=current))
            secret = "smx2_" + token_urlsafe(32)
            expiration = _now() + TOKEN_TTL_MS
            connection.execute(
                "INSERT INTO transfer_tokens(session_id, source, digest, expires_ms) "
                "VALUES (?, ?, ?, ?) ON CONFLICT(session_id, source) DO UPDATE "
                "SET digest=excluded.digest, expires_ms=excluded.expires_ms",
                (session_id, source, sha256(secret.encode()).hexdigest(), expiration),
            )
            return TransferToken(token=secret, expires_ms=expiration)

    def transfer_view(
        self,
        session_id: str,
        source: SourceKind,
        token: str | None,
    ) -> TransferView:
        self._validate_id(session_id)
        if not self.path.exists():
            raise ScanError(
                "scan_transfer_denied" if token is not None else "scan_not_found"
            )
        with self._connection(write=False) as connection:
            self._authorize_transfer(connection, session_id, source, token)
            view = self._transfer_view(self._read(connection, session_id), source)
            expiry = view.transfer.expires_ms
            if expiry is not None and expiry <= _now():
                return view.model_copy(
                    update={
                        "transfer": TransferState(),
                        "capture_status": "failed",
                    }
                )
            return view

    def update_progress(
        self,
        session_id: str,
        source: SourceKind,
        progress: ScanProgress,
        token: str | None,
    ) -> TransferView:
        self._validate_id(session_id)
        with self._connection(write=True) as connection:
            self._authorize_transfer(connection, session_id, source, token)
            scan = self._read(connection, session_id)
            current = self._source(scan, source)
            if source == "quest":
                bundle = self._bundle_row(connection, session_id=session_id)
                if bundle is not None and bundle[5]:
                    return self._transfer_view(scan, source)
            previous = current.progress
            if previous is not None and previous.seq == progress.seq:
                if (
                    previous.model_dump(exclude={"received_ms"})
                    != progress.model_dump()
                ):
                    raise ScanError("scan_transfer_conflict")
                return self._transfer_view(scan, source)
            if progress.seq != (0 if previous is None else previous.seq + 1):
                raise ScanError("scan_transfer_conflict")
            item = current.model_copy(
                update={
                    "capture_status": progress.status,
                    "progress": ReceivedProgress(
                        **progress.model_dump(),
                        received_ms=_now(),
                    ),
                }
            )
            scan = self._updated(scan, source=item)
            self._save(connection, scan)
            return self._transfer_view(scan, source)

    def upload_chunk(
        self,
        session_id: str,
        source: SourceKind,
        seq: int,
        digest: str,
        data: bytes,
        token: str | None,
    ) -> TransferView:
        self._validate_id(session_id)
        if not 0 <= seq < MAX_CHUNKS or not data:
            raise ScanError("invalid_scan")
        if len(data) > MAX_CHUNK_BYTES:
            raise ScanError("scan_payload_too_large")
        if sha256(data).hexdigest() != digest:
            raise ScanError("scan_hash_mismatch")
        with self._connection(write=True) as connection:
            self._authorize_transfer(connection, session_id, source, token)
            scan = self._read(connection, session_id)
            current = self._source(scan, source)
            if source == "quest" and self._bundle_row(
                connection, session_id=session_id
            ):
                raise ScanError("scan_transfer_conflict")
            if "chunk_transfer" not in current.capabilities:
                raise ScanError("scan_contribution_mismatch")
            state = current.transfer
            if seq < state.next_seq:
                row = connection.execute(
                    "SELECT digest FROM transfer_chunks WHERE session_id=? AND source=? AND seq=?",
                    (session_id, source, seq),
                ).fetchone()
                if row is not None and row[0] == digest:
                    return self._transfer_view(scan, source)
                raise ScanError("scan_transfer_conflict")
            if seq != state.next_seq or state.committed_sha256 is not None:
                raise ScanError("scan_transfer_conflict")
            total = state.received_bytes + len(data)
            limit = (
                MAX_MAP_BYTES
                if current.contribution == "geometry"
                else MAX_EVIDENCE_BYTES
            )
            if total > limit:
                raise ScanError("scan_payload_too_large")
            expiration = _now() + TRANSFER_TTL_MS
            connection.execute(
                "INSERT INTO transfer_chunks(session_id,source,seq,digest,data,expires_ms) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (session_id, source, seq, digest, data, expiration),
            )
            # Renew the entire staged input's idle TTL on each new chunk.
            connection.execute(
                "UPDATE transfer_chunks SET expires_ms=? WHERE session_id=? AND source=?",
                (expiration, session_id, source),
            )
            item = current.model_copy(
                update={
                    "transfer": TransferState(
                        next_seq=seq + 1,
                        received_bytes=total,
                        expires_ms=expiration,
                    ),
                    "capture_status": "transferring",
                }
            )
            scan = self._updated(scan, source=item)
            self._save(connection, scan)
            return self._transfer_view(scan, source)

    def commit_transfer(
        self,
        session_id: str,
        source: SourceKind,
        request: TransferCommit,
        token: str | None,
    ) -> TransferView:
        self._validate_id(session_id)
        with self._connection(write=True) as connection:
            self._authorize_transfer(connection, session_id, source, token)
            scan = self._read(connection, session_id)
            if source == "quest" and self._bundle_row(
                connection, session_id=session_id
            ):
                raise ScanError("scan_transfer_conflict")
            view = self._transfer_view(scan, source)
            state = view.transfer
            if state.committed_sha256 is not None:
                if (
                    state.committed_sha256 != request.sha256
                    or state.chunk_count != request.chunk_count
                    or state.format != request.format
                ):
                    raise ScanError("scan_transfer_conflict")
                return view
            current = self._source(scan, source)
            expected = "map" if current.contribution == "geometry" else "evidence"
            if (
                expected != request.format
                or "chunk_transfer" not in current.capabilities
            ):
                raise ScanError("scan_contribution_mismatch")
            if state.next_seq != request.chunk_count:
                raise ScanError("scan_transfer_conflict")
            rows = connection.execute(
                "SELECT seq,digest,data FROM transfer_chunks "
                "WHERE session_id=? AND source=? ORDER BY seq",
                (session_id, source),
            ).fetchall()
            if len(rows) != request.chunk_count or any(
                data is None or seq != index or digest != sha256(data).hexdigest()
                for index, (seq, digest, data) in enumerate(rows)
            ):
                raise ScanError("scan_storage_corrupt")
            raw = b"".join(row[2] for row in rows)
            if len(raw) != state.received_bytes:
                raise ScanError("scan_storage_corrupt")
            if sha256(raw).hexdigest() != request.sha256:
                raise ScanError("scan_hash_mismatch")
            committed = state.model_copy(
                update={
                    "expires_ms": None,
                    "committed_sha256": request.sha256,
                    "chunk_count": request.chunk_count,
                    "format": request.format,
                }
            )
            if request.format == "map":
                try:
                    document, original = _pending_map(decode_map(raw), scan, source)
                    scan = self._stage_locked(
                        connection,
                        scan,
                        current,
                        document,
                        input_map=original,
                        input_sha256=original.sha256,
                        transfer=committed,
                    )
                except MapSizeError:
                    raise ScanError("scan_payload_too_large") from None
                except ValueError:
                    raise ScanError("invalid_scan_map") from None
            else:
                try:
                    evidence = EvidenceManifest.model_validate_json(raw)
                    if source == "usb" and not any(
                        record.kind in {"rgb", "ir"} for record in evidence.observations
                    ):
                        raise ValueError("image_observation_required")
                except ValueError:
                    raise ScanError("invalid_scan_evidence") from None
                item = current.model_copy(
                    update={
                        "status": "ready",
                        "capture_status": "ready",
                        "error": None,
                        "input_sha256": request.sha256,
                        "transfer": committed,
                        "sample_count": len(evidence.observations),
                        "evidence": ReceivedEvidence(
                            **evidence.model_dump(),
                            sha256=request.sha256,
                            received_ms=_now(),
                        ),
                    }
                )
                scan = self._updated(scan, source=item)
                self._save(connection, scan)
            # Retain hashes for idempotent chunk retry, never raw transfer data.
            connection.execute(
                "UPDATE transfer_chunks SET data=NULL WHERE session_id=? AND source=?",
                (session_id, source),
            )
            return self._transfer_view(scan, source)

    def preview(self, session_id: str, source: SourceKind) -> MapDocument:
        self._validate_id(session_id)
        if not self.path.exists():
            raise ScanError("scan_not_found")
        with self._connection(write=False) as connection:
            connection.execute("BEGIN")
            scan = self._read(connection, session_id)
            view = self._transfer_view(scan, source)
            row = connection.execute(
                "SELECT document FROM artifacts WHERE session_id=? AND source=?",
                (session_id, source),
            ).fetchone()
            if row is None:
                raise ScanError("scan_preview_not_found")
            try:
                document = decode_map(row[0])
                if document.status != "pending" or _reference(document) != view.map:
                    raise ValueError("invalid_staged_map")
            except ValueError:
                raise ScanError("scan_storage_corrupt") from None
            return document

    def finish(self, session_id: str, catalog: MapCatalog) -> ScanSession:
        self._validate_id(session_id)
        # Freeze the exact ready artifacts before any catalogue publication.
        with self._connection(write=True) as connection:
            scan = self._read(connection, session_id)
            if scan.status == "finished":
                return scan
            if scan.status == "open":
                bundle = self._bundle_row(connection, session_id=session_id)
                if (
                    scan.scan_profile == "quest_comprehensive" or bundle is not None
                ) and (bundle is None or not bundle[5]):
                    raise ScanError("scan_not_ready")
                if any(
                    item.status != "ready"
                    or (
                        item.transfer.next_seq
                        and item.transfer.committed_sha256 is None
                    )
                    for item in scan.sources
                ):
                    raise ScanError("scan_not_ready")
                # Reject an existing conflicting catalogue revision before
                # entering the non-cancellable publication phase.
                for item in scan.sources:
                    if item.contribution == "observation":
                        if item.evidence is None:
                            raise ScanError("scan_storage_corrupt")
                        continue
                    if item.map is None:
                        raise ScanError("scan_storage_corrupt")
                    try:
                        existing = catalog.get(item.map.map_id, item.map.revision)
                    except CatalogError as exc:
                        if str(exc) != "map_not_found":
                            raise ScanError(str(exc)) from None
                    else:
                        if existing.reference() != item.map:
                            raise ScanError("map_revision_conflict")
                scan = self._updated(scan, status="finalizing")
                self._save(connection, scan)
            elif scan.status != "finalizing":
                raise ScanError("scan_not_open")
        # A concurrent finish is serialized at the SQLite boundary. One
        # catalogue import at a time; each completed source is checkpointed.
        for source in [item.source for item in scan.sources]:
            publication_error = None
            with self._connection(write=True) as connection:
                scan = self._read(connection, session_id)
                if scan.status == "finished":
                    return scan
                if scan.status != "finalizing":
                    raise ScanError("scan_not_open")
                item = next(item for item in scan.sources if item.source == source)
                if item.status == "published":
                    continue
                if item.contribution == "observation":
                    if item.evidence is None:
                        raise ScanError("scan_storage_corrupt")
                    item = item.model_copy(
                        update={"status": "published", "error": None}
                    )
                    self._save(connection, self._updated(scan, source=item))
                    continue
                row = connection.execute(
                    "SELECT document FROM artifacts WHERE session_id=? AND source=?",
                    (session_id, source),
                ).fetchone()
                if row is None or item.map is None:
                    raise ScanError("scan_storage_corrupt")
                try:
                    document = decode_map(row[0])
                    if _reference(document) != item.map or document.status != "pending":
                        raise ValueError("incorrect_staged_map")
                except ValueError:
                    raise ScanError("scan_storage_corrupt") from None
                try:
                    record = catalog.import_map(document)
                    if record.reference() != item.map:
                        raise CatalogError("map_revision_conflict")
                except CatalogError as exc:
                    publication_error = str(exc)
                except OSError:
                    publication_error = "scan_storage_unavailable"
                if publication_error:
                    item = item.model_copy(update={"error": publication_error})
                else:
                    item = item.model_copy(
                        update={"status": "published", "error": None}
                    )
                    connection.execute(
                        "DELETE FROM artifacts WHERE session_id=? AND source=?",
                        (session_id, source),
                    )
                scan = self._updated(scan, source=item)
                self._save(connection, scan)
            if publication_error:
                raise ScanError(publication_error)
        with self._connection(write=True) as connection:
            scan = self._read(connection, session_id)
            if scan.status == "finished":
                return scan
            if scan.status != "finalizing":
                raise ScanError("scan_not_open")
            scan = self._updated(scan, status="finished")
            self._save(connection, scan)
            connection.execute(
                "DELETE FROM transfer_chunks WHERE session_id=?", (session_id,)
            )
            return scan

    def cancel(self, session_id: str) -> ScanSession:
        self._validate_id(session_id)
        with self._connection(write=True) as connection:
            scan = self._read(connection, session_id)
            if scan.status == "cancelled":
                return scan
            blocked = scan.status == "finalizing" and any(
                item.error == "map_revision_conflict" for item in scan.sources
            )
            if scan.status != "open" and not blocked:
                raise ScanError("scan_not_open")
            # Preserve published references and the input audit trail. Discard
            # only the unpublished candidates that can no longer be fetched.
            items = [
                item
                if item.status == "published"
                else item.model_copy(
                    update={
                        "map": None,
                        "transfer": item.transfer
                        if item.transfer.committed_sha256
                        else TransferState(),
                    }
                )
                for item in scan.sources
            ]
            scan = self._updated(scan, status="cancelled", sources=items)
            self._save(connection, scan)
            connection.execute(
                "DELETE FROM artifacts WHERE session_id=?", (session_id,)
            )
            connection.execute(
                "DELETE FROM transfer_chunks WHERE session_id=?", (session_id,)
            )
            connection.execute(
                "DELETE FROM transfer_tokens WHERE session_id=?", (session_id,)
            )
            connection.execute(
                "DELETE FROM capture_bundles WHERE session_id=? AND committed=0",
                (session_id,),
            )
            return scan
