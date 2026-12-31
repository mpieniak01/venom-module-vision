"""Persistent operator scan sessions and staged pending maps."""

import sqlite3
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager
from hashlib import sha256
from pathlib import Path
from secrets import compare_digest, token_urlsafe
from typing import Annotated, BinaryIO, Literal
from uuid import uuid4

from pydantic import Field, TypeAdapter, model_validator

from .map_catalog import CatalogError, MapCatalog, MapRef
from .reconstruction import export_map, read_reconstruction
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
MAX_SESSIONS = 1024
ScanId = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")]
SourceState = Literal["waiting", "unavailable", "failed", "ready", "published"]
SessionState = Literal["open", "finalizing", "finished", "cancelled"]
_label = Annotated[str, Field(min_length=1, max_length=128, pattern=r"\S")]
_id = TypeAdapter(ScanId)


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
    contributions: dict[SourceKind, Contribution] = Field(default_factory=dict)

    @model_validator(mode="after")
    def unique_sources(self):
        if len(set(self.sources)) != len(self.sources):
            raise ValueError("duplicate_scan_source")
        if set(self.contributions) - set(self.sources):
            raise ValueError("unselected_contribution_source")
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


class ScanSession(Contract):
    schema_version: Literal[1] = 1
    session_id: ScanId
    label: _label
    building_id: Identifier | None = None
    level_id: Identifier | None = None
    room_id: Identifier | None = None
    scan_kind: Literal["scene", "object", "observation"] = "scene"
    status: SessionState = "open"
    created_ms: int = Field(ge=0)
    updated_ms: int = Field(ge=0)
    sources: list[ScanSource]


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
            return self._read(connection, session_id)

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
                    or any(
                        item.contribution != request.contribution(item.source)
                        for item in existing.sources
                    )
                ):
                    raise ScanError("scan_conflict")
                return existing
            sessions = self._list(connection)
            if (
                len(sessions) >= MAX_SESSIONS
                or sum(scan.status in {"open", "finalizing"} for scan in sessions)
                >= MAX_OPEN_SESSIONS
            ):
                raise ScanError("scan_capacity")
            now = _now()
            scan = ScanSession(
                session_id=session_id,
                label=request.label,
                building_id=request.building_id,
                level_id=request.level_id,
                room_id=request.room_id,
                scan_kind=request.scan_kind,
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
            return scan
