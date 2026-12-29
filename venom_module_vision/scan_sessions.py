"""Persistent operator scan sessions and staged pending maps."""

import sqlite3
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager
from hashlib import sha256
from pathlib import Path
from typing import Annotated, BinaryIO, Literal
from uuid import uuid4

from pydantic import Field, TypeAdapter, model_validator

from .map_catalog import CatalogError, MapCatalog, MapRef
from .reconstruction import export_map, read_reconstruction
from .sources import Contract
from .spatial_map import (
    Digest,
    MapDocument,
    MapSizeError,
    decode_map,
)

MAX_RECONSTRUCTION_BYTES = 128 * 1024 * 1024
MAX_OPEN_SESSIONS = 8
MAX_SESSIONS = 1024
ScanId = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")]
SourceKind = Literal["h40", "quest", "usb"]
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

    @model_validator(mode="after")
    def unique_sources(self):
        if len(set(self.sources)) != len(self.sources):
            raise ValueError("duplicate_scan_source")
        return self


class CaptureRequest(Contract):
    source: SourceKind


class ScanSource(Contract):
    source: SourceKind
    input_kind: Literal["map", "reconstruction"]
    capture_available: Literal[False] = False
    status: SourceState = "waiting"
    error: str | None = None
    map: MapRef | None = None
    input_map: MapRef | None = None
    input_sha256: Digest | None = None
    layer_count: int | None = None
    sample_count: int | None = None
    point_count: int | None = None


class ScanSession(Contract):
    schema_version: Literal[1] = 1
    session_id: ScanId
    label: _label
    status: SessionState = "open"
    created_ms: int = Field(ge=0)
    updated_ms: int = Field(ge=0)
    sources: list[ScanSource]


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
    original = _reference(document)
    value = document.model_dump(mode="json")
    value.update(
        map_id=_map_id(scan.session_id, source),
        revision="r1",
        previous_revision=None,
        created_ms=scan.created_ms,
        status="pending",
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
                connection.execute("BEGIN IMMEDIATE")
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
                created_ms=now,
                updated_ms=now,
                sources=[
                    ScanSource(
                        source=source,
                        input_kind="reconstruction" if source == "usb" else "map",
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
        encoded = document.encoded()
        reference = _reference(document)
        with self._connection(write=True) as connection:
            scan = self._read(connection, session_id)
            current = self._source(scan, source)
            item = current.model_copy(
                update={
                    "status": "ready",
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
                    (session_id, source, encoded),
                )
            scan = self._updated(scan, source=item)
            self._save(connection, scan)
            return scan

    def upload_map(
        self, session_id: str, source: SourceKind, raw: bytes
    ) -> ScanSession:
        scan = self.get(session_id)
        self._source(scan, source)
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
        self._source(scan, "usb")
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

    def finish(self, session_id: str, catalog: MapCatalog) -> ScanSession:
        self._validate_id(session_id)
        # Freeze the exact ready artifacts before any catalogue publication.
        with self._connection(write=True) as connection:
            scan = self._read(connection, session_id)
            if scan.status == "finished":
                return scan
            if scan.status == "open":
                if any(item.status != "ready" for item in scan.sources):
                    raise ScanError("scan_not_ready")
                # Reject an existing conflicting catalogue revision before
                # entering the non-cancellable publication phase.
                for item in scan.sources:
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
                else item.model_copy(update={"map": None})
                for item in scan.sources
            ]
            scan = self._updated(scan, status="cancelled", sources=items)
            self._save(connection, scan)
            connection.execute(
                "DELETE FROM artifacts WHERE session_id=?", (session_id,)
            )
            return scan
