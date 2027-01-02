"""Local, immutable map revisions and an explicitly switched active pointer."""

import logging
import os
from collections.abc import Iterator
from pathlib import Path
from tempfile import NamedTemporaryFile

from pydantic import TypeAdapter, ValidationError

from .sources import Contract
from .spatial_map import (
    MAX_MAP_BYTES,
    Digest,
    Identifier,
    MapDocument,
    canonical_json,
    decode_map,
)

_logger = logging.getLogger(__name__)
_id = TypeAdapter(Identifier)
_MAX_ENVELOPE_BYTES = MAX_MAP_BYTES + 128


class CatalogError(ValueError):
    """Stable error code, with no supplied values or paths in the message."""


class MapRef(Contract):
    map_id: Identifier
    revision: Identifier
    sha256: Digest


class MapRecord(Contract):
    sha256: Digest
    document: MapDocument

    def reference(self) -> MapRef:
        return MapRef(
            map_id=self.document.map_id,
            revision=self.document.revision,
            sha256=self.sha256,
        )

    def summary(self) -> dict:
        return {
            **self.reference().model_dump(),
            "created_ms": self.document.created_ms,
            "status": self.document.status,
            "previous_revision": self.document.previous_revision,
            "building": self.document.building,
            "level": self.document.level,
            "room": self.document.room,
            "frame": self.document.frame.model_dump(mode="json"),
            "layer_count": len(self.document.layers),
            "layer_summaries": [
                {
                    "layer_id": layer.layer_id,
                    "kind": layer.kind,
                    "semantic": layer.semantic,
                    "source_id": layer.source_id,
                    "source_revision": layer.source_revision,
                    "status": layer.status,
                }
                for layer in self.document.layers
            ],
            "sources": [
                {
                    "source_id": source.source_id,
                    "producer": source.metadata.get("producer"),
                    "captured_ms": source.captured_ms,
                }
                for source in self.document.sources
            ],
        }


def _read(path: Path, size: int) -> bytes:
    try:
        with path.open("rb") as stream:
            data = stream.read(size + 1)
    except FileNotFoundError:
        raise CatalogError("map_not_found") from None
    if len(data) > size:
        raise CatalogError("map_storage_corrupt")
    return data


def _write(path: Path, data: bytes, *, replace: bool) -> None:
    """Publish a complete file at once, with exclusive creation for revisions."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile("wb", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        if replace:
            temporary.replace(path)
            temporary = None
        else:
            # A hard link is atomic and never replaces an existing version.
            os.link(temporary, path)
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                # The publication may already be committed. A failed cleanup
                # must neither reverse its result nor conceal a write error.
                _logger.warning("Map catalogue temporary file cleanup failed")


class MapCatalog:
    def __init__(self, root: Path):
        self.root = root.resolve()

    def _version(self, map_id: str, revision: str) -> Path:
        try:
            _id.validate_python(map_id, strict=True)
            _id.validate_python(revision, strict=True)
        except ValidationError:
            raise CatalogError("invalid_map_reference") from None
        path = self.root / "versions" / map_id / f"{revision}.json"
        if not path.resolve().is_relative_to(self.root):
            raise CatalogError("invalid_map_reference")
        return path

    def get(self, map_id: str, revision: str) -> MapRecord:
        data = _read(self._version(map_id, revision), _MAX_ENVELOPE_BYTES)
        try:
            record = MapRecord.model_validate_json(data)
            document = record.document
            if (
                document.map_id != map_id
                or document.revision != revision
                or document.digest() != record.sha256
            ):
                raise ValueError("invalid_digest")
        except ValueError:
            raise CatalogError("map_storage_corrupt") from None
        return record

    def import_map(self, document: MapDocument) -> MapRecord:
        # Revalidate in case mutable containers in a programmatically built
        # model were modified after construction.
        document = decode_map(document.encoded())
        path = self._version(document.map_id, document.revision)
        if document.previous_revision is not None:
            try:
                self.get(document.map_id, document.previous_revision)
            except CatalogError as exc:
                if str(exc) != "map_not_found":
                    raise
                raise CatalogError("previous_revision_not_found") from None
        record = MapRecord(sha256=document.digest(), document=document)
        data = canonical_json(record.model_dump(mode="json"))
        try:
            _write(path, data, replace=False)
        except FileExistsError:
            # Competing imports cannot overwrite an accepted document.
            existing = self.get(document.map_id, document.revision)
            if not existing.document.same_revision(document):
                raise CatalogError("map_revision_conflict") from None
            return existing
        return record

    def records(self) -> Iterator[MapRecord]:
        versions = self.root / "versions"
        for path in sorted(versions.glob("*/*.json")):
            yield self.get(path.parent.name, path.stem)

    def summaries(self) -> list[dict]:
        return [record.summary() for record in self.records()]

    def _active_path(self) -> Path:
        path = self.root / "active.json"
        if not path.resolve().is_relative_to(self.root):
            raise CatalogError("invalid_map_reference")
        return path

    def active(self) -> MapRecord | None:
        try:
            data = _read(self._active_path(), 4096)
        except CatalogError as exc:
            if str(exc) == "map_not_found":
                return None
            raise
        try:
            reference = MapRef.model_validate_json(data)
            record = self.get(reference.map_id, reference.revision)
            if record.reference() != reference or record.document.status != "validated":
                raise ValueError("invalid_digest")
        except ValueError:
            raise CatalogError("map_storage_corrupt") from None
        return record

    def activate(self, map_id: str, revision: str) -> MapRecord:
        record = self.get(map_id, revision)
        if record.document.status != "validated":
            raise CatalogError("map_not_validated")
        _write(
            self._active_path(),
            canonical_json(record.reference().model_dump(mode="json")),
            replace=True,
        )
        return record
