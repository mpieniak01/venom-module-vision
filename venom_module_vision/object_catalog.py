"""Durable revisioned operator catalogue, independent of live detections."""

import os
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from hashlib import sha256
from pathlib import Path
from time import time_ns
from uuid import uuid4

from pydantic import TypeAdapter, ValidationError

from .map_catalog import MapCatalog, MapRef
from .object_annotations import annotation_on_layer
from .object_contracts import (
    Change,
    CreateObject,
    DecideProposal,
    HistoryEvent,
    ImportProposals,
    MergeObject,
    MeshGeometry,
    Mutation,
    ObjectFields,
    ObjectId,
    ObjectRecord,
    PatchObject,
    Placement,
    PlacementInput,
    PolygonGeometry,
    Proposal,
    RevertObject,
    SetPlacement,
    SplitObject,
)
from .object_taxonomy import CATEGORY_IDS, resolve_label
from .room_map_bindings import BindingReadError, read_bindings
from .shared_space import SharedSpaceCatalog
from .sources import Contract
from .spatial_map import (
    Digest,
    GridLayer,
    Identifier,
    MapDocument,
    MeshLayer,
    PointsLayer,
    PolygonLayer,
    canonical_json,
)

_SCHEMA_VERSION = 1
_SCHEMA = (
    """CREATE TABLE objects (
        id TEXT PRIMARY KEY, category_id TEXT NOT NULL, building_id TEXT,
        level_id TEXT, room_id TEXT, map_id TEXT, state TEXT NOT NULL,
        display_id TEXT UNIQUE NOT NULL, record TEXT NOT NULL)""",
    "CREATE INDEX object_scope ON objects(building_id, level_id, room_id, id)",
    "CREATE INDEX object_category ON objects(category_id, id)",
    "CREATE INDEX object_map ON objects(map_id, id)",
    """CREATE TABLE history (
        object_id TEXT NOT NULL REFERENCES objects(id), revision INTEGER NOT NULL,
        event TEXT NOT NULL, PRIMARY KEY(object_id, revision))""",
    """CREATE TABLE placements (
        object_id TEXT NOT NULL REFERENCES objects(id), revision INTEGER NOT NULL,
        record TEXT NOT NULL, PRIMARY KEY(object_id, revision))""",
    """CREATE TABLE mutations (
        key TEXT PRIMARY KEY, request_sha256 TEXT NOT NULL, result TEXT NOT NULL)""",
    """CREATE TABLE proposals (
        id TEXT PRIMARY KEY, map_id TEXT NOT NULL, record TEXT NOT NULL)""",
    "CREATE INDEX proposal_map ON proposals(map_id, id)",
)
_id = TypeAdapter(Identifier)
_object_id = TypeAdapter(ObjectId)
_digest = TypeAdapter(Digest)


class ObjectError(ValueError):
    """Stable public code, without any user-supplied values or private paths."""


def _validate(adapter, value):
    try:
        return adapter.validate_python(value, strict=True)
    except ValidationError:
        raise ObjectError("invalid_object_request") from None


def _now():
    return time_ns() // 1_000_000


def _decode(model, data):
    try:
        return model.model_validate_json(data)
    except ValueError:
        raise ObjectError("object_storage_corrupt") from None


def _copy(model, item, **updates):
    return model.model_validate({**item.model_dump(), **updates})


def _window(rows, model, key, limit, field):
    values = [_decode(model, row[0]) for row in rows[:limit]]
    return {
        field: values,
        "next_cursor": str(getattr(values[-1], key)) if len(rows) > limit else None,
    }


def _limit(limit):
    if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 100:
        raise ObjectError("invalid_object_request")
    return limit


class ObjectCatalog:
    def __init__(self, path: Path, maps: MapCatalog, bindings_path: Path | None = None):
        self.path = path
        self.maps = maps
        self.bindings_path = bindings_path

    @contextmanager
    def _connection(
        self, *, write: bool, timeout: float = 30
    ) -> Iterator[sqlite3.Connection]:
        if write:
            self.path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
            # Create with private permissions before SQLite writes any data.
            fd = os.open(self.path, os.O_CREAT | os.O_WRONLY, 0o600)
            os.close(fd)
            connection = sqlite3.connect(self.path, timeout=timeout)
        elif self.path.exists():
            connection = sqlite3.connect(
                self.path.resolve().as_uri() + "?mode=ro", uri=True, timeout=timeout
            )
        else:
            connection = sqlite3.connect(":memory:")
        with closing(connection), connection:
            connection.execute("PRAGMA foreign_keys=ON")
            if write:
                connection.execute("PRAGMA secure_delete=ON")
                connection.execute("BEGIN IMMEDIATE")
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            if version == 0:
                if not write and self.path.exists():
                    raise ObjectError("object_storage_unavailable")
                for statement in _SCHEMA:
                    connection.execute(statement)
                connection.execute("PRAGMA user_version=1")
                if write:
                    connection.commit()
                    connection.execute("BEGIN IMMEDIATE")
            elif version != _SCHEMA_VERSION:
                raise ObjectError("object_storage_version_unsupported")
            yield connection

    @staticmethod
    def _get(connection, object_id) -> ObjectRecord:
        row = connection.execute(
            "SELECT record FROM objects WHERE id=?", (object_id,)
        ).fetchone()
        if row is None:
            raise ObjectError("object_not_found")
        record = _decode(ObjectRecord, row[0])
        if record.object_id != object_id:
            raise ObjectError("object_storage_corrupt")
        return record

    @staticmethod
    def _event(connection, object_id, revision) -> HistoryEvent:
        row = connection.execute(
            "SELECT event FROM history WHERE object_id=? AND revision=?",
            (object_id, revision),
        ).fetchone()
        if row is None:
            raise ObjectError("object_revision_not_found")
        event = _decode(HistoryEvent, row[0])
        if (
            event.object.object_id != object_id
            or event.revision != revision
            or event.object.revision != revision
        ):
            raise ObjectError("object_storage_corrupt")
        return event

    def get(self, object_id: str) -> ObjectRecord:
        _validate(_object_id, object_id)
        with self._connection(write=False) as connection:
            return self._get(connection, object_id)

    def get_revision(self, object_id: str, revision: int) -> ObjectRecord:
        _validate(_object_id, object_id)
        with self._connection(write=False) as connection:
            return self._event(connection, object_id, revision).object

    def get_many(self, object_ids: list[str]) -> list[ObjectRecord]:
        if len(object_ids) > 512:
            raise ObjectError("invalid_object_request")
        for object_id in object_ids:
            _validate(_object_id, object_id)
        # Live presentation is best-effort while a catalogue writer owns SQLite.
        with self._connection(write=False, timeout=0) as connection:
            return [self._get(connection, object_id) for object_id in object_ids]

    def list(
        self,
        *,
        category_id=None,
        map_id=None,
        building_id=None,
        level_id=None,
        room_id=None,
        state=None,
        cursor=None,
        limit=50,
    ):
        limit = _limit(limit)
        params = {
            "category_id": category_id,
            "map_id": map_id,
            "building_id": building_id,
            "level_id": level_id,
            "room_id": room_id,
            "state": state,
        }
        terms = []
        values = []
        for field, value in params.items():
            if value is not None:
                _validate(_id, value)
                if field == "state" and value not in ("active", "archived", "merged"):
                    raise ObjectError("invalid_object_request")
                terms.append(f"{field}=?")
                values.append(value)
        if cursor is not None:
            terms.append("id>?")
            values.append(_validate(_object_id, cursor))
        where = " WHERE " + " AND ".join(terms) if terms else ""
        with self._connection(write=False) as connection:
            rows = connection.execute(
                f"SELECT record FROM objects{where} ORDER BY id LIMIT ?",
                (*values, limit + 1),
            ).fetchall()
            return _window(rows, ObjectRecord, "object_id", limit, "objects")

    def room_refs(self, building_id, level_id, room_id):
        """Bounded room summary and revision of its complete active object set."""
        scope = tuple(_validate(_id, item) for item in (building_id, level_id, room_id))
        references = []
        revision = sha256()
        count = 0
        with self._connection(write=False) as connection:
            rows = connection.execute(
                "SELECT record FROM objects WHERE building_id=? AND level_id=? AND room_id=? AND state='active' ORDER BY id",
                scope,
            )
            for (record_json,) in rows:
                data = record_json.encode("utf-8")
                revision.update(len(data).to_bytes(8, "big"))
                revision.update(data)
                count += 1
                if len(references) == 100:
                    continue
                record = _decode(ObjectRecord, record_json)
                if (
                    record.building_id,
                    record.level_id,
                    record.room_id,
                ) != scope or record.state != "active":
                    raise ObjectError("object_storage_corrupt")
                placement = record.current_placement
                references.append(
                    {
                        "object_id": record.object_id,
                        "revision": record.revision,
                        "display_name": record.display_name,
                        "category_id": record.category_id,
                        "placement": {
                            "map": placement.map.model_dump(mode="json"),
                            "frame_id": placement.frame_id,
                            "placement_id": placement.placement_id,
                            "status": placement.status,
                        }
                        if placement
                        else None,
                    }
                )
        return {
            "status": "available",
            "revision": revision.hexdigest(),
            "count": count,
            "objects": references,
            "truncated": count > len(references),
        }

    def history(self, object_id, *, cursor=None, limit=50):
        return self._timeline(
            object_id,
            cursor,
            limit,
            "history",
            "event",
            HistoryEvent,
            "events",
            "revision",
        )

    def placements(self, object_id, *, cursor=None, limit=50):
        return self._timeline(
            object_id,
            cursor,
            limit,
            "placements",
            "record",
            Placement,
            "placements",
            "object_revision",
        )

    def _timeline(self, object_id, cursor, limit, table, column, model, field, key):
        _validate(_object_id, object_id)
        limit = _limit(limit)
        if cursor is not None and (
            not cursor.isascii()
            or not cursor.isdecimal()
            or len(cursor) > 16
            or int(cursor) > 2**53 - 1
        ):
            raise ObjectError("invalid_object_request")
        with self._connection(write=False) as connection:
            self._get(connection, object_id)
            rows = connection.execute(
                f"SELECT {column} FROM {table} WHERE object_id=? AND revision>? ORDER BY revision LIMIT ?",
                (object_id, int(cursor or 0), limit + 1),
            ).fetchall()
            return _window(rows, model, key, limit, field)

    @staticmethod
    def _save(
        connection,
        record: ObjectRecord,
        action,
        reason,
        *,
        placement_changed=False,
        related_object_id=None,
    ):
        placement = record.current_placement
        connection.execute(
            """INSERT INTO objects(id,category_id,building_id,level_id,room_id,map_id,state,display_id,record)
            VALUES(?,?,?,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET
            category_id=excluded.category_id,building_id=excluded.building_id,level_id=excluded.level_id,
            room_id=excluded.room_id,map_id=excluded.map_id,state=excluded.state,record=excluded.record""",
            (
                record.object_id,
                record.category_id,
                record.building_id,
                record.level_id,
                record.room_id,
                placement.map.map_id if placement else None,
                record.state,
                record.display_id,
                record.model_dump_json(),
            ),
        )
        event = HistoryEvent(
            revision=record.revision,
            action=action,
            created_ms=record.updated_ms,
            reason=reason,
            related_object_id=related_object_id,
            object=record,
        )
        connection.execute(
            "INSERT INTO history VALUES(?,?,?)",
            (record.object_id, record.revision, event.model_dump_json()),
        )
        if placement_changed and placement is not None:
            connection.execute(
                "INSERT INTO placements VALUES(?,?,?)",
                (record.object_id, record.revision, placement.model_dump_json()),
            )
        return record

    def _mutate(self, operation: str, item: Mutation, action: Callable, model):
        digest = sha256(
            canonical_json(
                {
                    "operation": operation,
                    "request": item.model_dump(mode="json", exclude_unset=True),
                }
            )
        ).hexdigest()
        with self._connection(write=True) as connection:
            existing = connection.execute(
                "SELECT request_sha256,result FROM mutations WHERE key=?",
                (item.idempotency_key,),
            ).fetchone()
            if existing is not None:
                if existing[0] != digest:
                    raise ObjectError("object_idempotency_conflict")
                return _decode(model, existing[1])
            result = action(connection)
            connection.execute(
                "INSERT INTO mutations VALUES(?,?,?)",
                (item.idempotency_key, digest, result.model_dump_json()),
            )
            return result

    @staticmethod
    def _current(connection, object_id, change: Change, *, active=True):
        record = ObjectCatalog._get(connection, object_id)
        if record.revision != change.expected_revision:
            raise ObjectError("object_revision_conflict")
        if record.state == "merged" or (active and record.state != "active"):
            raise ObjectError("object_state_conflict")
        return record

    def _map(self, ref: MapRef) -> MapDocument:
        record = self.maps.get(ref.map_id, ref.revision)
        if record.reference() != ref:
            raise ObjectError("object_map_reference_mismatch")
        if record.document.status == "invalid":
            raise ObjectError("object_map_invalid")
        return record.document

    def _assigned_rooms(self, ref: MapRef):
        if self.bindings_path is None:
            return None
        try:
            bindings = read_bindings(self.bindings_path).bindings
        except (OSError, BindingReadError) as exc:
            raise ObjectError("object_storage_unavailable") from exc
        matching = [
            binding
            for binding in bindings
            if (binding.map.map_id, binding.map.revision) == (ref.map_id, ref.revision)
        ]
        if not matching:
            return None
        return {binding.room.key() for binding in matching if binding.map == ref}

    @staticmethod
    def _metadata_scope(document):
        return document.building, document.level, document.room

    @staticmethod
    def _object_scope(fields):
        return fields.building_id, fields.level_id, fields.room_id

    @staticmethod
    def _scope_matches(room, scope):
        return all(
            a is None or b is None or a == b for a, b in zip(room, scope, strict=True)
        )

    def _scope(self, document, fields, ref, *, historical=False):
        scope = self._object_scope(fields)
        metadata = self._metadata_scope(document)
        if historical and self._scope_matches(metadata, scope):
            return
        rooms = self._assigned_rooms(ref)
        if rooms is None:
            rooms = {metadata}
        if not any(self._scope_matches(room, scope) for room in rooms):
            raise ObjectError("object_scope_mismatch")

    def _placement(
        self,
        item: PlacementInput,
        record: ObjectRecord,
        *,
        document=None,
        validate_scope=True,
        historical_scope=False,
    ) -> Placement:
        if document is None:
            document = self._map(item.map)
        if validate_scope:
            self._scope(document, record, item.map, historical=historical_scope)
        if (item.frame_id, item.unit, item.axes) != (
            document.frame.id,
            document.frame.unit,
            document.frame.axes,
        ):
            raise ObjectError("object_frame_mismatch")
        if item.space:
            space = SharedSpaceCatalog(self.maps).space(
                item.space.space_id, item.space.revision
            )
            if space.sha256 != item.space.sha256 or not any(
                member.reference == item.map and member.frame_id == item.frame_id
                for member in space.record.members
            ):
                raise ObjectError("object_space_reference_mismatch")
            request = space.record.request
            if record.building_id not in (
                None,
                request.building_id,
            ) or record.level_id not in (None, request.level_id):
                raise ObjectError("object_scope_mismatch")
        self._validate_geometry(item, document)
        values = item.model_dump(include=set(PlacementInput.model_fields))
        return Placement(
            **values,
            placement_id=uuid4().hex,
            object_id=record.object_id,
            source_layer_id=(
                item.layer_id
                if isinstance(item, Proposal)
                else getattr(item, "source_layer_id", None)
            ),
            proposal_id=getattr(item, "proposal_id", None),
            object_revision=record.revision,
            created_ms=record.updated_ms,
            status="local" if item.unit == "cell" else "pending",
        )

    @staticmethod
    def _validate_geometry(item, document):
        geometry = item.geometry
        if isinstance(geometry, MeshGeometry) and not any(
            layer.layer_id == geometry.layer_id
            and isinstance(layer, MeshLayer)
            and layer.status != "invalid"
            for layer in document.layers
        ):
            raise ObjectError("object_layer_reference_invalid")
        if item.unit != "cell":
            return
        if document.frame.axes != ["column", "row", "plane_normal"]:
            if geometry.kind != "unknown":
                raise ObjectError("object_frame_mismatch")
            return
        grids = [
            layer
            for layer in document.layers
            if isinstance(layer, GridLayer)
            and layer.status != "invalid"
            and layer.origin is not None
            and layer.step is not None
        ]
        if not grids or geometry.kind == "unknown":
            return
        points = (
            geometry.vertices
            if isinstance(geometry, PolygonGeometry)
            else [geometry.point]
        )
        if not any(
            all(
                grid.origin[0] <= point[0] < grid.origin[0] + grid.width * grid.step
                and grid.origin[1]
                <= point[1]
                < grid.origin[1] + grid.height * grid.step
                for point in points
            )
            for grid in grids
        ):
            raise ObjectError("object_geometry_outside_grid")

    def _create(
        self, connection, fields, placement, action, reason, *, related_object_id=None
    ):
        object_id = uuid4().hex
        now = _now()
        values = fields.model_dump(include=set(ObjectFields.model_fields))
        record = ObjectRecord(
            **values,
            object_id=object_id,
            display_id=f"O-{object_id[:12]}",
            revision=1,
            created_ms=now,
            updated_ms=now,
        )
        if placement:
            record = _copy(
                ObjectRecord,
                record,
                current_placement=self._placement(placement, record).model_dump(),
            )
        return self._save(
            connection,
            record,
            action,
            reason,
            placement_changed=placement is not None,
            related_object_id=related_object_id,
        )

    def create(self, item: CreateObject):
        return self._mutate(
            "create",
            item,
            lambda connection: self._create(
                connection, item, item.initial_placement, "create", item.reason
            ),
            ObjectRecord,
        )

    def patch(self, object_id: str, item: PatchObject):
        _validate(_object_id, object_id)

        def action(connection):
            record = self._current(
                connection, object_id, item, active=item.placement is not None
            )
            values = item.model_dump(
                exclude_unset=True,
                exclude={"idempotency_key", "reason", "expected_revision", "placement"},
            )
            result = _copy(
                ObjectRecord,
                record,
                **values,
                revision=record.revision + 1,
                updated_ms=_now(),
            )
            if item.placement is not None:
                result = _copy(
                    ObjectRecord,
                    result,
                    current_placement=self._placement(
                        item.placement, result
                    ).model_dump(),
                )
            elif result.current_placement:
                self._placement(
                    result.current_placement,
                    result,
                    validate_scope=self._object_scope(record)
                    != self._object_scope(result),
                )
            return self._save(
                connection,
                result,
                "patch",
                item.reason,
                placement_changed=item.placement is not None,
            )

        return self._mutate(f"patch:{object_id}", item, action, ObjectRecord)

    def place(self, object_id: str, item: SetPlacement):
        _validate(_object_id, object_id)

        def action(connection):
            record = self._current(connection, object_id, item)
            record = _copy(
                ObjectRecord, record, revision=record.revision + 1, updated_ms=_now()
            )
            result = _copy(
                ObjectRecord,
                record,
                current_placement=self._placement(item, record).model_dump(),
            )
            return self._save(
                connection, result, "placement", item.reason, placement_changed=True
            )

        return self._mutate(f"place:{object_id}", item, action, ObjectRecord)

    def revert(self, object_id: str, item: RevertObject):
        _validate(_object_id, object_id)

        def action(connection):
            record = self._current(connection, object_id, item, active=False)
            snapshot = self._event(connection, object_id, item.target_revision).object
            if snapshot.state == "merged":
                raise ObjectError("object_state_conflict")
            result = _copy(
                ObjectRecord, snapshot, revision=record.revision + 1, updated_ms=_now()
            )
            if snapshot.current_placement:
                # Revert copies a previously authorized local historical record.
                placement = self._placement(
                    snapshot.current_placement, result, validate_scope=False
                )
                result = _copy(
                    ObjectRecord, result, current_placement=placement.model_dump()
                )
            return self._save(
                connection,
                result,
                "revert",
                item.reason,
                placement_changed=bool(result.current_placement),
            )

        return self._mutate(f"revert:{object_id}", item, action, ObjectRecord)

    def merge(self, object_id: str, item: MergeObject):
        _validate(_object_id, object_id)

        def action(connection):
            target = self._current(connection, object_id, item)
            source = self._get(connection, item.source_object_id)
            if source.object_id == target.object_id or source.state != "active":
                raise ObjectError("object_state_conflict")
            if source.revision != item.source_expected_revision:
                raise ObjectError("object_revision_conflict")
            for key in ("building_id", "level_id", "room_id"):
                a, b = getattr(source, key), getattr(target, key)
                if a is not None and b is not None and a != b:
                    raise ObjectError("object_scope_mismatch")
            now = _now()
            source = _copy(
                ObjectRecord,
                source,
                state="merged",
                merged_into=target.object_id,
                revision=source.revision + 1,
                updated_ms=now,
            )
            target = _copy(
                ObjectRecord, target, revision=target.revision + 1, updated_ms=now
            )
            self._save(
                connection,
                source,
                "merged",
                item.reason,
                related_object_id=target.object_id,
            )
            return self._save(
                connection,
                target,
                "merge",
                item.reason,
                related_object_id=source.object_id,
            )

        return self._mutate(f"merge:{object_id}", item, action, ObjectRecord)

    def split(self, object_id: str, item: SplitObject):
        _validate(_object_id, object_id)

        def action(connection):
            parent = self._current(connection, object_id, item)
            fields = ObjectFields(
                category_id=parent.category_id,
                display_name=item.display_name,
                building_id=parent.building_id,
                level_id=parent.level_id,
                room_id=parent.room_id,
                mobility=parent.mobility,
            )
            record = self._create(
                connection,
                fields,
                None,
                "split",
                item.reason,
                related_object_id=parent.object_id,
            )
            parent = _copy(
                ObjectRecord, parent, revision=parent.revision + 1, updated_ms=_now()
            )
            self._save(
                connection,
                parent,
                "split_from",
                item.reason,
                related_object_id=record.object_id,
            )
            return record

        return self._mutate(f"split:{object_id}", item, action, ObjectRecord)

    @staticmethod
    def _proposal(connection, proposal_id):
        row = connection.execute(
            "SELECT record FROM proposals WHERE id=?", (proposal_id,)
        ).fetchone()
        if row is None:
            raise ObjectError("object_proposal_not_found")
        return _decode(Proposal, row[0])

    def proposals(self, *, map_id=None, cursor=None, limit=50):
        limit = _limit(limit)
        if map_id is not None:
            _validate(_id, map_id)
        if cursor is not None:
            _validate(_digest, cursor)
        with self._connection(write=False) as connection:
            rows = connection.execute(
                """SELECT record FROM proposals WHERE (? IS NULL OR map_id=?) AND id>?
                   ORDER BY id LIMIT ?""",
                (map_id, map_id, cursor or "", limit + 1),
            ).fetchall()
            return _window(rows, Proposal, "proposal_id", limit, "proposals")

    @staticmethod
    def _proposal_geometry(layer, unit):
        if unit != "m":
            return {"kind": "unknown"}
        if isinstance(layer, MeshLayer):
            return {"kind": "mesh_reference", "layer_id": layer.layer_id}
        if isinstance(layer, PolygonLayer) and len(layer.vertices) <= 128:
            try:
                PolygonGeometry(kind="polygon", vertices=layer.vertices)
            except ValidationError:
                return {"kind": "unknown"}
            return {"kind": "polygon", "vertices": layer.vertices}
        if isinstance(layer, PointsLayer) and len(layer.vertices) == 1:
            return {"kind": "point", "point": layer.vertices[0]}
        return {"kind": "unknown"}

    @staticmethod
    def _make_proposal(ref, document, layer, profile, annotation=None):
        label = layer.semantic
        mapping = resolve_label("quest", profile, label) if label else None
        geometry = ObjectCatalog._proposal_geometry(layer, document.frame.unit)
        if annotation:
            geometry = {"kind": "point", "point": annotation.position}
        provenance = {"map": ref.model_dump(mode="json"), "layer_id": layer.layer_id}
        if annotation:
            provenance["annotation"] = annotation.model_dump(mode="json")
        proposal_id = sha256(canonical_json(provenance)).hexdigest()
        anchor = layer.metadata.get("anchor_id")
        try:
            anchor = _id.validate_python(anchor)
        except ValidationError:
            anchor = None
        return Proposal.model_validate(
            {
                "proposal_id": proposal_id,
                "map": ref.model_dump(),
                "layer_id": layer.layer_id,
                "frame_id": document.frame.id,
                "unit": document.frame.unit,
                "axes": document.frame.axes,
                "geometry": geometry,
                "method": "manual_point" if annotation else "source_anchor",
                "raw_label": label or "unknown",
                "category_id": mapping.category_id if mapping else "unknown",
                "provider": "quest",
                "profile": profile,
                "mapping": mapping.model_dump() if mapping else None,
                "anchor_id": anchor,
                "annotation": annotation.model_dump() if annotation else None,
            }
        )

    @staticmethod
    def _insert_proposal(connection, proposal):
        connection.execute(
            "INSERT OR IGNORE INTO proposals VALUES(?,?,?)",
            (proposal.proposal_id, proposal.map.map_id, proposal.model_dump_json()),
        )
        return ObjectCatalog._proposal(connection, proposal.proposal_id)

    def import_proposals(self, item: ImportProposals):
        def action(connection):
            document = self._map(item.map)
            sources = {
                (source.source_id, source.revision): source
                for source in document.sources
            }
            results = {}
            layers = {}
            for layer in document.layers:
                if layer.status == "invalid" or isinstance(layer, GridLayer):
                    continue
                source = sources[(layer.source_id, layer.source_revision)]
                profile = source.metadata.get("producer")
                if source.source_id != "quest" or profile not in (
                    "webxr-scene",
                    "native-scene-poc",
                    "unity-scene-fixture",
                ):
                    continue
                layers[layer.layer_id] = (layer, profile)
                if layer.semantic:
                    proposal = self._make_proposal(item.map, document, layer, profile)
                    results[proposal.proposal_id] = self._insert_proposal(
                        connection, proposal
                    )
            if item.annotations:
                annotations = item.annotations
                if (
                    annotations.map_id != document.map_id
                    or annotations.map_revision != document.revision
                    or annotations.frame != document.frame
                    or document.frame.unit != "m"
                ):
                    raise ObjectError("object_annotation_reference_mismatch")
                complexity = 0
                for annotation in annotations.annotations:
                    entry = layers.get(annotation.layer_id)
                    if entry is None or entry[1] != "webxr-scene":
                        raise ObjectError("object_annotation_reference_mismatch")
                    layer, profile = entry
                    complexity += (
                        len(layer.triangles)
                        if isinstance(layer, MeshLayer)
                        else len(layer.vertices)
                    )
                    if complexity > 2_000_000:
                        raise ObjectError("object_annotation_limit")
                    if not annotation_on_layer(annotation.position, layer):
                        raise ObjectError("object_annotation_outside_layer")
                    proposal = self._make_proposal(
                        item.map, document, layer, profile, annotation
                    )
                    results[proposal.proposal_id] = self._insert_proposal(
                        connection, proposal
                    )
            ordered = sorted(
                results.values(), key=lambda proposal: proposal.proposal_id
            )
            return ProposalPage(
                proposals=ordered[:50],
                next_cursor=ordered[49].proposal_id if len(ordered) > 50 else None,
            )

        return self._mutate("import_proposals", item, action, ProposalPage)

    def decide_proposal(self, proposal_id: str, item: DecideProposal):
        _validate(_digest, proposal_id)

        def action(connection):
            proposal = self._proposal(connection, proposal_id)
            if proposal.status != "pending":
                raise ObjectError("object_proposal_conflict")
            moved = None
            if item.decision == "accept":
                if (
                    item.category_id is not None
                    and item.category_id not in CATEGORY_IDS
                ):
                    raise ObjectError("invalid_object_request")
                document = self._map(proposal.map)
                assigned = self._assigned_rooms(proposal.map)
                if assigned is None:
                    scope = self._metadata_scope(document)
                elif len(assigned) == 1:
                    scope = next(iter(assigned))
                else:
                    raise ObjectError("object_scope_mismatch")
                fields = ObjectFields(
                    category_id=item.category_id or proposal.category_id,
                    display_name=item.display_name or proposal.raw_label,
                    building_id=scope[0],
                    level_id=scope[1],
                    room_id=scope[2],
                )
                moved = self._create(
                    connection, fields, proposal, "proposal", item.reason
                ).object_id
            elif item.category_id is not None or item.display_name is not None:
                raise ObjectError("invalid_object_request")
            result = _copy(
                Proposal,
                proposal,
                status="accepted" if moved else "rejected",
                object_id=moved,
                decision_reason=item.reason,
            )
            connection.execute(
                "UPDATE proposals SET record=? WHERE id=?",
                (result.model_dump_json(), proposal_id),
            )
            return result

        return self._mutate(f"decide:{proposal_id}", item, action, Proposal)


class ProposalPage(Contract):
    proposals: list[Proposal]
    next_cursor: str | None
