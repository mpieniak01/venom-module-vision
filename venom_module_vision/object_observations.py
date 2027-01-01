"""Exact preview evidence and operator decisions scoped to contiguous W1 traces."""

import json
import sqlite3
from base64 import b64decode
from collections import OrderedDict
from contextlib import closing
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from secrets import token_hex
from threading import RLock
from time import monotonic, time
from typing import Annotated, Literal

from pydantic import Field, model_validator

from .room_map_bindings import BindingSnapshot, RoomRef
from .sources import Contract, Id, Millis, NativeSourceFrame
from .spatial_map import Digest, Identifier, Label

MAX_FRAMES = 256
MAX_STREAMS = 24
FRAME_TTL_SECONDS = 45
MAX_DECISIONS = 100_000
Number = Annotated[int, Field(ge=1, le=2**53 - 1)]
Box = Annotated[
    list[Annotated[int, Field(ge=0, le=8192)]], Field(min_length=4, max_length=4)
]
Track = Number | Annotated[str, Field(min_length=1, max_length=256)]


class RoomContext(Contract):
    """Only room assignments at confirmation, never a camera pose."""

    name: Label
    snapshot: BindingSnapshot


class ObservationError(ValueError):
    pass


class FrameRef(Contract):
    source_id: Id
    device_id: Id
    session_id: Id
    transport_epoch: Id | None = None
    source_frame: NativeSourceFrame | None = None
    epoch: Id
    sequence: Number
    captured_ms: Millis
    sha256: Digest
    width: int = Field(ge=1, le=8192)
    height: int = Field(ge=1, le=8192)
    modality: Literal["rgb"] = "rgb"


class ManualLink(Contract):
    frame_ref: FrameRef
    track_id: Track | None = None
    bbox: Box | None = None
    object_id: Identifier
    catalog_revision: Number | None = None
    observed_room: RoomRef | None = None

    @model_validator(mode="after")
    def selector(self):
        if (self.track_id is None) == (self.bbox is None):
            raise ValueError("one_observation_selector_required")
        return self


class Revoke(Contract):
    decision_id: Identifier


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _identity(value):
    return sha256(_json(value).encode()).hexdigest()


def _box_valid(box, ref):
    if (
        not isinstance(box, list)
        or len(box) != 4
        or any(type(n) is not int for n in box)
    ):
        return False
    x, y, right, bottom = box
    return 0 <= x < right <= ref.width and 0 <= y < bottom <= ref.height


class ObservationStore:
    """Immutable frame evidence and append-only operator decisions, no image data."""

    def __init__(self, path: Path):
        self.path = path

    def _open(self):
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.path.touch(mode=0o600, exist_ok=True)
        db = sqlite3.connect(self.path, timeout=2)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        db.executescript(
            """
            CREATE TABLE IF NOT EXISTS observation (
                observation_id TEXT PRIMARY KEY, evidence TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS decision (
                serial INTEGER PRIMARY KEY AUTOINCREMENT,
                decision_id TEXT NOT NULL UNIQUE,
                observation_id TEXT NOT NULL REFERENCES observation,
                object_id TEXT NOT NULL,
                catalog_revision INTEGER NOT NULL,
                association_status TEXT NOT NULL CHECK(association_status IN ('confirmed','revoked')),
                created_ms INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS decision_room (
                decision_id TEXT PRIMARY KEY REFERENCES decision(decision_id),
                room TEXT NOT NULL,
                clock_key TEXT NOT NULL,
                captured_ms REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS decision_context (
                decision_id TEXT PRIMARY KEY REFERENCES decision(decision_id),
                context TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS decision_observation ON decision(observation_id, serial);
            CREATE INDEX IF NOT EXISTS decision_object ON decision(object_id, serial);
            """
        )
        return db

    @staticmethod
    def _latest(db, observation_id):
        row = db.execute(
            """
            SELECT d.decision_id, d.observation_id, d.object_id, d.catalog_revision,
                   d.association_status, d.created_ms, r.room
            FROM decision d LEFT JOIN decision_room r USING(decision_id)
            WHERE d.observation_id=? ORDER BY d.serial DESC LIMIT 1
            """,
            (observation_id,),
        ).fetchone()
        return ObservationStore._with_room(row) if row else None

    @staticmethod
    def _with_room(row):
        result = dict(row)
        room = result.pop("room", None)
        result["observed_room"] = (
            RoomRef.model_validate_json(room).model_dump(mode="json") if room else None
        )
        return result

    @staticmethod
    def _decision(db, observation_id, object_id, revision, status, room=None, ref=None):
        decision_id = token_hex(16)
        db.execute(
            "INSERT INTO decision(decision_id, observation_id, object_id, catalog_revision, association_status, created_ms) VALUES(?,?,?,?,?,?)",
            (
                decision_id,
                observation_id,
                object_id,
                revision,
                status,
                int(time() * 1000),
            ),
        )
        if room is not None:
            db.execute(
                "INSERT INTO decision_room VALUES(?,?,?,?)",
                (
                    decision_id,
                    room.model_dump_json(),
                    _identity(ObservationBuffer._stream(ref)),
                    ref.captured_ms,
                ),
            )
        return ObservationStore._latest(db, observation_id)

    def associate(
        self,
        evidence,
        object_id,
        revision,
        observed_room=None,
        *,
        context: RoomContext | None = None,
    ):
        observation_id = _identity(evidence)
        with closing(self._open()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            existing = self._latest(db, observation_id)
            if existing and existing["association_status"] == "confirmed":
                if existing["object_id"] != object_id:
                    raise ObservationError("observation_already_associated")
                if observed_room is not None and existing[
                    "observed_room"
                ] != observed_room.model_dump(mode="json"):
                    raise ObservationError("observation_room_conflict")
                return existing
            if (
                db.execute("SELECT COUNT(*) FROM decision").fetchone()[0]
                >= MAX_DECISIONS
            ):
                raise ObservationError("observation_capacity_reached")
            db.execute(
                "INSERT OR IGNORE INTO observation VALUES(?,?)",
                (observation_id, _json(evidence)),
            )
            ref = (
                FrameRef.model_validate(evidence["frame_ref"])
                if observed_room
                else None
            )
            decision = self._decision(
                db, observation_id, object_id, revision, "confirmed", observed_room, ref
            )
            if context is not None:
                if observed_room is None or any(
                    binding.room != observed_room
                    for binding in context.snapshot.bindings
                ):
                    raise ObservationError("observation_room_conflict")
                db.execute(
                    "INSERT INTO decision_context(decision_id, context) VALUES(?, ?)",
                    (decision["decision_id"], context.model_dump_json()),
                )
            return decision

    def revoke(self, observation_id, decision_id):
        with closing(self._open()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            old = self._latest(db, observation_id)
            if old is None:
                raise ObservationError("observation_not_found")
            if (
                old["decision_id"] != decision_id
                or old["association_status"] != "confirmed"
            ):
                raise ObservationError("observation_decision_conflict")
            return self._decision(
                db, observation_id, old["object_id"], old["catalog_revision"], "revoked"
            )

    def read_evidence(self, observation_id):
        """Read a saved immutable observation without initializing a store."""
        record = self.read_review_record(observation_id)
        return record[0] if record is not None else None

    def read_review_record(self, observation_id):
        """Evidence and latest decision from one read-only SQLite snapshot."""
        if not self.path.exists():
            return None
        with closing(
            sqlite3.connect(
                self.path.resolve().as_uri() + "?mode=ro", uri=True, timeout=2
            )
        ) as db:
            db.row_factory = sqlite3.Row
            db.execute("BEGIN")
            if not self._observation_tables(db):
                return None
            row = db.execute(
                "SELECT evidence FROM observation WHERE observation_id=?",
                (observation_id,),
            ).fetchone()
            if row is None:
                return None
            evidence = json.loads(row[0])
            if not isinstance(evidence, dict) or _identity(evidence) != observation_id:
                raise sqlite3.DatabaseError("corrupt observation")
            decision = db.execute(
                """SELECT decision_id, object_id, catalog_revision, association_status
                   FROM decision WHERE observation_id=? ORDER BY serial DESC LIMIT 1""",
                (observation_id,),
            ).fetchone()
            return evidence, dict(decision) if decision is not None else None

    def last_confirmed(
        self, object_ids: list[str], *, require_available: bool = False
    ) -> dict[str, dict]:
        """One still valid decision per object, even after revoke/reassignment."""
        if not object_ids:
            return {}
        if not self.path.exists():
            if require_available:
                raise FileNotFoundError("observation_store_missing")
            return {}
        if len(object_ids) > 100:
            raise ObservationError("invalid_batch")
        with closing(
            sqlite3.connect(
                self.path.resolve().as_uri() + "?mode=ro", uri=True, timeout=2
            )
        ) as db:
            db.row_factory = sqlite3.Row
            # Read the decisions, room metadata and competing confirmations from
            # one snapshot, including when a confirmation is revoked concurrently.
            db.execute("BEGIN")
            if not self._observation_tables(db):
                if require_available:
                    raise sqlite3.DatabaseError("observation_store_unavailable")
                return {}
            slots = ",".join("?" for _ in object_ids)
            rows = db.execute(
                f"""
                SELECT d.*, o.evidence FROM decision d
                JOIN observation o USING(observation_id)
                WHERE d.serial IN (
                    SELECT MAX(c.serial) FROM decision c
                    WHERE c.object_id IN ({slots}) AND c.association_status='confirmed'
                    AND NOT EXISTS (
                        SELECT 1 FROM decision later
                        WHERE later.observation_id=c.observation_id AND later.serial>c.serial
                    ) GROUP BY c.object_id
                )
                """,
                object_ids,
            )
            result = {}
            rooms = self._confirmed_rooms(db, object_ids)
            for row in rows:
                evidence = json.loads(row["evidence"])
                if (
                    not isinstance(evidence, dict)
                    or _identity(evidence) != row["observation_id"]
                ):
                    raise sqlite3.DatabaseError("corrupt observation")
                ref = FrameRef.model_validate(evidence.get("frame_ref"))
                latest = rooms.get(row["object_id"], [])
                clocks = {clock: captured_ms for clock, captured_ms, _ in latest}
                distinct = {room for _, _, room in latest}
                observed_room = self._room_for(db, row["decision_id"])
                latest_in_clock = None
                if observed_room is not None:
                    distinct.add(RoomRef.model_validate(observed_room).key())
                    clock = _identity(ObservationBuffer._stream(ref))
                    if clock in clocks:
                        latest_in_clock = ref.captured_ms == clocks[clock]
                result[row["object_id"]] = {
                    **dict(row),
                    "source_id": ref.source_id,
                    "captured_ms": ref.captured_ms,
                    "observed_room": observed_room,
                    "room_conflict": len(distinct) > 1,
                    "room_candidates": sorted(distinct),
                    "room_clock_count": len(clocks),
                    "room_capture_latest_in_clock": latest_in_clock,
                }
            return result

    @staticmethod
    def _has_rooms_table(db):
        return (
            db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='decision_room'"
            ).fetchone()
            is not None
        )

    @staticmethod
    def _room_for(db, decision_id):
        if not ObservationStore._has_rooms_table(db):
            return None
        row = db.execute(
            "SELECT room FROM decision_room WHERE decision_id=?", (decision_id,)
        ).fetchone()
        return (
            RoomRef.model_validate_json(row[0]).model_dump(mode="json") if row else None
        )

    @staticmethod
    def _confirmed_rooms(db, object_ids):
        """Keep all latest captures per clock; different clocks are unordered."""
        if not ObservationStore._has_rooms_table(db):
            return {}
        slots = ",".join("?" for _ in object_ids)
        rows = db.execute(
            f"""
            SELECT object_id, room, clock_key, captured_ms FROM (
                SELECT d.object_id, r.room, r.clock_key, r.captured_ms,
                       DENSE_RANK() OVER (
                           PARTITION BY d.object_id, r.clock_key
                           ORDER BY r.captured_ms DESC
                       ) AS rank
                FROM decision d JOIN decision_room r USING(decision_id)
                WHERE d.object_id IN ({slots})
                  AND d.association_status='confirmed'
                  AND NOT EXISTS (
                      SELECT 1 FROM decision later
                      WHERE later.observation_id=d.observation_id AND later.serial>d.serial
                  )
            ) WHERE rank=1
            """,
            object_ids,
        )
        result: dict[str, list[tuple[str, float, tuple[str, str, str]]]] = {}
        for row in rows:
            result.setdefault(row["object_id"], []).append(
                (
                    row["clock_key"],
                    row["captured_ms"],
                    RoomRef.model_validate_json(row["room"]).key(),
                )
            )
        return result

    @staticmethod
    def _observation_tables(db):
        tables = {
            row[0]
            for row in db.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            )
        }
        if tables and not {"observation", "decision"}.issubset(tables):
            raise sqlite3.DatabaseError("incomplete observation store schema")
        return tables

    def history(self, object_id, limit):
        """Read operator decisions without creating or migrating the store."""
        if not self.path.exists():
            return []
        with closing(
            sqlite3.connect(
                self.path.resolve().as_uri() + "?mode=ro", uri=True, timeout=2
            )
        ) as db:
            db.row_factory = sqlite3.Row
            db.execute("BEGIN")
            tables = self._observation_tables(db)
            if not tables:
                return []
            has_rooms = "decision_room" in tables
            has_context = "decision_context" in tables
            room_column = "r.room" if has_rooms else "NULL AS room"
            context_column = "c.context" if has_context else "NULL AS context"
            room_join = (
                "LEFT JOIN decision_room r USING(decision_id)" if has_rooms else ""
            )
            context_join = (
                "LEFT JOIN decision_context c USING(decision_id)" if has_context else ""
            )
            rows = db.execute(
                f"""
                SELECT d.decision_id,d.observation_id,d.object_id,d.catalog_revision,d.association_status,
                       d.created_ms,o.evidence,{room_column},{context_column},
                       NOT EXISTS (
                           SELECT 1 FROM decision later
                           WHERE later.observation_id=d.observation_id AND later.serial>d.serial
                       ) AS is_current
                FROM decision d JOIN observation o USING(observation_id)
                {context_join}
                {room_join}
                WHERE d.object_id=? ORDER BY d.serial DESC LIMIT ?
                """,
                (object_id, limit),
            )
            result = []
            for row in rows:
                entry = self._with_room(row)
                try:
                    evidence = json.loads(row["evidence"])
                except json.JSONDecodeError as exc:
                    raise sqlite3.DatabaseError("corrupt observation") from exc
                if (
                    not isinstance(evidence, dict)
                    or _identity(evidence) != row["observation_id"]
                ):
                    raise sqlite3.DatabaseError("corrupt observation")
                entry["evidence"] = evidence
                entry["is_current"] = bool(row["is_current"])
                context = entry.pop("context")
                if context:
                    entry["room_context"] = RoomContext.model_validate_json(
                        context
                    ).model_dump(mode="json")
                result.append(entry)
            return result


@dataclass
class BufferedFrame:
    ref: FrameRef
    received: float
    profile: str
    runtime: dict
    detections: dict


@dataclass
class Trace:
    sequence: int
    captured_ms: float
    native_sequence: int | None
    received: float
    tokens: dict


class ObservationBuffer:
    def __init__(self, clock=monotonic):
        self._clock = clock
        self._lock = RLock()
        self._frames = OrderedDict()
        self._streams = OrderedDict()
        self._bindings = {}

    def _prune(self, now):
        for key in list(self._frames):
            if now - self._frames[key].received > FRAME_TTL_SECONDS:
                del self._frames[key]
        for key in list(self._streams):
            if now - self._streams[key].received > 2:
                del self._streams[key]
        active = {
            token for trace in self._streams.values() for token in trace.tokens.values()
        }
        self._bindings = {
            token: value for token, value in self._bindings.items() if token in active
        }

    @staticmethod
    def _stream(ref):
        native = ref.source_frame
        return (
            ref.source_id,
            ref.device_id,
            ref.session_id,
            ref.transport_epoch,
            ref.epoch,
            native.camera_session if native else None,
            native.transport_epoch if native else None,
            native.pipeline_revision if native else None,
        )

    @staticmethod
    def _mapped(profile, label):
        from .object_taxonomy import resolve_label

        return resolve_label("vision", profile, label)

    def receive(self, packet, result, epoch, catalog_factory):
        if (
            not packet.device_id
            or packet.source_id == "recording"
            or not packet.rgb
            or not epoch
            or (packet.source_id == "rider" and packet.source_frame is None)
        ):
            return
        ref = FrameRef(
            source_id=packet.source_id,
            device_id=packet.device_id,
            session_id=packet.session_id,
            transport_epoch=packet.transport_epoch,
            source_frame=packet.source_frame,
            epoch=epoch,
            sequence=packet.sequence,
            captured_ms=packet.captured_ms,
            sha256=sha256(
                b64decode(result["images"]["rgb"].split(",", 1)[1], validate=True)
            ).hexdigest(),
            width=result["width"],
            height=result["height"],
        )
        stream = self._stream(ref)
        now = self._clock()
        if not self._lock.acquire(blocking=False):
            return
        try:
            self._prune(now)
            previous = self._streams.get(stream)
            if previous and (
                ref.sequence <= previous.sequence
                or ref.captured_ms <= previous.captured_ms
            ):
                return
            native_sequence = ref.source_frame.sequence if ref.source_frame else None
            if (
                previous
                and native_sequence is not None
                and native_sequence <= previous.native_sequence
            ):
                return
            contiguous = (
                previous
                and (
                    native_sequence is None
                    or native_sequence == previous.native_sequence + 1
                )
                and ref.sequence == previous.sequence + 1
                and ref.captured_ms - previous.captured_ms <= 1000
            )
            states = {
                row["track_id"]: row
                for row in result["diagnostics"].get("object_states", [])
            }
            tokens = {}
            evidence = {}
            pending = []
            for item in result["objects"]:
                track_id = item.get("track_id")
                if not _box_valid(item.get("bbox"), ref) or track_id is None:
                    continue
                mapping = self._mapped(packet.profile, item["label"])
                category = getattr(mapping, "category_id", None)
                if category:
                    item["category_id"] = category
                item["association_status"] = "unknown"
                state = states.get(track_id)
                if (
                    state
                    and state["status"] == "observed"
                    and state["last_sequence"] == ref.sequence
                    and state["last_seen_ms"] == ref.captured_ms
                ):
                    identity = (state["instance_id"], track_id)
                    token = (
                        previous.tokens.get(identity)
                        if previous is not None
                        and contiguous
                        and state["reason"] == "tracker_match"
                        else None
                    )
                    tokens[identity] = token or token_hex(16)
                    token = tokens[identity]
                    if token in self._bindings:
                        pending.append((item, token, self._bindings[token]))
                else:
                    token = None
                evidence[track_id] = (
                    {
                        "raw_label": item["label"],
                        "category_id": category,
                        "mapping_version": getattr(mapping, "mapping_version", None),
                        "model_runtime": getattr(mapping, "runtime", None),
                        "bbox": item["bbox"].copy(),
                        "track_id": track_id,
                        "instance_id": state["instance_id"]
                        if state and token
                        else None,
                    },
                    token,
                )
            self._streams[stream] = Trace(
                ref.sequence, ref.captured_ms, native_sequence, now, tokens
            )
            self._streams.move_to_end(stream)
            while len(self._streams) > MAX_STREAMS:
                self._streams.popitem(last=False)
            self._prune(now)
            runtime = {
                name: result["diagnostics"][name]
                for name in ("model", "runtime", "device")
                if name in result["diagnostics"]
            }
            self._frames[ref.sha256, stream, ref.sequence] = BufferedFrame(
                ref, now, packet.profile, runtime, evidence
            )
            while len(self._frames) > MAX_FRAMES:
                self._frames.popitem(last=False)
            result["frame_ref"] = ref.model_dump(mode="json")
        finally:
            self._lock.release()
        if not pending:
            return
        records = {
            record.object_id: record
            for record in catalog_factory().get_many(
                list({binding["object_id"] for _, _, binding in pending})
            )
        }
        if not self._lock.acquire(blocking=False):
            return
        try:
            for item, token, binding in pending:
                record = records.get(binding["object_id"])
                if (
                    self._bindings.get(token) == binding
                    and record is not None
                    and record.state == "active"
                ):
                    item.update(
                        category_id=record.category_id,
                        catalog_object_id=record.object_id,
                        object_display_name=record.display_name,
                        association_status="confirmed",
                        catalog_revision=record.revision,
                    )
        finally:
            self._lock.release()

    def recent_decisions(self) -> set[str]:
        """Snapshot live trace bindings. A binding is not proof of room location."""
        with self._lock:
            now = self._clock()
            return {
                self._bindings[token]["decision_id"]
                for trace in self._streams.values()
                if now - trace.received <= 2
                for token in trace.tokens.values()
                if token in self._bindings
            }

    def link(
        self,
        request: ManualLink,
        store: ObservationStore,
        catalog,
        *,
        context: RoomContext | None = None,
    ):
        ref = request.frame_ref
        stream = self._stream(ref)
        with self._lock:
            self._prune(self._clock())
            frame = self._frames.get((ref.sha256, stream, ref.sequence))
            if frame is None or frame.ref != ref:
                raise ObservationError("observation_frame_unavailable")
            if request.track_id is not None:
                detection = frame.detections.get(request.track_id)
                if detection is None:
                    raise ObservationError("observation_track_unavailable")
                evidence, token = detection
            else:
                if not _box_valid(request.bbox, ref):
                    raise ObservationError("observation_bbox_invalid")
                evidence = {
                    "bbox": request.bbox,
                    "track_id": None,
                    "instance_id": None,
                    "raw_label": None,
                    "category_id": None,
                    "mapping_version": None,
                    "model_runtime": None,
                }
                token = None
            record = catalog.get(request.object_id)
            if record.state != "active" or (
                request.catalog_revision is not None
                and request.catalog_revision != record.revision
            ):
                raise ObservationError("catalog_object_revision_conflict")
            entry = {
                "schema_version": 1,
                "frame_ref": ref.model_dump(mode="json"),
                "profile": frame.profile,
                "runtime": frame.runtime,
                "orientation": "preview_image_pixels_x_right_y_down",
                "source_frame_provenance": "provider_supplied"
                if ref.source_frame
                else None,
                **evidence,
            }
            current = self._streams.get(stream)
            ongoing = token and current and token in current.tokens.values()
            existing = self._bindings.get(token) if ongoing else None
            if existing and existing["object_id"] != request.object_id:
                raise ObservationError("observation_trace_already_associated")
            decision = store.associate(
                entry,
                record.object_id,
                record.revision,
                request.observed_room,
                context=context,
            )
            if ongoing:
                self._bindings[token] = decision
            return decision

    def revoke(self, observation_id, decision_id, store):
        with self._lock:
            result = store.revoke(observation_id, decision_id)
            self._bindings = {
                token: binding
                for token, binding in self._bindings.items()
                if binding["observation_id"] != observation_id
            }
            return result
