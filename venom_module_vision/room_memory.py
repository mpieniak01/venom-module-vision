"""Private room memory. Catalogue assignment never establishes camera location."""

import re
import sqlite3
from contextlib import closing
from functools import cached_property
from itertools import islice

from .object_catalog import ObjectError
from .object_contracts import ObjectRecord
from .room_map_bindings import RoomRef
from .sources import SOURCES


def _matches(item: ObjectRecord, name: str | None) -> bool:
    if name is None:
        return True
    phrase = name.strip().casefold()
    return bool(phrase) and any(
        re.search(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", label.casefold())
        for label in (item.display_name, *item.aliases)
    )


class ObservationReader:
    """Share read-only history availability between catalogue, world and chat views."""

    def __init__(self, store, issues, *, strict=False):
        self.store = store
        self.issues = issues
        self.strict = strict
        self.available = False
        try:
            if not store.path.exists():
                issues.append("observation_store_missing")
                return
            with closing(
                sqlite3.connect(
                    store.path.resolve().as_uri() + "?mode=ro", uri=True, timeout=2
                )
            ) as db:
                self.available = bool(store._observation_tables(db))
            if not self.available:
                issues.append("observation_store_unavailable")
        except (OSError, sqlite3.Error):
            if strict:
                raise
            issues.append("observation_store_unavailable")

    def last_confirmed(self, object_ids):
        if not self.available:
            return {}
        try:
            return self.store.last_confirmed(object_ids, require_available=True)
        except (ValueError, OSError, sqlite3.Error, KeyError, TypeError):
            if self.strict:
                raise
            self.available = False
            self.issues.append("observation_store_unavailable")
            return {}


class RoomMemory:
    """One reader per request. No streams, frames, or write connections are opened."""

    def __init__(self, catalog, locations, store, buffer):
        self.catalog = catalog
        self.store = store
        self.buffer = buffer
        self.rooms = {
            (building.id, level.id, room.id): room.name
            for building in locations.buildings
            for level in building.levels
            for room in level.rooms
        }

    @cached_property
    def active_map(self):
        record = self.catalog.maps.active()
        return record.reference() if record else None

    def _scope(self, item):
        if not item.room_id:
            return None
        candidates = [
            key
            for key in self.rooms
            if key[2] == item.room_id
            and (not item.level_id or key[1] == item.level_id)
            and (not item.building_id or key[0] == item.building_id)
        ]
        return candidates[0] if len(candidates) == 1 else None

    def _room(self, room):
        if room is None:
            return None
        matches = [
            key
            for key, label in self.rooms.items()
            if label.casefold() == room.strip().casefold()
        ]
        if len(matches) != 1:
            raise LookupError("unknown_or_ambiguous_room")
        return matches[0]

    def _status(self, item, decision, recent):
        if not decision:
            return "catalog_only"
        previous = self.catalog.get_revision(
            item.object_id, decision["catalog_revision"]
        )
        if any(
            getattr(previous, key) != getattr(item, key)
            for key in (
                "building_id",
                "level_id",
                "room_id",
                "current_placement",
                "category_id",
            )
        ):
            return "conflict"
        if item.revision != previous.revision or decision["decision_id"] not in recent:
            return "confirmed"
        if item.current_placement and item.current_placement.map != self.active_map:
            return "confirmed"
        return "recent"

    def _describe(self, item, decision, recent):
        # Capture time is session-relative. Only the operator confirmation has
        # a UTC timestamp. An explicit room describes the selected frame alone.
        source_id = decision["source_id"] if decision else None
        source = SOURCES.get(source_id) if source_id else None
        observed_room = decision.get("observed_room") if decision else None
        observed_key = (
            RoomRef.model_validate(observed_room).key() if observed_room else None
        )
        last_seen_room = (
            self.rooms.get(observed_key) if observed_key is not None else None
        )
        conflict = bool(decision and decision.get("room_conflict"))
        status = "conflict" if conflict else self._status(item, decision, recent)
        room_candidates = decision.get("room_candidates", []) if decision else []
        return {
            "memory_version": 2,
            "basis": "operator_observation" if decision else "catalog",
            "observation_history_status": "available"
            if self.store.available
            else "unavailable",
            "confirmed_at": decision["created_ms"] if decision else None,
            "observed_at": None,
            "captured_ms": decision["captured_ms"] if decision else None,
            "capture_clock": "session_relative" if decision else None,
            "observed_room": observed_room,
            "room_conflict": conflict,
            "room_candidates": [
                {
                    "building_id": key[0],
                    "level_id": key[1],
                    "room_id": key[2],
                    "name": self.rooms.get(key),
                }
                for key in room_candidates
            ],
            "room_clock_count": decision.get("room_clock_count", 0) if decision else 0,
            "room_capture_latest_in_clock": decision.get("room_capture_latest_in_clock")
            if decision
            else None,
            "live_observation": False,
            "object_id": item.object_id,
            "display_id": item.display_id,
            "name": item.display_name,
            "aliases": item.aliases,
            "revision": item.revision,
            "assigned_room": self.rooms.get(self._scope(item)),
            "updated_at": item.updated_ms,
            "last_seen_room": last_seen_room,
            "current_room": None,
            "last_seen_at": decision["created_ms"] if decision else None,
            "observation_id": decision["observation_id"] if decision else None,
            "confirmation_id": decision["decision_id"] if decision else None,
            "confirmation_catalog_revision": decision["catalog_revision"]
            if decision
            else None,
            "confirmation_trace_recent": decision["decision_id"] in recent
            if decision
            else None,
            "source_id": source_id,
            "source_name": source.name if source else None,
            "status": status,
        }

    def _pages(self, object_id):
        if object_id is not None:
            item = self.catalog.get(object_id)
            if item.state == "active":
                yield [item]
            return
        cursor = None
        # Bound chat searches. Never silently truncate a disambiguation.
        for _ in range(50):
            page = self.catalog.list(
                state="active",
                cursor=cursor,
                limit=100,
            )
            yield page["objects"]
            cursor = page["next_cursor"]
            if not cursor:
                return
        raise ObjectError("object_search_too_large")

    def iter_rows(self, *, name=None, room=None, object_id=None):
        scope = self._room(room)
        recent = None
        for page in self._pages(object_id):
            items = [item for item in page if _matches(item, name)]
            if items:
                decisions = self.store.last_confirmed(
                    [item.object_id for item in items]
                )
                if recent is None:
                    recent = self.buffer.recent_decisions()
                for item in items:
                    decision = decisions.get(item.object_id)
                    row = self._describe(item, decision, recent)
                    candidates = decision.get("room_candidates", []) if decision else []
                    if (
                        scope is None
                        or name is not None
                        or object_id is not None
                        or self._scope(item) == scope
                        or scope in candidates
                    ):
                        yield item, row

    def read(self, *, name=None, room=None, object_id=None, limit=None):
        rows = self.iter_rows(name=name, room=room, object_id=object_id)
        return [row for _, row in islice(rows, limit)]


def read_memory(
    *,
    name: str | None = None,
    room: str | None = None,
    object_id: str | None = None,
    limit: int | None = None,
    allow_partial_history: bool = False,
) -> list[dict]:
    from .api import locations, objects, observations

    catalog = objects._object_catalog()
    try:
        directory = locations.read_locations(locations._path(), catalog.maps)
        reader = ObservationReader(
            observations._store(), [], strict=not allow_partial_history
        )
        return RoomMemory(catalog, directory, reader, observations.buffer).read(
            name=name, room=room, object_id=object_id, limit=limit
        )
    except ObjectError:
        raise
    except ValueError as exc:
        raise ObjectError("object_storage_unavailable") from exc
