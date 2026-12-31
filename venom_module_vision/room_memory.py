"""Private room memory. Catalogue assignment never establishes camera location."""

import re
from functools import cached_property

from .object_catalog import ObjectError
from .object_contracts import ObjectRecord
from .sources import SOURCES


def _matches(item: ObjectRecord, name: str | None) -> bool:
    if name is None:
        return True
    phrase = name.strip().casefold()
    return bool(phrase) and any(
        re.search(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", label.casefold())
        for label in (item.display_name, *item.aliases)
    )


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
        # The device capture clock is session-relative. Only the operator's
        # confirmation has a server UTC timestamp. A track has no room pose.
        source_id = decision["source_id"] if decision else None
        source = SOURCES.get(source_id) if source_id else None
        return {
            "object_id": item.object_id,
            "display_id": item.display_id,
            "name": item.display_name,
            "aliases": item.aliases,
            "revision": item.revision,
            "assigned_room": self.rooms.get(self._scope(item)),
            "updated_at": item.updated_ms,
            "last_seen_room": None,
            "current_room": None,
            "last_seen_at": decision["created_ms"] if decision else None,
            "observation_id": decision["observation_id"] if decision else None,
            "source_id": source_id,
            "source_name": source.name if source else None,
            "status": self._status(item, decision, recent),
        }

    def _pages(self, object_id, scope):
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
                room_id=scope[2] if scope else None,
                cursor=cursor,
                limit=100,
            )
            yield page["objects"]
            cursor = page["next_cursor"]
            if not cursor:
                return
        raise ObjectError("object_search_too_large")

    def read(self, *, name=None, room=None, object_id=None):
        scope = self._room(room)
        result = []
        for page in self._pages(object_id, scope):
            items = [
                item
                for item in page
                if _matches(item, name)
                and (scope is None or self._scope(item) == scope)
            ]
            if items:
                decisions = self.store.last_confirmed(
                    [item.object_id for item in items]
                )
                recent = self.buffer.recent_decisions()
                result.extend(
                    self._describe(item, decisions.get(item.object_id), recent)
                    for item in items
                )
        return result


def read_memory(
    *, name: str | None = None, room: str | None = None, object_id: str | None = None
) -> list[dict]:
    from .api import locations, objects, observations

    catalog = objects._object_catalog()
    try:
        directory = locations.read_locations(locations._path(), catalog.maps)
        return RoomMemory(
            catalog, directory, observations._store(), observations.buffer
        ).read(name=name, room=room, object_id=object_id)
    except ObjectError:
        raise
    except ValueError as exc:
        raise ObjectError("object_storage_unavailable") from exc
