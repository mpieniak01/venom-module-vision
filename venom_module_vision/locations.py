"""Operator-defined location hierarchy, independent of map geometry."""

from pathlib import Path
from threading import Lock

from pydantic import Field, model_validator

from .map_catalog import MapCatalog, _write
from .sources import Contract
from .spatial_map import Identifier, Label

_lock = Lock()
_MAX_BYTES = 256 * 1024


class Location(Contract):
    id: Identifier
    name: Label
    is_default: bool = False


class Level(Location):
    rooms: list[Location] = Field(default_factory=list, max_length=128)


class Building(Location):
    levels: list[Level] = Field(default_factory=list, max_length=64)


class Locations(Contract):
    buildings: list[Building] = Field(default_factory=list, max_length=64)

    @model_validator(mode="after")
    def unique_siblings(self):
        def check(items):
            if sum(item.is_default for item in items) > 1:
                raise ValueError("duplicate_default")
            if len({item.id for item in items}) != len(items):
                raise ValueError("duplicate_location")

        check(self.buildings)
        for building in self.buildings:
            check(building.levels)
            for level in building.levels:
                check(level.rooms)
        return self


def initial_locations(catalog: MapCatalog) -> Locations:
    # The latest saved H40 map supplies names only, never metric qualification.
    latest = None
    scopes = set()
    for record in catalog.records():
        document = record.document
        if document.building and document.level:
            scopes.add((document.building, document.level, document.room))
        for layer in document.layers:
            if layer.metadata.get("adapter") == "xiaomi.h40" and (
                latest is None or document.created_ms > latest[0]
            ):
                latest = (document.created_ms, document, layer.metadata)
    rooms = {}
    if latest:
        raw_rooms = latest[2].get("rooms")
        for room in raw_rooms if isinstance(raw_rooms, list) else []:
            if not isinstance(room, dict):
                continue
            try:
                entry = Location(
                    id=room["id"],
                    name=room["name"],
                )
            except (KeyError, ValueError):
                continue
            rooms[entry.id] = entry
    # Two distinct H40 zones can share a name. Never guess which is preferred.
    salons = [room for room in rooms.values() if room.name.casefold() == "salon"]
    if len(salons) == 1:
        rooms[salons[0].id] = salons[0].model_copy(update={"is_default": True})
    building_id = latest[1].building if latest else None
    level_id = latest[1].level if latest else None
    building = Building(
        id=building_id or "home",
        name=building_id or "Dom",
        is_default=True,
        levels=[
            Level(
                id=level_id or "level-unassigned",
                name=level_id or "I",
                is_default=True,
                rooms=list(rooms.values()),
            )
        ],
    )
    buildings = [building]
    for bid, lid, rid in sorted(
        scopes, key=lambda scope: (scope[0], scope[1], scope[2] or "")
    ):
        entry = next((item for item in buildings if item.id == bid), None)
        if entry is None:
            entry = Building(id=bid, name=bid)
            buildings.append(entry)
        level = next((item for item in entry.levels if item.id == lid), None)
        if level is None:
            level = Level(id=lid, name=lid)
            entry.levels.append(level)
        if rid and not any(room.id == rid for room in level.rooms):
            level.rooms.append(Location(id=rid, name=rid))
    return Locations(buildings=buildings)


def read_locations(path: Path, catalog: MapCatalog) -> Locations:
    try:
        with path.open("rb") as stream:
            data = stream.read(_MAX_BYTES + 1)
    except FileNotFoundError:
        return initial_locations(catalog)
    if len(data) > _MAX_BYTES:
        raise ValueError("location_catalog_too_large")
    return Locations.model_validate_json(data)


def save_locations(
    path: Path, catalog: MapCatalog, expected: Locations, updated: Locations
) -> Locations:
    with _lock:
        if read_locations(path, catalog) != expected:
            raise ValueError("location_catalog_conflict")
        data = updated.model_dump_json().encode("utf-8")
        if len(data) > _MAX_BYTES:
            raise ValueError("location_catalog_too_large")
        _write(path, data, replace=True)
        return updated
