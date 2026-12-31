"""Operator-defined location hierarchy, independent of map geometry."""

import logging
from contextlib import contextmanager
from dataclasses import dataclass
from fcntl import LOCK_EX, flock
from pathlib import Path

from pydantic import Field, model_validator

from .map_catalog import MapCatalog, _write
from .sources import Contract
from .spatial_map import Identifier, Label

_logger = logging.getLogger(__name__)
_MAX_BYTES = 256 * 1024
_MAX_BUILDINGS = 64
_MAX_LEVELS = 64
_MAX_ROOMS = 128


class LocationReadError(RuntimeError):
    """The existing dictionary could not be read for a conditional update."""


class Location(Contract):
    id: Identifier
    name: Label
    is_default: bool = False


class Level(Location):
    rooms: list[Location] = Field(default_factory=list, max_length=_MAX_ROOMS)


class Building(Location):
    levels: list[Level] = Field(default_factory=list, max_length=_MAX_LEVELS)


class Locations(Contract):
    buildings: list[Building] = Field(default_factory=list, max_length=_MAX_BUILDINGS)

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


@dataclass
class _SeedBudget:
    used: int
    skipped: int = 0

    def append(self, target: list, item: Location, limit: int) -> None:
        # Compact JSON gains only the new entry and possibly one separator.
        cost = len(item.model_dump_json().encode("utf-8")) + int(bool(target))
        if len(target) >= limit or self.used + cost > _MAX_BYTES:
            self.skipped += 1
            return
        target.append(item)
        self.used += cost


def _h40_rooms(raw_rooms) -> list[Location]:
    rooms = {}
    invalid = 0
    for room in raw_rooms if isinstance(raw_rooms, list) else []:
        try:
            entry = Location(id=room["id"], name=room["name"])
        except (KeyError, TypeError, ValueError):
            invalid += 1
            continue
        rooms[entry.id] = entry
    if invalid:
        _logger.warning("Location seed skipped %d invalid H40 room entries", invalid)
    # Two distinct H40 zones can share a name. Never guess which is preferred.
    salons = [room for room in rooms.values() if room.name.casefold() == "salon"]
    if len(salons) == 1:
        rooms[salons[0].id] = salons[0].model_copy(update={"is_default": True})
    return list(rooms.values())


def _add_scope(buildings, budget, bid, lid, rid):
    # Add a new subtree atomically so a rejected scope leaves no empty parents.
    building = next((item for item in buildings if item.id == bid), None)
    level = (
        next((item for item in building.levels if item.id == lid), None)
        if building
        else None
    )
    if level:
        if rid and not any(room.id == rid for room in level.rooms):
            budget.append(level.rooms, Location(id=rid, name=rid), _MAX_ROOMS)
        return
    rooms = [Location(id=rid, name=rid)] if rid else []
    level = Level(id=lid, name=lid, rooms=rooms)
    if building:
        budget.append(building.levels, level, _MAX_LEVELS)
    else:
        entry = Building(id=bid, name=bid, levels=[level])
        budget.append(buildings, entry, _MAX_BUILDINGS)


def _map_sources(catalog: MapCatalog):
    # The latest saved H40 map supplies names only, never metric qualification.
    latest = None
    scopes = set()
    for record in catalog.records():
        document = record.document
        if document.building and document.level:
            scopes.add((document.building, document.level, document.room))
        for layer in document.layers:
            if layer.metadata.get("adapter") != "xiaomi.h40":
                continue
            key = (
                document.created_ms,
                document.map_id,
                document.revision,
                layer.layer_id,
            )
            if latest is None or key > latest[0]:
                latest = (key, document, layer.metadata)
    if latest is None:
        return None, None, [], scopes
    _, document, metadata = latest
    return document.building, document.level, _h40_rooms(metadata.get("rooms")), scopes


def initial_locations(catalog: MapCatalog) -> Locations:
    building_id, level_id, rooms, scopes = _map_sources(catalog)
    building = Building(
        id=building_id or "home",
        name=building_id or "Dom",
        is_default=True,
        levels=[
            Level(
                id=level_id or "level-unassigned",
                name=level_id or "I",
                is_default=True,
            )
        ],
    )
    seed = Locations(buildings=[building])
    budget = _SeedBudget(len(seed.model_dump_json().encode("utf-8")))
    for room in rooms:
        budget.append(building.levels[0].rooms, room, _MAX_ROOMS)
    for bid, lid, rid in sorted(
        scopes, key=lambda scope: (scope[0], scope[1], scope[2] or "")
    ):
        _add_scope(seed.buildings, budget, bid, lid, rid)
    if budget.skipped:
        _logger.warning(
            "Location seed skipped %d entries due to hierarchy or size limits",
            budget.skipped,
        )
    return seed


def read_locations(path: Path, catalog: MapCatalog) -> Locations:
    try:
        with path.open("rb") as stream:
            data = stream.read(_MAX_BYTES + 1)
    except FileNotFoundError:
        return initial_locations(catalog)
    if len(data) > _MAX_BYTES:
        raise ValueError("location_catalog_too_large")
    return Locations.model_validate_json(data)


@contextmanager
def location_lock(path: Path):
    """Serialize directory and binding writes across workers and threads."""
    lock_path = path.with_suffix(".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    # The lock file is never replaced with the atomically published state.
    with lock_path.open("a+b") as stream:
        flock(stream.fileno(), LOCK_EX)
        yield


def write_locations(path: Path, locations: Locations) -> None:
    data = locations.model_dump_json().encode("utf-8")
    if len(data) > _MAX_BYTES:
        raise ValueError("location_catalog_too_large")
    _write(path, data, replace=True)


def save_locations(
    path: Path, catalog: MapCatalog, expected: Locations, updated: Locations
) -> Locations:
    with location_lock(path):
        try:
            current = read_locations(path, catalog)
        except (OSError, ValueError) as exc:
            raise LocationReadError("location_catalog_unavailable") from exc
        if current != expected:
            raise ValueError("location_catalog_conflict")
        write_locations(path, updated)
        return updated
