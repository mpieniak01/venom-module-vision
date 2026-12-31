"""Operator assignments in the local map frame, independent of qualification."""

from pathlib import Path
from typing import Annotated

from pydantic import Field, model_validator

from .locations import Locations, location_lock, read_locations, write_locations
from .map_catalog import CatalogError, MapCatalog, MapRef, _write
from .sources import Contract
from .spatial_map import GridLayer, Identifier, PolygonLayer

_MAX_BINDINGS = 512
MAX_BINDING_BYTES = 512 * 1024
Revision = Annotated[int, Field(ge=0, le=2**53 - 1)]


class RoomRef(Contract):
    building_id: Identifier
    level_id: Identifier
    room_id: Identifier

    def key(self):
        return self.building_id, self.level_id, self.room_id

    def exists(self, locations: Locations) -> bool:
        return any(
            self.key() == (building.id, level.id, room.id)
            for building in locations.buildings
            for level in building.levels
            for room in level.rooms
        )


class RoomMapBinding(Contract):
    map: MapRef
    room: RoomRef
    zone_layer_id: Identifier | None = None
    zone_id: Identifier | None = None

    @model_validator(mode="after")
    def check_zone_ref(self):
        if self.zone_id is not None and self.zone_layer_id is None:
            raise ValueError("zone_layer_required")
        return self


class BindingSnapshot(Contract):
    revision: Revision = 0
    bindings: list[RoomMapBinding] = Field(
        default_factory=list, max_length=_MAX_BINDINGS
    )


class BindingUpdate(Contract):
    expected_revision: Revision
    bindings: list[RoomMapBinding] = Field(max_length=_MAX_BINDINGS)


class BindingConflict(ValueError):
    """The snapshot changed after an operator read it."""


class BindingReadError(RuntimeError):
    """The previous bindings cannot be read safely."""


def read_bindings(path: Path) -> BindingSnapshot:
    try:
        with path.open("rb") as stream:
            data = stream.read(MAX_BINDING_BYTES + 1)
    except FileNotFoundError:
        return BindingSnapshot()
    if len(data) > MAX_BINDING_BYTES:
        raise BindingReadError("room_map_bindings_unavailable")
    try:
        return BindingSnapshot.model_validate_json(data)
    except ValueError as exc:
        raise BindingReadError("room_map_bindings_unavailable") from exc


def _known_zone(zone, document):
    layer_id, zone_id = zone
    if layer_id is None:
        return True
    layer = next(
        (layer for layer in document.layers if layer.layer_id == layer_id),
        None,
    )
    if isinstance(layer, PolygonLayer) and zone_id is None:
        return True
    if isinstance(layer, GridLayer) and layer.metadata.get("adapter") == "xiaomi.h40":
        rooms = layer.metadata.get("rooms")
        return (
            isinstance(rooms, list)
            and zone_id is not None
            and sum(
                isinstance(room, dict) and room.get("id") == zone_id for room in rooms
            )
            == 1
        )
    return False


def _reference_and_zones(maps, key, requested):
    # Keep only references and requested valid zones, never full map records.
    record = maps.get(*key)
    return record.reference(), {
        zone for zone in requested if _known_zone(zone, record.document)
    }


def _validate_bindings(bindings, locations, maps):
    # A revision can represent a whole room or its individual zones. A zone
    # cannot identify two rooms. Multiple revisions can describe the same room.
    requested = {}
    for binding in bindings:
        key = binding.map.map_id, binding.map.revision
        requested.setdefault(key, set()).add((binding.zone_layer_id, binding.zone_id))
    references = {}
    selected = {}
    for binding in bindings:
        if not binding.room.exists(locations):
            raise ValueError("unknown_room")
        ref = binding.map
        key = ref.map_id, ref.revision
        if key not in references:
            references[key] = _reference_and_zones(maps, key, requested[key])
        reference, known_zones = references[key]
        if reference != ref:
            raise ValueError("invalid_map_reference")
        zone = binding.zone_layer_id, binding.zone_id
        if zone not in known_zones:
            raise ValueError("unknown_map_zone")
        zones = selected.setdefault(key, set())
        if zone in zones or (None, None) in zones or (zone == (None, None) and zones):
            raise ValueError("ambiguous_map_binding")
        zones.add(zone)


def save_bindings(
    path: Path, locations_path: Path, maps: MapCatalog, change: BindingUpdate
) -> BindingSnapshot:
    # Use the same lock as directory edits so a room cannot disappear during a
    # validation/write. Room IDs remain stable across renames.
    with location_lock(locations_path):
        current = read_bindings(path)
        if change.expected_revision != current.revision:
            raise BindingConflict("room_map_bindings_conflict")
        try:
            locations = read_locations(locations_path, maps)
        except (OSError, ValueError) as exc:
            raise BindingReadError("location_catalog_unavailable") from exc
        try:
            _validate_bindings(change.bindings, locations, maps)
        except CatalogError as exc:
            if str(exc) == "map_not_found":
                raise ValueError("invalid_map_reference") from None
            raise BindingReadError("map_catalog_unavailable") from exc
        if current.bindings == change.bindings:
            return current
        updated = BindingSnapshot(
            revision=current.revision + 1, bindings=change.bindings
        )
        data = updated.model_dump_json().encode("utf-8")
        if len(data) > MAX_BINDING_BYTES:
            raise ValueError("room_map_bindings_too_large")
        if change.bindings and not locations_path.exists():
            # Pin the directory used for validation before its first binding.
            write_locations(locations_path, locations)
        _write(path, data, replace=True)
        return updated
