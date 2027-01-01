"""Bounded read-only view of the existing world evidence.

Map revisions, measured planes and archived observations retain their own
coordinate frames and clocks. Nothing here opens a stream or estimates pose.
"""

import sqlite3
from hashlib import sha256
from itertools import islice
from threading import BoundedSemaphore
from typing import Any

from pydantic import TypeAdapter

from .locations import Locations, read_locations
from .map_catalog import CatalogError
from .object_contracts import ObjectId
from .object_observations import FrameRef
from .room_calibration import _array, _image_bytes
from .room_calibration_consumers import (
    PlaneProjection,
    current_profile,
    project_measured_plane,
)
from .room_map_bindings import BindingReadError, _known_zone, read_bindings
from .room_memory import ObservationReader, RoomMemory
from .sources import SOURCES

_capacity = BoundedSemaphore(2)
_object_id = TypeAdapter(ObjectId)
_STORAGE_ERRORS = (ValueError, OSError, sqlite3.Error, KeyError, TypeError)


def _bounded(items, limit, name, truncated):
    rows = list(islice(items, limit + 1))
    if len(rows) > limit:
        truncated.append(name)
    return rows[:limit]


def _map_context(maps, limit, context):
    issues = context["issues"]
    try:
        if not maps.root.exists():
            issues.append("map_catalog_missing")
            return None
        active = maps.active()
        if active is not None:
            context["active_map"] = active.reference().model_dump(mode="json")
    except _STORAGE_ERRORS:
        active = None
        issues.append("active_map_unavailable")
    try:
        for index, record in enumerate(maps.records()):
            if index == limit:
                context["truncated"].append("maps")
                break
            context["maps"].append(record.summary())
    except _STORAGE_ERRORS:
        issues.append("map_catalog_unavailable")
    return active.reference() if active is not None else None


def _map_reference(maps, ref):
    try:
        record = maps.get(ref.map_id, ref.revision)
    except CatalogError as exc:
        return ("missing" if str(exc) == "map_not_found" else "unavailable"), None
    except _STORAGE_ERRORS:
        return "unavailable", None
    if record.reference() != ref or record.document.status == "invalid":
        return "mismatch", None
    return "exact", record


def _bindings_context(path, maps, directory, active, limit, context):
    try:
        if not path.exists():
            context["issues"].append("room_map_bindings_missing")
            return
        snapshot = read_bindings(path)
    except (BindingReadError, OSError):
        context["issues"].append("room_map_bindings_unavailable")
        return
    context["bindings_revision"] = snapshot.revision
    selected = _bounded(snapshot.bindings, limit, "bindings", context["truncated"])
    for binding in selected:
        status, record = _map_reference(maps, binding.map)
        if record is not None and (
            not binding.room.exists(directory)
            or not _known_zone(
                (binding.zone_layer_id, binding.zone_id), record.document
            )
        ):
            status = "mismatch"
        context["bindings"].append(
            {
                **binding.model_dump(mode="json"),
                "status": status,
                "active": status == "exact" and binding.map == active,
            }
        )
    if any(row["status"] != "exact" for row in context["bindings"]):
        context["issues"].append("room_map_binding_unresolved")


def _profile_rows(profiles):
    latest: dict[tuple, dict] = {}
    for profile in profiles:
        scope = profile.get("room") or {"room_id": profile["room_id"]}
        key = (profile["template_id"], tuple(sorted(scope.items())))
        if key not in latest or profile["revision"] > latest[key]["revision"]:
            latest[key] = profile
    for profile in latest.values():
        for result in profile["results"]:
            yield profile, result


def _calibration_row(store, profile, result):
    row = {
        "profile_id": profile["id"],
        "revision": profile["revision"],
        "room": profile.get("room") or {"room_id": profile["room_id"]},
        "created_at": profile.get("created_at"),
        **{
            key: result.get(key)
            for key in (
                "capture_id",
                "source_id",
                "plane_id",
                "cabinet_region",
                "image_sha256",
                "width",
                "height",
                "validation_kind",
                "natural_error_cm",
                "natural_check_count",
                "natural_check_status",
                "role",
                "modality",
            )
        },
        "calibration_status": result.get("status"),
        "projection_status": "unavailable",
        "coordinate_frame": None,
        "support_px": [],
        "points": [],
        "sample_basis": None,
        "map_position_available": False,
        "world_pose_available": False,
        "fusion_allowed": False,
        "position_error_bound_m": None,
    }
    if (
        row["calibration_status"] != "validated"
        or row["role"] != "fit"
        or row["modality"] != "rgb"
    ):
        return row
    try:
        support = result["support_px"]
        if not 3 <= len(support) <= 128:
            raise ValueError("calibration_geometry_unavailable")
        pixel = (
            sum(point[0] for point in support) / len(support),
            sum(point[1] for point in support) / len(support),
        )
        reference = PlaneProjection(
            profile_id=profile["id"],
            revision=profile["revision"],
            capture_id=result["capture_id"],
            source_id=result["source_id"],
            image_sha256=result["image_sha256"],
            width=result["width"],
            height=result["height"],
            plane_id=result["plane_id"],
            cabinet_region=result.get("cabinet_region"),
            pixels=[pixel],
        )
        projection = project_measured_plane(profile, reference)
        image = store.image(profile["session_id"], reference.capture_id)
        if sha256(_image_bytes(image)).hexdigest() != reference.image_sha256 or _array(
            image
        ).shape[:2] != (reference.height, reference.width):
            raise ValueError("capture_identity_mismatch")
        current_profile(store, reference)
    except _STORAGE_ERRORS + (IndexError, OverflowError):
        return row
    return {
        **row,
        **projection,
        "projection_status": "local",
        "sample_basis": "support_centroid",
    }


def _calibration_context(store, limit, context):
    # Avoid even creating a lock file if evidence has not been installed.
    try:
        if not (store.path / "state.json").exists():
            context["issues"].append("calibration_profiles_missing")
            return
        if not (store.path / "state.lock").exists():
            context["issues"].append("calibration_profiles_unavailable")
            return
        profiles = store.profiles()
        for profile, result in _bounded(
            _profile_rows(profiles), limit, "calibrations", context["truncated"]
        ):
            row = _calibration_row(store, profile, result)
            context["calibrations"].append(row)
            if (
                row["calibration_status"] == "validated"
                and row["role"] == "fit"
                and (row["modality"] == "rgb" and row["projection_status"] != "local")
            ):
                if "calibration_projection_unavailable" not in context["issues"]:
                    context["issues"].append("calibration_projection_unavailable")
    except _STORAGE_ERRORS + (IndexError, AttributeError):
        context["issues"].append("calibration_profiles_unavailable")


def _placement(maps, item, active):
    placement = item.current_placement
    if placement is None:
        return None, "none", False
    status, record = _map_reference(maps, placement.map)
    if status != "exact":
        return (
            None,
            "map_mismatch" if status == "mismatch" else "map_unavailable",
            False,
        )
    frame = record.document.frame
    if (
        placement.frame_id != frame.id
        or placement.unit != frame.unit
        or tuple(placement.axes) != tuple(frame.axes)
    ):
        return None, "map_mismatch", False
    return placement.model_dump(mode="json"), placement.status, placement.map == active


def _observation(store, row):
    if row["observation_id"] is None:
        return None
    record = store.read_review_record(row["observation_id"])
    if record is None:
        raise ValueError("observation_unavailable")
    evidence, decision = record
    if decision != {
        "decision_id": row["confirmation_id"],
        "object_id": row["object_id"],
        "catalog_revision": row["confirmation_catalog_revision"],
        "association_status": "confirmed",
    }:
        raise ValueError("observation_decision_conflict")
    frame = FrameRef.model_validate(evidence["frame_ref"])
    if frame.source_id != row["source_id"] or frame.captured_ms != row["captured_ms"]:
        raise ValueError("observation_identity_mismatch")
    return {
        "observation_id": row["observation_id"],
        "frame_ref": frame.model_dump(mode="json"),
        "geometry_status": "image_plane_only",
    }


def _objects_context(
    catalog, directory, store, buffer, active, limit, filters, context
):
    reader = ObservationReader(store, context["issues"])
    try:
        if not catalog.path.exists():
            context["issues"].append("object_catalog_missing")
            return
        memory = RoomMemory(catalog, directory, reader, buffer)
        memory.active_map = active
        for index, (item, row) in enumerate(memory.iter_rows(**filters)):
            if index == limit:
                context["truncated"].append("objects")
                break
            placement, status, active_map = _placement(catalog.maps, item, active)
            if status in {"map_mismatch", "map_unavailable"}:
                if "object_placement_unresolved" not in context["issues"]:
                    context["issues"].append("object_placement_unresolved")
            try:
                evidence = _observation(store, row)
                evidence_status = (
                    "stored"
                    if evidence is not None
                    else "unavailable"
                    if not reader.available
                    else "none"
                )
            except _STORAGE_ERRORS:
                evidence, evidence_status = None, "unavailable"
                row["status"] = "conflict"
                if "observation_evidence_unavailable" not in context["issues"]:
                    context["issues"].append("observation_evidence_unavailable")
            context["objects"].append(
                {
                    **row,
                    "placement": placement,
                    "placement_map": item.current_placement.map.model_dump(mode="json")
                    if item.current_placement is not None
                    else None,
                    "placement_status": status,
                    "placement_active_map": active_map,
                    "observation_evidence": evidence,
                    "observation_evidence_status": evidence_status,
                }
            )
    except _STORAGE_ERRORS:
        context["issues"].append("object_or_observation_catalog_unavailable")


def _read_context(limit, filters) -> dict:
    from .api import locations, missions, objects, observations, room_map_bindings

    catalog = objects._object_catalog()
    context: dict[str, Any] = {
        "schema_version": 1,
        "basis": "stored_evidence",
        "issues": [],
        "truncated": [],
        "active_map": None,
        "maps": [],
        "bindings_revision": None,
        "bindings": [],
        "rooms": [],
        "sources": [
            {
                "source_id": key,
                "name": source.name,
                "motion": source.motion,
                "streams": source.streams,
                "availability": "unknown",
                "synchronization": "unknown",
                "world_pose_available": False,
            }
            for key, source in SOURCES.items()
        ],
        "calibrations": [],
        "objects": [],
        "world_fusion_available": False,
    }
    active = _map_context(catalog.maps, limit, context)
    location_path = locations._path()
    try:
        if location_path.exists():
            directory = read_locations(location_path, catalog.maps)
        else:
            directory = Locations()
            context["issues"].append("location_catalog_missing")
    except _STORAGE_ERRORS:
        directory = Locations()
        context["issues"].append("location_catalog_unavailable")
    context["rooms"] = _bounded(
        (
            {
                "building_id": building.id,
                "level_id": level.id,
                "room_id": room.id,
                "name": room.name,
            }
            for building in directory.buildings
            for level in building.levels
            for room in level.rooms
        ),
        limit,
        "rooms",
        context["truncated"],
    )
    _bindings_context(
        room_map_bindings._path(), catalog.maps, directory, active, limit, context
    )
    _calibration_context(missions._calibration_store(), limit, context)
    _objects_context(
        catalog,
        directory,
        observations._store(),
        observations.buffer,
        active,
        limit,
        filters,
        context,
    )
    context["status"] = (
        "partial" if context["issues"] or context["truncated"] else "complete"
    )
    return context


def read_world_context(
    *,
    limit: int = 50,
    name: str | None = None,
    room: str | None = None,
    object_id: str | None = None,
) -> dict:
    if type(limit) is not int or not 1 <= limit <= 100:
        raise ValueError("invalid_world_context_request")
    if object_id is not None:
        _object_id.validate_python(object_id, strict=True)
    if any(
        value is not None and (not value.strip() or len(value) > 128)
        for value in (name, room)
    ):
        raise ValueError("invalid_world_context_request")
    if not _capacity.acquire(blocking=False):
        raise RuntimeError("world_context_busy")
    try:
        return _read_context(
            limit, {"name": name, "room": room, "object_id": object_id}
        )
    finally:
        _capacity.release()
