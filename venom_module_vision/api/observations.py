"""Private operator catalogue observation endpoints."""

import sqlite3
from contextlib import suppress

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from ..locations import location_lock, read_locations, write_locations
from ..object_observations import (
    FrameRef,
    ManualLink,
    ObservationBuffer,
    ObservationError,
    ObservationStore,
    Revoke,
    RoomContext,
    _identity,
)
from ..room_map_bindings import (
    BindingReadError,
    BindingSnapshot,
    RoomMapBinding,
    read_bindings,
)
from ..spatial_capture import CaptureEvidence, ImageEvidence
from ..spatial_map import Identifier
from . import locations, room_map_bindings
from .maps import _allow_mutation, _operator_view

router = APIRouter(prefix="/observations")
buffer = ObservationBuffer()
MAX_DECISION_BODY = 8192


def _store():
    from venom_core.core.module_data_policy import resolve_module_state_path

    return ObservationStore(
        resolve_module_state_path(
            module_id="vision", file_name="object-observations.sqlite3"
        )
    )


def _catalog():
    from .objects import _object_catalog

    return _object_catalog()


def decorate(packet, result, epoch):
    """Best-effort catalogue presentation must never block the camera pipeline."""
    result["observation_capability"] = 1
    # Catalogue failure leaves the detector's original labels usable.
    with suppress(ValueError, OSError, ImportError, sqlite3.Error):
        buffer.receive(packet, result, epoch, _catalog)


async def _body(request, model):
    if (
        request.headers.get("content-type", "").split(";")[0].strip().lower()
        != "application/json"
    ):
        raise HTTPException(415, "json_required")
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > MAX_DECISION_BODY:
            raise HTTPException(413, "observation_request_too_large")
        data.extend(chunk)
    try:
        return model.model_validate_json(data)
    except ValidationError:
        raise HTTPException(422, "invalid_observation_request") from None


def _invoke(action):
    try:
        return action()
    except PermissionError:
        raise HTTPException(403, "observation_mutation_denied") from None
    except ObservationError as exc:
        code = str(exc)
        statuses = {
            "observation_not_found": 404,
            "observation_bbox_invalid": 422,
            "unknown_observed_room": 422,
            "observation_capacity_reached": 507,
        }
        raise HTTPException(statuses.get(code, 409), code) from None
    except (OSError, ImportError, sqlite3.Error):
        raise HTTPException(503, "observation_store_unavailable") from None
    except ValueError as exc:
        code = str(exc)
        if code == "object_not_found":
            raise HTTPException(404, code) from None
        raise HTTPException(409, "catalog_object_revision_conflict") from None


@router.post("/manual-link")
async def manual_link(request: Request, response: Response):
    _operator_view(request, response)
    _invoke(lambda: _allow_mutation("object_observation_link"))
    body = await _body(request, ManualLink)
    return await run_in_threadpool(_invoke, lambda: _link(body))


def _bindings():
    try:
        return read_bindings(room_map_bindings._path())
    except (OSError, BindingReadError):
        # A room confirmation remains useful even when its maps are unavailable.
        return None


def _link(body):
    catalog = _catalog()
    if body.observed_room is None:
        return buffer.link(body, _store(), catalog)
    path = locations._path()
    with location_lock(path):
        try:
            directory = read_locations(path, catalog.maps)
        except (OSError, ValueError):
            raise OSError("location_catalog_unavailable") from None
        labels = {
            (building.id, level.id, room.id): room.name
            for building in directory.buildings
            for level in building.levels
            for room in level.rooms
        }
        name = labels.get(body.observed_room.key())
        if name is None:
            raise ObservationError("unknown_observed_room")
        snapshot = _bindings()
        context = None
        if snapshot is not None:
            context = RoomContext(
                name=name,
                snapshot=BindingSnapshot(
                    revision=snapshot.revision,
                    bindings=[
                        b for b in snapshot.bindings if b.room == body.observed_room
                    ],
                ),
            )
        if not path.exists():
            # Preserve the selected seed room through later map import, just as
            # when the operator creates a room-to-map binding.
            write_locations(path, directory)
        return buffer.link(body, _store(), catalog, context=context)


@router.post("/{observation_id}/revoke")
async def revoke(observation_id: Identifier, request: Request, response: Response):
    _operator_view(request, response)
    _invoke(lambda: _allow_mutation("object_observation_revoke"))
    body = await _body(request, Revoke)
    return await run_in_threadpool(
        _invoke, lambda: buffer.revoke(observation_id, body.decision_id, _store())
    )


@router.get("")
def history(
    object_id: Identifier, request: Request, response: Response, limit: int = 50
):
    _operator_view(request, response)
    if not 1 <= limit <= 100:
        raise HTTPException(422, "observation_limit_invalid")
    return _invoke(lambda: {"observations": _history(object_id, limit)})


def _world_event(row, current):
    """Describe a historical operator decision, never the object's current pose."""
    evidence = row["evidence"]
    if not isinstance(evidence, dict) or _identity(evidence) != row["observation_id"]:
        raise sqlite3.DatabaseError("corrupt observation")
    capture = None
    epoch = None
    if "frame_ref" in evidence:
        try:
            ref = FrameRef.model_validate(evidence["frame_ref"])
        except ValidationError:
            raise sqlite3.DatabaseError("invalid observation frame") from None
        epoch = ref.epoch
        capture = CaptureEvidence(
            source_id=ref.source_id,
            session_id=ref.session_id,
            device_id=ref.device_id,
            transport_epoch=ref.transport_epoch,
            source_frame=ref.source_frame,
            captured_ms=ref.captured_ms,
            sequence=ref.sequence,
            digest_basis="preview_bytes",
            images=(
                ImageEvidence(
                    modality=ref.modality,
                    captured_ms=ref.captured_ms,
                    sha256=ref.sha256,
                ),
            ),
        ).model_dump(mode="json")
    context = row.get("room_context")
    revision = None
    state = "unknown"
    if context:
        snapshot = context["snapshot"]
        revision = snapshot["revision"]
        bindings = [RoomMapBinding.model_validate(b) for b in snapshot["bindings"]]
        room = row["observed_room"]
        if room is None or any(b.room.model_dump() != room for b in bindings):
            raise sqlite3.DatabaseError("inconsistent observation room")
        active = None
        if current is not None:
            active = {b for b in current.bindings if b.room.model_dump() == room}
            if current.revision < revision or (
                current.revision == revision and active != set(bindings)
            ):
                state = "conflict"
                active = None
            else:
                state = "unchanged" if active == set(bindings) else "historical"
        for raw, binding in zip(snapshot["bindings"], bindings, strict=True):
            raw["binding_state"] = (
                "unknown"
                if active is None
                else "unchanged"
                if binding in active
                else "historical"
            )
    return {
        "basis": "operator_decision_event",
        "object_id": row["object_id"],
        "catalog_revision": row["catalog_revision"],
        "decision_ms": row["created_ms"],
        "decision_id": row["decision_id"],
        "association_status": row["association_status"],
        "observation_sha256": row["observation_id"],
        "capture": capture,
        "epoch": epoch,
        "observed_room": row["observed_room"],
        "binding_revision": revision,
        "binding_state": state,
        "geometry": {"status": "unknown", "reason": "no_metric_evidence"},
    }


def _history(object_id, limit):
    rows = _store().history(object_id, limit)
    current = _bindings() if any("room_context" in row for row in rows) else None
    for row in rows:
        row["world_event"] = _world_event(row, current)
    return rows
