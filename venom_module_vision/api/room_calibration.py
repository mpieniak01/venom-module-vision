"""Private, operator-driven natural room calibration. No device control."""

from hashlib import sha256

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import TypeAdapter, ValidationError
from starlette.concurrency import run_in_threadpool

from ..locations import LocationReadError, read_locations
from ..room_calibration import (
    TEMPLATE_ID,
    Begin,
    CalibrationError,
    CaptureRequest,
    Correspondences,
    Measurements,
    RoomCalibrationStore,
    StationHeadingCorrection,
    StationRequest,
    VerifyRequest,
    VerifyStored,
    _validate_capture_image,
    _validate_point_bounds,
    capture_live,
    room_calibration_path,
    template,
)
from ..sources import Contract, Id
from . import locations, maps
from .maps import _allow_mutation
from .scans import _NO_STORE, _operator_only, _read_json

router = APIRouter(prefix="/room-calibration")
_verify = TypeAdapter(VerifyRequest | VerifyStored)


class Empty(Contract):
    pass


def _store():
    return RoomCalibrationStore(room_calibration_path())


def _invoke(action):
    try:
        return action()
    except PermissionError:
        raise HTTPException(
            403, "room_calibration_mutation_denied", headers=_NO_STORE
        ) from None
    except CalibrationError as exc:
        code = str(exc)
        statuses = {
            "session_not_found": 404,
            "profile_not_found": 404,
            "capture_not_found": 404,
            "station_not_found": 404,
            "reference_not_found": 404,
            "unknown_room": 404,
            "template_not_found": 404,
            "live_capture_unavailable": 409,
            "ambiguous_live_capture": 409,
            "duplicate_capture": 409,
            "session_committed": 409,
            "validation_required": 409,
            "profile_revision_conflict": 409,
            "verification_requires_new_capture": 409,
            "station_scene_in_use": 409,
            "station_in_use": 409,
            "station_heading_clone_required": 409,
            "station_heading_evidence_changed": 409,
            "station_heading_conflict": 409,
            "station_calibration_incomplete": 409,
            "calibration_storage_corrupt": 503,
            "calibration_storage_limit": 507,
            "calibration_image_capacity": 507,
            "calibration_capture_capacity": 507,
            "calibration_station_capacity": 507,
            "calibration_session_capacity": 507,
            "calibration_profile_capacity": 507,
            "invalid_reference_manifest": 503,
            "reference_digest_mismatch": 503,
            "capture_digest_mismatch": 503,
        }
        safe = (
            code
            if code in statuses or (code.isidentifier() and len(code) < 70)
            else "invalid_room_calibration"
        )
        raise HTTPException(statuses.get(safe, 422), safe, headers=_NO_STORE) from None
    except (OSError, ImportError, LocationReadError):
        raise HTTPException(
            503, "room_calibration_unavailable", headers=_NO_STORE
        ) from None
    except (ValueError, KeyError):
        raise HTTPException(
            422, "invalid_room_calibration", headers=_NO_STORE
        ) from None


def _operator(request, response, action=None):
    _operator_only(request, response)
    if action:
        _invoke(lambda: _allow_mutation(action))


async def _body(request, model):
    data = await _read_json(request, 16384)
    try:
        return model.model_validate_json(data)
    except ValidationError:
        raise HTTPException(
            422, "invalid_room_calibration_request", headers=_NO_STORE
        ) from None


async def _run(action):
    return await run_in_threadpool(_invoke, action)


async def _live_capture(item):
    if item.native_resolution:
        from ..room_calibration_xiaomi import capture_xiaomi_native

        try:
            info, image = await capture_xiaomi_native(item)
        except CalibrationError as exc:
            raise HTTPException(409, str(exc), headers=_NO_STORE) from None
    else:
        info, image = await _run(lambda: capture_live(item))
    if item.source_id == "xiaomi":
        from ..room_calibration_xiaomi import attach_xiaomi_capture_state

        await attach_xiaomi_capture_state(info)
    return info, image


def _rooms():
    catalogue = maps._catalog()
    directory = read_locations(locations._path(), catalogue)
    return [
        {
            "room": {
                "building_id": building.id,
                "level_id": level.id,
                "room_id": room.id,
            },
            "label": f"{building.name} · {level.name} · {room.name}",
        }
        for building in directory.buildings
        for level in building.levels
        for room in level.rooms
    ]


@router.get("/templates")
def templates(request: Request, response: Response):
    _operator(request, response)

    def perform():
        try:
            rooms = _rooms()
        except (OSError, ValueError, ImportError, LocationReadError):
            rooms = []
        return {"templates": [template(_store().references.public())], "rooms": rooms}

    return _invoke(perform)


@router.get("/templates/{template_id}/references/{reference_id}/image")
def reference_image(
    template_id: Id, reference_id: Id, request: Request, response: Response
):
    _operator(request, response)
    if template_id != TEMPLATE_ID:
        raise HTTPException(404, "template_not_found", headers=_NO_STORE)
    return _invoke(lambda: {"image": _store().references.image(reference_id)})


@router.get("/sessions")
def sessions(request: Request, response: Response):
    _operator(request, response)
    return _invoke(lambda: {"sessions": _store().sessions()})


@router.post("/sessions")
async def begin(request: Request, response: Response):
    _operator(request, response, "room_calibration_begin")
    item = await _body(request, Begin)

    def perform():
        if item.room and item.room.model_dump(mode="json") not in [
            row["room"] for row in _rooms()
        ]:
            raise CalibrationError("unknown_room")
        return _store().begin(item)

    return await _run(perform)


@router.get("/sessions/{session_id}")
def session(session_id: Id, request: Request, response: Response):
    _operator(request, response)
    return _invoke(lambda: _store().get_session(session_id))


@router.delete("/sessions/{session_id}")
async def delete_session(session_id: Id, request: Request, response: Response):
    _operator(request, response, "room_calibration_delete_session")
    return await _run(lambda: _store().delete_session(session_id))


@router.patch("/sessions/{session_id}/measurements")
async def measurements(session_id: Id, request: Request, response: Response):
    _operator(request, response, "room_calibration_measurements")
    item = await _body(request, Measurements)
    return await _run(lambda: _store().measure(session_id, item))


@router.post("/sessions/{session_id}/captures")
async def captures(session_id: Id, request: Request, response: Response):
    _operator(request, response, "room_calibration_capture")
    item = await _body(request, CaptureRequest)

    store = await _run(_store)
    await _run(lambda: store.get_session(session_id))
    info, image = await _live_capture(item)
    return await _run(lambda: store.add_capture(session_id, item, info, image))


@router.patch("/sessions/{session_id}/stations")
async def upsert_station(session_id: Id, request: Request, response: Response):
    _operator(request, response, "room_calibration_station")
    item = await _body(request, StationRequest)
    return await _run(lambda: _store().upsert_station(session_id, item))


@router.patch("/sessions/{session_id}/stations/{station_id}/heading-correction")
async def correct_station_heading(
    session_id: Id, station_id: Id, request: Request, response: Response
):
    _operator(request, response, "room_calibration_station_heading_correction")
    item = await _body(request, StationHeadingCorrection)
    return await _run(
        lambda: _store().correct_station_heading(session_id, station_id, item)
    )


@router.delete("/sessions/{session_id}/stations/{station_id}")
async def delete_station(
    session_id: Id, station_id: Id, request: Request, response: Response
):
    _operator(request, response, "room_calibration_delete_station")
    return await _run(lambda: _store().delete_station(session_id, station_id))


@router.get("/sessions/{session_id}/captures/{capture_id}/image")
def capture_image(session_id: Id, capture_id: Id, request: Request, response: Response):
    _operator(request, response)
    return _invoke(lambda: {"image": _store().image(session_id, capture_id)})


@router.delete("/sessions/{session_id}/captures/{capture_id}")
async def delete_capture(
    session_id: Id, capture_id: Id, request: Request, response: Response
):
    _operator(request, response, "room_calibration_delete_capture")
    return await _run(lambda: _store().delete_capture(session_id, capture_id))


@router.patch("/sessions/{session_id}/correspondences")
async def correspond(session_id: Id, request: Request, response: Response):
    _operator(request, response, "room_calibration_correspondences")
    item = await _body(request, Correspondences)
    return await _run(lambda: _store().correspond(session_id, item))


@router.post("/sessions/{session_id}/solve")
async def solve(session_id: Id, request: Request, response: Response):
    _operator(request, response, "room_calibration_solve")
    await _body(request, Empty)
    return await _run(lambda: _store().solve(session_id))


@router.post("/sessions/{session_id}/validate")
async def validate(session_id: Id, request: Request, response: Response):
    _operator(request, response, "room_calibration_validate")
    await _body(request, Empty)
    return await _run(lambda: _store().solve(session_id, validate=True))


@router.post("/sessions/{session_id}/commit")
async def commit(session_id: Id, request: Request, response: Response):
    _operator(request, response, "room_calibration_commit")
    await _body(request, Empty)
    return await _run(lambda: _store().commit(session_id))


@router.get("/profiles")
def profiles(request: Request, response: Response):
    _operator(request, response)
    return _invoke(lambda: {"profiles": _store().profiles()})


@router.get("/profiles/{profile_id}")
def profile(profile_id: Id, request: Request, response: Response):
    _operator(request, response)
    return _invoke(lambda: _store().get_profile(profile_id))


@router.post("/profiles/{profile_id}/verify")
async def verify(profile_id: Id, request: Request, response: Response):
    _operator(request, response)
    try:
        item = _verify.validate_json(await _read_json(request, 16384))
    except ValidationError:
        raise HTTPException(
            422, "invalid_room_calibration_request", headers=_NO_STORE
        ) from None

    store = await _run(_store)
    existing = await _run(lambda: store.get_profile(profile_id))
    if isinstance(item, VerifyStored):

        def verify_stored():
            current = store.get_session(item.session_id)
            if (existing["room"], existing["room_id"], existing["template_id"]) != (
                current["room"],
                current["room_id"],
                current["template_id"],
            ):
                raise CalibrationError("verification_room_mismatch")
            return store.verify_capture(
                profile_id, store._capture(current, item.capture_id)
            )

        return await _run(verify_stored)
    data = CaptureRequest(
        source_id=item.source_id,
        frame_ref=item.frame_ref,
        plane_id=item.plane_id,
        role="check",
        modality=item.modality,
    )
    info, image = await _live_capture(data)

    def verify_live():
        raw, digest = _validate_capture_image(info, image)
        capture = {
            **info,
            "id": sha256(raw).hexdigest()[:32],
            "image_sha256": digest,
            "plane_id": item.plane_id,
            "cabinet_region": item.cabinet_region,
            "role": "check",
            "confirmed": True,
            "points": item.points,
            "tape": item.tape.model_dump(mode="json") if item.tape else None,
        }
        _validate_point_bounds(capture, capture["points"], capture["tape"])
        return store.verify_capture(profile_id, capture)

    return await _run(verify_live)
