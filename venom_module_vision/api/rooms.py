"""Private, read-only room context and its exact-version occupancy preview."""

from collections.abc import Callable
from sqlite3 import Error as SqliteError

from fastapi import APIRouter, HTTPException, Request, Response

from ..locations import LocationReadError, read_locations
from ..map_catalog import CatalogError
from ..object_catalog import ObjectError
from ..room_calibration import CalibrationError
from ..room_context import RoomContextError, build_room_context, resolve_room
from ..room_map_bindings import BindingReadError, RoomRef, read_bindings
from ..room_occupancy import build_room_occupancy
from ..shared_space import SharedSpaceCatalog, SpaceError
from ..spatial_map import Digest, Identifier
from . import locations, maps, objects, room_calibration, room_map_bindings
from .maps import _NO_STORE, _operator_view
from .room_visual_variant import router as visual_variant_router

router = APIRouter(prefix="/rooms")
router.include_router(visual_variant_router)


def _call(action: Callable):
    try:
        return action()
    except RoomContextError as exc:
        code = str(exc)
        raise HTTPException(
            404 if code == "unknown_room" else 409, code, headers=_NO_STORE
        ) from None
    except CatalogError as exc:
        if str(exc) == "map_not_found":
            raise HTTPException(404, "map_not_found", headers=_NO_STORE) from None
        raise HTTPException(
            503, "room_context_unavailable", headers=_NO_STORE
        ) from None
    except (
        OSError,
        ImportError,
        SpaceError,
        CalibrationError,
        LocationReadError,
        BindingReadError,
        ValueError,
    ):
        raise HTTPException(
            503, "room_context_unavailable", headers=_NO_STORE
        ) from None


def _context(room):
    catalogue = maps._catalog()
    path = locations._path()
    binding_path = room_map_bindings._path()
    directory = read_locations(path, catalogue)
    bindings = read_bindings(binding_path)
    shared = SharedSpaceCatalog(catalogue)
    try:
        semantic = objects._object_catalog().room_refs(*room.key())
    except (ObjectError, SqliteError, OSError):
        semantic = None
    result = build_room_context(
        catalogue,
        directory,
        bindings,
        shared.spaces(),
        shared.registrations(),
        room_calibration._store().profiles(),
        room,
        semantic,
        reference_layout_path=path.parent / "room-reference-layout.json",
    )
    if bindings != read_bindings(binding_path) or directory != read_locations(
        path, catalogue
    ):
        raise RoomContextError("room_context_changed")
    return result


@router.get("/resolve")
def resolve(
    map_id: Identifier, revision: Identifier, request: Request, response: Response
):
    _operator_view(request, response)

    def read():
        catalogue = maps._catalog()
        return resolve_room(
            catalogue.get(map_id, revision),
            read_locations(locations._path(), catalogue),
            read_bindings(room_map_bindings._path()),
        )

    return _call(read)


@router.get("/context")
def context(
    building_id: Identifier,
    level_id: Identifier,
    room_id: Identifier,
    request: Request,
    response: Response,
):
    _operator_view(request, response)
    result = _call(
        lambda: _context(
            RoomRef(building_id=building_id, level_id=level_id, room_id=room_id)
        )
    )
    response.headers["ETag"] = f'"{result.payload["context_revision"]}"'
    return result.payload


@router.get("/occupancy")
def occupancy(
    building_id: Identifier,
    level_id: Identifier,
    room_id: Identifier,
    context_revision: Digest,
    request: Request,
    response: Response,
):
    _operator_view(request, response)

    def read():
        current = _context(
            RoomRef(building_id=building_id, level_id=level_id, room_id=room_id)
        )
        if current.payload["context_revision"] != context_revision:
            raise RoomContextError("room_context_changed")
        return build_room_occupancy(current)

    return _call(read)
