"""Version-conditional room-to-map assignments for the private operator."""

from fastapi import APIRouter, HTTPException, Request, Response
from starlette.concurrency import run_in_threadpool

from ..room_map_bindings import (
    MAX_BINDING_BYTES,
    BindingConflict,
    BindingReadError,
    BindingUpdate,
    read_bindings,
    save_bindings,
)
from . import locations
from .maps import _allow_mutation, _catalog, _operator_view, _read_json_body

router = APIRouter(prefix="/room-map-bindings")


def _path():
    from venom_core.core.module_data_policy import resolve_module_state_path

    return resolve_module_state_path(
        module_id="vision", file_name="room-map-bindings.json"
    )


@router.get("")
def get_bindings(request: Request, response: Response):
    _operator_view(request, response)
    try:
        return read_bindings(_path())
    except (OSError, BindingReadError):
        raise HTTPException(503, "room_map_bindings_unavailable") from None


@router.put("")
async def put_bindings(request: Request, response: Response):
    _operator_view(request, response)
    body = await _read_json_body(request, MAX_BINDING_BYTES)
    try:
        change = BindingUpdate.model_validate_json(body)
        _allow_mutation("save_room_map_bindings")
        return await run_in_threadpool(
            save_bindings, _path(), locations._path(), _catalog(), change
        )
    except PermissionError:
        raise HTTPException(403, "room_map_bindings_mutation_denied") from None
    except BindingConflict:
        raise HTTPException(409, "room_map_bindings_conflict") from None
    except (OSError, BindingReadError):
        raise HTTPException(503, "room_map_bindings_unavailable") from None
    except ValueError:
        raise HTTPException(422, "invalid_room_map_bindings") from None
