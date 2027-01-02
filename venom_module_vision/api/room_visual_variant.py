"""Private operator visual variant selection, independent of room geometry."""

from fastapi import APIRouter, HTTPException, Request, Response
from starlette.concurrency import run_in_threadpool

from ..room_map_bindings import RoomRef
from ..room_reference_layout import QuestSupplement
from ..room_visual_variant import (
    VisualSelectionChange,
    VisualVariantError,
    read_visual_variant,
    save_visual_variant,
)
from ..spatial_map import Identifier
from . import locations
from .maps import _NO_STORE, _allow_mutation, _operator_view, _read_json_body

router = APIRouter()


def _supplement(room: RoomRef):
    # Reuse the current qualified room scope and exact baseline, without changing
    # its model or context revision. Imported lazily to avoid a routing cycle.
    from .rooms import _call, _context

    payload = _call(lambda: _context(room)).payload
    value = payload.get("reference_layout", {}).get("quest_supplement")
    return QuestSupplement.model_validate(value) if value else None


@router.get("/visual-variant")
def get_visual_variant(
    building_id: Identifier,
    level_id: Identifier,
    room_id: Identifier,
    request: Request,
    response: Response,
):
    _operator_view(request, response)
    room = RoomRef(building_id=building_id, level_id=level_id, room_id=room_id)
    return read_visual_variant(locations._path().parent, room, _supplement(room))


@router.put(
    "/visual-variant",
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "application/json": {
                    "schema": VisualSelectionChange.model_json_schema()
                }
            },
        },
    },
)
async def put_visual_variant(
    building_id: Identifier,
    level_id: Identifier,
    room_id: Identifier,
    request: Request,
    response: Response,
):
    _operator_view(request, response)
    body = await _read_json_body(request, 4096)
    room = RoomRef(building_id=building_id, level_id=level_id, room_id=room_id)

    def save():
        change = VisualSelectionChange.model_validate_json(body)
        _allow_mutation("save_room_visual_variant")
        return save_visual_variant(
            locations._path().parent, room, _supplement(room), change
        )

    try:
        return await run_in_threadpool(save)
    except PermissionError:
        raise HTTPException(
            403, "visual_variant_mutation_denied", headers=_NO_STORE
        ) from None
    except VisualVariantError:
        raise HTTPException(
            409, "visual_variant_incompatible", headers=_NO_STORE
        ) from None
    except ValueError:
        raise HTTPException(422, "invalid_visual_variant", headers=_NO_STORE) from None
    except OSError:
        raise HTTPException(
            503, "visual_variant_unavailable", headers=_NO_STORE
        ) from None
