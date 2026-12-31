"""Local operator settings for reusable spatial names."""

from fastapi import APIRouter, HTTPException, Request, Response
from starlette.concurrency import run_in_threadpool

from ..locations import LocationStorageError, Locations, read_locations, save_locations
from ..sources import Contract
from .maps import _allow_mutation, _catalog, _operator_view, _read_json_body

router = APIRouter(prefix="/locations")


class LocationUpdate(Contract):
    expected: Locations
    updated: Locations


def _path():
    from venom_core.core.module_data_policy import resolve_module_state_path

    return resolve_module_state_path(module_id="vision", file_name="locations.json")


@router.get("")
def get_locations(request: Request, response: Response):
    _operator_view(request, response)
    try:
        return read_locations(_path(), _catalog())
    except (OSError, ValueError):
        raise HTTPException(503, "location_catalog_unavailable") from None


@router.put("")
async def put_locations(request: Request, response: Response):
    _operator_view(request, response)
    body = await _read_json_body(request, 512 * 1024 + 128)
    try:
        change = LocationUpdate.model_validate_json(body)
        _allow_mutation("save_locations")
        return await run_in_threadpool(
            save_locations, _path(), _catalog(), change.expected, change.updated
        )
    except PermissionError:
        raise HTTPException(403, "location_mutation_denied") from None
    except ValueError as exc:
        if str(exc) == "location_catalog_conflict":
            raise HTTPException(409, "location_catalog_conflict") from None
        raise HTTPException(422, "invalid_locations") from None
    except (OSError, LocationStorageError):
        raise HTTPException(503, "location_catalog_unavailable") from None
