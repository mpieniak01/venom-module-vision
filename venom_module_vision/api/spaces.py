"""Operator-only shared-space and registration catalogue endpoints."""

from collections.abc import Callable

from fastapi import APIRouter, HTTPException, Request, Response
from starlette.concurrency import run_in_threadpool

from ..map_catalog import CatalogError
from ..shared_space import (
    MAX_REQUEST_BYTES,
    RegistrationSubmission,
    SharedSpaceCatalog,
    SpaceError,
    SpaceRequest,
)
from .maps import (
    _NO_STORE,
    _allow_mutation,
    _catalog,
    _invoke,
    _operator_view,
    _read_json_body,
)

router = APIRouter(prefix="/spaces")


def _store() -> SharedSpaceCatalog:
    return SharedSpaceCatalog(_catalog())


def _call(action: Callable):
    def invoke():
        try:
            return action()
        except SpaceError as exc:
            code = str(exc)
            statuses = {
                "registration_not_found": 404,
                "space_not_found": 404,
                "space_storage_corrupt": 503,
                "space_revision_conflict": 409,
                "registration_conflict": 409,
                "space_map_reference_mismatch": 409,
                "space_target_reference_mismatch": 409,
                "space_scope_mismatch": 409,
                "space_reference_unqualified": 409,
            }
            raise HTTPException(
                statuses.get(code, 422), code, headers=_NO_STORE
            ) from None

        except CatalogError:
            raise
        except ValueError:
            raise HTTPException(
                422, "invalid_space_document", headers=_NO_STORE
            ) from None

    return _invoke(invoke)


@router.get("/registrations")
def list_registrations(request: Request, response: Response):
    _operator_view(request, response)
    return _call(
        lambda: {
            "registrations": [
                {
                    "registration_id": item.registration_id,
                    "sha256": item.sha256,
                    "status": item.record.status,
                    "reason": item.record.reason,
                    "source": item.record.result.source,
                    "target": item.record.result.target,
                }
                for item in _store().registrations()
            ]
        }
    )


@router.post("/registrations")
async def save_registration(request: Request, response: Response):
    _operator_view(request, response)
    body = await _read_json_body(request, MAX_REQUEST_BYTES)

    def save():
        item = RegistrationSubmission.model_validate_json(body)
        _allow_mutation("store_spatial_registration")
        return _store().store_registration(item)

    return await run_in_threadpool(_call, save)


@router.get("/registrations/{registration_id}")
def get_registration(registration_id: str, request: Request, response: Response):
    _operator_view(request, response)
    return _call(lambda: _store().registration(registration_id))


@router.get("")
def list_spaces(request: Request, response: Response):
    _operator_view(request, response)
    return _call(lambda: {"spaces": _store().spaces()})


@router.post("")
async def save_space(request: Request, response: Response):
    _operator_view(request, response)
    body = await _read_json_body(request, MAX_REQUEST_BYTES)

    def save():
        item = SpaceRequest.model_validate_json(body)
        _allow_mutation("store_shared_space")
        return _store().store_space(item)

    return await run_in_threadpool(_call, save)


@router.get("/revisions/{space_id}/{revision}")
def get_space(space_id: str, revision: str, request: Request, response: Response):
    _operator_view(request, response)
    return _call(lambda: _store().space(space_id, revision))
