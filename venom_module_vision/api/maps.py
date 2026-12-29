"""Operator-only map catalogue endpoints. Request bodies contain data, not paths."""

import re
from collections.abc import Callable

from fastapi import APIRouter, HTTPException, Request, Response
from starlette.concurrency import run_in_threadpool

from ..map_catalog import CatalogError, MapCatalog
from ..sources import Contract
from ..spatial_map import (
    MAX_MAP_BYTES,
    Identifier,
    MapDocument,
    MapSizeError,
    decode_map,
)
from ..spatial_registration import RegistrationRequest, register_catalogued

router = APIRouter(prefix="/maps")
_NO_STORE = {"Cache-Control": "no-store"}
_MAX_ACTIVATION_BYTES = 4096
_LOOPBACK_HOST = re.compile(
    r"(?:localhost|127\.0\.0\.1|\[::1\])(?::[0-9]{1,5})?",
    re.IGNORECASE | re.ASCII,
)


def _require_transport_context(request: Request) -> None:
    # Core is available in the integrated host, not in the module's isolated
    # package tests. Load its authoritative transport policy at request time.
    try:
        from venom_core.api.transport_access import (
            is_localhost_request,
            is_same_origin_request,
        )
    except ImportError:
        raise HTTPException(
            503, "operator_policy_unavailable", headers=_NO_STORE
        ) from None

    hosts = request.headers.getlist("host")
    if (
        len(hosts) != 1
        or (is_localhost_request(request) and not _LOOPBACK_HOST.fullmatch(hosts[0]))
        or request.headers.get("sec-fetch-site") in {"cross-site", "same-site"}
        or (request.headers.get("origin") and not is_same_origin_request(request))
    ):
        raise HTTPException(403, "map_operator_access_required", headers=_NO_STORE)


def _require_access(request: Request) -> None:
    _require_transport_context(request)
    try:
        from venom_core.api.transport_access import require_operator_request
    except ImportError:
        raise HTTPException(
            503, "operator_policy_unavailable", headers=_NO_STORE
        ) from None
    try:
        require_operator_request(request)
    except HTTPException as exc:
        raise HTTPException(
            exc.status_code, "map_operator_access_required", headers=_NO_STORE
        ) from None


def _catalog() -> MapCatalog:
    from venom_core.core.module_data_policy import resolve_module_state_path

    return MapCatalog(
        resolve_module_state_path(module_id="vision", file_name="spatial-maps")
    )


def _allow_mutation(operation: str) -> None:
    from venom_core.core.module_data_policy import ensure_module_mutation_allowed

    ensure_module_mutation_allowed(module_id="vision", operation_name=operation)


def _invoke(action: Callable):
    try:
        return action()
    except PermissionError:
        raise HTTPException(403, "map_mutation_denied", headers=_NO_STORE) from None
    except CatalogError as exc:
        code = str(exc)
        statuses = {
            "map_not_found": 404,
            "map_revision_conflict": 409,
            "previous_revision_not_found": 409,
            "map_not_validated": 409,
            "invalid_map_reference": 422,
            "map_storage_corrupt": 503,
        }
        raise HTTPException(statuses.get(code, 503), code, headers=_NO_STORE) from None
    except (OSError, ImportError):
        raise HTTPException(503, "map_catalog_unavailable", headers=_NO_STORE) from None
    except MapSizeError:
        raise HTTPException(413, "map_too_large", headers=_NO_STORE) from None
    except ValueError:
        raise HTTPException(422, "invalid_map_document", headers=_NO_STORE) from None


def _operator_view(request: Request, response: Response) -> None:
    _require_access(request)
    response.headers.update(_NO_STORE)


@router.get("/schema")
def schema():
    return MapDocument.model_json_schema()


@router.get("")
def list_maps(request: Request, response: Response):
    _operator_view(request, response)
    return _invoke(lambda: {"maps": _catalog().summaries()})


@router.get("/active")
def active_map(request: Request, response: Response):
    _operator_view(request, response)

    def read():
        record = _catalog().active()
        return record.model_dump(mode="json") if record else None

    return _invoke(read)


@router.get("/{map_id}/{revision}")
def get_map(map_id: str, revision: str, request: Request, response: Response):
    _operator_view(request, response)
    return _invoke(lambda: _catalog().get(map_id, revision).model_dump(mode="json"))


async def _read_json_body(request: Request, limit: int) -> bytearray:
    if (
        request.headers.get("content-type", "").split(";")[0].strip().lower()
        != "application/json"
    ):
        raise HTTPException(415, "json_required", headers=_NO_STORE)
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > limit:
            raise HTTPException(413, "map_too_large", headers=_NO_STORE)
        data.extend(chunk)
    return data


@router.post("/import")
async def import_map(request: Request, response: Response):
    _operator_view(request, response)
    data = await _read_json_body(request, MAX_MAP_BYTES)

    def write():
        _allow_mutation("import_map")
        document = decode_map(bytes(data))
        return _catalog().import_map(document).summary()

    return await run_in_threadpool(_invoke, write)


class Activation(Contract):
    map_id: Identifier
    revision: Identifier


@router.put(
    "/active",
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {"application/json": {"schema": Activation.model_json_schema()}},
        },
    },
)
async def activate_map(request: Request, response: Response):
    _operator_view(request, response)
    data = await _read_json_body(request, _MAX_ACTIVATION_BYTES)

    def activate():
        item = Activation.model_validate_json(data)
        _allow_mutation("activate_map")
        return _catalog().activate(item.map_id, item.revision).summary()

    return await run_in_threadpool(_invoke, activate)


@router.post("/registration")
async def registration(request: Request, response: Response):
    """Estimate a planar transform without mutating either catalogue revision."""
    _operator_view(request, response)
    data = await _read_json_body(request, 256 * 1024)

    def estimate():
        item = RegistrationRequest.model_validate_json(data)
        return register_catalogued(item, _catalog()).model_dump(mode="json")

    return await run_in_threadpool(_invoke, estimate)
