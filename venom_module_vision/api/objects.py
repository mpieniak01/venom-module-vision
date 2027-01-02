"""Operator-only catalogue, manual placements, and reviewable map proposals."""

import sqlite3

from fastapi import APIRouter, HTTPException, Request, Response
from starlette.concurrency import run_in_threadpool

from ..map_catalog import CatalogError
from ..object_catalog import ObjectCatalog, ObjectError
from ..object_contracts import (
    CreateObject,
    DecideProposal,
    ImportProposals,
    MergeObject,
    PatchObject,
    RevertObject,
    SetPlacement,
    SplitObject,
)
from ..object_snapshot import (
    MAX_SNAPSHOT_BYTES,
    SnapshotEnvelope,
    export_snapshot,
    restore_snapshot,
)
from ..object_suggestions import suggestions
from ..object_taxonomy import (
    CATEGORIES,
    LABEL_MAPPINGS,
    MAPPING_VERSION,
    ade20k_classes,
)
from ..shared_space import SpaceError
from .maps import _NO_STORE, _allow_mutation, _catalog
from .scans import _operator_only

router = APIRouter(prefix="/objects")
_MAX_BODY = 64 * 1024
_NOT_FOUND = {
    "object_not_found",
    "object_observation_not_found",
    "object_revision_not_found",
    "object_proposal_not_found",
    "map_not_found",
    "space_not_found",
}
_CONFLICT = {
    "object_idempotency_conflict",
    "object_snapshot_conflict",
    "object_observation_review_conflict",
    "object_revision_conflict",
    "object_state_conflict",
    "object_map_reference_mismatch",
    "object_space_reference_mismatch",
    "object_scope_mismatch",
    "object_proposal_conflict",
    "object_map_invalid",
    "object_annotation_reference_mismatch",
}
_STORAGE = {
    "object_storage_corrupt",
    "object_storage_unavailable",
    "object_storage_version_unsupported",
    "map_storage_corrupt",
    "space_storage_corrupt",
}
_INVALID = {
    "invalid_object_request",
    "invalid_object_snapshot",
    "object_frame_mismatch",
    "object_layer_reference_invalid",
    "object_geometry_outside_grid",
    "invalid_map_reference",
    "object_annotation_limit",
    "object_annotation_outside_layer",
}


def _object_catalog() -> ObjectCatalog:
    from venom_core.core.module_data_policy import resolve_module_state_path

    from .room_map_bindings import _path as bindings_path

    return ObjectCatalog(
        resolve_module_state_path(
            module_id="vision", file_name="spatial-objects.sqlite3"
        ),
        _catalog(),
        bindings_path(),
    )


def _call(action):
    try:
        return action()
    except PermissionError:
        raise HTTPException(403, "object_mutation_denied", headers=_NO_STORE) from None
    except (ObjectError, CatalogError, SpaceError) as exc:
        code = str(exc)
        if code in _NOT_FOUND:
            status = 404
        elif code == "object_payload_too_large":
            status = 413
        elif code in _CONFLICT:
            status = 409
        elif code in _INVALID:
            status = 422
        else:
            status = 503
            if code not in _STORAGE:
                code = "object_storage_unavailable"
        raise HTTPException(status, code, headers=_NO_STORE) from None
    except (ImportError, OSError, sqlite3.Error):
        raise HTTPException(
            503, "object_storage_unavailable", headers=_NO_STORE
        ) from None
    except ValueError:
        raise HTTPException(422, "invalid_object_request", headers=_NO_STORE) from None


def _query(request, allowed):
    values = {}
    for key, value in request.query_params.multi_items():
        if key in values or key not in allowed or len(value) > 128:
            raise HTTPException(422, "invalid_object_request", headers=_NO_STORE)
        if key == "limit":
            if (
                not value.isascii()
                or not value.isdecimal()
                or len(value) > 3
                or not 1 <= int(value) <= 100
            ):
                raise HTTPException(422, "invalid_object_request", headers=_NO_STORE)
            value = int(value)
        values[key] = value
    return values


async def _read_json(request, maximum):
    if (
        request.headers.get("content-type", "").split(";")[0].strip().lower()
        != "application/json"
    ):
        raise HTTPException(415, "json_required", headers=_NO_STORE)
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > maximum:
            raise HTTPException(413, "object_payload_too_large", headers=_NO_STORE)
        body.extend(chunk)
    return body


async def _mutate(request, response, model, method, *args):
    _operator_only(request, response)
    body = await _read_json(request, _MAX_BODY)

    def write():
        _allow_mutation(f"object_{method}")
        item = model.model_validate_json(body)
        return getattr(_object_catalog(), method)(*args, item)

    return await run_in_threadpool(_call, write)


@router.get("/categories")
def categories(request: Request, response: Response):
    _operator_only(request, response)
    return {
        "schema_version": 1,
        "mapping_version": MAPPING_VERSION,
        "categories": CATEGORIES,
        "model_classes": {"ade20k": ade20k_classes()},
    }


@router.get("/label-mappings")
def label_mappings(request: Request, response: Response):
    _operator_only(request, response)
    return {
        "schema_version": 1,
        "mapping_version": MAPPING_VERSION,
        "mappings": LABEL_MAPPINGS,
    }


@router.get("")
def list_objects(request: Request, response: Response):
    _operator_only(request, response)
    values = _query(
        request,
        {
            "category_id",
            "map_id",
            "building_id",
            "level_id",
            "room_id",
            "state",
            "cursor",
            "limit",
        },
    )
    return _call(lambda: _object_catalog().list(**values))


@router.post("")
async def create(request: Request, response: Response):
    return await _mutate(request, response, CreateObject, "create")


@router.get("/proposals")
def proposals(request: Request, response: Response):
    _operator_only(request, response)
    values = _query(request, {"map_id", "cursor", "limit"})
    return _call(lambda: _object_catalog().proposals(**values))


@router.post("/import-proposals")
async def import_proposals(request: Request, response: Response):
    return await _mutate(request, response, ImportProposals, "import_proposals")


@router.post("/proposals/{proposal_id}/decision")
async def decide_proposal(proposal_id: str, request: Request, response: Response):
    return await _mutate(
        request, response, DecideProposal, "decide_proposal", proposal_id
    )


@router.get("/export")
def export_catalog(request: Request, response: Response):
    _operator_only(request, response)
    return _call(lambda: export_snapshot(_object_catalog()))


@router.post("/import")
async def restore_catalog(request: Request, response: Response):
    _operator_only(request, response)
    body = await _read_json(request, MAX_SNAPSHOT_BYTES)

    def write():
        _allow_mutation("object_import")
        return restore_snapshot(
            _object_catalog(), SnapshotEnvelope.model_validate_json(body)
        )

    return await run_in_threadpool(_call, write)


@router.get("/suggestions")
def candidate_suggestions(request: Request, response: Response):
    from .observations import _store

    _operator_only(request, response)
    values = _query(request, {"observation_id", "decision_id", "cursor", "limit"})
    if "observation_id" not in values:
        raise HTTPException(422, "invalid_object_request", headers=_NO_STORE)
    return _call(lambda: suggestions(_object_catalog(), _store(), **values))


@router.get("/{object_id}/memory")
def object_memory(object_id: str, request: Request, response: Response):
    from ..room_memory import read_memory

    _operator_only(request, response)
    _query(request, set())
    items = _call(lambda: read_memory(object_id=object_id))
    if not items:
        raise HTTPException(404, "object_not_found", headers=_NO_STORE)
    return items[0]


@router.get("/{object_id}")
def get_object(object_id: str, request: Request, response: Response):
    _operator_only(request, response)
    return _call(lambda: _object_catalog().get(object_id))


@router.patch("/{object_id}")
async def patch(object_id: str, request: Request, response: Response):
    return await _mutate(request, response, PatchObject, "patch", object_id)


@router.get("/{object_id}/history")
def history(object_id: str, request: Request, response: Response):
    _operator_only(request, response)
    values = _query(request, {"cursor", "limit"})
    return _call(lambda: _object_catalog().history(object_id, **values))


@router.get("/{object_id}/placements")
def placements(object_id: str, request: Request, response: Response):
    _operator_only(request, response)
    values = _query(request, {"cursor", "limit"})
    return _call(lambda: _object_catalog().placements(object_id, **values))


@router.post("/{object_id}/placements")
async def placement(object_id: str, request: Request, response: Response):
    return await _mutate(request, response, SetPlacement, "place", object_id)


@router.post("/{object_id}/revert")
async def revert(object_id: str, request: Request, response: Response):
    return await _mutate(request, response, RevertObject, "revert", object_id)


@router.post("/{object_id}/merge")
async def merge(object_id: str, request: Request, response: Response):
    return await _mutate(request, response, MergeObject, "merge", object_id)


@router.post("/{object_id}/split")
async def split(object_id: str, request: Request, response: Response):
    return await _mutate(request, response, SplitObject, "split", object_id)
