"""Private offline reconstruction jobs over committed capture bundles."""

import json
import os
import re
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import BoundedSemaphore
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Query, Request, Response
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from ..capture_reconstruction import (
    Archive,
    BuildSettings,
    GroupBuildSettings,
    build,
    build_group,
    group_digest,
)
from ..scan_coverage import operation_coverage
from ..sources import Id
from ..spatial_map import Digest, Identifier, canonical_json, decode_map
from ..spatial_registration import (
    SpatialRegistrationRequest,
    register_spatial,
    verify_spatial_basis,
)
from .maps import _allow_mutation, _catalog
from .maps import _invoke as map_invoke
from .reconstruction_history import read_history
from .scans import _NO_STORE, _operator_only, _read_json, _store
from .scans import _invoke as scan_invoke

router = APIRouter(prefix="/reconstruction")
_SLOT = BoundedSemaphore(1)
_MEDIA = {
    "map": "application/json",
    "report": "application/json",
    "ply": "application/octet-stream",
    "glb": "model/gltf-binary",
    "scene_glb": "model/gltf-binary",
    "depth_glb": "model/gltf-binary",
}
_MAX_STORAGE_BYTES = 256 * 1024 * 1024
_MAX_SUMMARY_BYTES = 512 * 1024


def _root() -> Path:
    from venom_core.core.module_data_policy import resolve_module_state_path

    return resolve_module_state_path(
        module_id="vision", file_name="capture-reconstructions"
    )


def _bundle(capture_id):
    store = _store()
    view = scan_invoke(store.read_bundle, capture_id)
    session = scan_invoke(store.get, view.session_id)
    return Archive(
        view.manifest,
        lambda artifact_id: scan_invoke(
            store.read_bundle_artifact, capture_id, artifact_id
        ),
        manifest_sha256=view.manifest_sha256,
        room={
            "building": session.building_id,
            "level": session.level_id,
            "room": session.room_id,
        },
        scene_map_ref=view.map.model_dump(mode="json") if view.map else None,
    )


def _capture_directory(capture_id):
    return _root() / capture_id


def _read_summary(path):
    try:
        with (path / "summary.json").open("rb") as stream:
            data = stream.read(_MAX_SUMMARY_BYTES + 1)
        if len(data) > _MAX_SUMMARY_BYTES:
            raise ValueError("reconstruction_summary_too_large")
        value = json.loads(data)
        if value["result_id"] != path.name:
            raise ValueError("reconstruction_identity_mismatch")
        if "group_id" in value:
            if (
                value["group_id"] != path.parent.name
                or value["operation_id"] != path.parent.parent.name
            ):
                raise ValueError("reconstruction_identity_mismatch")
        elif value["capture_id"] != path.parent.name:
            raise ValueError("reconstruction_identity_mismatch")
        return value
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise HTTPException(
            503, "reconstruction_storage_corrupt", headers=_NO_STORE
        ) from exc


def _latest(capture_id, archive_digest):
    folder = _capture_directory(capture_id)
    try:
        path = max(
            (
                path
                for path in folder.iterdir()
                if path.is_dir() and re.fullmatch(r"[a-f0-9]{64}", path.name)
            ),
            key=lambda path: path.stat().st_mtime_ns,
            default=None,
        )
    except FileNotFoundError:
        path = None
    if path:
        summary = _read_summary(path)
        if summary["capture_sha256"] != archive_digest:
            raise HTTPException(409, "capture_reconstruction_stale", headers=_NO_STORE)
        return summary
    return {"capture_id": capture_id, "status": "not_built"}


def _save(capture_id, summary, artifacts):
    return _save_to(_capture_directory(capture_id), summary, artifacts)


def _save_to(folder, summary, artifacts):
    destination = folder / summary["result_id"]
    if destination.exists():
        existing = _read_summary(destination)
        if existing != summary:
            raise HTTPException(
                503, "reconstruction_result_conflict", headers=_NO_STORE
            )
        for kind, body in artifacts.items():
            path = destination / kind
            with path.open("rb") as stream:
                if stream.read(len(body) + 1) != body:
                    raise HTTPException(
                        503, "reconstruction_artifact_corrupt", headers=_NO_STORE
                    )
        return existing
    data = canonical_json(summary)
    existing_size = sum(
        path.stat().st_size for path in _root().rglob("*") if path.is_file()
    )
    if (
        existing_size + len(data) + sum(map(len, artifacts.values()))
        > _MAX_STORAGE_BYTES
    ):
        raise HTTPException(507, "reconstruction_storage_capacity", headers=_NO_STORE)
    folder.mkdir(parents=True, exist_ok=True)
    # Rename a complete immutable result in a single filesystem operation.
    with TemporaryDirectory(prefix="staging-", dir=folder) as temp:
        staged = Path(temp) / "result"
        staged.mkdir()
        for kind, body in artifacts.items():
            (staged / kind).write_bytes(body)
        (staged / "summary.json").write_bytes(data)
        os.rename(staged, destination)
    return summary


def _invoke(action):
    try:
        return action()
    except HTTPException:
        raise
    except PermissionError as exc:
        raise HTTPException(
            403, "reconstruction_mutation_denied", headers=_NO_STORE
        ) from exc
    except (OSError, ImportError) as exc:
        raise HTTPException(
            503, "reconstruction_storage_unavailable", headers=_NO_STORE
        ) from exc
    except (ValueError, KeyError, TypeError) as exc:
        raise HTTPException(
            422, "invalid_capture_reconstruction", headers=_NO_STORE
        ) from exc


@router.get("/captures/{capture_id}")
def status(capture_id: Id, request: Request, response: Response):
    _operator_only(request, response)
    return _invoke(lambda: _latest(capture_id, _bundle(capture_id).digest))


@router.post("/captures/{capture_id}/build")
async def reconstruct(capture_id: Id, request: Request, response: Response):
    _operator_only(request, response)
    _invoke(lambda: _allow_mutation("capture_reconstruction_build"))
    data = await _read_json(request, 4096)
    try:
        settings = BuildSettings.model_validate_json(data)
    except ValidationError as exc:
        raise HTTPException(
            422, "invalid_reconstruction_settings", headers=_NO_STORE
        ) from exc
    if not _SLOT.acquire(blocking=False):
        raise HTTPException(
            429, "reconstruction_busy", headers={**_NO_STORE, "Retry-After": "2"}
        )

    def run():
        archive = _bundle(capture_id)
        summary, artifacts = build(archive, settings)
        return _save(capture_id, summary, artifacts)

    try:
        return await run_in_threadpool(_invoke, run)
    finally:
        _SLOT.release()


def _artifact(capture_id, result_id, kind):
    archive = _bundle(capture_id)
    path = _capture_directory(capture_id) / result_id
    if not path.is_dir():
        raise HTTPException(404, "reconstruction_not_found", headers=_NO_STORE)
    summary = _read_summary(path)
    if summary["capture_sha256"] != archive.digest:
        raise HTTPException(409, "capture_reconstruction_stale", headers=_NO_STORE)
    return _read_artifact(path, summary, kind)


def _read_artifact(path, summary, kind):
    info = next((item for item in summary["artifacts"] if item["kind"] == kind), None)
    if info is None or kind not in _MEDIA:
        raise HTTPException(404, "reconstruction_artifact_not_found", headers=_NO_STORE)
    size = info["size_bytes"]
    if not 0 <= size <= _MAX_STORAGE_BYTES:
        raise HTTPException(503, "reconstruction_storage_corrupt", headers=_NO_STORE)
    with (path / kind).open("rb") as stream:
        data = stream.read(size + 1)
    if len(data) != size or sha256(data).hexdigest() != info["sha256"]:
        raise HTTPException(503, "reconstruction_artifact_corrupt", headers=_NO_STORE)
    return data


@router.get("/captures/{capture_id}/results/{result_id}/artifacts/{kind}")
def artifact(
    capture_id: Id, result_id: Digest, kind: str, request: Request, response: Response
):
    _operator_only(request, response)
    data = _invoke(lambda: _artifact(capture_id, result_id, kind))
    extension = "json" if kind in ("map", "report") else kind
    return Response(
        data,
        media_type=_MEDIA[kind],
        headers={
            **_NO_STORE,
            "Content-Disposition": f'attachment; filename="{kind}.{extension}"',
        },
    )


@router.get("/captures/{capture_id}/results/{result_id}/preview")
def preview(capture_id: Id, result_id: Digest, request: Request, response: Response):
    _operator_only(request, response)

    def perform():
        data = _artifact(capture_id, result_id, "map")
        document = decode_map(data)
        return {
            "document": document.model_dump(mode="json"),
            "sha256": document.digest(),
        }

    return _invoke(perform)


@router.post("/captures/{capture_id}/results/{result_id}/registration/preview")
async def registration_preview(
    capture_id: Id, result_id: Digest, request: Request, response: Response
):
    """Fit independent metric controls without creating a room registration."""
    _operator_only(request, response)
    body = await _read_json(request, 128 * 1024)

    def perform():
        item = SpatialRegistrationRequest.model_validate_json(body)
        document = decode_map(_artifact(capture_id, result_id, "map"))
        verify_spatial_basis(item.source, document, document.digest())
        target = map_invoke(
            lambda: _catalog().get(item.target.map_id, item.target.revision)
        )
        verify_spatial_basis(item.target, target.document, target.sha256)
        if any(
            getattr(document, field) is not None
            and getattr(target.document, field) is not None
            and getattr(document, field) != getattr(target.document, field)
            for field in ("building", "level", "room")
        ):
            raise ValueError("registration_map_scope_mismatch")
        return register_spatial(item)

    return await run_in_threadpool(_invoke, perform)


def _group(operation_id, group_id):
    # Recompute server-verified correspondences. The UI supplies only the group ID.
    from .spaces import _call
    from .spaces import _store as _spaces

    coverage = scan_invoke(
        operation_coverage,
        _store(),
        operation_id,
        _call(lambda: _spaces().registrations()),
        _catalog(),
    )
    group = next(
        (item for item in coverage["groups"] if item["group_id"] == group_id), None
    )
    if group is None:
        raise HTTPException(404, "reconstruction_group_not_found", headers=_NO_STORE)
    return group


def _group_folder(operation_id, group_id):
    # Separate namespace: operation results never replace individual capture results.
    return _root() / "operations" / operation_id / group_id


_GROUP_PATH = "/operations/{operation_id}/groups/{group_id}"


@router.get(_GROUP_PATH)
def group_status(
    operation_id: Id, group_id: Digest, request: Request, response: Response
):
    _operator_only(request, response)

    def perform():
        group = _group(operation_id, group_id)
        folder = _group_folder(operation_id, group_id)
        if folder.is_dir():
            path = max(
                (
                    path
                    for path in folder.iterdir()
                    if path.is_dir() and re.fullmatch(r"[a-f0-9]{64}", path.name)
                ),
                key=lambda path: path.stat().st_mtime_ns,
                default=None,
            )
            if path:
                summary = _read_summary(path)
                summary["stale"] = summary["group_sha256"] != group_digest(group)
                return summary
        return {
            "operation_id": operation_id,
            "group_id": group_id,
            "status": "not_built",
        }

    return _invoke(perform)


@router.post(_GROUP_PATH + "/build")
async def reconstruct_group(
    operation_id: Id, group_id: Digest, request: Request, response: Response
):
    _operator_only(request, response)
    _invoke(lambda: _allow_mutation("capture_reconstruction_build"))
    body = await _read_json(request, 4096)
    try:
        settings = GroupBuildSettings.model_validate_json(body)
    except ValidationError as exc:
        raise HTTPException(
            422, "invalid_reconstruction_settings", headers=_NO_STORE
        ) from exc
    if not _SLOT.acquire(blocking=False):
        raise HTTPException(
            429, "reconstruction_busy", headers={**_NO_STORE, "Retry-After": "2"}
        )

    def perform():
        group = _group(operation_id, group_id)
        report, artifacts = build_group(operation_id, group, _bundle, settings)
        return _save_to(_group_folder(operation_id, group_id), report, artifacts)

    try:
        return await run_in_threadpool(_invoke, perform)
    finally:
        _SLOT.release()


def _group_output(operation_id, group_id, result_id, kind):
    scan_invoke(_store().attempts, operation_id)
    path = _group_folder(operation_id, group_id) / result_id
    if not path.is_dir():
        raise HTTPException(404, "reconstruction_not_found", headers=_NO_STORE)
    summary = _read_summary(path)
    return _read_artifact(path, summary, kind)


@router.get(_GROUP_PATH + "/results/{result_id}/artifacts/{kind}")
def group_artifact(
    operation_id: Id,
    group_id: Digest,
    result_id: Digest,
    kind: str,
    request: Request,
    response: Response,
):
    _operator_only(request, response)
    data = _invoke(lambda: _group_output(operation_id, group_id, result_id, kind))
    extension = "json" if kind in ("map", "report") else kind
    return Response(
        data,
        media_type=_MEDIA[kind],
        headers={
            **_NO_STORE,
            "Content-Disposition": f'attachment; filename="{kind}.{extension}"',
        },
    )


@router.get(_GROUP_PATH + "/results/{result_id}/preview")
def group_preview(
    operation_id: Id,
    group_id: Digest,
    result_id: Digest,
    request: Request,
    response: Response,
):
    _operator_only(request, response)

    def perform():
        document = decode_map(_group_output(operation_id, group_id, result_id, "map"))
        return {
            "document": document.model_dump(mode="json"),
            "sha256": document.digest(),
        }

    return _invoke(perform)


@router.get("/history")
def history(
    request: Request,
    response: Response,
    scope: Literal["room", "all"] = "room",
    building_id: Identifier | None = None,
    level_id: Identifier | None = None,
    room_id: Identifier | None = None,
    limit: Annotated[int, Query(ge=1, le=250)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
    sort: Literal["newest", "oldest"] = "newest",
    status: Literal["pending", "unavailable", "not_built"] | None = None,
    usage: Literal["active", "archive"] | None = None,
    result_id: Digest | None = None,
    operation_id: Id | None = None,
    active_result_id: Digest | None = None,
    active_operation_id: Id | None = None,
    active_group_id: Digest | None = None,
    active_map_id: Identifier | None = None,
    active_map_revision: Identifier | None = None,
    active_map_sha256: Digest | None = None,
    active_building_id: Identifier | None = None,
    active_level_id: Identifier | None = None,
    active_room_id: Identifier | None = None,
):
    _operator_only(request, response)
    if scope == "room":
        if building_id is None or level_id is None or room_id is None:
            raise HTTPException(422, "history_room_required", headers=_NO_STORE)
        room = (building_id, level_id, room_id)
    else:
        room = None
    active_fields = (
        active_result_id,
        active_operation_id,
        active_group_id,
        active_map_id,
        active_map_revision,
        active_map_sha256,
        active_building_id,
        active_level_id,
        active_room_id,
    )
    active = None
    if any(field is not None for field in active_fields):
        if any(field is None for field in active_fields):
            raise HTTPException(
                422, "history_active_identity_required", headers=_NO_STORE
            )
        active = {
            "result_id": active_result_id,
            "operation_id": active_operation_id,
            "group_id": active_group_id,
            "map_ref": {
                "map_id": active_map_id,
                "revision": active_map_revision,
                "sha256": active_map_sha256,
            },
            "room": {
                "building_id": active_building_id,
                "level_id": active_level_id,
                "room_id": active_room_id,
            },
        }
    return _invoke(
        lambda: read_history(
            _root(),
            _store(),
            _read_summary,
            room,
            limit=limit,
            offset=offset,
            sort=sort,
            status=status,
            usage=usage,
            active=active,
            result_id=result_id,
            operation_id=operation_id,
        )
    )
