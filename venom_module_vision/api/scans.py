"""Operator-only scan session API with bounded, local artifact uploads."""

import sqlite3
from collections.abc import Callable
from tempfile import SpooledTemporaryFile
from threading import BoundedSemaphore
from typing import BinaryIO

from fastapi import APIRouter, HTTPException, Request, Response
from starlette.concurrency import run_in_threadpool

from ..scan_sessions import (
    MAX_RECONSTRUCTION_BYTES,
    CaptureRequest,
    CreateScan,
    ScanError,
    ScanSession,
    ScanStore,
)
from ..spatial_map import MAX_MAP_BYTES
from .maps import _allow_mutation, _catalog, _operator_view

router = APIRouter(prefix="/scans")
_NO_STORE = {"Cache-Control": "no-store"}
_SMALL_BODY = 4096
_UPLOADS = BoundedSemaphore(2)


def _store() -> ScanStore:
    from venom_core.core.module_data_policy import resolve_module_state_path

    return ScanStore(
        resolve_module_state_path(module_id="vision", file_name="scan-sessions.sqlite3")
    )


def _invoke(action: Callable, *args):
    try:
        return action(*args)
    except PermissionError:
        raise HTTPException(403, "scan_mutation_denied", headers=_NO_STORE) from None
    except ScanError as exc:
        code = str(exc)
        statuses = {
            "scan_not_found": 404,
            "scan_conflict": 409,
            "scan_capacity": 409,
            "scan_not_open": 409,
            "scan_not_ready": 409,
            "source_not_selected": 409,
            "map_revision_conflict": 409,
            "previous_revision_not_found": 409,
            "scan_payload_too_large": 413,
            "invalid_scan": 422,
            "invalid_scan_map": 422,
            "invalid_reconstruction": 422,
            "scan_storage_corrupt": 503,
            "map_storage_corrupt": 503,
        }
        if code not in statuses:
            code = "scan_storage_unavailable"
        raise HTTPException(statuses.get(code, 503), code, headers=_NO_STORE) from None
    except (OSError, sqlite3.Error, ImportError):
        raise HTTPException(
            503, "scan_storage_unavailable", headers=_NO_STORE
        ) from None
    except ValueError:
        raise HTTPException(422, "invalid_scan", headers=_NO_STORE) from None


def _mutation(request: Request, response: Response, operation: str) -> None:
    _operator_view(request, response)
    _invoke(_allow_mutation, operation)


def _require_media(request: Request, allowed: set[str]) -> None:
    media = request.headers.get("content-type", "").split(";")[0].strip().lower()
    if media not in allowed:
        raise HTTPException(415, "unsupported_media_type", headers=_NO_STORE)


async def _read_json(request: Request, limit: int) -> bytes:
    _require_media(request, {"application/json"})
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > limit:
            raise HTTPException(413, "scan_payload_too_large", headers=_NO_STORE)
        data.extend(chunk)
    return bytes(data)


async def _read_reconstruction(request: Request, output: BinaryIO) -> None:
    _require_media(request, {"application/x-ndjson", "application/jsonl"})
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > MAX_RECONSTRUCTION_BYTES:
            raise HTTPException(413, "scan_payload_too_large", headers=_NO_STORE)
        await run_in_threadpool(output.write, chunk)
    output.seek(0)


async def _empty_body(request: Request) -> None:
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > _SMALL_BODY:
            raise HTTPException(413, "scan_payload_too_large", headers=_NO_STORE)
        data.extend(chunk)
    if data.strip() not in (b"", b"{}"):
        raise HTTPException(422, "invalid_scan", headers=_NO_STORE)


def _reserve_upload() -> None:
    if not _UPLOADS.acquire(blocking=False):
        raise HTTPException(503, "scan_busy", headers=_NO_STORE)


@router.get("")
def list_scans(request: Request, response: Response) -> dict[str, list[ScanSession]]:
    _operator_view(request, response)
    return _invoke(lambda: {"sessions": _store().list()})


@router.post("")
async def create_scan(request: Request, response: Response) -> ScanSession:
    _mutation(request, response, "create_scan")
    raw = await _read_json(request, _SMALL_BODY)
    return await run_in_threadpool(
        _invoke, lambda: _store().create(CreateScan.model_validate_json(raw))
    )


@router.get("/{session_id}")
def get_scan(session_id: str, request: Request, response: Response) -> ScanSession:
    _operator_view(request, response)
    return _invoke(lambda: _store().get(session_id))


@router.post("/{session_id}/capture")
async def capture_scan(
    session_id: str, request: Request, response: Response
) -> ScanSession:
    _mutation(request, response, "capture_scan")
    raw = await _read_json(request, _SMALL_BODY)
    return await run_in_threadpool(
        _invoke,
        lambda: _store().capture(
            session_id, CaptureRequest.model_validate_json(raw).source
        ),
    )


@router.post("/{session_id}/map")
async def upload_scan_map(
    session_id: str, request: Request, response: Response
) -> ScanSession:
    _mutation(request, response, "upload_scan_map")
    sources = request.query_params.getlist("source")
    if len(sources) != 1 or sources[0] not in {"h40", "quest"}:
        raise HTTPException(422, "invalid_scan", headers=_NO_STORE)
    _reserve_upload()
    try:
        raw = await _read_json(request, MAX_MAP_BYTES)
        return await run_in_threadpool(
            _invoke, lambda: _store().upload_map(session_id, sources[0], raw)
        )
    finally:
        _UPLOADS.release()


@router.post("/{session_id}/reconstruction")
async def upload_scan_reconstruction(
    session_id: str, request: Request, response: Response
) -> ScanSession:
    _mutation(request, response, "upload_scan_reconstruction")
    _reserve_upload()
    try:
        with SpooledTemporaryFile(max_size=1024 * 1024, mode="w+b") as output:
            await _read_reconstruction(request, output)
            return await run_in_threadpool(
                _invoke, lambda: _store().upload_reconstruction(session_id, output)
            )
    except OSError:
        raise HTTPException(
            503, "scan_storage_unavailable", headers=_NO_STORE
        ) from None
    finally:
        _UPLOADS.release()


@router.post("/{session_id}/finish")
async def finish_scan(
    session_id: str, request: Request, response: Response
) -> ScanSession:
    _mutation(request, response, "finish_scan")
    await _empty_body(request)
    return await run_in_threadpool(
        _invoke, lambda: _store().finish(session_id, _catalog())
    )


@router.post("/{session_id}/cancel")
async def cancel_scan(
    session_id: str, request: Request, response: Response
) -> ScanSession:
    _mutation(request, response, "cancel_scan")
    await _empty_body(request)
    return await run_in_threadpool(_invoke, lambda: _store().cancel(session_id))
