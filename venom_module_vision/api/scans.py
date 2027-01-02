"""Operator-only scan session API with bounded, local artifact uploads."""

import re
import sqlite3
from collections.abc import Callable
from tempfile import SpooledTemporaryFile
from threading import BoundedSemaphore
from typing import BinaryIO

from fastapi import APIRouter, HTTPException, Request, Response
from starlette.concurrency import run_in_threadpool
from starlette.responses import StreamingResponse

from ..quest_pairing import (
    PairApproval,
    PairDismissal,
    PairPoll,
    PairRequest,
    QuestPairing,
)
from ..scan_bundle import MAX_MANIFEST_BYTES, BundleView
from ..scan_sessions import (
    MAX_RECONSTRUCTION_BYTES,
    CaptureRequest,
    CreateScan,
    ScanAttemptSummary,
    ScanError,
    ScanSession,
    ScanStore,
    TransferView,
)
from ..scan_transport import (
    MAX_CHUNK_BYTES,
    MAX_CHUNKS,
    ScanProgress,
    SourceKind,
    TokenRequest,
    TransferCommit,
    TransferToken,
)
from ..spatial_map import MAX_MAP_BYTES
from .maps import _allow_mutation, _catalog, _operator_view, _require_transport_context

router = APIRouter(prefix="/scans")
_NO_STORE = {"Cache-Control": "no-store"}
_SMALL_BODY = 4096
_UPLOADS = BoundedSemaphore(2)
_TOKEN = re.compile(r"Bearer (smx2_[A-Za-z0-9_-]{43})", re.ASCII | re.IGNORECASE)
_MAX_PROGRESS_BYTES = 8192
_QUEST_PAIRING = QuestPairing()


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
            "scan_preview_not_found": 404,
            "scan_bundle_not_found": 404,
            "scan_transfer_denied": 403,
            "scan_transfer_conflict": 409,
            "scan_contribution_mismatch": 409,
            "scan_hash_mismatch": 422,
            "invalid_scan_evidence": 422,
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


def _operator_only(request: Request, response: Response) -> None:
    if any(
        _TOKEN.fullmatch(value) for value in request.headers.getlist("authorization")
    ):
        raise HTTPException(403, "scan_transfer_denied", headers=_NO_STORE)
    _operator_view(request, response)


def _mutation(request: Request, response: Response, operation: str) -> None:
    _operator_only(request, response)
    _invoke(_allow_mutation, operation)


def _require_media(request: Request, allowed: set[str]) -> None:
    media = request.headers.get("content-type", "").split(";")[0].strip().lower()
    if media not in allowed:
        raise HTTPException(415, "unsupported_media_type", headers=_NO_STORE)


async def _read_json(request: Request, limit: int) -> bytes:
    _require_media(request, {"application/json"})
    return await _read_body(request, limit)


async def _read_body(request: Request, limit: int) -> bytes:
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
    _operator_only(request, response)
    return _invoke(lambda: {"sessions": _store().list()})


@router.post("")
async def create_scan(request: Request, response: Response) -> ScanSession:
    _mutation(request, response, "create_scan")
    raw = await _read_json(request, _SMALL_BODY)
    return await run_in_threadpool(
        _invoke, lambda: _store().create(CreateScan.model_validate_json(raw))
    )


@router.post("/quest-pairing/request")
async def request_quest_pairing(request: Request, response: Response):
    _require_transport_context(request)
    response.headers.update(_NO_STORE)
    _invoke(_allow_mutation, "request_quest_pairing")
    raw = await _read_json(request, _SMALL_BODY)
    return await run_in_threadpool(
        _invoke,
        lambda: _QUEST_PAIRING.request(
            PairRequest.model_validate_json(raw),
            request.client.host if request.client else "unknown",
        ),
    )


@router.post("/quest-pairing/poll")
async def poll_quest_pairing(request: Request, response: Response):
    _require_transport_context(request)
    response.headers.update(_NO_STORE)
    raw = await _read_json(request, _SMALL_BODY)
    return await run_in_threadpool(
        _invoke,
        lambda: _QUEST_PAIRING.poll(PairPoll.model_validate_json(raw), _store()),
    )


@router.get("/quest-pairing/requests")
def list_quest_pairing(request: Request, response: Response):
    _operator_only(request, response)
    return {"requests": _QUEST_PAIRING.list()}


@router.post("/quest-pairing/dismiss")
async def dismiss_quest_pairing(request: Request, response: Response):
    _operator_only(request, response)
    raw = await _read_json(request, _SMALL_BODY)
    return await run_in_threadpool(
        _invoke, lambda: _QUEST_PAIRING.dismiss(PairDismissal.model_validate_json(raw))
    )


@router.post("/quest-pairing/approve")
async def approve_quest_pairing(request: Request, response: Response):
    _mutation(request, response, "issue_scan_token")
    raw = await _read_json(request, _SMALL_BODY)
    return await run_in_threadpool(
        _invoke,
        lambda: _QUEST_PAIRING.approve(PairApproval.model_validate_json(raw), _store()),
    )


@router.get("/{session_id}")
def get_scan(session_id: str, request: Request, response: Response) -> ScanSession:
    _operator_only(request, response)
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


def _source_query(request: Request) -> SourceKind:
    sources = request.query_params.getlist("source")
    if len(sources) != 1 or sources[0] not in {"h40", "quest", "usb"}:
        raise HTTPException(422, "invalid_scan", headers=_NO_STORE)
    return sources[0]


def _transfer_access(
    request: Request,
    response: Response,
    operation: str | None = None,
) -> str | None:
    headers = request.headers.getlist("authorization")
    if not headers:
        _operator_only(request, response)
        token = None
    else:
        match = _TOKEN.fullmatch(headers[0]) if len(headers) == 1 else None
        if match is None:
            raise HTTPException(403, "scan_transfer_denied", headers=_NO_STORE)
        _require_transport_context(request)
        response.headers.update(_NO_STORE)
        token = match.group(1)
    if operation is not None:
        _invoke(_allow_mutation, operation)
    return token


@router.post("/{session_id}/transfer-token")
async def issue_scan_token(
    session_id: str,
    request: Request,
    response: Response,
) -> TransferToken:
    _mutation(request, response, "issue_scan_token")
    raw = await _read_json(request, _SMALL_BODY)

    def issue():
        body = TokenRequest.model_validate_json(raw)
        return _store().issue_token(session_id, body.source, reset=body.reset)

    return await run_in_threadpool(_invoke, issue)


@router.get("/{session_id}/transfer")
def get_scan_transfer(
    session_id: str, request: Request, response: Response
) -> TransferView:
    token = _transfer_access(request, response)
    source = _source_query(request)
    return _invoke(lambda: _store().transfer_view(session_id, source, token))


@router.post("/{session_id}/progress")
async def update_scan_progress(
    session_id: str,
    request: Request,
    response: Response,
) -> TransferView:
    token = _transfer_access(request, response, "scan_progress")
    source = _source_query(request)
    raw = await _read_json(request, _MAX_PROGRESS_BYTES)
    return await run_in_threadpool(
        _invoke,
        lambda: _store().update_progress(
            session_id,
            source,
            ScanProgress.model_validate_json(raw),
            token,
        ),
    )


@router.post("/{session_id}/chunks")
async def upload_scan_chunk(
    session_id: str,
    request: Request,
    response: Response,
) -> TransferView:
    token = _transfer_access(request, response, "scan_chunk")
    source = _source_query(request)
    sequences = request.query_params.getlist("seq")
    digests = request.headers.getlist("x-chunk-sha256")
    if (
        len(sequences) != 1
        or re.fullmatch(r"[0-9]{1,3}", sequences[0]) is None
        or int(sequences[0]) >= MAX_CHUNKS
        or len(digests) != 1
        or re.fullmatch(r"[0-9a-f]{64}", digests[0]) is None
    ):
        raise HTTPException(422, "invalid_scan", headers=_NO_STORE)
    if token is not None:
        await run_in_threadpool(
            _invoke, lambda: _store().transfer_view(session_id, source, token)
        )
    _reserve_upload()
    try:
        _require_media(request, {"application/octet-stream"})
        raw = await _read_body(request, MAX_CHUNK_BYTES)
        return await run_in_threadpool(
            _invoke,
            lambda: _store().upload_chunk(
                session_id,
                source,
                int(sequences[0]),
                digests[0],
                raw,
                token,
            ),
        )
    finally:
        _UPLOADS.release()


@router.post("/{session_id}/commit")
async def commit_scan_transfer(
    session_id: str,
    request: Request,
    response: Response,
) -> TransferView:
    token = _transfer_access(request, response, "commit_scan_transfer")
    source = _source_query(request)
    if token is not None:
        await run_in_threadpool(
            _invoke, lambda: _store().transfer_view(session_id, source, token)
        )
    _reserve_upload()
    try:
        raw = await _read_json(request, _SMALL_BODY)
        return await run_in_threadpool(
            _invoke,
            lambda: _store().commit_transfer(
                session_id,
                source,
                TransferCommit.model_validate_json(raw),
                token,
            ),
        )
    finally:
        _UPLOADS.release()


@router.get("/{session_id}/preview")
def get_scan_preview(session_id: str, request: Request, response: Response):
    _operator_only(request, response)
    source = _source_query(request)

    def read():
        document = _store().preview(session_id, source)
        return {
            "sha256": document.digest(),
            "document": document.model_dump(mode="json"),
        }

    return _invoke(read)


def _bundle_query(request: Request, name: str, pattern: str, *, optional=False):
    values = request.query_params.getlist(name)
    if optional and not values:
        return None
    if len(values) != 1 or re.fullmatch(pattern, values[0], re.ASCII) is None:
        raise HTTPException(422, "invalid_scan", headers=_NO_STORE)
    return values[0]


def _capture_query(request: Request, *, optional=False):
    return _bundle_query(
        request, "capture_id", r"capture-[a-f0-9]{32}", optional=optional
    )


@router.get("/{session_id}/bundle")
def get_capture_bundle(
    session_id: str, request: Request, response: Response
) -> BundleView:
    token = _transfer_access(request, response)
    capture = _capture_query(request, optional=token is None)
    return _invoke(lambda: _store().bundle_view(session_id, capture, token))


@router.get("/{session_id}/attempts")
def get_capture_attempts(
    session_id: str, request: Request, response: Response
) -> dict[str, str | list[ScanAttemptSummary]]:
    _operator_only(request, response)
    return _invoke(
        lambda: {"operation_id": session_id, "attempts": _store().attempts(session_id)}
    )


@router.post("/{session_id}/attempts/manifest")
async def upload_attempt_manifest(
    session_id: str, request: Request, response: Response
) -> BundleView:
    _mutation(request, response, "scan_chunk")
    _reserve_upload()
    try:
        raw = await _read_json(request, MAX_MANIFEST_BYTES)
        return await run_in_threadpool(
            _invoke, lambda: _store().begin_attempt(session_id, raw)
        )
    finally:
        _UPLOADS.release()


@router.post("/{session_id}/bundle/manifest")
async def upload_capture_manifest(
    session_id: str, request: Request, response: Response
) -> BundleView:
    token = _transfer_access(request, response, "scan_chunk")
    _reserve_upload()
    try:
        if token is not None:
            await run_in_threadpool(
                _invoke, lambda: _store().transfer_view(session_id, "quest", token)
            )
        raw = await _read_json(request, MAX_MANIFEST_BYTES)
        return await run_in_threadpool(
            _invoke, lambda: _store().begin_bundle(session_id, raw, token)
        )
    finally:
        _UPLOADS.release()


@router.post("/{session_id}/bundle/chunks")
async def upload_capture_chunk(
    session_id: str, request: Request, response: Response
) -> BundleView:
    token = _transfer_access(request, response, "scan_chunk")
    capture = _capture_query(request)
    artifact = _bundle_query(request, "artifact_id", r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
    seq = int(_bundle_query(request, "seq", r"[0-9]{1,3}"))
    digests = request.headers.getlist("x-chunk-sha256")
    if (
        seq >= MAX_CHUNKS
        or len(digests) != 1
        or re.fullmatch(r"[0-9a-f]{64}", digests[0]) is None
    ):
        raise HTTPException(422, "invalid_scan", headers=_NO_STORE)
    _reserve_upload()
    try:
        if token is not None:
            await run_in_threadpool(
                _invoke, lambda: _store().transfer_view(session_id, "quest", token)
            )
        _require_media(request, {"application/octet-stream"})
        raw = await _read_body(request, MAX_CHUNK_BYTES)
        return await run_in_threadpool(
            _invoke,
            lambda: _store().upload_bundle_chunk(
                session_id, capture, artifact, seq, digests[0], raw, token
            ),
        )
    finally:
        _UPLOADS.release()


@router.post("/{session_id}/bundle/commit")
async def commit_capture_bundle(
    session_id: str, request: Request, response: Response
) -> BundleView:
    token = _transfer_access(request, response, "commit_scan_transfer")
    capture = _capture_query(request)
    _reserve_upload()
    try:
        await _empty_body(request)
        return await run_in_threadpool(
            _invoke, lambda: _store().commit_bundle(session_id, capture, token)
        )
    finally:
        _UPLOADS.release()


@router.get("/{session_id}/bundle/artifacts/{artifact_id}")
def get_capture_artifact(
    session_id: str, artifact_id: str, request: Request, response: Response
) -> Response:
    _operator_only(request, response)
    capture = _capture_query(request, optional=True)
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", artifact_id, re.ASCII) is None:
        raise HTTPException(422, "invalid_scan", headers=_NO_STORE)

    def read():
        store = _store()
        bundle = store.bundle_view(session_id, capture, None)
        artifact = store.verify_bundle_artifact(bundle.capture_id, artifact_id)
        return store, bundle.capture_id, artifact

    store, capture, artifact = _invoke(read)
    inline = artifact.modality == "rgb" and artifact.media_type in {
        "image/jpeg",
        "image/png",
    }
    return StreamingResponse(
        store.iter_bundle_artifact(capture, artifact_id),
        media_type=artifact.media_type
        if artifact.media_type
        in {
            "image/jpeg",
            "image/png",
            "application/json",
            "application/x-ndjson",
            "text/csv",
        }
        else "application/octet-stream",
        headers={
            **_NO_STORE,
            "Content-Length": str(artifact.size_bytes),
            "X-Content-Type-Options": "nosniff",
            "Content-Disposition": f'{"inline" if inline else "attachment"}; filename="{artifact.path.split("/")[-1]}"',
        },
    )


@router.get("/{session_id}/bundle/artifacts/{artifact_id}/preview")
def get_depth_preview(
    session_id: str, artifact_id: str, request: Request, response: Response
) -> Response:
    _operator_only(request, response)
    capture = _capture_query(request, optional=True)
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", artifact_id, re.ASCII) is None:
        raise HTTPException(422, "invalid_scan", headers=_NO_STORE)

    def read():
        store = _store()
        bundle = store.bundle_view(session_id, capture, None)
        return store.depth_bundle_preview(bundle.capture_id, artifact_id)

    _reserve_upload()
    try:
        return Response(
            _invoke(read),
            media_type="image/png",
            headers={**_NO_STORE, "X-Content-Type-Options": "nosniff"},
        )
    finally:
        _UPLOADS.release()
