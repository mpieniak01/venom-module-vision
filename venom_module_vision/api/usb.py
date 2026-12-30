"""Operator-only USB capture lifecycle. No device paths or shell arguments."""

import asyncio
import json
from time import monotonic

from fastapi import (
    APIRouter,
    HTTPException,
    Request,
    Response,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import StreamingResponse
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from ..sources import Contract
from ..usb_provider import BridgeError, StartUsb, StopUsb, provider
from .maps import _allow_mutation
from .scans import _operator_only, _read_json

router = APIRouter(prefix="/usb-rgb-ir")
_NO_STORE = {"Cache-Control": "no-store"}
_STREAM_HEADERS = {**_NO_STORE, "X-Accel-Buffering": "no"}


class Preview(Contract):
    enabled: bool


def _operator(request, response, operation=None):
    _operator_only(request, response)
    if operation:
        try:
            _allow_mutation(operation)
        except PermissionError:
            raise HTTPException(403, "usb_mutation_denied", headers=_NO_STORE) from None
        except (OSError, ImportError):
            raise HTTPException(
                503, "usb_policy_unavailable", headers=_NO_STORE
            ) from None


async def _parse(request, model):
    data = await _read_json(request, 4096)
    try:
        return model.model_validate_json(data)
    except ValidationError:
        raise HTTPException(422, "invalid_usb_request", headers=_NO_STORE) from None


@router.get("/status")
def status(request: Request, response: Response):
    _operator(request, response)
    return provider.status()


def _supervisor(request: Request):
    supervisor = getattr(request.app.state, "vision_usb_preview", None)
    if supervisor is None:
        raise HTTPException(503, "usb_provider_unavailable", headers=_NO_STORE)
    return supervisor


@router.get("/devices")
def devices(request: Request, response: Response, refresh: bool = False):
    _operator(request, response)
    supervisor = _supervisor(request)
    if refresh:
        supervisor.refresh()
    return supervisor.snapshot()


@router.post("/preview")
async def preview(request: Request, response: Response):
    _operator(request, response)
    item = await _parse(request, Preview)
    _operator(
        request, response, "usb_rgb_ir_start" if item.enabled else "usb_rgb_ir_stop"
    )
    supervisor = _supervisor(request)
    try:
        await run_in_threadpool(supervisor.set_enabled, item.enabled)
    except BridgeError:
        raise HTTPException(409, "camera_unavailable", headers=_NO_STORE) from None
    return supervisor.snapshot()


def _state_key(state):
    return tuple(
        state.get(key)
        for key in (
            "available",
            "enabled",
            "requested_enabled",
            "capture_active",
            "streaming",
            "reason",
        )
    )


async def _device_events(supervisor):
    previous = None
    last = monotonic()
    while True:
        state = supervisor.snapshot()
        # Age is sampled with each transition. A steadily arriving frame should
        # not cause a new state event or a browser component/stream remount.
        changed = _state_key(state)
        if previous != changed:
            previous = changed
            last = monotonic()
            yield f"data: {json.dumps(state)}\n\n"
        elif monotonic() - last >= 15:
            last = monotonic()
            yield ": keepalive\n\n"
        await asyncio.sleep(0.5)


@router.get("/events")
async def events(request: Request, response: Response):
    _operator(request, response)
    return StreamingResponse(
        _device_events(_supervisor(request)),
        media_type="text/event-stream",
        headers=_STREAM_HEADERS,
    )


@router.websocket("/ws")
async def device_websocket(websocket: WebSocket):
    # The HTTP operator guard also accepts Starlette WebSocket's connection
    # metadata. Browser upgrades additionally require a single explicit Origin.
    if len(websocket.headers.getlist("origin")) != 1 or not websocket.headers.get(
        "origin"
    ):
        await websocket.close(code=1008)
        return
    try:
        _operator(websocket, Response())
        supervisor = _supervisor(websocket)
    except HTTPException as exc:
        await websocket.close(code=1013 if exc.status_code == 503 else 1008)
        return
    await websocket.accept()
    previous = None
    try:
        while True:
            state = supervisor.snapshot()
            changed = _state_key(state)
            if changed != previous:
                previous = changed
                await websocket.send_json(state)
            try:
                message = await asyncio.wait_for(websocket.receive(), timeout=0.5)
            except TimeoutError:
                continue
            if message["type"] == "websocket.disconnect":
                return
            # The status channel never accepts client commands.
            await websocket.close(code=1008)
            return
    except WebSocketDisconnect:
        return


def _fresh_sample():
    sample = provider.preview_sample()
    return sample if sample and monotonic() - sample[2] < 2.5 else None


@router.get("/preview.jpg")
def preview_jpeg(request: Request, response: Response):
    _operator(request, response)
    sample = _fresh_sample()
    if sample is None:
        raise HTTPException(404, "camera_frame_unavailable", headers=_NO_STORE)
    return Response(sample[0], media_type="image/jpeg", headers=_NO_STORE)


async def _preview_parts(sample):
    previous = None
    while sample is not None:
        jpeg, frame_id, received = sample
        if monotonic() - received >= 2.5:
            break
        if frame_id != previous:
            previous = frame_id
            yield (
                b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                + str(len(jpeg)).encode("ascii")
                + b"\r\n\r\n"
                + jpeg
                + b"\r\n"
            )
        await asyncio.sleep(0.1)
        sample = _fresh_sample()


@router.get("/preview.mjpg")
async def preview_mjpeg(request: Request, response: Response):
    _operator(request, response)
    sample = _fresh_sample()
    if sample is None:
        raise HTTPException(404, "camera_frame_unavailable", headers=_NO_STORE)
    return StreamingResponse(
        _preview_parts(sample),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers=_STREAM_HEADERS,
    )


@router.post("/start")
async def start(request: Request, response: Response):
    _operator(request, response, "usb_rgb_ir_start")
    item = await _parse(request, StartUsb)
    try:
        return provider.start(item)
    except BridgeError:
        raise HTTPException(409, "camera_busy", headers=_NO_STORE) from None


@router.post("/stop")
async def stop(request: Request, response: Response):
    _operator(request, response, "usb_rgb_ir_stop")
    item = await _parse(request, StopUsb)
    try:
        return provider.stop_session(item.session_id)
    except BridgeError:
        raise HTTPException(404, "session_not_found", headers=_NO_STORE) from None
