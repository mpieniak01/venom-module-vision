"""HTTP boundary for local analysis. Never accept device paths or URLs."""

from time import monotonic
from threading import BoundedSemaphore

import cv2
from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from .. import live
from ..pipeline import Pipeline, StaleFrame
from ..sources import MAX_BODY, Packet

router = APIRouter(prefix="/api/vision/v1", tags=["Vision"])
pipeline = Pipeline()
_slots = BoundedSemaphore(4)


@router.get("/status")
def status():
    return {
        **pipeline.status(),
        "live": True,
        "automation": bool(live.automation_sources()),
    }


@router.get("/schema")
def packet_schema():
    """Self-contained request schema for providers that cannot import Packet."""
    return Packet.model_json_schema()


async def _packet(request: Request) -> Packet:
    if (
        request.headers.get("content-type", "").split(";")[0].strip().lower()
        != "application/json"
    ):
        raise HTTPException(415, "json_required")
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > MAX_BODY:
            raise HTTPException(413, "packet_too_large")
        data.extend(chunk)
    try:
        return Packet.model_validate_json(data)
    except ValidationError as exc:
        # Never echo supplied frames, file paths or other submitted values.
        error = exc.errors(include_input=False, include_url=False)[0]
        code = (
            str(error["ctx"]["error"])
            if error["type"] == "value_error"
            else "invalid_packet"
        )
        raise HTTPException(422, code) from None


@router.post("/analyze")
async def analyze(request: Request, response: Response):
    return await _analyze(request, response, False)


@router.post("/live")
async def ingest(request: Request, response: Response):
    return await _analyze(request, response, True)


@router.post("/view")
async def view(request: Request, response: Response):
    response.headers["Cache-Control"] = "no-store"
    return live.preview(request.headers.get("x-vision-view"))


async def _analyze(request: Request, response: Response, stream: bool):
    started = monotonic()
    if not _slots.acquire(blocking=False):
        raise HTTPException(429, "analysis_busy", headers={"Retry-After": "1"})
    try:
        key = request.headers.get("x-vision-view") if stream else None
        token = request.headers.get("x-vision-automation") if stream else None
        live.authorize(token)
        if key is not None:
            live.valid_key(key)
        packet = await _packet(request)
        if stream:
            packet = live.live_packet(packet, pipeline.engine.catalog())
        response.headers["Cache-Control"] = "no-store"
        channel = "trusted" if token is not None else "panel" if stream else "offline"
        result = await run_in_threadpool(pipeline.analyze, packet, channel)
        if monotonic() - started < 1.2:
            if key is not None:
                live.share(key, result)
            if token is not None:
                live.observe(result)
        return result
    except StaleFrame:
        raise HTTPException(409, "stale_frame") from None
    except ValueError as exc:
        detail = str(exc)
        raise HTTPException(
            422,
            detail
            if detail.isidentifier() and len(detail) <= 64
            else "invalid_frame_or_profile",
        ) from None
    except (cv2.error, RuntimeError, ImportError, OSError):
        raise HTTPException(503, "analysis_unavailable") from None
    finally:
        _slots.release()
