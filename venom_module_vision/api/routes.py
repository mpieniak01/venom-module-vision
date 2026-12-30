"""HTTP boundary for local analysis. Never accept device paths or URLs."""

import os
from contextlib import asynccontextmanager
from pathlib import Path
from re import fullmatch
from threading import BoundedSemaphore
from time import monotonic

import cv2
from anyio import move_on_after, to_thread
from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from .. import live
from ..object_taxonomy import (
    CATEGORIES,
    LABEL_MAPPINGS,
    MAPPING_VERSION,
    ade20k_classes,
)
from ..pipeline import Pipeline, StaleFrame
from ..profiles import LiveProfiles, Selection
from ..sources import MAX_BODY, Packet
from ..usb_provider import UsbPreviewSupervisor
from ..usb_provider import provider as usb_provider
from .maps import _operator_view
from .maps import router as maps_router
from .objects import router as objects_router
from .observations import decorate
from .observations import router as observations_router
from .scans import router as scans_router
from .spaces import router as spaces_router
from .usb import router as usb_router
from .usb_calibration import router as usb_calibration_router


@asynccontextmanager
async def vision_lifespan(app):
    supervisor = None
    if os.getenv("VISION_USB_AUTO_PREVIEW", "").lower() in {"1", "true", "yes", "on"}:
        supervisor = UsbPreviewSupervisor(usb_provider)
        supervisor.start()
    try:
        yield
    finally:
        if supervisor is not None:
            supervisor.close()


router = APIRouter(prefix="/api/vision/v1", tags=["Vision"], lifespan=vision_lifespan)
router.include_router(maps_router)
router.include_router(objects_router)
router.include_router(observations_router)
router.include_router(scans_router)
router.include_router(spaces_router)
router.include_router(usb_router)
router.include_router(usb_calibration_router)
pipeline = Pipeline(object_memory=True, memory_readback=True)
profiles = LiveProfiles(Path.home() / ".config/venom/vision-live.json")
_slots = BoundedSemaphore(4)
_memory_slots = BoundedSemaphore(4)
_last_frame: dict[str, float] = {}


def rider_owner(request: Request):
    read = getattr(getattr(request.app.state, "rider", None), "preview_owner", None)
    return read() if read else "unknown"


@router.get("/taxonomy")
def taxonomy():
    """Static model vocabulary, independent of any camera or catalogue records."""
    return {
        "schema_version": 1,
        "mapping_version": MAPPING_VERSION,
        "categories": CATEGORIES,
        "mappings": LABEL_MAPPINGS,
        "model_classes": {"ade20k": ade20k_classes()},
    }


@router.get("/status")
def status(request: Request, response: Response):
    response.headers["Cache-Control"] = "no-store"
    seen = _last_frame.copy()
    now = monotonic()
    return {
        **pipeline.status(),
        "live_profiles": profiles.snapshot(),
        "rider_owner": rider_owner(request),
        "recent_sources": [key for key, stamp in seen.items() if now - stamp < 15],
        "live": True,
        "automation": bool(live.automation_sources()),
    }


@router.put("/live-profile")
def update_profile(item: Selection):
    if not item.valid():
        raise HTTPException(422, "invalid_live_source")
    if item.profile not in ("raw", "provider", "inherit") and not any(
        m["id"] == item.profile and m["available"] for m in pipeline.engine.catalog()
    ):
        raise HTTPException(422, "model_unavailable")
    try:
        return profiles.save(item)
    except OSError:
        raise HTTPException(503, "profile_write_failed") from None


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


@router.post("/object-states")
def object_states(request: Request, response: Response):
    """Age one analysis session even while no new frame arrives."""
    response.headers["Cache-Control"] = "no-store"
    token = request.headers.get("x-vision-automation")
    live.authorize(token)
    key = request.headers.get("x-vision-memory", "")
    if fullmatch("[0-9a-f]{32}", key) is None:
        raise HTTPException(422, "invalid_memory_key")
    if not _memory_slots.acquire(blocking=False):
        raise HTTPException(429, "memory_busy", headers={"Retry-After": "1"})
    try:
        snapshot = pipeline.memory_snapshot(key, trusted=token is not None)
        if snapshot is None:
            raise HTTPException(404, "memory_inactive")
        return snapshot
    finally:
        _memory_slots.release()


@router.post("/view")
async def view(request: Request, response: Response):
    response.headers["Cache-Control"] = "no-store"
    return live.preview(request.headers.get("x-vision-view"))


@router.get("/camera-previews")
async def camera_previews(request: Request, response: Response):
    """Read only the already running local RGB/IR and operator Quest streams."""
    _operator_view(request, response)
    frames = []
    quest = live.operator_quest()
    if quest is not None:
        frames.append(quest)
    key = usb_provider.preview_key()
    if key is not None:
        try:
            frame = live.preview(key)
        except HTTPException as exc:
            if exc.status_code != 404:
                raise
        else:
            if frame.get("source_id") == "rgbd":
                frames.append(frame)
    return {"frames": frames}


def _operator_stream(request: Request, response: Response):
    try:
        _operator_view(request, response)
    except HTTPException:
        return False
    return True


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
        owner = None
        if stream:
            packet = live.live_packet(packet, pipeline.engine.catalog())
            if token is None:
                settings = profiles.snapshot()
                profile = settings.get(packet.source_id, settings["default"])
                if packet.source_id == "rider":
                    owner = rider_owner(request)
                if owner is not None and owner != "venom":
                    # Preserve the Pi preview. Never start a second detector
                    # while the owner is unknown, changing or on the device.
                    profile = "raw"
                if profile != "provider":
                    packet = packet.model_copy(update={"profile": profile})
        response.headers["Cache-Control"] = "no-store"
        channel = "trusted" if token is not None else "panel" if stream else "offline"
        result = await run_in_threadpool(pipeline.analyze, packet, channel)
        epoch = result.pop("_observation_epoch", None)
        operator_stream = (
            stream and token is None and _operator_stream(request, response)
        )
        if operator_stream:
            # Give best-effort catalogue presentation a bounded budget. A late
            # read may finish on the worker, but cannot mutate the published frame.
            decorated = {
                **result,
                "objects": [item.copy() for item in result["objects"]],
            }
            with move_on_after(0.1) as scope:
                await to_thread.run_sync(
                    decorate, packet, decorated, epoch, abandon_on_cancel=True
                )
            if not scope.cancel_called:
                result = decorated
        if stream:
            if owner is not None:
                result["analysis_location"] = owner
            _last_frame[packet.source_id] = monotonic()
        if monotonic() - started < 1.2:
            if key is not None:
                # Paired previews do not grant the sender's W1 read capability.
                diagnostics = result["diagnostics"].copy()
                diagnostics.pop("object_memory_key", None)
                if token is not None:
                    diagnostics.pop("object_states", None)
                live.share(key, {**result, "diagnostics": diagnostics})
            if operator_stream and packet.source_id == "quest" and key is None:
                diagnostics = result["diagnostics"].copy()
                diagnostics.pop("object_memory_key", None)
                diagnostics.pop("object_states", None)
                live.share_operator_quest({**result, "diagnostics": diagnostics})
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
