"""HTTP boundary for local analysis. Never accept device paths or URLs."""

import asyncio
import os
from base64 import b64decode
from contextlib import asynccontextmanager
from pathlib import Path
from re import fullmatch
from threading import BoundedSemaphore
from time import monotonic
from typing import Literal

import cv2
from anyio import move_on_after, to_thread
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

from .. import environment_metric, live, quest_control
from ..environment_depth import (
    EnvironmentObservation,
    EnvironmentStop,
    build_preview,
    invalidate_repeated_samples,
)
from ..object_taxonomy import (
    CATEGORIES,
    LABEL_MAPPINGS,
    MAPPING_VERSION,
    ade20k_classes,
)
from ..pipeline import Pipeline, StaleFrame
from ..profiles import LiveProfiles, Selection
from ..room_calibration import live_captures
from ..sources import MAX_BODY, Contract, Id, Packet
from ..usb_provider import UsbPreviewSupervisor
from ..usb_provider import provider as usb_provider
from .locations import router as locations_router
from .maps import _catalog, _operator_view
from .maps import router as maps_router
from .missions import router as missions_router
from .objects import router as objects_router
from .observations import decorate
from .observations import router as observations_router
from .perception import router as perception_router
from .reconstruction import router as reconstruction_router
from .room_calibration import router as room_calibration_router
from .room_map_bindings import router as room_map_bindings_router
from .rooms import router as rooms_router
from .scan_coverage import router as scan_coverage_router
from .scans import _read_json
from .scans import router as scans_router
from .spaces import router as spaces_router
from .usb import router as usb_router
from .usb_calibration import router as usb_calibration_router


@asynccontextmanager
async def vision_lifespan(app):
    enabled = os.getenv("VISION_USB_AUTO_PREVIEW", "").lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    supervisor = UsbPreviewSupervisor(usb_provider, enabled=enabled)
    app.state.vision_usb_preview = supervisor
    supervisor.start()
    try:
        yield
    finally:
        supervisor.close()
        pipeline.stereo.close()


router = APIRouter(prefix="/api/vision/v1", tags=["Vision"], lifespan=vision_lifespan)
router.include_router(maps_router)
router.include_router(missions_router)
router.include_router(locations_router)
router.include_router(room_map_bindings_router)
router.include_router(rooms_router)
router.include_router(objects_router)
router.include_router(observations_router)
router.include_router(perception_router)
router.include_router(reconstruction_router)
router.include_router(room_calibration_router)
router.include_router(scans_router)
router.include_router(scan_coverage_router)
router.include_router(spaces_router)
router.include_router(usb_router)
router.include_router(usb_calibration_router)
pipeline = Pipeline(object_memory=True, memory_readback=True)
profiles = LiveProfiles(Path.home() / ".config/venom/vision-live.json")
_slots = BoundedSemaphore(4)
_memory_slots = BoundedSemaphore(4)
_quest_slots = BoundedSemaphore(1)
_environment_read_slots = BoundedSemaphore(2)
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
async def status(request: Request, response: Response):
    response.headers["Cache-Control"] = "no-store"
    seen = _last_frame.copy()
    now = monotonic()
    return {
        **pipeline.status(),
        "live_profiles": profiles.snapshot(),
        "rider_owner": rider_owner(request),
        "recent_sources": [
            key
            for key, stamp in seen.items()
            if now - stamp < 15
            and (key != "quest" or live.operator_quest() is not None)
        ],
        "live": True,
        "automation": bool(live.automation_sources()),
    }


class StereoSelection(Contract):
    backend: Literal["auto", "cpu", "cuda"]
    disparities: Literal[0, 64, 128, 256] = 0
    paths: Literal[4, 8] = 4


@router.put("/stereo-config")
def configure_stereo(item: StereoSelection, request: Request, response: Response):
    _operator_view(request, response)
    return pipeline.configure_stereo(item.backend, item.disparities, item.paths)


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


@router.get("/quest/capabilities")
async def quest_capabilities(response: Response):
    response.headers["Cache-Control"] = "no-store"
    return {
        "version": 1,
        "scopes": list(live.QUEST_SCOPES),
        "profiles": list(live.QUEST_PROFILES),
        "max_body_bytes": MAX_BODY,
        "frame_ttl_seconds": live.VIEW_TTL,
    }


@router.get("/quest/status")
async def quest_status(request: Request, response: Response):
    _operator_view(request, response)
    return _quest_status_with_control()


def _quest_control_snapshot():
    data = live.quest_control.snapshot()
    data["streaming"] = live.quest_status()["streaming"]
    return data


def _quest_status_with_control():
    state = live.quest_status()
    state["control"] = _quest_control_snapshot()
    if state["control"]["available"]:
        state["available"] = True
        actual = state["control"]["actual"]
        state["enabled"] = any(actual.values()) if actual else None
    return state


@router.get("/quest/control")
async def quest_control_status(request: Request, response: Response):
    _quest_authorize(
        request, response, "operator", request.headers.get("x-vision-view")
    )
    return _quest_control_snapshot()


@router.put("/quest/control")
async def quest_control_update(request: Request, response: Response):
    _quest_authorize(
        request, response, "operator", request.headers.get("x-vision-view")
    )
    data = await _read_json(request, 4096)
    try:
        item = quest_control.Selection.model_validate_json(data)
    except ValidationError:
        raise HTTPException(422, "invalid_quest_control") from None
    if item.active():
        try:
            from venom_core.core.module_data_policy import (
                ensure_module_mutation_allowed,
            )

            ensure_module_mutation_allowed(
                module_id="vision", operation_name="quest_sensor_control"
            )
        except PermissionError:
            raise HTTPException(403, "quest_control_mutation_denied") from None
        except (OSError, ImportError):
            raise HTTPException(503, "quest_control_policy_unavailable") from None
    live.quest_control.update(item)
    return _quest_control_snapshot()


@router.post("/quest/control/poll")
async def quest_control_poll(request: Request, response: Response):
    _quest_authorize(
        request, response, "operator", request.headers.get("x-vision-view")
    )
    data = await _read_json(request, 4096)
    try:
        item = quest_control.Poll.model_validate_json(data)
    except ValidationError:
        raise HTTPException(422, "invalid_quest_control_poll") from None
    live.quest_control.poll(item)
    return _quest_control_snapshot()


class QuestProfileSelection(Contract):
    session_id: Id
    profile: Literal["stereo_640", "stereo_1280"]


@router.put("/quest/profile")
async def quest_profile(
    item: QuestProfileSelection, request: Request, response: Response
):
    _operator_view(request, response)
    return live.request_quest_profile(item.session_id, item.profile)


@router.websocket("/quest/ws")
async def quest_websocket(websocket: WebSocket):
    if len(websocket.headers.getlist("origin")) != 1 or not websocket.headers.get(
        "origin"
    ):
        await websocket.close(code=1008)
        return
    try:
        _operator_view(websocket, Response())
    except HTTPException as exc:
        await websocket.close(code=1013 if exc.status_code == 503 else 1008)
        return
    await websocket.accept()
    previous = None
    try:
        while True:
            state = _quest_status_with_control()
            changed = tuple(
                state[k]
                for k in (
                    "available",
                    "enabled",
                    "streaming",
                    "reason",
                    "session_id",
                    "profile",
                    "profile_control",
                    "requested_profile",
                    "control",
                )
            )
            if changed != previous:
                previous = changed
                await websocket.send_json(state)
            try:
                message = await asyncio.wait_for(websocket.receive(), timeout=0.5)
            except TimeoutError:
                continue
            if message["type"] != "websocket.disconnect":
                await websocket.close(code=1008)
            return
    except WebSocketDisconnect:
        return


def _quest_jpeg(frame):
    raw = frame.get("images", {}).get("rgb", "")
    if not raw.startswith("data:image/jpeg;base64,"):
        return None
    return b64decode(raw.split(",", 1)[1])


async def _quest_preview(session):
    previous = None
    while True:
        frame = live.operator_quest()
        if frame is None or frame["session_id"] != session:
            return
        if frame["sequence"] != previous:
            jpeg = _quest_jpeg(frame)
            if jpeg is None:
                return
            previous = frame["sequence"]
            yield (
                b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                + str(len(jpeg)).encode()
                + b"\r\n\r\n"
                + jpeg
                + b"\r\n"
            )
        await asyncio.sleep(0.1)


@router.get("/quest/preview.mjpg")
async def quest_preview(request: Request, response: Response):
    _operator_view(request, response)
    frame = live.operator_quest()
    if frame is None or _quest_jpeg(frame) is None:
        raise HTTPException(
            404, "quest_preview_inactive", headers={"Cache-Control": "no-store"}
        )
    return StreamingResponse(
        _quest_preview(frame["session_id"]),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


def _quest_authorize(request, response, scope, key):
    if request.headers.get("x-vision-automation") is not None:
        raise HTTPException(403, "quest_automation_denied")
    if scope == "private":
        live.valid_key(key)
    elif key is not None:
        raise HTTPException(422, "quest_scope_key_conflict")
    if scope == "operator":
        _operator_view(request, response)


class QuestStop(Contract):
    scope: Literal["local", "private", "operator"]
    session_id: Id


@router.post("/quest/stop")
async def quest_stop(request: Request, response: Response):
    response.headers["Cache-Control"] = "no-store"
    data = await _read_json(request, 4096)
    try:
        item = QuestStop.model_validate_json(data)
    except ValidationError:
        raise HTTPException(422, "invalid_quest_stop") from None
    key = request.headers.get("x-vision-view")
    _quest_authorize(request, response, item.scope, key)
    live.stop_quest(item.session_id, item.scope, key)
    return {"stopped": True}


@router.post("/quest/live")
async def quest_ingest(request: Request, response: Response):
    return await _analyze(request, response, True, quest_required=True)


@router.get("/quest/environment-schema")
def environment_schema():
    return EnvironmentObservation.model_json_schema()


@router.post("/quest/environment-observation")
async def environment_ingest(request: Request, response: Response):
    _quest_authorize(
        request, response, "operator", request.headers.get("x-vision-view")
    )
    if not _environment_read_slots.acquire(blocking=False):
        raise HTTPException(429, "quest_frame_busy", headers={"Retry-After": "1"})
    try:
        data = await _read_json(request, MAX_BODY)
        try:
            item = EnvironmentObservation.model_validate_json(data)
        except ValidationError:
            raise HTTPException(422, "invalid_environment_observation") from None
    finally:
        _environment_read_slots.release()
    if not live.quest_control.accepts(item):
        raise HTTPException(409, "quest_control_observation_denied")
    received = monotonic()
    if not _quest_slots.acquire(blocking=False):
        raise HTTPException(429, "quest_frame_busy", headers={"Retry-After": "1"})
    analysis_slot = False
    session = None
    try:
        analysis = None
        if item.rgb and item.rgb.valid:
            selected = profiles.snapshot()
            profile = selected.get("quest", selected["default"])
            if profile == "provider":
                model_available = any(
                    model["id"] == "segformer" and model["available"]
                    for model in pipeline.engine.catalog()
                )
                profile = "segformer" if model_available else "hog"
            if profile != "raw":
                analysis_slot = _slots.acquire(blocking=False)
                if analysis_slot:

                    def analysis(rgb):
                        try:
                            return pipeline.analyze_environment_rgb(rgb, profile)
                        except (ValueError, RuntimeError, OSError, cv2.error):
                            # The independent camera and depth samples are still usable.
                            return None

        # Validate image payloads before advancing session sequence.
        result = await run_in_threadpool(build_preview, item, analysis)
        if not live.quest_control.accepts(item):
            raise HTTPException(409, "quest_control_observation_denied")
        session, repeated = live.begin_environment(item, received)
        invalidate_repeated_samples(result, repeated)
        live.finish_quest(session, result)
        live.remember_environment(item, repeated)
        live_captures.remember_quest_environment(item, result)
        _last_frame["quest"] = monotonic()
        return {"accepted": True, "sequence": item.sequence}
    except (ValueError, cv2.error):
        raise HTTPException(422, "invalid_environment_payload") from None
    finally:
        if session is not None:
            live.finish_quest(session, None)
        if analysis_slot:
            _slots.release()
        _quest_slots.release()


@router.post("/quest/environment-stop")
async def environment_stop(request: Request, response: Response):
    _quest_authorize(
        request, response, "operator", request.headers.get("x-vision-view")
    )
    data = await _read_json(request, 4096)
    try:
        item = EnvironmentStop.model_validate_json(data)
    except ValidationError:
        raise HTTPException(422, "invalid_environment_stop") from None
    live.stop_quest(item.session_id, item.scope, None)
    return {"stopped": True}


@router.get("/quest/environment-readiness")
async def environment_readiness(request: Request, response: Response):
    _quest_authorize(
        request, response, "operator", request.headers.get("x-vision-view")
    )
    sample = live.environment_sample()
    reference = live.environment_reference()
    return environment_metric.readiness(
        sample.item if sample else None,
        sample.repeated if sample else None,
        measured=bool(reference and reference.measured),
        native_preview_available=bool(sample and sample.depth_preview),
    )


@router.get("/quest/environment-projection-schema")
def environment_projection_schema():
    return environment_metric.ProjectionRequest.model_json_schema()


async def _environment_request(request, response, model, maximum):
    _quest_authorize(
        request, response, "operator", request.headers.get("x-vision-view")
    )
    data = await _read_json(request, maximum)
    try:
        return model.model_validate_json(data)
    except ValidationError:
        raise HTTPException(422, "invalid_environment_request") from None


@router.post("/quest/environment-reference")
async def environment_reference(request: Request, response: Response):
    selection = await _environment_request(
        request, response, environment_metric.ReferenceSelection, 4096
    )
    sample = live.environment_sample()
    if sample is None or (sample.item.session_id, sample.item.tracking_epoch) != (
        selection.session_id,
        selection.tracking_epoch,
    ):
        raise HTTPException(409, "sample_unavailable")
    item = sample.item
    native = selection.mode == "native"
    reasons = (
        environment_metric.native_reasons(item, sample.repeated)
        if native
        else environment_metric.alignment_reasons(item, sample.repeated)
    )
    if reasons:
        raise HTTPException(409, reasons[0])
    record = item.depth if native else item.rgb
    rgb = (
        sample.depth_preview
        if native
        else "data:image/jpeg;base64," + record.jpeg_base64
    )
    if not rgb:
        raise HTTPException(409, "depth_unavailable")
    digest = (
        environment_metric.native_digest(item)
        if native
        else environment_metric.geometry_digest(item)
    )
    reference = live.freeze_environment(selection, sample)
    return {
        "reference_id": reference.id,
        "session_id": item.session_id,
        "tracking_epoch": item.tracking_epoch,
        "sequence": item.sequence,
        "width": record.width,
        "height": record.height,
        "rgb": rgb,
        "geometry_sha256": digest,
        "mode": selection.mode,
    }


def _environment_reference(reference_id):
    reference = live.environment_reference(reference_id)
    if reference is None:
        raise HTTPException(409, "reference_expired")
    return reference


@router.post("/quest/environment-measure")
async def environment_measure(request: Request, response: Response):
    selection = await _environment_request(
        request, response, environment_metric.MeasurementRequest, 16 * 1024
    )
    reference = _environment_reference(selection.reference_id)
    if not _memory_slots.acquire(blocking=False):
        raise HTTPException(429, "memory_busy")
    try:
        result = await run_in_threadpool(
            environment_metric.measure,
            reference.sample.item,
            reference.sample.repeated,
            selection,
            reference.mode,
        )
    except ValidationError:
        raise HTTPException(409, "invalid_environment_measurement") from None
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from None
    finally:
        _memory_slots.release()
    _environment_reference(selection.reference_id).measurement = result
    return result


@router.post("/quest/environment-project")
async def environment_project(request: Request, response: Response):
    selection = await _environment_request(
        request, response, environment_metric.ProjectionRequest, 4 * 1024 * 1024
    )
    reference = _environment_reference(selection.reference_id)
    if reference.mode != "registered" or not reference.measured:
        raise HTTPException(409, "external_qualification_required")
    if not _memory_slots.acquire(blocking=False):
        raise HTTPException(429, "memory_busy")
    try:
        result = await run_in_threadpool(
            environment_metric.project,
            reference.sample.item,
            reference.sample.repeated,
            selection,
            _catalog(),
            reference.measurement,
        )
    except ValidationError:
        raise HTTPException(409, "invalid_environment_projection") from None
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from None
    except OSError:
        raise HTTPException(503, "map_catalog_unavailable") from None
    finally:
        _memory_slots.release()
    _environment_reference(selection.reference_id)
    return result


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


async def _analyze(
    request: Request, response: Response, stream: bool, *, quest_required=False
):
    started = monotonic()
    if not _slots.acquire(blocking=False):
        raise HTTPException(429, "analysis_busy", headers={"Retry-After": "1"})
    quest_session = None
    quest_slot = False
    try:
        scope = request.headers.get("x-vision-quest-scope")
        quest_profile = request.headers.get("x-vision-quest-profile")
        explicit = quest_required or scope is not None or quest_profile is not None
        if explicit and (
            not stream
            or scope not in live.QUEST_SCOPES
            or quest_profile not in live.QUEST_PROFILES
        ):
            raise HTTPException(422, "invalid_quest_scope_or_profile")
        key = request.headers.get("x-vision-view") if stream else None
        token = request.headers.get("x-vision-automation") if stream else None
        live.authorize(token)
        if key is not None:
            live.valid_key(key)
        if explicit:
            _quest_authorize(request, response, scope, key)
        packet = await _packet(request)
        if explicit and packet.source_id != "quest":
            raise HTTPException(422, "quest_source_required")
        if (
            not explicit
            and packet.source_id == "quest"
            and live.quest_session_registered(packet.session_id)
        ):
            raise HTTPException(409, "quest_scope_required")
        if explicit and scope != "operator":
            packet = packet.model_copy(
                update={"device_id": None, "transport_epoch": None}
            )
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
        if explicit:
            quest_slot = _quest_slots.acquire(blocking=False)
            if not quest_slot:
                raise HTTPException(
                    429, "quest_frame_busy", headers={"Retry-After": "1"}
                )
            quest_session = live.begin_quest(
                packet,
                scope,
                quest_profile,
                key,
                profile_control=request.headers.get("x-vision-quest-profile-control")
                == "1",
            )
            if scope != "operator":
                channel = "quest-" + scope
            result = await run_in_threadpool(
                pipeline.analyze, packet, channel, quest_profile
            )
            result.update(quest_scope=scope, quest_profile=quest_profile)
        else:
            result = await run_in_threadpool(pipeline.analyze, packet, channel)
        if explicit and quest_session.stopped:
            raise HTTPException(409, "quest_session_closed")
        if (
            not explicit
            and packet.source_id == "quest"
            and live.quest_session_registered(packet.session_id)
        ):
            raise HTTPException(409, "quest_scope_required")
        epoch = result.pop("_observation_epoch", None)
        operator_stream = (
            stream
            and token is None
            and (
                scope == "operator" if explicit else _operator_stream(request, response)
            )
        )
        if operator_stream:
            # Give best-effort catalogue presentation a bounded budget. A late
            # read may finish on the worker, but cannot mutate the published frame.
            decorated = {
                **result,
                "objects": [item.copy() for item in result["objects"]],
            }
            with move_on_after(0.1) as budget:
                await to_thread.run_sync(
                    decorate, packet, decorated, epoch, abandon_on_cancel=True
                )
            if not budget.cancel_called:
                result = decorated
            live_captures.remember(packet, result)
        if explicit and quest_session.stopped:
            raise HTTPException(409, "quest_session_closed")
        if (
            not explicit
            and packet.source_id == "quest"
            and live.quest_session_registered(packet.session_id)
        ):
            raise HTTPException(409, "quest_scope_required")
        if stream:
            if owner is not None:
                result["analysis_location"] = owner
            if packet.source_id != "quest" or (operator_stream and key is None):
                _last_frame[packet.source_id] = monotonic()
        if explicit:
            diagnostics = result["diagnostics"].copy()
            diagnostics.pop("object_memory_key", None)
            diagnostics.pop("object_states", None)
            published = {**result, "diagnostics": diagnostics}
            if monotonic() - started < live.VIEW_TTL:
                live.finish_quest(quest_session, published)
                current = live.operator_quest()
                if (
                    scope == "operator"
                    and current
                    and current["session_id"] == packet.session_id
                ):
                    requested = live.pending_quest_profile(quest_session)
                    if requested:
                        result["quest_requested_profile"] = requested
            return result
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
        if quest_session is not None:
            live.finish_quest(quest_session, None)
        if quest_slot:
            _quest_slots.release()
        _slots.release()
