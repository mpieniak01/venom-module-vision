"""Operator-only analysis. Read-only access to selected maps, no robot or camera I/O."""

from threading import BoundedSemaphore

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import Field, ValidationError
from starlette.concurrency import run_in_threadpool

from ..mission import Allocation, Dispatch, Mission, Preview, allocate, preview
from ..mission_compare import CompareRequest, Comparison, compare
from ..mission_benchmark import BenchmarkRequest, BenchmarkResult, benchmark
from ..mission_explore import ExploreRequest, ExploreResult, explore
from ..mission_motion import MotionRequest, MotionResult, simulate_motion
from ..mission_stop import StopRequest, StopResult, audit_stop
from ..mission_patch import PatchRequest, PatchResult, project_patch
from ..mission_pose import PoseRequest, PoseResult, estimate_pose
from ..mission_replay import ReplayRequest, ReplayResult, replay
from ..mission_trace import TraceRequest, TraceResult, analyze_trace
from ..mission_tracking import TrackingRequest, TrackingResult, track
from ..mission_room_evidence import room_evidence
from ..room_calibration_consumers import (
    CalibrationMapRegistration,
    CalibrationRef,
    FloorProjection,
    current_profile,
    export_measurements,
    map_registration,
    project_measured_floor,
    room_calibration_summary,
)
from ..room_map_bindings import BindingReadError, Revision, RoomRef, read_bindings
from ..locations import LocationReadError, read_locations
from . import locations, maps, room_map_bindings
from ..sources import MAX_BODY, Contract
from ..map_catalog import CatalogError, MapRef
from ..mission_corridors import room_corridors
from .scans import _NO_STORE, _operator_only, _read_json

router = APIRouter(prefix="/missions")
_capacity = BoundedSemaphore(2)


def _evaluate(model, operation, body):
    if not _capacity.acquire(blocking=False):
        raise HTTPException(429, "mission_busy", headers=_NO_STORE)
    try:
        try:
            data = model.model_validate_json(body)
        except ValidationError:
            raise HTTPException(422, "invalid_mission", headers=_NO_STORE) from None
        try:
            return operation(data)
        except ValueError as exc:
            code = str(exc)
            # Never include payload excerpts or arbitrary exception text.
            if not (
                code.startswith(("pose_", "calibration_"))
                and code.replace("_", "").isalpha()
                and len(code) < 64
                or code
                in {
                    "outside_patch",
                    "outside_calibration",
                    "outside_calibration_support",
                }
            ):
                code = "invalid_mission"
            raise HTTPException(422, code, headers=_NO_STORE) from None
    finally:
        _capacity.release()


async def _analyze(request, response, model, operation, limit=MAX_BODY):
    _operator_only(request, response)
    body = await _read_json(request, limit)
    return await run_in_threadpool(_evaluate, model, operation, body)


@router.post("/preview")
async def mission_preview(request: Request, response: Response) -> Preview:
    return await _analyze(request, response, Mission, preview)


@router.post("/pose")
async def mission_pose(request: Request, response: Response) -> PoseResult:
    return await _analyze(request, response, PoseRequest, estimate_pose)


@router.post("/replay")
async def mission_replay(request: Request, response: Response) -> ReplayResult:
    return await _analyze(request, response, ReplayRequest, replay)


@router.post("/dispatch")
async def mission_dispatch(request: Request, response: Response) -> Allocation:
    return await _analyze(request, response, Dispatch, allocate, 65536)


@router.post("/trace")
async def mission_trace(request: Request, response: Response) -> TraceResult:
    return await _analyze(request, response, TraceRequest, analyze_trace)


@router.post("/compare")
async def mission_compare(request: Request, response: Response) -> Comparison:
    return await _analyze(request, response, CompareRequest, compare)


@router.post("/patch")
async def mission_patch(request: Request, response: Response) -> PatchResult:
    return await _analyze(request, response, PatchRequest, project_patch)


@router.post("/benchmark")
async def mission_benchmark(request: Request, response: Response) -> BenchmarkResult:
    return await _analyze(request, response, BenchmarkRequest, benchmark)


@router.post("/explore")
async def mission_explore(request: Request, response: Response) -> ExploreResult:
    return await _analyze(request, response, ExploreRequest, explore)


@router.post("/motion")
async def mission_motion(request: Request, response: Response) -> MotionResult:
    return await _analyze(request, response, MotionRequest, simulate_motion)


@router.post("/stop")
async def mission_stop(request: Request, response: Response) -> StopResult:
    return await _analyze(request, response, StopRequest, audit_stop)


@router.post("/track")
async def mission_track(request: Request, response: Response) -> TrackingResult:
    return await _analyze(request, response, TrackingRequest, track)


class CorridorRequest(Contract):
    room: RoomRef
    binding_revision: Revision
    source_index: int = Field(ge=0, lt=12)
    map: MapRef
    start: tuple[int | float, int | float] | None = None
    goal: tuple[int | float, int | float] | None = None
    h40_cell_m: float | None = Field(default=None, ge=0.01, le=1)


def _corridors(data: CorridorRequest, result: dict):
    i = data.source_index
    sources = result["sources"]
    if (
        result["binding_revision"] != data.binding_revision
        or i >= len(sources)
        or any(sources[i].get(k) != v for k, v in data.map.model_dump().items())
    ):
        raise HTTPException(409, "room_changed", headers=_NO_STORE)
    source = sources[i]
    try:
        routes = room_corridors(
            source, data.start, data.goal, h40_cell_m=data.h40_cell_m
        )
    except ValueError:
        raise HTTPException(422, "invalid_corridor", headers=_NO_STORE) from None
    return {
        **routes,
        "binding_revision": data.binding_revision,
        "map": data.map.model_dump(),
        "source_index": i,
        "mesh_band_m": source.get("mesh_band_m"),
    }


def _room_preview(room: RoomRef, query: CorridorRequest | None = None):
    catalog = maps._catalog()
    addresses = locations._path()
    bindings = room_map_bindings._path()
    try:
        snapshot = read_bindings(bindings)
        if not room.exists(read_locations(addresses, catalog)):
            raise HTTPException(404, "room_unknown", headers=_NO_STORE)
        result = room_evidence(catalog, snapshot, room)
        if query is None:
            try:
                result["natural_calibrations"] = room_calibration_summary(
                    _calibration_store().profiles(), room
                )
            except (OSError, ImportError, ValueError):
                result["natural_calibrations"] = []
        if query is not None:
            result = _corridors(query, result)
        else:
            for source in result.get("sources", []):
                source.pop("_mesh", None)
        if snapshot != read_bindings(bindings) or not room.exists(
            read_locations(addresses, catalog)
        ):
            raise HTTPException(409, "room_changed", headers=_NO_STORE)
        return result
    except (OSError, BindingReadError, ValueError):
        raise HTTPException(503, "room_unavailable", headers=_NO_STORE) from None


@router.post("/room-evidence")
async def mission_room_evidence(request: Request, response: Response):
    return await _analyze(request, response, RoomRef, _room_preview, 4096)


@router.post("/room-corridors")
async def mission_room_corridors(request: Request, response: Response):
    return await _analyze(
        request,
        response,
        CorridorRequest,
        lambda data: _room_preview(data.room, data),
        4096,
    )


def _calibration_store():
    from ..room_calibration import RoomCalibrationStore, room_calibration_path

    return RoomCalibrationStore(room_calibration_path())


def _with_calibration(data, action):
    from ..room_calibration import CalibrationError

    try:
        store = _calibration_store()
        profile = current_profile(store, data)
        result = action(profile)
        # Recheck the revision after the operation to reject concurrent changes.
        current_profile(store, data)
        return result
    except (KeyError, FileNotFoundError):
        raise HTTPException(
            404, "calibration_profile_not_found", headers=_NO_STORE
        ) from None
    except CalibrationError as exc:
        if str(exc) == "profile_not_found":
            raise HTTPException(
                404, "calibration_profile_not_found", headers=_NO_STORE
            ) from None
        raise HTTPException(503, "calibration_unavailable", headers=_NO_STORE) from None
    except (OSError, ImportError, BindingReadError, LocationReadError):
        raise HTTPException(503, "calibration_unavailable", headers=_NO_STORE) from None
    except CatalogError as exc:
        if str(exc) == "map_not_found":
            raise HTTPException(
                404, "calibration_map_not_found", headers=_NO_STORE
            ) from None
        raise HTTPException(503, "calibration_unavailable", headers=_NO_STORE) from None


@router.post("/calibrated-floor")
async def calibrated_floor(request: Request, response: Response):
    return await _analyze(
        request,
        response,
        FloorProjection,
        lambda data: _with_calibration(
            data, lambda profile: project_measured_floor(profile, data)
        ),
        65536,
    )


@router.post("/calibration-measurements")
async def calibration_measurements(request: Request, response: Response):
    return await _analyze(
        request,
        response,
        CalibrationRef,
        lambda data: _with_calibration(data, export_measurements),
        4096,
    )


def _register_calibrated_map(profile, data):
    if not data.room.exists(read_locations(locations._path(), maps._catalog())):
        raise ValueError("calibration_map_room_mismatch")
    path = room_map_bindings._path()
    snapshot = read_bindings(path)
    result = map_registration(profile, data, snapshot, maps._catalog())
    if snapshot != read_bindings(path):
        raise ValueError("calibration_map_room_mismatch")
    return result


@router.post("/calibration-map-registration")
async def calibration_map_registration(request: Request, response: Response):
    return await _analyze(
        request,
        response,
        CalibrationMapRegistration,
        lambda data: _with_calibration(
            data, lambda profile: _register_calibrated_map(profile, data)
        ),
        65536,
    )
