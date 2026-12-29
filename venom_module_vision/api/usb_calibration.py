"""Authorized calibration controls with only bounded profile data on disk."""

from base64 import b64encode
from json import dumps
from secrets import token_hex
from threading import Lock

import cv2
from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from ..usb_calibration import (
    BeginOptical,
    CheckOptical,
    InvalidateProfile,
    OpticalAction,
    ProfileAction,
    StationRequest,
    board_pdf,
    common_support,
    optical,
    read_optical,
    station_candidate,
    write_profile,
)
from ..usb_provider import BridgeError, provider
from .scans import _read_json
from .usb import _operator

router = APIRouter(prefix="/usb-rgb-ir/calibration")
_PROFILE_LOCK = Lock()
_NO_STORE = {"Cache-Control": "no-store"}


def _folder():
    from venom_core.core.module_data_policy import resolve_module_state_path

    return resolve_module_state_path(module_id="vision", file_name="usb-calibration")


async def _body(request, model, limit=4096):
    data = await _read_json(request, limit)
    try:
        return model.model_validate_json(data)
    except ValidationError:
        raise HTTPException(
            422, "invalid_usb_calibration_request", headers=_NO_STORE
        ) from None


async def _run(action):
    try:
        return await run_in_threadpool(action)
    except BridgeError as exc:
        raise HTTPException(409, str(exc), headers=_NO_STORE) from None
    except FileNotFoundError:
        raise HTTPException(404, "usb_profile_not_found", headers=_NO_STORE) from None
    except (OSError, ImportError):
        raise HTTPException(
            503, "usb_calibration_storage_unavailable", headers=_NO_STORE
        ) from None
    except ValueError as exc:
        code = str(exc)
        if not code.isidentifier() or len(code) > 80:
            code = "invalid_usb_calibration"
        raise HTTPException(422, code, headers=_NO_STORE) from None
    except cv2.error:
        raise HTTPException(
            422, "usb_calibration_fit_failed", headers=_NO_STORE
        ) from None


@router.get("/status")
def status(request: Request, response: Response):
    _operator(request, response)
    return optical.status()


@router.get("/board")
async def board(request: Request, response: Response, square_mm: int = 22):
    _operator(request, response)
    content = await _run(lambda: board_pdf(square_mm))
    return {"pdf_base64": b64encode(content).decode("ascii")}


@router.post("/begin")
async def begin(request: Request, response: Response):
    _operator(request, response, "usb_optical_begin")
    item = await _body(request, BeginOptical)

    def perform():
        provider.latest_pair(item.session_id)
        result = optical.begin(item.session_id, item.square_mm)
        try:
            provider.latest_pair(item.session_id)
        except BridgeError:
            optical.end(item.session_id)
            raise
        return result

    return await _run(perform)


@router.post("/sample")
async def sample(request: Request, response: Response):
    _operator(request, response, "usb_optical_sample")
    item = await _body(request, OpticalAction)
    return await _run(
        lambda: optical.add(item.session_id, provider.latest_pair(item.session_id))
    )


@router.post("/solve")
async def solve(request: Request, response: Response):
    _operator(request, response, "usb_optical_solve")
    item = await _body(request, OpticalAction)
    return await _run(lambda: optical.solve(item.session_id))


@router.post("/check")
async def check(request: Request, response: Response):
    _operator(request, response, "usb_optical_check")
    item = await _body(request, CheckOptical)
    return await _run(
        lambda: optical.check(
            item.session_id, provider.latest_pair(item.session_id), item.distance_m
        )
    )


@router.post("/save")
async def save(request: Request, response: Response):
    _operator(request, response, "usb_optical_save")
    item = await _body(request, OpticalAction)
    key = await _run(lambda: optical.save(item.session_id, _folder()))
    return {"profile_id": key}


@router.get("/profiles")
async def profiles(request: Request, response: Response):
    _operator(request, response)

    def collect():
        folder = _folder()
        if not folder.exists():
            return []
        rows = []
        paths = sorted(
            folder.glob("*.json"), key=lambda path: path.stat().st_mtime, reverse=True
        )
        for path in paths[:32]:
            try:
                profile = read_optical(folder, path.stem)
            except (ValueError, FileNotFoundError):
                continue
            rows.append(
                {
                    "profile_id": profile.profile_id,
                    "created_ms": profile.created_ms,
                    "fit_poses": profile.fit_poses,
                    "rms_px": profile.alignment.rig.rms_px,
                    "qualification": profile.qualification,
                }
            )
        return rows

    return {"profiles": await _run(collect)}


def _locked(action):
    with _PROFILE_LOCK:
        return action()


@router.get("/profiles/{profile_id}")
async def profile_detail(request: Request, response: Response, profile_id: str):
    _operator(request, response)
    return await _run(lambda: read_optical(_folder(), profile_id))


@router.post("/align")
async def align(request: Request, response: Response):
    _operator(request, response, "usb_optical_align")
    item = await _body(request, ProfileAction)

    def perform():
        if item.profile_id is None:
            return provider.align(item.session_id, None, None, None)
        profile = read_optical(_folder(), item.profile_id)
        support = common_support(profile.alignment, profile.rgb_size, profile.ir_size)
        return provider.align(
            item.session_id, profile.profile_id, profile.alignment, support
        )

    return await _run(lambda: _locked(perform))


@router.post("/invalidate")
async def invalidate(request: Request, response: Response):
    _operator(request, response, "usb_optical_invalidate")
    item = await _body(request, InvalidateProfile)

    def perform():
        folder = _folder()
        marker = folder / (item.profile_id + ".invalid")
        if not marker.exists():
            read_optical(folder, item.profile_id)
            marker.touch(exist_ok=True)
        current = provider.status()
        if (
            current.get("alignment_id") == item.profile_id
            and current["state"] == "running"
        ):
            provider.align(current["session_id"], None, None, None)
        return {"invalidated": item.profile_id}

    return await _run(lambda: _locked(perform))


@router.post("/station")
async def station(request: Request, response: Response):
    _operator(request, response, "usb_station_candidate")
    item = await _body(request, StationRequest, 32768)

    def perform():
        folder = _folder()
        profile = read_optical(folder, item.profile_id)
        result = station_candidate(profile, item)
        if result["qualification"] == "candidate":
            key = token_hex(16)
            result["candidate_id"] = key
            result["survey"] = item.model_dump(mode="json", exclude_none=True)
            write_profile(
                folder / "stations", key, dumps(result, allow_nan=False, indent=2)
            )
        return result

    return await _run(lambda: _locked(perform))
