"""Operator-only USB capture lifecycle. No device paths or shell arguments."""

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import ValidationError

from ..usb_provider import BridgeError, StartUsb, StopUsb, connected_rgb_ir, provider
from .maps import _allow_mutation
from .scans import _operator_only, _read_json

router = APIRouter(prefix="/usb-rgb-ir")
_NO_STORE = {"Cache-Control": "no-store"}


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


@router.get("/devices")
def devices(request: Request, response: Response):
    _operator(request, response)
    state = provider.status()["state"]
    return {"connected": True if state == "running" else connected_rgb_ir()}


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
