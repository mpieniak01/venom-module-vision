"""Read Xiaomi's reported controls only for an operator-selected frame.

The Smart Life connector is optional. Its camera controls represent Home
Assistant state observed after frame selection, not sampled PTZ encoder angles.
"""

import asyncio
import base64
from datetime import UTC, datetime
from hashlib import sha256
from time import monotonic

from fastapi import HTTPException


_STATE_TIMEOUT_SECONDS = 3.0
_KNOWN_STANDARD_PIXELS = 1920 * 1080


def _stamp():
    return datetime.now(UTC).isoformat()


def private_camera_id(entity_id):
    # Match the browser's privateSourceId(source, NativeCamera.id) exactly.
    return sha256(("xiaomi\0wifi-" + entity_id).encode("utf-8")).hexdigest()


def _provider():
    from venom_module_smart_home.api import smart_home

    return smart_home


async def _read_state(provider, camera, token):
    settings = camera.camera_control
    roles = {
        camera.entity_id: "camera_power",
        settings.active_preset: "active_preset",
        settings.patrol: "patrol",
        settings.patrol_mode: "patrol_mode",
        settings.human_tracking: "human_tracking",
    }
    timestamps = {}

    async def read(client, entity_id):
        snapshot = await provider.read_snapshot(client, entity_id)
        if entity_id in roles:
            timestamps[roles[entity_id]] = {
                "last_changed": snapshot.last_changed,
                "last_updated": snapshot.last_updated,
                "last_reported": snapshot.last_reported,
            }
        return snapshot.state, snapshot.attributes

    async with provider.home_assistant_client(token) as client:
        state = await provider.read_camera_controls(
            client, camera.entity_id, settings, read
        )
    return {
        "camera_on": state.camera_on,
        "active_preset": state.active_preset,
        "preset_available": state.preset_available,
        "patrol": state.patrol,
        "patrol_mode": state.patrol_mode,
        "human_tracking": state.human_tracking,
        "entity_state_timestamps": timestamps,
    }


async def attach_xiaomi_capture_state(info: dict) -> None:
    """Append bounded, best-effort reported state without opening or moving a camera."""
    if info.get("source_id") != "xiaomi":
        return
    metadata = info.setdefault("capture_metadata", {})
    started_at = _stamp()
    started = monotonic()
    report = {
        "status": "unavailable",
        "source": "smart_home_home_assistant",
        "hardware_pose_measured": False,
        "capture_state_relation": "read_after_frame_selected",
        "read_started_at_utc": started_at,
    }
    metadata["xiaomi_control"] = report
    try:
        provider = _provider()
        config = provider.load_device_config()
        device_id = info.get("device_id")
        camera = next(
            (
                item
                for item in config.devices
                if item.device_type == "camera"
                and item.camera_control is not None
                and private_camera_id(item.entity_id) == device_id
            ),
            None,
        )
        if camera is None:
            report["reason"] = "camera_control_not_configured_or_identity_unknown"
            return
        token = provider.load_token()
        state = await asyncio.wait_for(
            _read_state(provider, camera, token), timeout=_STATE_TIMEOUT_SECONDS
        )
        report.update(status="reported", **state)
    except ImportError:
        report["reason"] = "smart_life_unavailable"
    except TimeoutError:
        report["reason"] = "camera_state_timeout"
    except (HTTPException, OSError, ValueError):
        report["reason"] = "camera_state_unavailable"
    finally:
        report["read_completed_at_utc"] = _stamp()
        report["read_duration_ms"] = round((monotonic() - started) * 1000, 1)


async def capture_xiaomi_native(request):
    """Request a fresh, unscaled snapshot from an operator-configured adapter."""
    from .room_calibration import CalibrationError, MAX_IMAGE_BYTES, _array

    try:
        provider = _provider()
        config = provider.load_device_config()
    except (ImportError, HTTPException, OSError, ValueError):
        raise CalibrationError("native_xiaomi_not_configured") from None
    requested_device = request.frame_ref.device_id if request.frame_ref else None
    cameras = [
        item
        for item in config.devices
        if item.device_type == "camera"
        and item.camera_analysis is not None
        and item.camera_analysis.snapshot_executable is not None
        and item.camera_analysis.snapshot_config is not None
        and (
            requested_device is None
            or private_camera_id(item.entity_id) == requested_device
        )
    ]
    if not cameras:
        raise CalibrationError("native_xiaomi_not_configured")
    if len(cameras) != 1:
        raise CalibrationError("native_xiaomi_device_ambiguous")
    camera = cameras[0]
    analysis = camera.camera_analysis
    power = None
    try:
        async with provider.home_assistant_client(provider.load_token()) as client:
            power, _ = await asyncio.wait_for(
                provider.read_entity(client, camera.entity_id),
                timeout=_STATE_TIMEOUT_SECONDS,
            )
    except (HTTPException, OSError, TimeoutError, ValueError):
        pass
    if power == "off":
        raise CalibrationError("native_xiaomi_camera_off")

    best = None
    for high_resolution in (True, False):
        started_at = _stamp()
        try:
            command = [str(analysis.snapshot_executable)]
            if high_resolution:
                command.append("--high-resolution")
            command.append(str(analysis.snapshot_config))
            raw = await provider.capture_process(*command, timeout=16)
            if not 0 < len(raw) <= MAX_IMAGE_BYTES:
                raise ValueError("invalid_native_camera_frame")
            jpeg = await provider.capture_process(
                analysis.ffmpeg_executable,
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "hevc",
                "-i",
                "pipe:0",
                "-map",
                "0:v:0",
                "-an",
                "-frames:v",
                "1",
                "-threads",
                "1",
                "-c:v",
                "mjpeg",
                "-q:v",
                "3",
                "-f",
                "image2pipe",
                "pipe:1",
                data=raw,
                timeout=8,
            )
            if not jpeg.startswith(b"\xff\xd8") or not jpeg.endswith(b"\xff\xd9"):
                raise ValueError("invalid_native_camera_jpeg")
            image = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
            height, width = _array(image).shape[:2]
        except (OSError, TimeoutError, ValueError, HTTPException):
            continue
        info = {
            "source_id": "xiaomi",
            "device_id": private_camera_id(camera.entity_id),
            "modality": "rgb",
            "width": width,
            "height": height,
            "frame_ref": None,
            "capture_metadata": {
                "geometry": "xiaomi_native_snapshot",
                "profile": "native_resolution",
                "native_resolution_requested": True,
                "adapter_high_resolution": high_resolution,
                "adapter_fallback": not high_resolution,
                "jpeg_quality": 3,
                "source_width": width,
                "source_height": height,
                "clock": "server_snapshot_interval",
                "capture_started_at_utc": started_at,
                "capture_completed_at_utc": _stamp(),
                "device_identity": "configured_device",
                "calibration": None,
            },
        }
        if best is None or width * height > best[0]["width"] * best[0]["height"]:
            best = (info, image)
        if high_resolution and width * height >= _KNOWN_STANDARD_PIXELS:
            info["capture_metadata"]["adapter_fallback_attempted"] = False
            return info, image
    if best is None:
        raise CalibrationError("native_xiaomi_capture_unavailable")
    best[0]["capture_metadata"]["adapter_fallback_attempted"] = True
    return best
