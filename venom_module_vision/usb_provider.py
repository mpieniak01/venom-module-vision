"""Bounded opt-in WinRT RGB/IR sessions for a trusted local Linux bridge."""

import base64
import logging
import os
import secrets
import select
import shutil
import subprocess
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.client import HTTPException
from pathlib import Path
from threading import Event, Lock, Thread
from time import monotonic
from typing import Literal

import cv2
import numpy as np
from pydantic import Field

from .live_transport import post_packet
from .sources import Contract
from .usb_ir import SIZE, BridgeReport, Sample, read_report

Mode = Literal["shared", "exclusive"]
Profile = Literal["preview", "native"]

_logger = logging.getLogger(__name__)
_COLD_POST_TIMEOUT = 10
_POST_TIMEOUT = 3
_RGB_PREVIEW_MAX_AGE = 2.5
_RGB_CAPTURE_TIMEOUT = 10.0


class StartUsb(Contract):
    mode: Mode = "shared"
    profile: Profile = "preview"
    fps: float = Field(default=10, ge=0.1, le=10)
    ttl_seconds: int = Field(default=120, ge=1, le=300)


class ManagedUsb(StartUsb):
    """Provider-owned shared capture with a daily renewal boundary."""

    mode: Literal["shared"] = "shared"
    profile: Literal["native"] = "native"
    fps: float = Field(default=5, ge=0.1, le=10)
    ttl_seconds: int = Field(default=86400, ge=1, le=86400)


class StopUsb(Contract):
    session_id: str = Field(pattern=r"^[a-f0-9]{32}$")


class StreamInfo(Contract):
    kind: Literal["Color", "Infrared"]
    subtype: Literal["NV12", "L8"]
    width: int = Field(ge=64, le=3840)
    height: int = Field(ge=64, le=2160)
    fps_num: int = Field(default=0, ge=0, le=100_000)
    fps_den: int = Field(default=1, ge=1, le=100_000)

    def preview(self):
        scale = min(SIZE[0] / self.width, SIZE[1] / self.height)
        width, height = round(self.width * scale), round(self.height * scale)
        return {
            **self.model_dump(),
            "conversion": "NV12->RGB8" if self.kind == "Color" else "L8->Gray8",
            "resized": [width, height],
            "padding": [
                (SIZE[0] - width) // 2,
                (SIZE[1] - height) // 2,
                SIZE[0] - width - (SIZE[0] - width) // 2,
                SIZE[1] - height - (SIZE[1] - height) // 2,
            ],
        }


class BridgeInfo(Contract):
    status: Literal["waiting"]
    fingerprint: str = Field(pattern=r"^[a-f0-9]{64}$")
    streams: list[StreamInfo] = Field(min_length=2, max_length=2)

    def validate_profile(self, profile):
        rgb, ir = self.streams
        if (
            (rgb.kind, rgb.subtype, ir.kind, ir.subtype)
            != ("Color", "NV12", "Infrared", "L8")
            or any(item.width % 2 or item.height % 2 for item in self.streams)
            or (
                profile == "native"
                and (rgb.width, rgb.height, ir.width, ir.height)
                != (2592, 1944, 640, 360)
            )
        ):
            raise BridgeError("profile_mismatch")


class BridgeError(RuntimeError):
    """Report a safe capture status."""


class TimedReader:
    def __init__(self, stream, stop):
        self.stream = stream
        self.stop = stop
        self.deadline = 0.0

    def limit(self, seconds):
        self.deadline = monotonic() + seconds

    def read(self, size):
        result = bytearray()
        fd = self.stream.fileno()
        while len(result) < size:
            if self.stop.is_set():
                raise BridgeError("stopped")
            remaining = self.deadline - monotonic()
            if remaining <= 0:
                raise BridgeError("timeout")
            if not select.select([fd], [], [], min(0.1, remaining))[0]:
                continue
            data = os.read(fd, size - len(result))
            if not data:
                raise BridgeError("disconnected")
            result.extend(data)
        return bytes(result)


def bridge_available():
    return shutil.which("powershell.exe") is not None


def connected_rgb_ir():
    """Enumerate the supported USB camera without opening either sensor."""
    if not bridge_available():
        return None
    command = (
        "$ErrorActionPreference = 'Stop'; "
        "$devices = @(Get-PnpDevice -PresentOnly -Class Camera,Image | "
        "Where-Object { $_.InstanceId -like 'USB\\VID_0C45&PID_6375&*' }); "
        "if ($devices.Count -gt 0) { 'present' } else { 'absent' }"
    )
    try:
        result = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command],
            capture_output=True,
            timeout=7,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    answer = result.stdout.strip()
    return answer == b"present" if answer in (b"present", b"absent") else None


def _command(config):
    # Only an enum and a bounded integer, never arbitrary shell arguments.
    prelude = (
        f"$VisionMode = '{config.mode}'; "
        f"$VisionProfile = '{config.profile}'; "
        f"$VisionTtl = {config.ttl_seconds}; "
    )
    source = Path(__file__).resolve().parents[1] / "scripts" / "usb_winrt.ps1"
    argument = base64.b64encode(
        (prelude + source.read_text(encoding="utf-8")).encode("utf-16le")
    ).decode("ascii")
    return [
        "powershell.exe",
        "-NoProfile",
        "-NonInteractive",
        "-EncodedCommand",
        argument,
    ]


@contextmanager
def open_bridge(config: StartUsb, stop: Event):
    if not bridge_available():
        raise BridgeError("unavailable")
    proc = subprocess.Popen(
        _command(config),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        env={k: v for k, v in os.environ.items() if k != "VISION_AUTOMATION_TOKEN"},
        bufsize=0,
    )
    try:
        reader = TimedReader(proc.stdout, stop)
        reader.limit(20)
        report = read_report(reader)
        if report.get("status") != "waiting":
            raise BridgeError(BridgeReport.model_validate(report).status)
        info = BridgeInfo.model_validate(report)
        info.validate_profile(config.profile)
        prior = (-1.0, -1.0)

        def sample():
            nonlocal prior
            reader.limit(6)
            proc.stdin.write(b"\x01")
            proc.stdin.flush()
            item = Sample.read(reader, info.fingerprint)
            rgb, ir = info.streams
            if item.rgb is not None:
                if item.rgb.size != (rgb.width, rgb.height):
                    raise BridgeError("profile_mismatch")
                if item.rgb.timestamp_ms <= prior[0]:
                    raise BridgeError("disconnected")
                prior = item.rgb.timestamp_ms, prior[1]
            if item.pair is not None:
                pair = item.pair
                if pair.ir_size != (ir.width, ir.height):
                    raise BridgeError("profile_mismatch")
                if pair.ir_ms <= prior[1]:
                    raise BridgeError("disconnected")
                prior = prior[0], pair.ir_ms
            return item

        yield info, sample
    finally:
        try:
            proc.stdin.close()
        finally:
            proc.stdout.close()
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=3)


class Stats:
    def __init__(self):
        self.pairs = self.rejected = self.sent = 0
        self.samples = 0
        self.skews = deque(maxlen=256)
        self.started = monotonic()
        self.ended = None

    def add(self, item):
        self.samples += 1
        if item.report.skew_ms is not None:
            self.skews.append(item.report.skew_ms)
        if item.pair is not None:
            self.pairs += 1
        else:
            self.rejected += 1

    def snapshot(self):
        elapsed = max(0.001, (self.ended or monotonic()) - self.started)
        return {
            "samples": self.samples,
            "valid_pairs": self.pairs,
            "rejected_pairs": self.rejected,
            "sent_pairs": self.sent,
            "fps": round(self.pairs / elapsed, 2),
            "skew_p50_ms": float(np.percentile(self.skews, 50)) if self.skews else None,
            "skew_p95_ms": float(np.percentile(self.skews, 95)) if self.skews else None,
            "skew_sample_count": len(self.skews),
            "transport_skew_limit_ms": 35,
            "stereo_skew_limit_ms": None,
        }


def _post(packet, key, *, timeout=_POST_TIMEOUT):
    # Share the local provider transport and frame policy with the CLI.
    return post_packet(
        packet,
        {"Content-Type": "application/json", "X-Vision-View": key},
        timeout=timeout,
    )


class UsbProvider:
    def __init__(self):
        self.lock = Lock()
        self.thread = None
        self.stop = Event()
        self.state = {"state": "idle", "session_id": None, "capture_status": None}
        self.stats = None
        self.latest = None
        self.alignment = None
        self._view_key = None
        self._rgb_preview = None

    def preview_sample(self):
        """Return the latest shared RGB JPEG, identity and monotonic receive time."""
        with self.lock:
            if (
                self.stop.is_set()
                or self.state["state"] != "running"
                or self._rgb_preview is None
            ):
                return None
            return self._rgb_preview[:3]

    def preview_info(self):
        with self.lock:
            return self._preview_info()

    def preview_key(self):
        with self.lock:
            if self.state["state"] == "running":
                return self._view_key
            return None

    def status(self):
        with self.lock:
            return self._snapshot()

    def _snapshot(self):
        data = dict(self.state)
        data["statistics"] = self.stats.snapshot() if self.stats else None
        data["preview_rgb"] = self._preview_info()
        return data

    def _preview_info(self):
        if (
            self.stop.is_set()
            or self.state["state"] != "running"
            or self._rgb_preview is None
        ):
            return None
        _, (_, sequence), received, (width, height) = self._rgb_preview
        age = monotonic() - received
        return {
            "width": width,
            "height": height,
            "sequence": sequence,
            "age_seconds": round(age, 3),
            "fresh": age <= _RGB_PREVIEW_MAX_AGE,
        }

    def start(self, config: StartUsb):
        with self.lock:
            if self.thread is not None and self.thread.is_alive():
                raise BridgeError("camera_busy")
            if not bridge_available():
                self.state = {
                    "state": "unavailable",
                    "session_id": None,
                    "capture_status": None,
                }
                return self._snapshot()
            session_id = secrets.token_hex(16)
            key = secrets.token_hex(16)
            self._view_key = key
            self.stop = Event()
            self.stats = Stats()
            self.latest = None
            self._rgb_preview = None
            self.alignment = None
            self.state = {
                "state": "starting",
                "session_id": session_id,
                "capture_status": "waiting",
                "managed": isinstance(config, ManagedUsb),
                **config.model_dump(),
                "streams": None,
                "output_size": list(SIZE),
                "depth_available": False,
                "alignment_id": None,
            }
            self.thread = Thread(
                target=self._run, args=(config, session_id, key), daemon=True
            )
            self.thread.start()
            return {**self._snapshot(), "view_key": key}

    def stop_session(self, session_id):
        with self.lock:
            if self.state["session_id"] != session_id:
                raise BridgeError("session_not_found")
            if (
                self.thread
                and self.thread.is_alive()
                and self.state["state"] in ("starting", "running", "stopping")
            ):
                self.state["state"] = "stopping"
                self.stop.set()
                self.latest = None
                self._rgb_preview = None
            return self._snapshot()

    def latest_pair(self, session_id):
        with self.lock:
            if (
                self.state["session_id"] != session_id
                or self.state["state"] != "running"
                or self.latest is None
                or monotonic() - self.latest[0] > 2.5
            ):
                raise BridgeError("fresh_usb_pair_required")
            return self.latest[1]

    def align(self, session_id, profile_id, alignment, support):
        with self.lock:
            if (
                self.state["session_id"] != session_id
                or self.state["state"] != "running"
            ):
                raise BridgeError("fresh_usb_pair_required")
            if alignment is not None and (
                self.latest is None
                or monotonic() - self.latest[0] > 2.5
                or self.latest[1].device != alignment.device
            ):
                raise BridgeError("profile_mismatch")
            self.alignment = alignment
            self.state["alignment_id"] = profile_id
            self.state["alignment_from_sequence"] = None
            self.state["common_support"] = support
            return self._snapshot()

    def _deliver(self, pair, session_id, sequence, alignment, key, end):
        packet = pair.packet(session_id, sequence, "auto", alignment)
        remaining = end - monotonic()
        if self.stop.is_set() or remaining <= 0:
            return
        with self.lock:
            budget = _POST_TIMEOUT if self.stats.sent else _COLD_POST_TIMEOUT
        if _post(packet, key, timeout=min(budget, remaining)):
            with self.lock:
                self.stats.sent += 1
                if (
                    alignment is not None
                    and alignment is self.alignment
                    and not self.state.get("alignment_from_sequence")
                ):
                    self.state["alignment_from_sequence"] = sequence

    def _run(self, config, session_id, key):
        final = "stopped"
        terminal = None
        end = monotonic() + config.ttl_seconds
        sequence = 0
        rgb_sequence = 0
        empty = 0
        try:
            with (
                ThreadPoolExecutor(max_workers=1) as deliveries,
                open_bridge(config, self.stop) as (info, sample),
            ):
                pending = None
                with self.lock:
                    if not self.stop.is_set():
                        self.state["state"] = "running"
                    self.state["streams"] = [s.preview() for s in info.streams]
                last_rgb = monotonic()
                while not self.stop.is_set() and monotonic() < end:
                    started = monotonic()
                    item = sample()
                    received = monotonic()
                    preview = None
                    if item.rgb is not None:
                        preview = item.rgb.preview_jpeg()
                        last_rgb = received
                    with self.lock:
                        self.state["capture_status"] = item.report.status
                        self.stats.add(item)
                        self.latest = (
                            (received, item.pair) if item.pair is not None else None
                        )
                        if preview is not None and not self.stop.is_set():
                            jpeg, size = preview
                            rgb_sequence += 1
                            self._rgb_preview = (
                                jpeg,
                                (session_id, rgb_sequence),
                                received,
                                size,
                            )
                        alignment = self.alignment
                    empty = empty + 1 if item.report.status == "waiting" else 0
                    if empty >= 5:
                        raise BridgeError("disconnected")
                    if received - last_rgb > _RGB_CAPTURE_TIMEOUT:
                        raise BridgeError("rgb_timeout")
                    if pending is not None and pending.done():
                        pending.result()
                        pending = None
                    # Drop analysis frames while a delivery is in flight. RGB capture
                    # and preview must never wait for the detector or HTTP transport.
                    if (
                        pending is None
                        and item.pair is not None
                        and not self.stop.is_set()
                    ):
                        sequence += 1
                        pending = deliveries.submit(
                            self._deliver,
                            item.pair,
                            session_id,
                            sequence,
                            alignment,
                            key,
                            end,
                        )
                    self.stop.wait(max(0, 1 / config.fps - (monotonic() - started)))
                if pending is not None:
                    pending.result()
        except BridgeError as exc:
            if not self.stop.is_set():
                terminal = str(exc)
                final = "unavailable" if terminal == "unavailable" else "failed"
        except TimeoutError:
            if not self.stop.is_set() and monotonic() < end:
                _logger.warning("USB RGB/IR delivery timed out")
                terminal = "transport_timeout"
                final = "failed"
        except (
            OSError,
            ValueError,
            RuntimeError,
            HTTPException,
            cv2.error,
            ImportError,
        ) as exc:
            if not self.stop.is_set():
                # Do not log exception messages, which could contain packet data.
                _logger.warning("USB RGB/IR session failed (%s)", type(exc).__name__)
                terminal = "disconnected"
                final = "failed"
        finally:
            with self.lock:
                self.stats.ended = monotonic()
                self.latest = None
                self._rgb_preview = None
                self.alignment = None
                self.state["state"] = final
                self._view_key = None
                self.state["alignment_id"] = None
                self.state["common_support"] = None
                if terminal:
                    self.state["capture_status"] = terminal
            # A stopped capture cannot keep a board-image collection alive.
            from .usb_calibration import optical

            optical.end(session_id)


provider = UsbProvider()


class UsbPreviewSupervisor:
    """Own one capture and a cached physical-presence state for every viewer."""

    def __init__(self, source, enabled=True):
        self.source = source
        self.enabled = enabled
        self.available = None
        self.lock = Lock()
        self.scan_lock = Lock()
        self.closed = Event()
        self.wake = Event()
        self.retry_after = 0.0
        self.thread = Thread(target=self.run, name="vision-usb-preview", daemon=True)
        self.watcher = Thread(
            target=self.watch_presence, name="vision-usb-presence", daemon=True
        )

    def _active(self):
        with self.source.lock:
            state = self.source.state
            running = self.source.thread is not None and self.source.thread.is_alive()
            return (
                running,
                state.get("managed", False),
                state.get("session_id"),
                state["state"],
            )

    def snapshot(self):
        with self.lock:
            active, managed, _, capture = self._active()
            available = True if capture == "running" else self.available
            preview = self.source.preview_info() if capture == "running" else None
            age = preview["age_seconds"] if preview else None
            requested = self.enabled
            enabled = requested or (active and not managed and capture != "stopping")
            # A stop clears the preview immediately, but the capture owns the
            # device until the producer thread finishes unwinding the bridge.
            stopping = active and capture == "stopping"
            capture_active = (
                True
                if capture == "running" and active
                else None
                if active or available is None
                else False
            )
        # Keep the requested preference across a disconnect, while reporting the
        # effective state of hardware whose physical presence is confirmed.
        enabled = enabled if available is True else None
        streaming = bool(preview and preview["fresh"])
        if stopping:
            reason = "stopping"
        elif available is None:
            reason = "unknown"
        elif not available:
            reason = "unavailable"
        elif not enabled:
            reason = "powered_off"
        elif streaming:
            reason = "live"
        elif preview is not None:
            reason = "frame_expired"
        elif capture in ("unavailable", "failed"):
            reason = "capture_failed"
        else:
            reason = "starting"
        return {
            "connected": available,  # Legacy field for older clients.
            "available": available,
            "enabled": enabled,
            "requested_enabled": requested,
            "capture_active": capture_active,
            "streaming": streaming,
            "frame_age_seconds": age,
            "reason": reason,
            "preview_rgb": preview,
        }

    def _stop_active(self):
        active, _, session, _ = self._active()
        if active and session:
            try:
                self.source.stop_session(session)
            except BridgeError:
                pass  # The session ended in the meantime.

    def refresh(self):
        # Only startup, local device-change notifications and explicit refresh
        # enumerate PnP devices. A viewer's read is always an in-memory operation.
        with self.scan_lock:
            available = connected_rgb_ir()
            with self.lock:
                if self.closed.is_set():
                    return
                self.available = available
                if available is False:
                    self._stop_active()
                if available is True:
                    self.retry_after = 0.0
            self.wake.set()

    def set_enabled(self, enabled):
        with self.lock:
            if self.closed.is_set():
                raise BridgeError("unavailable")
            _, _, _, capture = self._active()
            if enabled and self.available is not True and capture != "running":
                raise BridgeError("unavailable")
            self.enabled = enabled
            self.retry_after = 0.0
            if not enabled:
                self._stop_active()
        self.wake.set()

    def run(self):
        self.refresh()
        while not self.closed.is_set():
            with self.lock:
                active, _, _, _ = self._active()
                if (
                    self.enabled
                    and self.available is True
                    and not active
                    and monotonic() >= self.retry_after
                    and not self.closed.is_set()
                ):
                    self.retry_after = monotonic() + 10
                    try:
                        self.source.start(ManagedUsb())
                    except BridgeError:
                        # A calibration command acquired the source in the meantime.
                        pass
            self.wake.wait(1)
            self.wake.clear()

    def watch_presence(self):
        """Subscribe to Windows device-arrival/removal events without a LAN scan."""
        if not bridge_available():
            return
        command = (
            "$ErrorActionPreference = 'Stop'; "
            "Register-WmiEvent -Query 'SELECT * FROM Win32_DeviceChangeEvent WHERE "
            "EventType = 2 OR EventType = 3' -SourceIdentifier VisionDevice | Out-Null; "
            "$pipe = [Console]::OpenStandardInput(); $byte = New-Object byte[] 1; "
            "$closing = $pipe.ReadAsync($byte, 0, 1); "
            "'ready'; try { while (!$closing.IsCompleted) { "
            "$event = Wait-Event -SourceIdentifier VisionDevice -Timeout 1; "
            "if ($null -ne $event) { Remove-Event -EventIdentifier $event.EventIdentifier; 'changed' } "
            "} } finally { Unregister-Event -SourceIdentifier VisionDevice; $pipe.Dispose() }"
        )
        try:
            proc = subprocess.Popen(
                [
                    "powershell.exe",
                    "-NoProfile",
                    "-NonInteractive",
                    "-Command",
                    command,
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                env={
                    k: v
                    for k, v in os.environ.items()
                    if k != "VISION_AUTOMATION_TOKEN"
                },
                bufsize=0,
            )
        except OSError:
            _logger.warning(
                "USB device change events are unavailable; use manual discovery"
            )
            return
        try:
            while not self.closed.is_set():
                if not select.select([proc.stdout], [], [], 0.5)[0]:
                    continue
                event = proc.stdout.readline()
                if not event:
                    if not self.closed.is_set():
                        _logger.warning(
                            "USB device change events ended; use manual discovery"
                        )
                    break
                if event.strip() in (b"ready", b"changed"):
                    self.refresh()
        finally:
            # Windows receives EOF through its standard-input pipe even when
            # launched through WSL. Let PowerShell unregister the subscription.
            proc.stdin.close()
            proc.stdout.close()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=3)

    def start(self):
        self.thread.start()
        self.watcher.start()

    def close(self):
        self.closed.set()
        self.wake.set()
        with self.lock:
            self._stop_active()
        if self.thread.is_alive():
            self.thread.join(8)
        if self.watcher.is_alive():
            self.watcher.join(10)
