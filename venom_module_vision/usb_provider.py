"""Bounded opt-in WinRT RGB/IR sessions for a trusted local Linux bridge."""

import base64
import logging
import os
import secrets
import select
import shutil
import subprocess
from collections import deque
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
            if item.pair is not None:
                pair = item.pair
                rgb, ir = info.streams
                if pair.rgb_size != (rgb.width, rgb.height) or pair.ir_size != (
                    ir.width,
                    ir.height,
                ):
                    raise BridgeError("profile_mismatch")
                if pair.color_ms <= prior[0] or pair.ir_ms <= prior[1]:
                    raise BridgeError("disconnected")
                prior = pair.color_ms, pair.ir_ms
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
        return data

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

    def _run(self, config, session_id, key):
        final = "stopped"
        terminal = None
        end = monotonic() + config.ttl_seconds
        sequence = 0
        empty = 0
        try:
            with open_bridge(config, self.stop) as (info, sample):
                with self.lock:
                    if not self.stop.is_set():
                        self.state["state"] = "running"
                    self.state["streams"] = [s.preview() for s in info.streams]
                while not self.stop.is_set() and monotonic() < end:
                    started = monotonic()
                    item = sample()
                    with self.lock:
                        self.state["capture_status"] = item.report.status
                        self.stats.add(item)
                        self.latest = (
                            (monotonic(), item.pair) if item.pair is not None else None
                        )
                        alignment = self.alignment
                    empty = empty + 1 if item.report.status == "waiting" else 0
                    if empty >= 5:
                        raise BridgeError("disconnected")
                    if item.pair is not None and not self.stop.is_set():
                        sequence += 1
                        packet = item.pair.packet(
                            session_id, sequence, "auto", alignment
                        )
                        remaining = end - monotonic()
                        if self.stop.is_set() or remaining <= 0:
                            break
                        # The first accepted frame can initialize the selected model.
                        # Keep subsequent delivery bounded by the normal live timeout.
                        budget = (
                            _POST_TIMEOUT if self.stats.sent else _COLD_POST_TIMEOUT
                        )
                        if _post(packet, key, timeout=min(budget, remaining)):
                            with self.lock:
                                self.stats.sent += 1
                                if (
                                    alignment is not None
                                    and alignment is self.alignment
                                    and not self.state.get("alignment_from_sequence")
                                ):
                                    self.state["alignment_from_sequence"] = sequence
                    self.stop.wait(max(0, 1 / config.fps - (monotonic() - started)))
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
    """Maintain one shared source regardless of the number of viewers."""

    def __init__(self, source):
        self.source = source
        self.closed = Event()
        self.thread = Thread(target=self.run, name="vision-usb-preview", daemon=True)

    def run(self):
        while not self.closed.is_set():
            with self.source.lock:
                active = (
                    self.source.thread is not None and self.source.thread.is_alive()
                )
            if not active and connected_rgb_ir() is True and not self.closed.is_set():
                try:
                    self.source.start(ManagedUsb())
                    if self.closed.is_set():
                        self.source.stop.set()
                except BridgeError:
                    # A calibration command acquired the source in the meantime.
                    pass
            self.closed.wait(10)

    def start(self):
        self.thread.start()

    def close(self):
        self.closed.set()
        with self.source.lock:
            if self.source.state.get("managed"):
                self.source.stop.set()
