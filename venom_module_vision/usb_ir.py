"""Paired USB colour/infrared samples. Infrared intensity is never metric depth."""

import json
import math
import struct
from dataclasses import dataclass
from functools import lru_cache
from typing import BinaryIO, Literal

import cv2
import numpy as np
from pydantic import Field, model_validator

from .adapters import Capture
from .calibration import Rig, fit
from .sources import MAX_SKEW_MS, Calibration, Contract, Intrinsics

FRAME = struct.Struct("<iidi")
MESSAGE = struct.Struct("<I")
MAX_REPORT = 8192
CaptureStatus = Literal[
    "waiting",
    "pair_valid",
    "pair_skew",
    "rgb_only",
    "ir_only",
    "camera_busy",
    "disconnected",
    "profile_mismatch",
    "timeout",
]
GRID = (7, 6)
SIZE = (640, 480)
RGB_PREVIEW_SIZE = (1600, 1200)
POSES = 10


def _read(stream: BinaryIO, size: int):
    data = stream.read(size)
    if len(data) != size:
        raise RuntimeError(
            "USB stream closed. Check WinRT, camera access and synchronized timestamps."
        )
    return data


def read_report(stream: BinaryIO) -> dict:
    size = MESSAGE.unpack(_read(stream, MESSAGE.size))[0]
    if not 0 < size <= MAX_REPORT:
        raise ValueError("invalid_usb_report")
    data = json.loads(_read(stream, size))
    if not isinstance(data, dict):
        # Invalid wire payloads use the same ValueError contract as invalid lengths.
        raise ValueError("invalid_usb_report")  # noqa: TRY004
    return data


def _read_frame(stream: BinaryIO, color: bool):
    w, h, t, length = FRAME.unpack(_read(stream, FRAME.size))
    expected = w * h * 3 // 2 if color else w * h
    if not (
        64 <= w <= 3840
        and 64 <= h <= 2160
        and math.isfinite(t)
        and t >= 0
        and length == expected
        and not (w % 2 or h % 2)
    ):
        raise ValueError("invalid_usb_frame")
    image = np.frombuffer(_read(stream, length), np.uint8).reshape(-1, w)
    if color:
        image = cv2.cvtColor(image, cv2.COLOR_YUV2RGB_NV12)
    return t, image, (w, h)


def _fit_pair_frame(image):
    h, w = image.shape[:2]
    factor = min(SIZE[0] / w, SIZE[1] / h)
    width, height = round(w * factor), round(h * factor)
    dx, dy = (SIZE[0] - width) // 2, (SIZE[1] - height) // 2
    resized = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    canvas = cv2.copyMakeBorder(
        resized,
        dy,
        SIZE[1] - height - dy,
        dx,
        SIZE[0] - width - dx,
        cv2.BORDER_CONSTANT,
    )
    return canvas


@dataclass(frozen=True)
class ColorFrame:
    timestamp_ms: float
    image: np.ndarray

    @property
    def size(self):
        height, width = self.image.shape[:2]
        return width, height

    @classmethod
    def read(cls, stream: BinaryIO):
        stamp, image, _ = _read_frame(stream, True)
        return cls(stamp, image)

    def preview_jpeg(self):
        width, height = self.size
        scale = min(1.0, RGB_PREVIEW_SIZE[0] / width, RGB_PREVIEW_SIZE[1] / height)
        image = self.image
        if scale < 1:
            width, height = round(width * scale), round(height * scale)
            image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
        encoded, jpeg = cv2.imencode(
            ".jpg",
            cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_JPEG_QUALITY, 90],
        )
        if not encoded:
            raise ValueError("invalid_usb_preview")
        return jpeg.tobytes(), (width, height)


@dataclass(frozen=True)
class Pair:
    rgb: np.ndarray
    ir: np.ndarray
    color_ms: float
    ir_ms: float
    device: str
    rgb_size: tuple[int, int] | None = None
    ir_size: tuple[int, int] | None = None

    @classmethod
    def read(cls, stream: BinaryIO, fingerprint: str):
        pair, _ = cls.read_with_color(stream, fingerprint)
        return pair

    @classmethod
    def read_with_color(cls, stream: BinaryIO, fingerprint: str):
        color = ColorFrame.read(stream)
        ir_ts, infrared, ir_size = _read_frame(stream, False)
        if abs(color.timestamp_ms - ir_ts) > MAX_SKEW_MS:
            raise ValueError("unsynchronized_streams")
        key = f"{fingerprint}:{color.size}:{ir_size}"
        pair = cls(
            _fit_pair_frame(color.image),
            _fit_pair_frame(infrared),
            color.timestamp_ms,
            ir_ts,
            key,
            color.size,
            ir_size,
        )
        return pair, color

    def packet(self, session, sequence, profile, alignment=None):
        cal = None
        rgb, ir = self.rgb, self.ir
        if alignment is not None:
            if alignment.device != self.device:
                raise ValueError("usb_device_or_resolution_changed")
            first, second, cal = _rectify(alignment.rig)
            rgb = cv2.remap(rgb, *first, cv2.INTER_LINEAR)
            ir = cv2.remap(ir, *second, cv2.INTER_LINEAR)
        fingerprint = self.device.split(":", 1)[0]
        device_id = (
            fingerprint
            if len(fingerprint) == 64
            and all(c in "0123456789abcdef" for c in fingerprint)
            else None
        )
        return Capture(
            session,
            sequence,
            self.color_ms,
            profile,
            device_id=device_id,
            transport_epoch=session,
        ).usb(rgb, ir=ir, timestamps={"ir": self.ir_ms}, calibration=cal)


class BridgeReport(Contract):
    status: CaptureStatus
    skew_ms: float | None = Field(default=None, ge=0, le=60_000)
    rgb_preview: bool = False

    @model_validator(mode="after")
    def check_skew(self):
        if self.rgb_preview and self.status not in ("rgb_only", "pair_skew"):
            raise ValueError("invalid_usb_preview")
        if self.status == "pair_valid":
            if self.skew_ms is None or self.skew_ms > MAX_SKEW_MS:
                raise ValueError("invalid_usb_skew")
        elif self.status == "pair_skew":
            if self.skew_ms is None or self.skew_ms <= MAX_SKEW_MS:
                raise ValueError("invalid_usb_skew")
        elif self.skew_ms is not None:
            raise ValueError("invalid_usb_skew")
        return self


@dataclass(frozen=True)
class Sample:
    report: BridgeReport
    pair: Pair | None = None
    rgb: ColorFrame | None = None

    @classmethod
    def read(cls, stream: BinaryIO, fingerprint: str):
        report = BridgeReport.model_validate(read_report(stream))
        if report.status != "pair_valid":
            color = ColorFrame.read(stream) if report.rgb_preview else None
            return cls(report, rgb=color)
        pair, color = Pair.read_with_color(stream, fingerprint)
        skew = abs(pair.color_ms - pair.ir_ms)
        if report.skew_ms is None or abs(report.skew_ms - skew) > 0.01:
            raise ValueError("invalid_usb_skew")
        return cls(report, pair, color)


class Alignment(Contract):
    device: str = Field(min_length=1, max_length=128)
    rig: Rig


@lru_cache(maxsize=1)
def _rectify(rig):
    """Match epipolar lines while preserving the parallax between sensors."""
    a, b = rig.first, rig.second
    if (
        rig.kind != "rgbd"
        or a.size != SIZE
        or b.size != SIZE
        or rig.rms_px is None
        or rig.rms_px > 1
        or not 0.001 <= np.linalg.norm(rig.translation_m) <= 0.30
    ):
        raise ValueError("invalid_usb_calibration")
    r1, r2, p1, p2, *_ = cv2.stereoRectify(
        a.K,
        a.D,
        b.K,
        b.D,
        SIZE,
        np.array(rig.rotation),
        np.array(rig.translation_m),
        flags=cv2.CALIB_ZERO_DISPARITY,
        alpha=0,
    )
    if not np.isfinite(p1).all() or not (
        0 < p1[0, 2] < SIZE[0] and 0 < p1[1, 2] < SIZE[1]
    ):
        raise ValueError("invalid_projection")
    lens = Intrinsics(fx=p1[0, 0], fy=p1[1, 1], cx=p1[0, 2], cy=p1[1, 2])
    return (
        cv2.initUndistortRectifyMap(a.K, a.D, r1, p1, SIZE, cv2.CV_16SC2),
        cv2.initUndistortRectifyMap(b.K, b.D, r2, p2, SIZE, cv2.CV_16SC2),
        Calibration(intrinsics=lens),
    )


def board_views(pair):
    return cv2.cvtColor(pair.rgb, cv2.COLOR_RGB2GRAY), cv2.equalizeHist(pair.ir)


def board_corners(view):
    found, points = cv2.findChessboardCornersSB(view, GRID)
    if not found:
        return None, {"found": False, "sharpness": None}
    x, y, w, h = cv2.boundingRect(points)
    crop = view[y : y + h, x : x + w]
    sharpness = float(cv2.Laplacian(crop, cv2.CV_32F).var())
    return points, {"found": True, "sharpness": round(sharpness, 2)}


class BoardSession:
    """Collect varied poses in memory. Persist only fitted geometry."""

    def __init__(self):
        self.samples = []
        self.points = []
        self.ir_points = []
        self.device = None
        self.last = {}

    def add(self, pair: Pair, *, minimum_sharpness=0):
        if self.device and self.device != pair.device:
            raise ValueError("usb_device_or_resolution_changed")
        rgb, ir = board_views(pair)
        left, color_quality = board_corners(rgb)
        right, ir_quality = board_corners(ir)
        self.last = {"rgb": color_quality, "ir": ir_quality}
        if left is None:
            self.last["code"] = "missing_rgb"
            return "Nie widzę całego wzorca w kolorze."
        if right is None:
            self.last["code"] = "missing_ir"
            return "Nie widzę wzorca w IR. Sprawdź matowy wydruk i oświetlenie."
        if min(color_quality["sharpness"], ir_quality["sharpness"]) < minimum_sharpness:
            self.last["code"] = "blurred"
            return "Wzorzec jest nieostry."
        if np.sum((left[0] - left[-1]) * (right[0] - right[-1])) <= 0:
            self.last["code"] = "orientation"
            return "Niezgodna orientacja narożników. Obróć kartkę."
        if any(
            min(
                np.linalg.norm(left - x, axis=2).mean(),
                np.linalg.norm(left - x[::-1], axis=2).mean(),
            )
            < 16
            for x in self.points
        ):
            self.last["code"] = "duplicate"
            return "Zmień położenie lub nachylenie kartki."
        self.device = pair.device
        self.points.append(left)
        self.ir_points.append(right)
        self.samples.append((rgb, ir))
        self.last["code"] = "accepted"
        return f"Przyjęto {len(self.points)}/{POSES}. Zmień położenie i kąt."

    def solve(self, square_mm):
        if len(self.samples) < POSES:
            raise ValueError("not_enough_board_poses")
        rig = fit("rgbd", self.samples, grid=GRID, square_m=square_mm / 1000)
        _rectify(rig)
        return Alignment(device=self.device, rig=rig)
