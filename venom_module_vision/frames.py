"""Decode bounded in-memory samples and generate repeatable offline scenes."""

from base64 import b64decode, b64encode
from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO

import cv2
import numpy as np
from PIL import Image

from .sources import Calibration, Intrinsics, Packet, Source


@dataclass
class Frame:
    rgb: np.ndarray
    calibration: Calibration
    right: np.ndarray | None = None
    depth: np.ndarray | None = None
    ir: np.ndarray | None = None
    pose: dict | None = None


def check_size(w: int, h: int):
    if min(w, h) < 64 or max(w, h) > 1920 or w * h > 1920 * 1080:
        raise ValueError("unsupported_image_size")


def decode(value: str, kind: str) -> np.ndarray:
    try:
        raw = b64decode(value, validate=True)
        with Image.open(BytesIO(raw), formats=("JPEG", "PNG")) as image:
            check_size(*image.size)
            if getattr(image, "is_animated", False):
                raise ValueError("animated_image")
            if kind in ("rgb", "right"):
                return np.array(image.convert("RGB"))
            if image.mode == "I;16" or (kind == "ir" and image.mode == "L"):
                return np.array(image)
            raise ValueError("invalid_sensor_format")
    except (
        OSError,
        ValueError,
        SyntaxError,
        Image.DecompressionBombError,
        OverflowError,
    ) as exc:
        raise ValueError("invalid_" + kind) from exc


def encoded(data: np.ndarray, *, jpeg=False) -> str:
    pixels = cv2.cvtColor(data, cv2.COLOR_RGB2BGR) if data.ndim == 3 else data
    suffix = ".jpg" if jpeg else ".png"
    ok, raw = cv2.imencode(
        suffix,
        pixels,
        [cv2.IMWRITE_JPEG_QUALITY, 85] if jpeg else [cv2.IMWRITE_PNG_COMPRESSION, 2],
    )
    if not ok:
        raise ValueError("image_encoding_failed")
    return b64encode(raw).decode("ascii")


def preview(data: np.ndarray, *, jpeg=False) -> str:
    if data.dtype == np.uint16:
        data = cv2.normalize(data, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    mime = "image/jpeg" if jpeg else "image/png"
    return "data:" + mime + ";base64," + encoded(data, jpeg=jpeg)


def unpack(packet: Packet, source: Source) -> Frame:
    if packet.rgb is None:
        return scene(source, packet.sequence)
    frame = Frame(decode(packet.rgb, "rgb"), packet.calibration or Calibration())
    h, w = frame.rgb.shape[:2]
    lens = frame.calibration.intrinsics
    if lens and (lens.cx >= w or lens.cy >= h):
        raise ValueError("intrinsics_outside_frame")
    for key in ("ir", "right", "depth"):
        raw = getattr(packet, key)
        if raw:
            array = decode(raw, key)
            if array.shape[:2] != (h, w):
                raise ValueError("stream_size_mismatch")
            setattr(frame, key, array)
    if packet.pose:
        frame.pose = packet.pose.model_dump(exclude_none=True)
    return frame


@lru_cache(maxsize=1)
def _texture():
    tile = np.random.default_rng(42).integers(44, 100, (270, 480), dtype=np.uint8)
    for x in range(0, 480, 40):
        cv2.line(tile, (x, 0), (x, 269), 136, 1)
    for y in range(0, 270, 30):
        cv2.line(tile, (0, y), (479, y), 136, 1)
    for y in (16, 138, 238):
        for x in range(12, 480, 60):
            cv2.circle(tile, (x, y), 4, 161, -1)
    return tile


def scene(source: Source, sequence: int) -> Frame:
    t = (sequence - 1) % 120
    shift = round(30 * np.sin(t * np.pi / 60)) if source.motion != "fixed" else 0
    gray = np.roll(_texture(), shift, axis=1)
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    depth = np.full(gray.shape, 4000, dtype=np.uint16)
    for x, y, w, h, color, mm in (
        (80 + shift, 66, 54, 76, (255, 0, 0), 2000),
        (303 + shift, 41, 66, 60, (0, 255, 0), 1500),
        (100 + shift + 4 * min(t, 120 - t), 161, 76, 45, (0, 0, 255), 1000),
    ):
        rgb[y : y + h, x : x + w] = color
        depth[y : y + h, x : x + w] = mm
    frame = Frame(
        rgb,
        Calibration(
            intrinsics=Intrinsics(fx=400, fy=400, cx=240, cy=135),
            depth_aligned=True,
            rectified=True,
            baseline_m=0.06,
        ),
    )
    if "depth" in source.streams:
        frame.depth = depth
    if "ir" in source.streams:
        frame.ir = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if "right" in source.streams:
        # 12 pixels at fx=400 and B=60mm gives a planar scene at 2m.
        frame.right = np.zeros_like(rgb)
        frame.right[:, :-12] = rgb[:, 12:]
        if frame.depth is not None:
            frame.depth.fill(2000)
    if source.motion == "ptz":
        frame.pose = {
            "frame": "demo",
            "pan_deg": float(-np.degrees(np.arctan(shift / 400))),
            "tilt_deg": 0.0,
        }
    return frame
