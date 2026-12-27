"""Calibrate a fixed, planar workspace and an optically observed host clock."""

from math import dist
from typing import Annotated, Literal, get_args

import cv2
import numpy as np
from pydantic import Field, model_validator

from .frames import check_size
from .sources import Contract, Id, Millis, Positive

Pixel = Annotated[float, Field(ge=0, lt=1920)]
Point = tuple[Pixel, Pixel]
Corners = tuple[Point, Point, Point, Point]
Zone = Literal["A", "B", "C"]
SecondarySource = Literal["loona", "xiaomi"]
SECONDARY_SOURCES = get_args(SecondarySource)
TableSource = Literal["rider", SecondarySource]
_UNIT = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])


class Table(Contract):
    """Native image coordinates, in the same physical corner order on both views."""

    source: TableSource
    calibration_id: Id
    width: int
    height: int
    corners: Corners
    controls: tuple[Point, Point, Point]
    margin: float = Field(gt=0, lt=1 / 6)
    pose_tolerance_px: Positive
    marker_xywh: tuple[int, int, int, int]

    @model_validator(mode="after")
    def check_geometry(self):
        check_size(self.width, self.height)
        x, y, w, h = self.marker_xywh
        if (
            min(x, y) < 0
            or w < 64
            or h < 8
            or x + w > self.width
            or y + h > self.height
        ):
            raise ValueError("invalid_marker_roi")
        if any(u >= self.width or v >= self.height for u, v in self.corners):
            raise ValueError("corner_outside_image")
        if not cv2.isContourConvex(np.float32(self.corners)):
            raise ValueError("invalid_corner_order")
        if tuple(self.zone(p) for p in self.controls) != ("A", "B", "C"):
            raise ValueError("failed_held_out_controls")
        return self

    def aligned(self, observed: Corners | None) -> bool:
        return observed is not None and all(
            dist(a, b) <= self.pose_tolerance_px
            and b[0] < self.width
            and b[1] < self.height
            for a, b in zip(self.corners, observed, strict=True)
        )

    def zone(self, point: Point | None) -> Zone | None:
        if point is None or point[0] >= self.width or point[1] >= self.height:
            return None
        u, v, w, h = self.marker_xywh
        if u <= point[0] < u + w and v <= point[1] < v + h:
            return None
        matrix = cv2.getPerspectiveTransform(np.float32(self.corners), _UNIT)
        x, y = cv2.perspectiveTransform(np.float64([[point]]), matrix)[0, 0]
        if not (self.margin < y < 1 - self.margin):
            return None
        for i, label in enumerate(("A", "B", "C")):
            if i / 3 + self.margin < x < (i + 1) / 3 - self.margin:
                return label
        return None


def marker(code: int) -> np.ndarray:
    """Two rows of complementary 16-bit Gray cells. Enlarge by nearest neighbour."""
    if type(code) is not int or not 0 <= code < 65536:
        raise ValueError("marker_out_of_range")
    row = np.unpackbits(np.array([code ^ (code >> 1)], dtype=">u2").view(np.uint8))
    return np.stack((row, 1 - row)) * 255


def read_marker(rgb: np.ndarray) -> int | None:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    # Sample the centre of every cell, leaving a guard against JPEG ringing.
    cells = [
        [
            gray[
                (4 * r + 1) * h // 8 : (4 * r + 3) * h // 8,
                (4 * c + 1) * w // 64 : (4 * c + 3) * w // 64,
            ]
            for c in range(16)
        ]
        for r in range(2)
    ]
    bits = 0
    for top, bottom in zip(*cells, strict=True):
        if top.min() > 175 and bottom.max() < 80:
            bit = 1
        elif top.max() < 80 and bottom.min() > 175:
            bit = 0
        else:
            return None
        bits = (bits << 1) | ((bits & 1) ^ bit)
    return bits


class DisplayClock(Contract):
    """Measured swap log. Each code appears once, starting at first_code."""

    clock: Literal["host_monotonic"]
    first_code: int = Field(ge=0, lt=65536)
    swaps_ms: tuple[Millis, ...] = Field(min_length=2, max_length=65536)
    period_ms: Positive
    tolerance_ms: Millis
    delay_min_ms: Millis
    delay_max_ms: Millis
    uncertainty_ms: Millis

    @model_validator(mode="after")
    def check_log(self):
        if (
            self.first_code + len(self.swaps_ms) > 65536
            or self.delay_max_ms < self.delay_min_ms
            or self.tolerance_ms >= self.period_ms
        ):
            raise ValueError("invalid_display_bounds")
        for i, t in enumerate(self.swaps_ms[1:], 1):
            if (
                abs(t - self.swaps_ms[i - 1] - self.period_ms) > self.tolerance_ms
                or abs(t - self.swaps_ms[0] - i * self.period_ms) > self.tolerance_ms
            ):
                raise ValueError("clock_jump_or_drift")
        return self

    def exposure(
        self, code: int, received_ms: float, age_floor_ms: float
    ) -> dict | None:
        i = code - self.first_code
        if not 0 <= i < len(self.swaps_ms) - 1 or self.swaps_ms[i] > received_ms:
            return None
        low = self.swaps_ms[i] + self.delay_min_ms - self.uncertainty_ms
        high = min(
            received_ms - age_floor_ms,
            self.swaps_ms[i + 1] + self.delay_max_ms + self.uncertainty_ms,
        )
        if low < 0 or high < low:
            return None
        return {
            "min_ms": low,
            "max_ms": high,
            "uncertainty_ms": self.uncertainty_ms,
            "method": "optical",
        }
