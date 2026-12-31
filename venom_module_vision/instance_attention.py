"""Bounded JPEG selection for offline replay of one finite camera window."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from math import sqrt
from typing import Literal

import cv2
import numpy as np


@dataclass(frozen=True)
class SelectedFrame:
    index: int
    emitted_at: int
    jpeg: bytes
    changed: bool = False


def select_frames(
    frames: Iterable[bytes],
    *,
    length: int,
    budget: int,
    mode: Literal["online", "peak"],
) -> Iterator[SelectedFrame]:
    """Yield one frame per block, resetting all history for each window.

    Online emits the first unusual change or the block's final frame.
    Peak buffers the strongest change until the block closes. Indices
    start at zero. Exhaust the iterator to validate the input length.
    """
    if type(length) is not int or type(budget) is not int or not 1 <= budget <= length:
        raise ValueError("invalid_frame_budget")
    if mode not in ("online", "peak"):
        raise ValueError("invalid_selection_mode")
    source = iter(frames)
    size, extra = divmod(length, budget)
    previous = None
    mean = m2 = 0.0
    start = 0
    for block in range(budget):
        end = start + size + int(block < extra)
        peak = -1.0
        sent = False
        for index in range(start, end):
            try:
                raw = next(source)
            except StopIteration:
                raise ValueError("short_frame_window") from None
            if not isinstance(raw, bytes) or not raw:
                raise ValueError("invalid_frame")
            image = cv2.imdecode(
                np.frombuffer(raw, np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_4
            )
            if image is None:
                raise ValueError("invalid_frame")
            thumb = cv2.resize(image, (160, 90), interpolation=cv2.INTER_AREA)
            change = (
                0.0 if previous is None else cv2.mean(cv2.absdiff(thumb, previous))[0]
            )
            previous = thumb
            unusual = index >= 4 and change > mean + 2 * sqrt(
                max(0.0, m2 / (index - 1))
            )
            if index:
                delta = change - mean
                mean += delta / index
                m2 += delta * (change - mean)
            if mode == "peak":
                if change > peak:
                    peak = change
                    best = SelectedFrame(index, end - 1, raw, unusual)
                if index == end - 1:
                    yield best
            elif not sent and (unusual or index == end - 1):
                sent = True
                yield SelectedFrame(index, index, raw, unusual)
        start = end
    sentinel = object()
    if next(source, sentinel) is not sentinel:
        raise ValueError("long_frame_window")
