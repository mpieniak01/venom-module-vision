"""Offline localization of an unordered pair from cached detector proposals."""

from collections.abc import Sequence
from heapq import nlargest
from itertools import combinations
from math import isfinite

Box = Sequence[int]
Pair = tuple[Box, Box]


def _validate_box(box: Box) -> None:
    if (
        len(box) != 4
        or not all(map(isfinite, box))
        or box[0] >= box[2]
        or box[1] >= box[3]
    ):
        raise ValueError("invalid_box")


def _iou(a: Box, b: Box) -> float:
    x, y, r, s = a
    u, v, w, h = b
    common = max(0, min(r, w) - max(x, u)) * max(0, min(s, h) - max(y, v))
    return common / ((r - x) * (s - y) + (w - u) * (h - v) - common)


def rank_pair(
    items: Sequence[tuple[float, Box]],
    prior: Sequence[Box] | None = None,
    *,
    history: float = 0.1,
    overlap: float = 0.0,
    appearance: Sequence[Sequence[float]] | None = None,
    weight: float = 0.0,
) -> tuple[Pair | None, float | None]:
    """Return original xyxy boxes in proposal order and the runner-up gap.

    History and optional two-gallery similarities are scored independently
    under both permutations. Neither assigns identity. A tie keeps the first
    combination with gap zero. Without a competing pair the gap is unknown.
    """
    if not all(map(isfinite, (history, overlap, weight))):
        raise ValueError("invalid_weight")
    for score, box in items:
        if not isfinite(score):
            raise ValueError("invalid_score")
        _validate_box(box)
    if prior is not None:
        if len(prior) != 2:
            raise ValueError("expected_prior_pair")
        for box in prior:
            _validate_box(box)
    if appearance is None:
        if weight:
            raise ValueError("missing_appearance")
    elif len(appearance) != len(items) or any(
        len(row) != 2 or not all(map(isfinite, row)) for row in appearance
    ):
        raise ValueError("invalid_appearance")
    if len(items) < 2:
        return None, None

    def value(indices: tuple[int, int]) -> float:
        i, j = indices
        (s, a), (t, b) = items[i], items[j]
        total = s + t
        if prior is not None:
            c, d = prior
            total += history * max(_iou(a, c) + _iou(b, d), _iou(a, d) + _iou(b, c))
        if overlap:
            total -= overlap * _iou(a, b)
        if appearance is not None and weight:
            p, q = appearance[i], appearance[j]
            total += weight * max(p[0] + q[1], p[1] + q[0])
        return float(total)

    best = nlargest(2, combinations(range(len(items)), 2), key=value)
    i, j = best[0]
    gap = value(best[0]) - value(best[1]) if len(best) == 2 else None
    return (items[i][1], items[j][1]), gap
