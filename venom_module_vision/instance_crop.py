"""Causal framing for offline replay. All boxes use half-open pixel bounds."""

from collections.abc import Iterable, Sequence

Region = tuple[int, int, int, int]
Detection = tuple[float, list[int]]


def _span(start: int, end: int, limit: int) -> tuple[int, int]:
    # Keep the doubled span near an edge by shifting padding to the other side.
    size = min(limit, 2 * (end - start))
    left = max(0, min((start + end - size) // 2, limit - size))
    return left, left + size


def crop_region(
    width: int,
    height: int,
    pair: Sequence[Sequence[int]] | None,
    age_ms: float | None,
    changed: bool,
) -> Region | None:
    """Use a fresh anonymous pair only on change. None requests a full frame."""
    if not changed or age_ms is None or not 0 <= age_ms <= 1000:
        return None
    if pair is None or len(pair) != 2:
        return None
    for box in pair:
        if len(box) != 4 or any(type(v) is not int for v in box):
            return None
        x, y, r, b = box
        if not (0 <= x < r <= width and 0 <= y < b <= height):
            return None
    a, b_box = pair
    x, r = _span(min(a[0], b_box[0]), max(a[2], b_box[2]), width)
    y, b = _span(min(a[1], b_box[1]), max(a[3], b_box[3]), height)
    if (x, y, r, b) == (0, 0, width, height):
        return None
    return x, y, r, b


def restore_boxes(items: Iterable[Detection], region: Region | None) -> list[Detection]:
    """Translate detector boxes from the unscaled crop to the original frame."""
    if region is None:
        return list(items)
    dx, dy, _, _ = region
    return [(score, [x + dx, y + dy, r + dx, b + dy]) for score, (x, y, r, b) in items]
