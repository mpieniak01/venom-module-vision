"""Conservative image-space changes on an operator-selected floor patch.

Each character represents a rectangle in the original BGR image. A dot
means unchanged and similar to the reference sample. It cannot certify
clearance, depth, stopping distance, or support for a physical robot.
"""

import hashlib
import re

import cv2
import numpy as np

_COLS, _ROWS = 11, 7
_CLEAR_FRAMES = 3
_PATCH = 6
_SEARCH = 16


def _validate(reference, current, area, seed):
    if (
        any(
            not isinstance(image, np.ndarray)
            or image.dtype != np.uint8
            or image.ndim != 3
            or image.shape[2] != 3
            or image.shape[0] < 96
            or image.shape[1] < 128
            for image in (reference, current)
        )
        or reference.shape != current.shape
    ):
        raise ValueError("invalid_frame")
    height, width = reference.shape[:2]
    bounds = (0, 0, width, height)
    for rect, name, min_width, min_height in (
        (area, "area", 88, 56),
        (seed, "seed", 8, 8),
    ):
        if (
            not isinstance(rect, (tuple, list))
            or len(rect) != 4
            or any(type(v) is not int for v in rect)
            or not bounds[0] <= rect[0] < rect[2] <= bounds[2]
            or not bounds[1] <= rect[1] < rect[3] <= bounds[3]
            or rect[2] - rect[0] < min_width
            or rect[3] - rect[1] < min_height
        ):
            raise ValueError(f"invalid_{name}")
        bounds = rect


def _validate_previous(previous):
    if previous is None:
        return
    if (
        not isinstance(previous, dict)
        or previous.get("status") not in ("tracking", "unknown", "view_changed")
        or not isinstance(previous.get("reason"), str)
        or not isinstance(previous.get("reference_id"), str)
        or not re.fullmatch("[0-9a-f]{32}", previous["reference_id"])
    ):
        raise ValueError("invalid_previous")
    for key, pattern in (("grid", r"[.#?]{11}"), ("clear_streak", r"[0-3]{11}")):
        rows = previous.get(key)
        if (
            not isinstance(rows, list)
            or len(rows) != _ROWS
            or any(
                not isinstance(row, str) or not re.fullmatch(pattern, row)
                for row in rows
            )
        ):
            raise ValueError("invalid_previous")
    for marks, counts in zip(previous["grid"], previous["clear_streak"], strict=True):
        if any(
            (mark == ".") != (count == "3")
            for mark, count in zip(marks, counts, strict=True)
        ):
            raise ValueError("invalid_previous")
        if previous["status"] != "tracking" and (
            marks != "?" * _COLS or counts != "0" * _COLS
        ):
            raise ValueError("invalid_previous")


def _spread(points, frame_area):
    return (
        len(points) >= 6
        and cv2.contourArea(cv2.convexHull(np.float32(points))) >= 0.035 * frame_area
    )


def _background(reference, current, area):
    """Match distributed reference corners outside the monitored rectangle."""
    base = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    frame = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
    height, width = base.shape
    x1, y1, x2, y2 = area
    mask = np.zeros_like(base)
    r = _PATCH
    mask[r:-r, r:-r] = 255
    mask[max(y1 - r, 0) : y2 + r, max(x1 - r, 0) : x2 + r] = 0
    anchors = cv2.goodFeaturesToTrack(base, 64, 0.02, 2 * r + 1, mask=mask)
    if anchors is None:
        return "insufficient_background"

    stable, shifted, usable = [], [], []
    for x, y in anchors.reshape(-1, 2).astype(int).tolist():
        template = base[y - r : y + r + 1, x - r : x + r + 1]
        if template.std() < 7:
            continue
        usable.append((x, y))
        left, top = max(x - r - _SEARCH, 0), max(y - r - _SEARCH, 0)
        window = frame[top : y + r + 1 + _SEARCH, left : x + r + 1 + _SEARCH]
        scores = cv2.matchTemplate(window, template, cv2.TM_CCOEFF_NORMED)
        _, score, _, (u, v) = cv2.minMaxLoc(scores)
        if score < 0.8:
            continue
        # Repeated textures can have several equal maxima. Prefer the
        # original location on a tie, not the first maximum in scan order.
        if scores[y - top - r, x - left - r] >= score - 1e-5:
            u, v = x - left - r, y - top - r
        candidate = window[v : v + 2 * r + 1, u : u + 2 * r + 1]
        if (u + left + r - x) ** 2 + (v + top + r - y) ** 2 > 2:
            shifted.append((x, y))
        elif abs(candidate.mean() - template.mean()) <= 20:
            stable.append((x, y))
    if not _spread(usable, width * height):
        return "insufficient_background"
    if len(shifted) >= 0.3 * len(usable):
        return "background_shift"
    if len(stable) < 0.8 * len(usable) or not _spread(stable, width * height):
        return "background_lost"
    return None


def _supported(mask):
    # Keep one-pixel-wide lines, suppress isolated sensor noise.
    neighbours = cv2.boxFilter(
        mask.astype(np.uint8),
        -1,
        (3, 3),
        normalize=False,
        borderType=cv2.BORDER_CONSTANT,
    )
    return mask & (neighbours >= 3)


def _matching_cast(reference, current, window, inside, shift, local):
    """Check a larger colour cast against similar surfaces outside the patch.

    White balance affects light and dark surfaces differently. Require two
    independent populations with the original patch colour, one in the
    surrounding strip and one farther away. Neither sample is selected by
    the current frame. No observation can change the reference.
    """
    unchanged = np.zeros(3, dtype=np.int16)
    if not 13 <= np.max(np.abs(local)) <= 48:
        return unchanged
    base = reference[window]
    colour = np.median(base[inside], axis=0).astype(np.int16)
    nearby = cv2.inRange(base, colour - 18, colour + 18).astype(bool) & ~inside
    neighbours = shift[nearby]
    if len(neighbours) < 256:
        return unchanged
    estimate = np.median(neighbours, axis=0)
    if (
        np.max(np.abs(estimate)) > 48
        or np.max(np.abs(estimate - local)) > 4
        or np.mean(np.max(np.abs(neighbours - local), axis=1) < 13) < 2 / 3
    ):
        return unchanged

    # A large occluder can cover the strip too. Check a sparse sample
    # beyond the entire strip before using its independently measured cast.
    step = 4
    far_base = reference[::step, ::step]
    distant = cv2.inRange(far_base, colour - 18, colour + 18).astype(bool)
    ys, xs = window
    distant[
        ys.start // step : (ys.stop + step - 1) // step,
        xs.start // step : (xs.stop + step - 1) // step,
    ] = False
    if np.count_nonzero(distant) < 64:
        return unchanged
    remote = current[::step, ::step][distant].astype(np.int16) - far_base[distant]
    if np.any(np.abs(np.median(remote, axis=0) - local) > np.abs(local) / 2 + 4):
        return unchanged
    return np.rint(estimate).astype(np.int16)


def _offset(reference, current, area):
    """Estimate a colour cast only if corroborated outside the monitored area.

    Compare medians on both sides of the boundary. An object covering even
    most of the patch must not become the new baseline by itself.
    """
    x, y, right, bottom = area
    left, top = max(x - 48, 0), max(y - 48, 0)
    window = np.s_[top : bottom + 48, left : right + 48]
    shift = current[window].astype(np.int16) - reference[window]
    inside = np.zeros(shift.shape[:2], dtype=bool)
    inside[y - top : bottom - top, x - left : right - left] = True
    outer = shift[~inside]
    if len(outer) < 128:
        return np.zeros(3, dtype=np.int16)
    background = np.median(outer, axis=0)
    local = np.median(shift[inside], axis=0)
    if np.max(np.abs(local - background)) >= 13:
        # Even with two colours of floor in view, a purely local change
        # must not be interpreted as a global white-balance adjustment.
        channel = np.argmax(np.abs(local))
        if np.sign(local[channel]) * background[channel] < abs(local[channel]) / 3:
            return np.zeros(3, dtype=np.int16)
        return _matching_cast(reference, current, window, inside, shift, local)
    if np.max(np.abs(local)) > 42:
        return np.zeros(3, dtype=np.int16)
    return np.rint(local).astype(np.int16)


def _observe(reference, current, area, seed):
    x1, y1, x2, y2 = area
    sx, sy, ex, ey = seed
    sample = reference[sy:ey, sx:ex].reshape(-1, 3)
    low, middle, high = np.percentile(sample, [5, 50, 95], axis=0)
    if max(high - low) > 85 or not 18 <= middle.mean() <= 237:
        return None, "invalid_floor_sample"
    tolerance = np.clip(np.maximum(middle - low, high - middle) + 10, 18, 48)
    base, frame = reference[y1:y2, x1:x2], current[y1:y2, x1:x2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if np.mean((gray < 10) | (gray > 245)) > 0.9:
        return None, "poor_exposure"
    # Classify the immutable base once per call. Re-testing its noisy
    # colour boundary on every frame turns tiny fluctuations into flicker.
    colors = (middle - tolerance, middle + tolerance)
    mean_base = cv2.blur(base, (5, 5))
    allowance = np.clip(tolerance - 18, 0, 14)
    matched = cv2.inRange(base, *colors) | (
        cv2.inRange(mean_base, *colors)
        & cv2.inRange(
            base, middle - tolerance - allowance, middle + tolerance + allowance
        )
    )
    offset = _offset(reference, current, area)
    frame = np.clip(frame.astype(np.int16) - offset, 0, 255).astype(np.uint8)
    # Compare local means to suppress compression noise on patterned rugs.
    # Also test the raw image for thin obstacles. Only the reference sets
    # the texture allowance, so a new object cannot raise its own threshold.
    smooth = cv2.absdiff(mean_base, cv2.blur(frame, (5, 5))).max(axis=2)
    delta = cv2.absdiff(base, frame).max(axis=2)
    detail = cv2.absdiff(base, cv2.blur(base, (3, 3))).max(axis=2)
    texture = np.minimum(cv2.blur(detail, (5, 5)), 10)
    changed = _supported((delta >= 26 + texture) | ((smooth >= 26) & (delta >= 26)))
    uncertain = _supported(
        (matched == 0) | (delta >= 13 + 2 * texture) | ((smooth >= 13) & (delta >= 13))
    )
    # Split by integer pixel edges so no remainder strip goes unchecked.
    labels = np.where(changed, 2, np.where(uncertain, 1, 0)).astype(np.uint8)
    xs = np.arange(_COLS) * labels.shape[1] // _COLS
    ys = np.arange(_ROWS) * labels.shape[0] // _ROWS
    return np.maximum.reduceat(np.maximum.reduceat(labels, ys), xs, axis=1), None


def _advance(labels, previous):
    grid, streak = [], []
    for y, row in enumerate(labels):
        marks, counts = "", ""
        for x, label in enumerate(row):
            old = previous["grid"][y][x] if previous else "."
            count = int(previous["clear_streak"][y][x]) if previous else _CLEAR_FRAMES
            if label:
                count = 0
                mark = "#" if label == 2 or old == "#" else "?"
            else:
                count = min(count + 1, _CLEAR_FRAMES)
                mark = "." if count == _CLEAR_FRAMES else old
            marks += mark
            counts += str(count)
        grid.append(marks)
        streak.append(counts)
    return grid, streak


def update_grid(
    reference: np.ndarray,
    current: np.ndarray,
    area: tuple[int, int, int, int],
    seed: tuple[int, int, int, int],
    previous: dict | None = None,
) -> dict:
    """Compare one frame with the fixed reference and carry per-cell hysteresis.

    Rectangle ends are exclusive. Pass the last result from the same stream
    on each subsequent call. There are no frame identifiers or clocks here.
    """
    _validate(reference, current, area, seed)
    _validate_previous(previous)
    identity = hashlib.blake2s(digest_size=16)
    identity.update(np.asarray((*reference.shape, *area, *seed), dtype="<i8").tobytes())
    identity.update(np.ascontiguousarray(reference))
    key = identity.hexdigest()

    def lost(reason):
        return {
            "grid": ["?" * _COLS] * _ROWS,
            "clear_streak": ["0" * _COLS] * _ROWS,
            "reference_id": key,
            "reason": reason,
            "status": "view_changed" if reason == "background_shift" else "unknown",
        }

    if previous and previous["reference_id"] != key:
        return lost("reference_changed")
    issue = _background(reference, current, area)
    if issue:
        return lost(issue)
    labels, issue = _observe(reference, current, area, seed)
    if issue:
        return lost(issue)
    grid, streak = _advance(labels, previous)
    return {
        "grid": grid,
        "clear_streak": streak,
        "reference_id": key,
        "reason": "floor_comparison",
        "status": "tracking",
    }
