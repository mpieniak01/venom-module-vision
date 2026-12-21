"""Per-stream image motion and short-lived object associations. No device I/O."""

from dataclasses import dataclass
from math import acos, cos, radians, sin

import cv2
import numpy as np


@dataclass
class _View:
    gray: np.ndarray
    pose: dict
    calibration: dict
    sequence: int
    captured_ms: float
    tracks: list[dict]


def _rotation(pose: dict) -> np.ndarray | None:
    if pose.get("orientation") is not None:
        q = np.asarray(pose["orientation"], dtype=float)
        if q.shape != (4,) or not np.isclose(np.linalg.norm(q), 1, atol=0.001):
            return None
        x, y, z, w = q / np.linalg.norm(q)
        cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        return np.eye(3) + 2 * (w * cross + cross @ cross)
    if pose.get("pan_deg") is None or pose.get("tilt_deg") is None:
        return None
    a, b = radians(pose["pan_deg"]), radians(pose["tilt_deg"])
    yaw = np.array([[cos(a), 0, sin(a)], [0, 1, 0], [-sin(a), 0, cos(a)]])
    pitch = np.array([[1, 0, 0], [0, cos(b), -sin(b)], [0, sin(b), cos(b)]])
    return yaw @ pitch


def _intrinsics(calibration: dict) -> np.ndarray:
    return np.array(
        [
            [calibration["fx"], 0, calibration["cx"]],
            [0, calibration["fy"], calibration["cy"]],
            [0, 0, 1],
        ]
    )


def _pose_warp(prev: _View, curr: _View) -> tuple[bool, np.ndarray | None]:
    """Return a discontinuity flag and an optional calibrated rotation warp."""
    p, q = prev.pose, curr.pose
    if not p or not q:
        return False, None
    if p.get("frame") != q.get("frame"):
        return True, None
    zoomed = p.get("zoom") != q.get("zoom")
    if (
        zoomed
        and p.get("zoom")
        and q.get("zoom")
        and not 0.75 < q["zoom"] / p["zoom"] < 1.35
    ):
        return True, None
    old, new = _rotation(p), _rotation(q)
    if old is None or new is None:
        return False, None
    relative = new.T @ old
    if acos(float(np.clip((relative.trace() - 1) / 2, -1, 1))) > radians(20):
        return True, None
    if not prev.calibration or not curr.calibration or zoomed:
        return False, None
    if p.get("position_m") != q.get("position_m"):
        return False, None
    return False, _intrinsics(curr.calibration) @ relative @ np.linalg.inv(
        _intrinsics(prev.calibration)
    )


def _background(view: _View) -> np.ndarray:
    mask = np.full(view.gray.shape, 255, np.uint8)
    for obj in view.tracks:
        x, y, x2, y2 = obj["bbox"]
        mask[max(0, y - 5) : y2 + 5, max(0, x - 5) : x2 + 5] = 0
    return mask


def _flow(prev: _View, curr: _View) -> tuple[np.ndarray | None, int]:
    """Fit translation, rotation and uniform scale to consistent background features."""
    a, b = prev.gray, curr.gray
    points = cv2.goodFeaturesToTrack(a, 220, 0.01, 7, mask=_background(prev))
    if points is None or len(points) < 8:
        return None, 0
    moved, ok, error = cv2.calcOpticalFlowPyrLK(a, b, points, None, maxLevel=2)
    back, back_ok, _ = cv2.calcOpticalFlowPyrLK(b, a, moved, None, maxLevel=2)
    height, width = b.shape
    x, y = np.rint(moved[:, 0]).astype(int).T
    valid = (ok[:, 0] == 1) & (back_ok[:, 0] == 1) & (error[:, 0] < 30)
    valid &= np.linalg.norm(back[:, 0] - points[:, 0], axis=1) < 1.5
    valid &= (x >= 0) & (x < width) & (y >= 0) & (y < height)
    valid[valid] &= _background(curr)[y[valid], x[valid]] > 0
    if np.count_nonzero(valid) < max(8, len(points) * 0.25):
        return None, 0
    matrix, mask = cv2.estimateAffinePartial2D(
        points[valid], moved[valid], method=cv2.RANSAC, ransacReprojThreshold=2.0
    )
    count = int(np.count_nonzero(mask))
    if matrix is None or count < max(8, valid.sum() * 0.60):
        return None, 0
    inliers = points[valid][mask.ravel() > 0, 0]
    if np.any(np.ptp(inliers, axis=0) < np.array([width, height]) * 0.20):
        return None, 0
    return np.vstack([matrix, [0, 0, 1]]), count


def _pan(prev: _View, curr: _View) -> tuple[np.ndarray | None, int]:
    """Recover a full PTZ step when the flow pyramid cannot bridge the pan."""
    detector = cv2.ORB_create(nfeatures=750)
    left, first = detector.detectAndCompute(prev.gray, _background(prev))
    right, second = detector.detectAndCompute(curr.gray, _background(curr))
    if first is None or second is None or min(len(first), len(second)) < 12:
        return None, 0
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(first, second, k=2)
    good = [a for a, b in pairs if a.distance < 0.72 * b.distance]
    if len(good) < 12:
        return None, 0
    old = np.float32([left[m.queryIdx].pt for m in good])
    new = np.float32([right[m.trainIdx].pt for m in good])
    matrix, mask = cv2.estimateAffinePartial2D(
        old, new, method=cv2.RANSAC, ransacReprojThreshold=3.0
    )
    count = int(np.count_nonzero(mask))
    if matrix is None or count < max(12, len(good) * 0.65):
        return None, 0
    # Reject isolated matches on repeating textures or a single moving patch.
    spread = np.ptp(old[mask.ravel() > 0], axis=0)
    if np.any(spread < np.array(prev.gray.shape[::-1]) * 0.25):
        return None, 0
    return np.vstack([matrix, [0, 0, 1]]), count


def _project(xy: list, warp: np.ndarray) -> np.ndarray:
    return cv2.perspectiveTransform(np.array([xy], dtype=float), warp)[0]


def _estimate(prev: _View | None, curr: _View) -> tuple[dict, np.ndarray | None]:
    empty = {
        "state": "lost",
        "dx_px": 0.0,
        "dy_px": 0.0,
        "method": "none",
        "inliers": 0,
    }
    if prev is None:
        return {**empty, "state": "initial"}, None
    if (
        curr.gray.shape != prev.gray.shape
        or curr.sequence != prev.sequence + 1
        or not 0 < curr.captured_ms - prev.captured_ms <= 1000
    ):
        return {**empty, "reason": "discontinuity"}, None
    jump, pose = _pose_warp(prev, curr)
    if jump:
        return {**empty, "reason": "pose_jump"}, None
    warp, count = _flow(prev, curr)
    method = "flow"
    if warp is None and pose is None and prev.tracks and curr.tracks:
        warp, count = _pan(prev, curr)
        method = "features"
    if warp is None:
        if pose is None:
            return {**empty, "reason": "insufficient_background"}, None
        warp = pose
    h, w = curr.gray.shape
    anchors = [[w * 0.5, h * 0.5], [0, 0], [w, 0], [w, h], [0, h]]
    delta = _project(anchors, warp) - anchors
    shift = float(np.max(np.linalg.norm(delta, axis=1)))
    if not np.isfinite(shift) or shift > max(w, h) * 0.35:
        return {**empty, "reason": "view_jump"}, None
    return {
        "state": "moving" if shift >= 1.5 else "stable",
        "dx_px": round(float(delta[0, 0]), 2),
        "dy_px": round(float(delta[0, 1]), 2),
        "method": method if count else "rotation",
        "inliers": count,
    }, warp


def _corners(track: dict, warp: np.ndarray) -> np.ndarray:
    x, y, u, v = track["bbox"]
    return _project([[x, y], [u, y], [x, v], [u, v]], warp)


def _associations(old: list[dict], new: list[dict], warp: np.ndarray) -> dict:
    candidates = []
    for i, track in enumerate(old):
        corners = _corners(track, warp)
        center = corners.mean(axis=0)
        size = np.ptp(corners, axis=0)
        for j, detection in enumerate(new):
            if track["label"] != detection["label"]:
                continue
            box = np.array(detection["bbox"]).reshape(2, 2)
            observed = box[1] - box[0]
            ratio = observed / np.maximum(size, 1)
            delta = box.mean(axis=0) - center
            distance = float(np.linalg.norm(delta))
            extent = float(np.linalg.norm(size))
            # A mask can shrink along one axis without changing its centre.
            if np.any((ratio < 0.45) | (ratio > 2.2)) and (
                distance > extent * 0.18
                or np.any((ratio < 0.32) | (ratio > 3.1))
                or not 0.32 <= ratio.prod() <= 3.1
            ):
                continue
            if distance <= max(14, extent * 0.8):
                cost = (
                    distance / max(14, extent)
                    + float(np.abs(np.log(ratio)).mean()) * 0.25
                )
                candidates.append((cost, i, j, delta, extent))
    # Require a mutual nearest neighbour with a margin on both sides.
    # An ambiguous crossing ends the track rather than picking a new subject.
    by_old: dict[int, list[float]] = {}
    by_new: dict[int, list[float]] = {}
    for cost, i, j, _, _ in sorted(candidates, key=lambda row: row[0]):
        by_old.setdefault(i, []).append(cost)
        by_new.setdefault(j, []).append(cost)

    def clear(cost: float, options: list[float]) -> bool:
        return options[0] == cost and (len(options) == 1 or options[1] > cost + 0.08)

    matches = {}
    for cost, i, j, delta, extent in candidates:
        if clear(cost, by_old[i]) and clear(cost, by_new[j]):
            matches[j] = (old[i], delta, extent)
    return matches


def _similarity(prev: _View, curr: _View, track: dict, warp: np.ndarray) -> float:
    """Compare corresponding image patches, including edges of solid objects."""
    x, y, u, v = track["bbox"]
    h, w = prev.gray.shape
    x, y, u, v = max(0, x - 2), max(0, y - 2), min(w, u + 2), min(h, v + 2)
    if min(u - x, v - y) < 6:
        return -1
    corners = _project([[x, y], [u, y], [x, v], [u, v]], warp)
    if np.any(corners < -1) or np.any(corners > [w + 1, h + 1]):
        return -1
    # Bound per-object cost on large semantic regions.
    step = max(1, (max(u - x, v - y) + 159) // 160)
    patch = prev.gray[y:v:step, x:u:step]
    transform = warp @ np.array([[step, 0, x], [0, step, y], [0, 0, 1]])
    sample = cv2.warpPerspective(
        curr.gray,
        transform,
        patch.shape[::-1],
        flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    if min(cv2.meanStdDev(a)[1][0, 0] for a in (patch, sample)) < 5:
        return -1
    return float(cv2.matchTemplate(sample, patch, cv2.TM_CCOEFF_NORMED)[0, 0])


def _motion(
    prev: _View,
    curr: _View,
    track: dict,
    warp: np.ndarray,
    delta: np.ndarray,
    extent: float,
) -> tuple[str, float | None]:
    """Require the shifted patch to fit better than camera motion alone."""
    fixed = _similarity(prev, curr, track, warp)
    distance = float(np.linalg.norm(delta))
    if distance > max(2.5, extent * 0.03):
        shifted = warp.copy()
        shifted[:2] += delta[:, None] * warp[2]
        moving = _similarity(prev, curr, track, shifted)
        if fixed > -1 and moving >= 0.6 and moving > fixed + 0.1:
            return "moving", round(distance, 2)
    if fixed >= 0.6:
        return "static", round(distance, 2)
    return "unknown", None


def _bridge(
    prev: _View, curr: _View, warp: np.ndarray, matched: set[int]
) -> list[dict]:
    """Keep isolated misses with visual evidence for one frame only."""
    pending = []
    for track in prev.tracks:
        if track["track_id"] in matched:
            continue
        corners = _corners(track, warp)
        x, y = np.rint(corners.min(axis=0)).astype(int)
        u, v = np.rint(corners.max(axis=0)).astype(int)
        if any(
            a < u and b < v and c > x and d > y
            for a, b, c, d in (obj["bbox"] for obj in curr.tracks)
        ):
            continue
        if _similarity(prev, curr, track, warp) < 0.85:
            if track.get("motion") != "moving":
                continue
            a, b, c, d = track["bbox"]
            template = prev.gray[b:d, a:c]
            margin = min(32, min(c - a, d - b) // 2)
            left, top = max(0, x - margin), max(0, y - margin)
            region = curr.gray[top : v + margin, left : u + margin]
            if (
                margin < 4
                or not 1 <= template.size <= 65536
                or any(
                    x0 < left + region.shape[1]
                    and t < top + region.shape[0]
                    and r > left
                    and bottom > top
                    for x0, t, r, bottom in (obj["bbox"] for obj in curr.tracks)
                )
                or template.std() < 8
                or any(i < j for i, j in zip(region.shape, template.shape, strict=True))
            ):
                continue
            scores = cv2.matchTemplate(region, template, cv2.TM_CCOEFF_NORMED)
            _, score, _, (dx, dy) = cv2.minMaxLoc(scores)
            scores[max(0, dy - 3) : dy + 4, max(0, dx - 3) : dx + 4] = -1
            if score < 0.9 or scores.max() > score - 0.08:
                continue
            x, y = left + dx, top + dy
            u, v = x + c - a, y + d - b
        if u > x and v > y:
            pending.append({**track, "bbox": [int(x), int(y), int(u), int(v)]})
    return pending


class Tracker:
    """Use one instance per source, session and analysis profile."""

    def __init__(self) -> None:
        self._prev: _View | None = None
        self._next_id = 1
        self._missing: list[dict] = []

    def update(
        self,
        rgb: np.ndarray,
        objects: list[dict],
        *,
        sequence: int,
        captured_ms: float,
        pose: dict | None = None,
        intrinsics: dict | None = None,
    ) -> dict:
        curr = _View(
            cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY),
            pose or {},
            intrinsics or {},
            sequence,
            captured_ms,
            [dict(obj) for obj in objects],
        )
        camera, warp = _estimate(self._prev, curr)
        matches = {}
        pending = []
        if warp is not None and self._prev is not None:
            matches = _associations(self._prev.tracks, curr.tracks, warp)
            if self._missing:
                recovered = _associations(self._missing, curr.tracks, warp)
                for j, (track, delta, extent) in recovered.items():
                    if (
                        j not in matches
                        and np.linalg.norm(delta)
                        <= extent * (0.5 if track.get("motion") == "moving" else 0.15)
                        and (
                            _similarity(self._prev, curr, track, warp) >= 0.85
                            or (
                                track.get("motion") == "moving"
                                and _motion(
                                    self._prev, curr, track, warp, delta, extent
                                )[0]
                                == "moving"
                            )
                        )
                    ):
                        matches[j] = (track, delta, extent)
            pending = _bridge(
                self._prev,
                curr,
                warp,
                {track["track_id"] for track, _, _ in matches.values()},
            )
        self._missing = pending
        h, w = curr.gray.shape
        for index, obj in enumerate(curr.tracks):
            if index in matches:
                track, delta, extent = matches[index]
                track_id = track["track_id"]
                obj["motion"], obj["residual_px"] = _motion(
                    self._prev, curr, track, warp, delta, extent
                )
            else:
                track_id = self._next_id
                self._next_id += 1
                obj["motion"] = "unknown" if camera["state"] == "lost" else "new"
                obj["residual_px"] = None
            obj["track_id"] = track_id
            x, y, u, v = obj["bbox"]
            obj["center_offset"] = [
                round((x + u) / w - 1, 4),
                round((y + v) / h - 1, 4),
            ]
        self._prev = curr
        return {"objects": curr.tracks, "camera": camera}
