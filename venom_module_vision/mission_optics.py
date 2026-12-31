"""Marker-free offline diagnostics. A straighter edge is not a verified range."""

from hashlib import sha256
import cv2
import numpy as np
from .mission_distortion import undistort_points, fit_distortion, straightness_rms
from .mission_rider_tilt import estimate_scene_tilt
from .mission_vanishing import estimate_vanishing


def corrected_segments(segments, frame_size, k):
    """Undistort endpoints and clip each chord to the visible corrected canvas."""
    pixels = np.asarray(segments, dtype=float)
    if pixels.ndim != 2 or pixels.shape[1] != 4 or not 1 <= len(pixels) <= 64:
        raise ValueError("invalid_segments")
    result = []
    for a, b in undistort_points(pixels.reshape(-1, 2), frame_size, k).reshape(
        -1, 2, 2
    ):
        delta = b - a
        low, high = 0.0, 1.0
        for start, step, size in zip(a, delta, frame_size):
            if step == 0:
                if not 0 <= start <= size - 1:
                    raise ValueError("outside_canvas")
                continue
            u, v = sorted((-start / step, (size - 1 - start) / step))
            low, high = max(low, u), min(high, v)
        if low >= high or np.linalg.norm(delta) < 1:
            raise ValueError("outside_canvas")
        chord = a + np.array([[low], [high]]) * delta
        result.append(np.clip(chord, 0, np.asarray(frame_size) - 1).ravel().tolist())
    return result


def scene_models(lines, rider_focal_px, rider_k, xiaomi_k):
    """Re-estimate both tilts in corrected coordinates, keeping the Rider focal prior."""
    x = lines["xiaomi"]
    size = x["frame_size"]
    world = estimate_vanishing(
        dict(
            frame_size=size,
            **{
                name: corrected_segments(x[name], size, xiaomi_k)
                for name in ("vertical", "floor_a", "floor_b")
            },
        )
    )
    size = lines["rider"].get("frame_size", [320, 240])
    rider = estimate_scene_tilt(
        **{
            name: corrected_segments(lines["rider"][name], size, rider_k)
            for name in ("verticals", "parallel_edges")
        },
        frame_size=size,
        focal_px=rider_focal_px,
    )
    rider["principal_px"] = (np.asarray(size) / 2).tolist()
    return rider, world


def trace_edge(gray, segment, search_px=4):
    """Measure subpixel locations of a contrast edge in an approximate corridor."""
    if (
        not isinstance(gray, np.ndarray)
        or gray.dtype != np.uint8
        or gray.ndim != 2
        or type(search_px) is not int
        or not 1 <= search_px <= 16
    ):
        raise ValueError("invalid_edge_input")
    a, b = undistort_points(
        np.asarray(segment, dtype=float).reshape(2, 2), gray.shape[::-1], 0
    )
    if np.max(np.abs(b - a)) < 16:
        raise ValueError("short_trace")
    if abs(b[1] - a[1]) > abs(b[0] - a[0]):
        return trace_edge(gray.T, [*a[::-1], *b[::-1]], search_px)[:, ::-1]
    if b[0] < a[0]:
        a, b = b, a
    x = np.arange(int(np.ceil(a[0])) + 3, int(np.floor(b[0])) - 2)
    y = a[1] + (b[1] - a[1]) * (x - a[0]) / (b[0] - a[0])
    rows = np.rint(y).astype(int)[:, None] + np.arange(-search_px - 1, search_px + 2)
    valid = (rows.min(1) >= 1) & (rows.max(1) < gray.shape[0] - 1)
    x, rows, y = x[valid], rows[valid], y[valid]
    if len(x) < 10:
        raise ValueError("short_trace")
    blur = cv2.GaussianBlur(gray.astype(np.float32), (3, 3), 0.7)
    edges = (blur[rows + 1, x[:, None]] - blur[rows - 1, x[:, None]]).astype(float)
    sign = np.sign(np.median(edges[:, search_px : search_px + 3]))
    edges *= sign
    middle = edges[:, 1:-1]
    peaks = (middle >= edges[:, 2:]) & (middle > edges[:, :-2])
    score = middle / (1 + 0.5 * (rows[:, 1:-1] - y[:, None]) ** 2)
    i = np.where(peaks, score, -np.inf).argmax(1) + 1
    j = np.arange(len(i))
    left, v, r = edges[j, i - 1], edges[j, i], edges[j, i + 1]
    ok = (v >= max(3, 0.3 * np.median(v))) & (v > left) & (v >= r)
    shift = np.divide(
        r - left, 2 * (2 * v - left - r), out=np.zeros_like(left), where=ok
    )
    offset = rows[j, i] + shift - y
    # Reject isolated edge swaps without fitting away smooth curvature.
    local = np.median(
        np.lib.stride_tricks.sliding_window_view(np.pad(offset, 3, mode="edge"), 7),
        axis=1,
    )
    ok &= np.abs(offset - local) <= 0.8
    if ok.any():
        ok &= np.abs(offset - np.median(offset[ok])) < 2.0
    if ok.mean() < 0.55 or np.ptp(x[ok]) < 10:
        raise ValueError("poor_trace")
    points = np.column_stack((x[ok], (y + offset)[ok]))
    # Reject discontinuities and double contours before estimating k.
    a, b = points.T
    if np.std(b - np.polyval(np.polyfit(a, b, 2), a)) > 0.3:
        raise ValueError("irregular_trace")
    return points


def review_lens(training, validation):
    """Both groups contain (grayscale array, edge corridors) pairs of one lens.

    Never tune on validation. Reject duplicates even with different annotations.
    The returned selected_k applies only to diagnostic processing.
    """
    seen = set()
    size = None
    records = []

    def measure(frames):
        nonlocal size
        group = []
        for gray, segments in frames:
            if (
                not isinstance(gray, np.ndarray)
                or gray.ndim != 2
                or gray.dtype != np.uint8
            ):
                raise ValueError("invalid_frame")
            if size is None:
                size = gray.shape[::-1]
            digest = sha256(gray.tobytes()).hexdigest()
            if size != gray.shape[::-1] or digest in seen:
                raise ValueError("incompatible_or_reused_frame")
            seen.add(digest)
            samples = []
            for i, seg in enumerate(segments):
                try:
                    samples.append((i, trace_edge(gray, seg)))
                except ValueError as exc:
                    if str(exc) not in {"poor_trace", "irregular_trace", "short_trace"}:
                        raise
            if not samples:
                raise ValueError("no_edges")
            records.append(
                dict(
                    gray_sha256=digest,
                    accepted_edges=[i for i, _ in samples],
                    total=len(segments),
                )
            )
            group.extend(p for _, p in samples)
        if not group:
            raise ValueError("empty_group")
        return group

    train = measure(training)
    fit = fit_distortion(size, train)
    test = measure(validation)
    before = straightness_rms(size, test, 0)
    after = straightness_rms(size, test, fit["k"])
    accepted = (
        fit["accepted"]
        and len(test) >= 4
        and before >= 0.05
        and after <= 0.9 * before
        and after <= 1
    )
    return dict(
        diagnostic_only=True,
        metric_verified=False,
        fit=fit,
        frames=records,
        training_edges=len(train),
        validation_edges=len(test),
        validation_before_px=before,
        validation_after_px=after,
        accepted=accepted,
        selected_k=fit["k"] if accepted else 0.0,
    )


def floor_spans(first, second):
    """Compare corresponding floor distances, without aligning or fitting scale."""
    a, b = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    if (
        a.ndim != 2
        or a.shape[1] != 2
        or not 2 <= len(a) <= 256
        or a.shape != b.shape
        or not np.isfinite([a, b]).all()
    ):
        raise ValueError("invalid_floor_points")
    i, j = np.triu_indices(len(a), 1)
    da, db = [np.linalg.norm(t[i] - t[j], axis=1) for t in (a, b)]
    diff = np.abs(da - db)
    return dict(
        diagnostic_only=True,
        metric_verified=False,
        pairs=len(diff),
        first_cm=da.tolist(),
        second_cm=db.tolist(),
        median_abs_cm=float(np.median(diff)),
        max_abs_cm=float(diff.max()),
    )


def pan_transfer(reference, other, targets, camera, frame_size, k):
    """Express other-view pixels in the undistorted reference plane.

    Assume rotation at one optical center. Return the fit residual so callers
    can see failures of that assumption. Targets must not be used in the fit.
    """
    c = np.asarray(camera["principal_px"], dtype=float)
    f = float(camera["focal_px"])
    if c.shape != (2,) or not np.isfinite(c).all() or not 0 < f < np.inf:
        raise ValueError("invalid_intrinsics")

    def rays(points):
        h = np.c_[
            (undistort_points(points, frame_size, k) - c) / f, np.ones(len(points))
        ]
        return h / np.linalg.norm(h, axis=1)[:, None]

    a, b, t = map(rays, (reference, other, targets))
    if (
        len(a) != len(b)
        or len(a) < 4
        or len(t) == 0
        or min(np.linalg.matrix_rank(a), np.linalg.matrix_rank(b)) < 3
    ):
        raise ValueError("degenerate_pan_matches")
    u, _, v = np.linalg.svd(a.T @ b)
    rotation = u @ np.diag([1, 1, np.linalg.det(u @ v)]) @ v

    def project(p):
        if (p[:, 2] <= 1e-6).any():
            raise ValueError("invalid_pan_ray")
        return c + f * p[:, :2] / p[:, 2:]

    err = np.linalg.norm(project(a @ rotation) - project(b), axis=1)
    return project(t @ rotation.T), dict(
        diagnostic_only=True,
        metric_verified=False,
        match_count=len(a),
        median_px=float(np.median(err)),
        max_px=float(err.max()),
        rotation=rotation.tolist(),
    )
