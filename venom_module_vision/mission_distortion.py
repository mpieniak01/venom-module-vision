"""Offline one-parameter division model from sampled straight scene edges."""

import cv2
import numpy as np

_LIMIT = 0.8


def _geometry(frame_size, k):
    size = np.asarray(frame_size)
    if (
        size.shape != (2,)
        or size.dtype.kind not in "ui"
        or not np.all((size >= 2) & (size <= 16384))
    ):
        raise ValueError("invalid_frame_size")
    # r/(1+k r²) has derivative (1-k r²)/(1+k r²)². Keep the entire
    # unit disk monotone with a strictly positive denominator.
    if not np.isscalar(k) or np.asarray(k).dtype.kind not in "fiu" or not -1 < k < 1:
        raise ValueError("invalid_distortion")
    return (size - 1) / 2, np.linalg.norm(size) / 2


def _points(points, frame_size):
    p = np.asarray(points, dtype=float)
    if (
        p.ndim != 2
        or p.shape[1] != 2
        or not ((p >= 0) & (p <= np.asarray(frame_size) - 1)).all()
    ):
        raise ValueError("invalid_image_points")
    return p


def undistort_points(points, frame_size, k) -> np.ndarray:
    """Map source pixels (x, y) into the corrected, uncropped coordinate system."""
    center, radius = _geometry(frame_size, k)
    p = _points(points, frame_size) - center
    return center + p / (1 + k * (p * p).sum(axis=1, keepdims=True) / radius**2)


def undistort_image(image: np.ndarray, k) -> np.ndarray:
    """Inverse-sample the original canvas. Black outside support means unknown."""
    if (
        not isinstance(image, np.ndarray)
        or image.dtype != np.uint8
        or not (image.ndim == 2 or (image.ndim == 3 and image.shape[2] in (3, 4)))
    ):
        raise ValueError("invalid_image")
    h, w = image.shape[:2]
    (cx, cy), radius = _geometry((w, h), k)
    if k == 0:
        return image.copy()
    # Invert the branch continuous at zero using the rationalized root.
    x = np.arange(w, dtype=np.float32) - cx
    y = np.arange(h, dtype=np.float32)[:, None] - cy
    discriminant = 1 - 4 * k * (x * x + y * y) / radius**2
    scale = 2 / (1 + np.sqrt(np.maximum(discriminant, 0)))
    sx = (cx + x * scale).astype(np.float32)
    sy = (cy + y * scale).astype(np.float32)
    invalid = (discriminant < 0) | (sx < 0) | (sx > w - 1) | (sy < 0) | (sy > h - 1)
    sx[invalid] = -1
    return cv2.remap(image, sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def _costs(curve, radius, coefficients):
    # Fit the best orthogonal line for each candidate k. Divide by the
    # projected normal's local magnification so shrinking the frame alone
    # cannot improve the score. Errors are in approximate source pixels.
    factor = coefficients[:, None] / radius**2
    d = 1 + factor * (curve * curve).sum(axis=1)
    mapped = curve / d[:, :, None]
    centered = mapped - mapped.mean(axis=1, keepdims=True)
    _, vectors = np.linalg.eigh(centered.transpose(0, 2, 1) @ centered)
    normal = vectors[:, :, 0]
    residual = np.einsum("kni,ki->kn", centered, normal)
    radial = 2 * factor * (normal @ curve.T) / d
    gradient = (normal[:, None, :] - radial[:, :, None] * curve) / d[:, :, None]
    return np.mean(residual**2 / (gradient * gradient).sum(axis=2), axis=1)


def _profiles(curves, radius, coefficients):
    losses = np.stack([_costs(curve, radius, coefficients) for curve in curves])
    # Each edge gets equal weight, regardless of sampling density.
    total = losses.sum(axis=0)
    return np.vstack((total / len(curves), (total - losses) / (len(curves) - 1)))


def _optimal(curves, radius):
    # A shared coarse search for the full fit and every leave-one-edge-out
    # fit, then two successive local quadratic refinements.
    grid = np.linspace(-_LIMIT, _LIMIT, 81)
    profiles = _profiles(curves, radius, grid)
    selected = grid[profiles.argmin(axis=1)]
    for step in (0.02, 0.0001):
        samples = (selected[:, None] + step * np.array([-1, 0, 1])).ravel()
        scores = _profiles(curves, radius, samples)
        left, middle, right = scores.reshape(len(selected), -1, 3)[
            np.arange(len(selected)), np.arange(len(selected))
        ].T
        curvature = left + right - 2 * middle
        delta = np.divide(
            (left - right) / 2,
            curvature,
            out=np.zeros_like(left),
            where=curvature > 1e-14,
        )
        selected = np.clip(selected + step * np.clip(delta, -1, 1), -_LIMIT, _LIMIT)
    # Radial lines through the centre alone cannot identify k.
    selected[np.ptp(profiles, axis=1) < 1e-10] = 0
    return selected


def _reason(k, span, before, after, held):
    if np.max(np.abs(k)) >= _LIMIT - 1e-6:
        return "fit_at_limit"
    if span > 0.05 or k.min() < 0 < k.max():
        return "unstable_omissions"
    if before < 0.05 or max(after, held) > 0.9 * before:
        return "insufficient_improvement"
    if held > 1:
        return "large_held_out_error"
    return "consistent"


def _edges(curves, frame_size, center, min_count):
    if (
        not isinstance(curves, (list, tuple, np.ndarray))
        or not min_count <= len(curves) <= 64
    ):
        raise ValueError("invalid_curve_count")
    edges = []
    seen = set()
    for curve in curves:
        p = _points(curve, frame_size)
        if (
            not 5 <= len(p) <= 4096
            or len(np.unique(p, axis=0)) != len(p)
            or np.linalg.norm(np.ptp(p, axis=0)) < 10
        ):
            raise ValueError("invalid_curve_samples")
        fingerprint = p[np.lexsort(p.T)].tobytes()
        if fingerprint in seen:
            raise ValueError("duplicate_curve")
        seen.add(fingerprint)
        edges.append(p - center)
    return edges


def straightness_rms(frame_size, curves, k) -> float:
    """Evaluate one or more new edges at fixed k, using the fit's source-pixel RMS."""
    center, radius = _geometry(frame_size, k)
    edges = _edges(curves, frame_size, center, 1)
    return float(
        np.sqrt(np.mean([_costs(edge, radius, np.array([k]))[0] for edge in edges]))
    )


def fit_distortion(frame_size, curves) -> dict:
    """Fit independent polylines, never synthetic samples between two endpoints.

    frame_size is (width, height). Each curve contains at least five measured
    (x, y) samples of a physically straight feature. Hold out entire curves.
    The report describes straightness only, not a metric calibration.
    """
    center, radius = _geometry(frame_size, 0)
    edges = _edges(curves, frame_size, center, 4)
    ks = _optimal(edges, radius)
    errors = np.stack(
        [
            _costs(edge, radius, np.array([0, ks[0], k]))
            for edge, k in zip(edges, ks[1:])
        ]
    )
    before, after, held = np.sqrt(errors.mean(axis=0)).tolist()
    span = float(np.ptp(ks))
    reason = _reason(ks, span, before, after, held)
    return {
        "diagnostic_only": True,
        "accepted": reason == "consistent",
        "reason": reason,
        "k": float(ks[0]),
        "principal_px": center.tolist(),
        "radius_px": float(radius),
        "before_rms_px": before,
        "after_rms_px": after,
        "held_out_rms_px": held,
        "before_by_curve_px": np.sqrt(errors[:, 0]).tolist(),
        "after_by_curve_px": np.sqrt(errors[:, 1]).tolist(),
        "held_out_by_curve_px": np.sqrt(errors[:, 2]).tolist(),
        "held_out_k": ks[1:].tolist(),
        "k_span": span,
    }
