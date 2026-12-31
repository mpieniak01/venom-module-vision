"""Offline pinhole hypothesis from two horizontal directions and upright edges."""

import numpy as np

_FAMILIES = ("floor_a", "floor_b", "vertical")
# Diagnostic tolerances, not instrument accuracy or permission for travel.
_MAX_LINE_ERROR_DEG = 2.0
_MAX_VERTICAL_ERROR_DEG = 2.0
_MAX_CHANGE_DEG = 2.0
_MAX_FOCAL_CHANGE = 0.1


def _lines(values, size):
    lines = np.asarray(values, dtype=float)
    if lines.ndim != 2 or lines.shape[1] != 4 or not 3 <= len(lines) <= 64:
        raise ValueError("invalid_line_family")
    points = lines.reshape(-1, 2, 2)
    if not ((points >= 0) & (points < size)).all():
        raise ValueError("outside_image")
    if np.min(np.linalg.norm(points[:, 0] - points[:, 1], axis=1)) < 10:
        raise ValueError("short_line")
    if len({tuple(sorted(map(tuple, segment))) for segment in points}) != len(points):
        raise ValueError("duplicate_segment")
    return points - (size - 1) / 2


def _vanishing(segments):
    # Unit normals give one vote per observed line. At infinity this
    # Euclidean fit is ill-conditioned, so do not extrapolate in that case.
    delta = segments[:, 1] - segments[:, 0]
    normal = delta[:, ::-1] * [1, -1]
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    offsets = (normal * segments[:, 0]).sum(axis=1)
    if np.linalg.cond(normal) > 100:
        raise ValueError("unstable_vanishing_point")
    point = np.linalg.lstsq(normal, offsets, rcond=None)[0]
    distance = np.linalg.norm(segments.mean(axis=1) - point, axis=1)
    if distance.min() < 1:
        raise ValueError("invalid_vanishing_point")
    sine = np.abs(normal @ point - offsets) / distance
    return point, float(np.degrees(np.arcsin(min(1.0, sine.max()))))


def _fit(families):
    solutions = [_vanishing(family) for family in families]
    a, b, vertical = [p for p, _ in solutions]
    # For orthogonal rays (a.x, a.y, f) and (b.x, b.y, f) the dot
    # product vanishes. Keep uprights independent to check the estimate.
    f2 = -a @ b
    if f2 <= 0:
        raise ValueError("nonphysical_focal_length")
    f = np.sqrt(f2)
    down = np.cross([*a, f], [*b, f])
    down /= np.linalg.norm(down)
    if down[1] < 0:
        down = -down
    measured = np.array([*vertical, f])
    measured /= np.linalg.norm(measured)
    error = np.degrees(np.arccos(np.clip(down @ measured, -1, 1)))
    return {
        "focal_px": float(f),
        "pitch_deg": float(np.degrees(np.arcsin(down[2]))),
        "roll_deg": float(np.degrees(np.arctan2(-down[0], down[1]))),
        "vertical_error_deg": float(error),
        "line_error_deg": max(e for _, e in solutions),
    }, [a, b, vertical]


def _sensitivity(families, main):
    fits = [main]
    failures = 0
    for i, segments in enumerate(families):
        for j in range(len(segments)):
            reduced = families.copy()
            reduced[i] = np.delete(segments, j, axis=0)
            try:
                fits.append(_fit(reduced)[0])
            except ValueError:
                failures += 1
    ranges = {}
    for key in main:
        values = [fit[key] for fit in fits]
        ranges[key] = [min(values), max(values)]
    return {
        "failed_omissions": failures,
        "omissions": sum(map(len, families)),
        **ranges,
    }


def _reason(fit, sensitivity, width):
    if not 0.15 * width < fit["focal_px"] < 5 * width or fit["pitch_deg"] <= 0:
        return "nonphysical_view"
    if sensitivity["failed_omissions"]:
        return "degenerate_omission"
    if fit["line_error_deg"] > _MAX_LINE_ERROR_DEG:
        return "inconsistent_lines"
    if fit["vertical_error_deg"] > _MAX_VERTICAL_ERROR_DEG:
        return "inconsistent_vertical"
    for key in ("pitch_deg", "roll_deg", "focal_px"):
        limit = fit[key] * _MAX_FOCAL_CHANGE if key == "focal_px" else _MAX_CHANGE_DEG
        if max(abs(x - fit[key]) for x in sensitivity[key]) > limit:
            return "sensitive_to_omission"
    return "consistent"


def estimate_vanishing(spec: dict) -> dict:
    """Estimate a diagnostic pinhole model in image coordinates, x right, y down.

    Use frame_size [width, height] and three families of [x1, y1, x2, y2].
    Pitch is positive looking down. Positive roll slopes the horizon down to
    the right. Sensitivity ranges include the full fit and valid omissions.
    """
    if not isinstance(spec, dict) or not all(k in spec for k in _FAMILIES):
        raise ValueError("invalid_line_spec")
    size = np.asarray(spec.get("frame_size"))
    if (
        size.shape != (2,)
        or size.dtype.kind not in "ui"
        or not ((size >= 32) & (size <= 16384)).all()
    ):
        raise ValueError("invalid_frame_size")
    principal = (size - 1) / 2
    families = [_lines(spec[name], size) for name in _FAMILIES]
    fit, points = _fit(families)
    sensitivity = _sensitivity(families, fit)
    reason = _reason(fit, sensitivity, size[0])
    return {
        **fit,
        "diagnostic_only": True,
        "accepted": reason == "consistent",
        "reason": reason,
        "principal_px": principal.tolist(),
        "vanishing_points": {
            name: (point + principal).tolist() for name, point in zip(_FAMILIES, points)
        },
        "sensitivity": sensitivity,
    }
