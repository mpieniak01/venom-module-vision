"""Optical tilt hypotheses only. Neither SDK posture nor a calibrated robot pose."""

import numpy as np

from .mission_range import RangeReference


def _projection(p, ref, cy):
    f, t, offset = p
    d, v = np.array(ref.markers).T
    width, height = ref.frame_size
    h = ref.camera_height_cm
    left, right = np.array(ref.left_edge), np.array(ref.right_edge)
    d = d + offset
    c, s = np.cos(t), np.sin(t)
    z = d * c + h * s
    if f <= 0 or np.min(d) <= 0 or np.min(z) <= 0 or c <= 0:
        raise ValueError("nonphysical_projection")
    v_norm = (h * c - d * s) / z
    y = cy + f * v_norm
    # Straight parallel track, square pixels, zero roll. At a given row
    # the projected width is independent of the forward distance origin.
    dy = left[:, 1] * height - cy
    ratio = ref.track_width_cm / h
    span = ratio * (f * s + dy * c)
    residual = np.r_[y - v * height, span - (right[:, 0] - left[:, 0]) * width]
    # Jacobian columns correspond to focal length, tilt and forward offset.
    rows = np.column_stack((v_norm, -f * (1 + v_norm**2), -f * h / z**2))
    widths = ratio * np.column_stack((np.full(2, s), f * c - dy * s, np.zeros(2)))
    return residual, np.vstack((rows, widths))


def _fit(ref, *, offset=False, lane=False, omit=None, cy_shift=0):
    cy = ref.frame_size[1] / 2 + cy_shift
    n = len(ref.markers)
    use = np.arange(n + 2 if lane else n)
    if omit is not None:
        use = use[use != omit]
    # Local least-squares solution on the shallow-angle branch. A different
    # depth origin can trade off against both focal length and pitch.
    p = np.array([ref.frame_size[0] * 0.6, 0.0, 0.0])
    converged = False
    for _ in range(60):
        err, jacobian = _projection(p, ref, cy)
        r = err[use]
        jac = jacobian[use, : 3 if offset else 2]
        delta, _, rank, _ = np.linalg.lstsq(jac, -r, rcond=None)
        if rank < jac.shape[1]:
            raise ValueError("degenerate_reference")
        if np.linalg.norm(delta) < 1e-6:
            converged = True
            break
        for i in range(20):
            q = p.copy()
            q[: len(delta)] += delta / 2**i
            if abs(q[1]) >= np.pi / 4:
                continue
            try:
                trial = _projection(q, ref, cy)[0][use]
            except ValueError:
                continue
            if np.linalg.norm(trial) < np.linalg.norm(r):
                p = q
                break
        else:
            break
    err, _ = _projection(p, ref, cy)
    return dict(
        converged=converged,
        pitch_deg=float(np.degrees(p[1])),
        focal_px=float(p[0]),
        camera_behind_origin_cm=float(p[2]),
        horizon_y_px=float(cy - p[0] * np.tan(p[1])),
        marker_errors_px=err[:n].tolist(),
        track_width_errors_px=err[n:].tolist(),
    )


def estimate_rider_tilt(reference: RangeReference) -> dict:
    """Compare distance-origin and lane assumptions using a centred pinhole.

    Positive pitch points down. Errors are signed predictions minus image
    observations. The lane fit weights each width like one marker row.
    Leave-one-out ranges describe sensitivity, not confidence intervals.
    A positive offset places the camera behind the reference distance origin.
    """
    ref = reference.values
    if not ref.visible:
        raise ValueError("reference_hidden")
    full = _fit(ref, offset=True)
    held = []
    for i in range(len(ref.markers)):
        fit = _fit(ref, offset=True, omit=i)
        held.append(
            dict(
                converged=fit["converged"],
                omitted_cm=ref.markers[i][0],
                held_out_error_px=fit["marker_errors_px"][i],
                pitch_deg=fit["pitch_deg"],
                focal_px=fit["focal_px"],
            )
        )
    return dict(
        diagnostic_only=True,
        posture_verified=False,
        metric_verified=False,
        reference_revision=reference.revision,
        reference_pose=ref.reference_pose,
        camera_height_cm=ref.camera_height_cm,
        markers_zero_offset=_fit(ref),
        markers_free_offset=full,
        markers_and_lane=_fit(ref, offset=True, lane=True),
        leave_one_out=held,
        pitch_sensitivity_deg=[fn(d["pitch_deg"] for d in held) for fn in (min, max)],
        focal_sensitivity_px=[fn(d["focal_px"] for d in held) for fn in (min, max)],
        center_y_sensitivity_deg=[
            _fit(ref, offset=True, cy_shift=dy)["pitch_deg"] for dy in (-1, 1)
        ],
    )


def _lines(segments, size=None):
    a = np.asarray(segments, dtype=float)
    if (
        a.ndim != 2
        or a.shape[1] != 4
        or not np.isfinite(a).all()
        or (size is not None and ((a < 0).any() or (a >= np.tile(size, 2)).any()))
    ):
        raise ValueError("invalid_segments")
    if (np.linalg.norm(a[:, 2:] - a[:, :2], axis=1) < 1).any():
        raise ValueError("short_segments")
    ones = np.ones(len(a))
    return np.cross(np.c_[a[:, :2], ones], np.c_[a[:, 2:], ones])


def _scene(lines, edges, k):
    point = np.cross(*edges)
    if abs(point[2]) < 1e-9:
        raise ValueError("no_finite_vanishing_point")
    point /= point[2]
    # A vertical lies in the back-projection plane of its image line.
    # It is also perpendicular to the horizontal rug vanishing direction.
    normals = np.cross(lines @ k, np.linalg.solve(k, point))
    if (np.abs(normals[:, 1]) < 1e-9).any():
        raise ValueError("ambiguous_vertical")
    normals *= np.sign(normals[:, 1, None])
    roll = np.degrees(np.arctan2(-normals[:, 0], normals[:, 1]))
    pitch = np.degrees(np.arctan2(normals[:, 2], np.hypot(*normals[:, :2].T)))
    return point[:2], roll, pitch


def estimate_scene_tilt(verticals, parallel_edges, frame_size, focal_px) -> dict:
    """Use [x1,y1,x2,y2] verticals and two edges of one horizontal stripe.

    Pitch is positive down. Positive roll means the horizon descends to
    image right. A sensitivity range is not a statistical confidence bound.
    """
    w, h = frame_size
    if (
        not np.isfinite([w, h, focal_px]).all()
        or min(w, h, focal_px) <= 0
        or len(verticals) < 3
        or len(parallel_edges) != 2
    ):
        raise ValueError("invalid_scene")
    k = np.array([[focal_px, 0, w / 2], [0, focal_px, h / 2], [0, 0, 1]])
    lines = _lines(verticals, frame_size)
    edges = _lines(parallel_edges, frame_size)
    point, roll, pitch = _scene(lines, edges, k)
    sensitivity = []
    for delta in np.vstack((np.eye(8), -np.eye(8))):
        shifted = np.array(parallel_edges) + delta.reshape(2, 4)
        _, _, trial = _scene(lines, _lines(shifted), k)
        sensitivity.append(float(np.median(trial)))
    return dict(
        diagnostic_only=True,
        posture_verified=False,
        vanishing_point_px=point.tolist(),
        focal_px=float(focal_px),
        roll_deg=float(np.median(roll)),
        pitch_deg=float(np.median(pitch)),
        roll_range_deg=[float(roll.min()), float(roll.max())],
        pitch_one_pixel_sensitivity_deg=[min(sensitivity), max(sensitivity)],
    )
