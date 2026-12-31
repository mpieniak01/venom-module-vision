"""Conditional floor coordinates for offline review. No navigation output."""

import numpy as np

from .mission_joint_map import CODES, _hull, rider_projections
from .mission_overlap import assess_overlap
from .mission_rider_tilt import estimate_rider_tilt, estimate_scene_tilt
from .mission_vanishing import estimate_vanishing


def floor_xy(points, camera, height_cm):
    """Project image pixels to (right, forward) relative to the camera footprint."""
    u, v = (np.asarray(points) - camera["principal_px"]).T
    p, r = np.deg2rad([camera["pitch_deg"], camera["roll_deg"]])
    f = camera["focal_px"]
    x = u * np.cos(r) + v * np.sin(r)
    y = -u * np.sin(r) + v * np.cos(r)
    down = f * np.sin(p) + y * np.cos(p)
    forward = f * np.cos(p) - y * np.sin(p)
    if not (
        np.isfinite([height_cm, f]).all()
        and height_cm > 0
        and f > 0
        and np.isfinite([x, down, forward]).all()
        and (down > 1e-6 * f).all()
        and (forward > 0).all()
    ):
        raise ValueError("invalid_ground_ray")
    return height_cm * np.column_stack((x, forward)) / down[:, None]


def _rigid(a, b):
    # Row vectors, proper rotation only. No scaling, shear or reflection.
    u, _, vt = np.linalg.svd((a - a.mean(0)).T @ (b - b.mean(0)))
    rotation = u @ np.diag([1, np.linalg.det(u @ vt)]) @ vt
    return rotation, b.mean(0) - a.mean(0) @ rotation


def _fit(models, target, train):
    best = None
    for camera, points in models:
        rot, offset = _rigid(points[train], target[train])
        errors = np.linalg.norm(points @ rot + offset - target, axis=1)
        rms = float(np.sqrt(np.mean(errors[train] ** 2)))
        if best is None or rms < best[0]:
            best = (rms, camera, rot, offset, errors)
    return best


def _models(ref, prior, lines, pixels):
    # Bracket by three interpretations of the historical reference.
    fits = [
        prior[key]
        for key in ("markers_zero_offset", "markers_free_offset", "markers_and_lane")
    ]
    if not all(item["converged"] for item in fits):
        raise ValueError("unresolved_reference")
    fs = [item["focal_px"] for item in fits]
    models = []
    for f in np.linspace(min(fs), max(fs), 129):
        camera = estimate_scene_tilt(
            **lines, frame_size=ref.frame_size, focal_px=float(f)
        )
        camera["principal_px"] = (np.array(ref.frame_size) / 2).tolist()
        models.append((camera, floor_xy(pixels, camera, ref.camera_height_cm)))
    return models


def _height_check(models, target, groups, nominal):
    """Free the scale as a separate diagnostic, never to rescale the map.

    For each focal length, solve the optimal positive scale in closed form.
    Camera height scales all planar coordinates by exactly that factor.
    """

    def estimate(mask):
        b = target[mask]
        b = b - b.mean(0)
        trials = []
        for cam, points in models:
            a = points[mask]
            rot, _ = _rigid(a, b)
            centered = (a - a.mean(0)) @ rot
            scale = np.sum(centered * b) / np.sum(centered**2)
            if scale > 0:
                error = np.sqrt(np.mean(np.sum((centered * scale - b) ** 2, axis=1)))
                trials.append((float(error), float(scale * nominal), cam["focal_px"]))
        if not trials:
            raise ValueError("unresolved_scale")
        return min(trials)

    rms, h, f = estimate(np.ones(len(target), bool))
    held = [estimate(groups != g)[1] for g in sorted(set(groups))]
    return dict(
        height_cm=h,
        focal_px=f,
        fit_rms_cm=rms,
        omitted_group_height_range_cm=[min(held), max(held)],
        used_for_map=False,
    )


def _registration(models, target, groups):
    rms, camera, rotation, offset, _ = _fit(models, target, np.ones(len(target), bool))
    held = {}
    for group in sorted(set(groups)):
        train = groups != group
        _, cam, rot, _, errors = _fit(models, target, train)
        held[str(group)] = dict(
            max_error_cm=float(errors[~train].max()),
            focal_px=cam["focal_px"],
            pitch_deg=cam["pitch_deg"],
            heading_deg=float(np.degrees(np.arctan2(*rot[1]))),
        )
    limits = [models[i][0]["focal_px"] for i in (0, -1)]
    report = dict(
        rider=camera,
        rider_focal_search_px=limits,
        at_search_boundary=camera["focal_px"] in limits,
        fit_rms_cm=rms,
        held_out_by_group=held,
        held_out_max_cm=max(i["max_error_cm"] for i in held.values()),
        rider_origin_in_xiaomi_cm=offset.tolist(),
        heading_right_from_xiaomi_forward_deg=float(
            np.degrees(np.arctan2(*rotation[1]))
        ),
    )
    return report, rotation, offset


def _layers(review, labels, world, rider, rotation, offset):
    shared = np.isin(labels, [CODES["both_floor"], CODES["both_rug"]])
    hull = _hull(labels.shape, np.array([i.xiaomi for i in review.landmarks]))
    if (shared & ~hull).any():
        raise ValueError("outside_shared_hull")
    rows, cols = np.nonzero(shared)
    xy = np.column_stack((cols, rows))
    # Keep both estimates separate so a large disagreement cannot disappear
    # through averaging. Xiaomi is transformed into the Rider camera frame.
    a = (floor_xy(xy, *world) - offset) @ rotation.T
    b = floor_xy(next(rider_projections(review, xy)), *rider)
    error = np.linalg.norm(a - b, axis=1)
    layers = {}
    for name, value in zip(
        (
            "xiaomi_right_cm",
            "xiaomi_forward_cm",
            "rider_right_cm",
            "rider_forward_cm",
            "difference_cm",
        ),
        [*a.T, *b.T, error],
        strict=True,
    ):
        layer = np.full(labels.shape, np.nan, np.float32)
        layer[rows, cols] = value
        layers[name] = layer
    return dict(
        shared_pixels=len(rows),
        median_difference_cm=float(np.median(error)) if len(rows) else None,
        max_difference_cm=float(error.max()) if len(rows) else None,
    ), layers


def ground_review(review, reference, labels, lines):
    """Hold out entire landmark groups, refitting focal length and rigid pose."""
    if any(
        getattr(review, k).reference_sha256 != lines[k + "_sha256"]
        for k in ("rider", "xiaomi")
    ):
        raise ValueError("line_reference_mismatch")
    h = lines["xiaomi_height_cm"]
    if type(h) not in (int, float) or not 0 < h <= 1000:
        raise ValueError("invalid_xiaomi_height")
    x = estimate_vanishing(lines["xiaomi"])
    if (
        labels.dtype != np.uint8
        or list(labels.shape[::-1]) != lines["xiaomi"]["frame_size"]
        or not np.isin(labels, list(CODES.values())).all()
    ):
        raise ValueError("invalid_joint_labels")
    ref = reference.values
    overlap = assess_overlap(review, ref.frame_size, labels.shape[::-1])
    prior = estimate_rider_tilt(reference)
    a, b = [
        np.array([getattr(i, k) for i in review.landmarks]) for k in ("rider", "xiaomi")
    ]
    world = (x, lines["xiaomi_height_cm"])
    models = _models(ref, prior, lines["rider"], a)
    target = floor_xy(b, *world)
    groups = np.array([i.group for i in review.landmarks])
    fit, rot, offset = _registration(models, target, groups)
    check = _height_check(models, target, groups, ref.camera_height_cm)
    summary, layers = _layers(
        review, labels, world, (fit["rider"], ref.camera_height_cm), rot, offset
    )
    blockers = ["rider_height_unconfirmed", "exposure_clock_unverified"]
    if not x["accepted"]:
        blockers.append("xiaomi_" + x["reason"])
    if not overlap["within_pixel_tolerance"]:
        blockers.append("overlap_rejected")
    if fit["at_search_boundary"]:
        blockers.append("focal_boundary")
    return dict(
        diagnostic_only=True,
        metric_verified=False,
        confirmed_free_pixels=0,
        blockers=blockers,
        reference_fit=prior,
        free_height_check=check,
        xiaomi=x,
        xiaomi_height_cm=world[1],
        assumed_rider_height_cm=ref.camera_height_cm,
        **fit,
        **summary,
    ), layers
