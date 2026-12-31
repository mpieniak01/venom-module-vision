"""Offline comparison of stationary ground reports. No extrinsic calibration."""

import re
from itertools import product

import numpy as np


def _angles(series):
    if not isinstance(series, dict) or not 2 <= len(series) <= 300:
        raise ValueError("need_independent_series")
    rows = []
    manifests = set()
    for name, report in series.items():
        if (
            not isinstance(name, str)
            or not name.strip()
            or not isinstance(report, dict)
        ):
            raise ValueError("invalid_series")
        if "manifest_sha256" in report:
            digest = report["manifest_sha256"]
            if (
                not isinstance(digest, str)
                or not re.fullmatch(r"[a-fA-F0-9]{64}", digest)
                or digest.lower() in manifests
            ):
                raise ValueError("invalid_or_repeated_manifest")
            manifests.add(digest.lower())
        imu, camera = report.get("imu_median_deg"), report.get("rider")
        if not isinstance(imu, dict) or not isinstance(camera, dict):
            raise ValueError("missing_tilt")
        row = [
            imu.get("roll"),
            imu.get("pitch"),
            camera.get("roll_deg"),
            camera.get("pitch_deg"),
        ]
        # Only model stationary, near-level recordings on the upright branch.
        if not all(type(v) in (int, float) and -45 < v < 45 for v in row):
            raise ValueError("invalid_near_level_tilt")
        rows.append(row)
    return np.deg2rad(rows).T


def _down(roll, pitch):
    # Rz(yaw) Ry(pitch) Rx(roll) transposed times world down.
    return np.array(
        [np.sin(pitch), -np.sin(roll) * np.cos(pitch), -np.cos(roll) * np.cos(pitch)]
    )


def _rotate(a, b, theta):
    c, s = np.cos(theta), np.sin(theta)
    return a * c - b * s, a * s + b * c


def _residual(body, camera, roll, pitch):
    # Camera-to-body mount is Ry(pitch) Rx(roll) after the yaw hypothesis.
    x, y, z = body
    x, z = _rotate(x, z, pitch)
    y, z = _rotate(y, z, -roll)
    return _separation(np.array([x, y, z]), camera)


def _separation(a, b):
    chord = np.linalg.norm(a - b, axis=0)
    return np.degrees(2 * np.arcsin(np.minimum(1, chord / 2)))


def _fit(body, camera, yaw_deg=0):
    x, y, z = body
    x, y = _rotate(x, y, -np.deg2rad(yaw_deg))
    # Solve one mount per series from the corresponding down vectors.
    # After inverse pitch we know x from the camera, y is unchanged and
    # z is negative on the near-level branch. Inverse roll aligns y,z.
    radius = np.hypot(x, z)
    if np.any(np.abs(camera[0]) >= radius):
        raise ValueError("incompatible_mount_hypothesis")
    pitch = np.arcsin(camera[0] / radius) - np.arctan2(x, -z)
    _, z1 = _rotate(x, z, pitch)
    roll = np.arctan2(y, -z1) - np.arctan2(camera[1], -camera[2])
    angles = np.array([roll, pitch])
    fit = np.median(angles, axis=1)
    # Equal weight per series. Hold out a whole recording, including all frames.
    held = np.column_stack(
        [np.median(np.delete(angles, i, axis=1), axis=1) for i in range(len(x))]
    )
    adjusted = (x, y, z)
    residual = _residual(adjusted, camera, *fit)
    unseen = _residual(adjusted, camera, *held)
    return dict(
        assumed_yaw_deg=yaw_deg,
        roll_deg=float(np.degrees(fit[0])),
        pitch_deg=float(np.degrees(fit[1])),
        max_residual_deg=float(residual.max()),
        held_out_max_deg=float(unseen.max()),
    )


def estimate_mount(series: dict[str, dict]) -> dict:
    """Compare ground reports indexed by distinct stationary recording IDs.

    Uses the R-1.1.6 degree interpretation from mission_posture. Only the
    conditional model assumes rider-body-zyx-v1 (X forward, Y left, Z up).
    The camera uses the same frame at zero mount angles, with X optical.
    Horizon falling to the right is a negative rotation about X. Both pitches
    are positive down. IMU yaw cancels out of the gravity vector.

    Offsets include sensor bias and visual systematic errors. Small residuals
    on repeated poses cannot resolve axis order, signs or mounting yaw.
    """
    r, p, image_roll, image_pitch = _angles(series)
    camera = _down(-image_roll, image_pitch)
    body = _down(r, p)
    # Any fixed rotation preserves angles between pairs of down vectors.
    # By the triangle inequality, at least one endpoint must have residual
    # >= half the discrepancy, independently of assumed mount yaw.
    i, j = np.triu_indices(len(series), k=1)
    imu_delta = _separation(body[:, i], body[:, j])
    camera_delta = _separation(camera[:, i], camera[:, j])
    discrepancy = np.abs(imu_delta - camera_delta)
    alternatives = {}
    for swap, sr, sp in product((False, True), (1, -1), (1, -1)):
        a, b = ("pitch", "roll") if swap else ("roll", "pitch")
        u, v = (p, r) if swap else (r, p)
        key = ("+" if sr == 1 else "-") + a + "," + ("+" if sp == 1 else "-") + b
        alternatives[key] = _fit(_down(sr * u, sp * v), camera)
    conditional = alternatives.pop("+roll,+pitch")
    return dict(
        diagnostic_only=True,
        posture_verified=False,
        mount_verified=False,
        axes_verified=False,
        confirmed_free_pixels=0,
        series_ids=list(series),
        assumed_body_convention="rider-body-zyx-v1",
        assumed_angle_profile="rider-r1.1.6-angle-registers-v1",
        camera_to_body_rotation="Rz(yaw) Ry(pitch) Rx(roll)",
        imu_span_deg=dict(
            roll=float(np.degrees(np.ptp(r))), pitch=float(np.degrees(np.ptp(p)))
        ),
        camera_span_deg=dict(
            roll=float(np.degrees(np.ptp(image_roll))),
            pitch=float(np.degrees(np.ptp(image_pitch))),
        ),
        max_imu_tilt_change_deg=float(imu_delta.max()),
        max_camera_tilt_change_deg=float(camera_delta.max()),
        fixed_rotation_max_error_lower_bound_deg=float(discrepancy.max() / 2),
        conditional=conditional,
        signed_axis_alternatives=alternatives,
        yaw_sensitivity=[_fit(body, camera, yaw) for yaw in (-15, 15)],
        yaw_deg=None,
        translation_cm=None,
        limitations=[
            "imu_axes_and_signs_unverified",
            "exposure_clock_unverified",
            "mount_offsets_confounded_with_imu_bias_and_visual_error",
            "yaw_hypotheses_only",
            "translation_unobservable_from_tilt",
        ],
    )
