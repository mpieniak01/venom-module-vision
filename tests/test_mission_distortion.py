"""Synthetic straight edges and independent radial inversion, no camera files."""

import json

import numpy as np
import pytest

from venom_module_vision.mission_distortion import (
    fit_distortion,
    straightness_rms,
    undistort_image,
    undistort_points,
)


def _curves(size, k, noise=0):
    width, height = size
    center = (np.array(size) - 1) / 2
    radius = np.hypot(*size) / 2
    rng = np.random.default_rng(42)
    curves = []
    for i, offset in enumerate([-0.29, 0.26, -0.17, 0.16, -0.25, 0.25]):
        axis = int(i >= 4)
        line = np.zeros((80, 2))
        line[:, axis] = np.linspace(-0.31, 0.31, len(line)) * size[axis]
        line[:, 1 - axis] = offset * size[1 - axis]
        target = np.linalg.norm(line, axis=1) / radius
        lo = np.zeros_like(target)
        hi = np.ones_like(target)
        for _ in range(55):
            mid = (lo + hi) / 2
            less = mid / (1 + k * mid**2) < target
            lo[less] = mid[less]
            hi[~less] = mid[~less]
        observed = center + line * (lo / target)[:, None]
        curves.append(observed + rng.normal(0, noise, observed.shape))
    return curves


@pytest.mark.parametrize("size,k", [((320, 240), -0.19), ((960, 540), 0.16)])
def test_known_straight_edges_and_omissions(size, k):
    curves = _curves(size, k)
    report = fit_distortion(size, curves)
    assert report["accepted"] and report["diagnostic_only"]
    assert report["k"] == pytest.approx(k, abs=1e-6)
    assert report["before_rms_px"] > 0.1
    assert report["after_rms_px"] < 1e-5
    assert report["held_out_rms_px"] < 1e-5
    assert report["held_out_k"] == pytest.approx([k] * 6, abs=1e-6)
    assert report["k_span"] < 1e-6
    corrected = undistort_points(curves[0], size, report["k"])
    assert np.ptp(corrected[:, 1]) < 1e-5
    assert report == fit_distortion(size, curves)
    json.dumps(report, allow_nan=False)


def test_noisy_and_inconsistent_edges():
    size = (960, 540)
    curves = _curves(size, 0.2, noise=0.1)
    report = fit_distortion(size, curves)
    assert report["accepted"] and report["k"] == pytest.approx(0.2, abs=0.01)
    assert 0.06 < report["held_out_rms_px"] < 0.14
    curves[0] = _curves(size, -0.3)[0]
    report = fit_distortion(size, curves)
    assert not report["accepted"] and report["reason"] == "unstable_omissions"
    assert report["held_out_k"][0] == pytest.approx(0.2, abs=0.01)
    assert report["held_out_by_curve_px"][0] > report["after_by_curve_px"][0]


def test_fails_closed_for_boundary_and_large_residuals():
    size = (960, 540)
    curves = _curves(size, -0.85)
    assert fit_distortion(size, curves)["reason"] == "fit_at_limit"
    curves = _curves(size, -0.45, noise=1.5)
    assert fit_distortion(size, curves)["reason"] == "large_held_out_error"


def test_radial_or_straight_lines_do_not_support_correction():
    size = (320, 240)
    center = (np.array(size) - 1) / 2
    radial = [center + np.arange(-60, 61)[:, None] * [1, t] for t in (0, 0.5, 1, -1)]
    report = fit_distortion(size, radial)
    assert report["reason"] == "insufficient_improvement"
    assert report["k"] == 0
    assert not fit_distortion(size, _curves(size, 0))["accepted"]


@pytest.mark.parametrize("k", [-0.75, 0, 0.4])
def test_image_mapping_agrees_with_point_mapping_and_keeps_centre(k):
    # Source colour encodes position so the sampled value identifies the
    # source pixel without relying on any remap implementation detail.
    y, x = np.indices((161, 201))
    rgb = np.stack([x, y, np.full_like(x, 255)], axis=2).astype(np.uint8)
    result = undistort_image(rgb, k)
    assert result.dtype == rgb.dtype and result.shape == rgb.shape
    assert not np.shares_memory(rgb, result)
    np.testing.assert_array_equal(result[80, 100], rgb[80, 100])
    if k == 0:
        np.testing.assert_array_equal(result, rgb)
    elif k > 0:
        assert not result[0, 0].any()
    else:
        assert np.all(result[:, :, 2] == 255)
    source = result[51, 155, :2]
    mapped = undistort_points([source], (201, 161), k)
    np.testing.assert_allclose(mapped, [[155, 51]], atol=1.1)


def test_monotonic_at_edges():
    size = (321, 241)
    points = np.linspace([160, 120], [320, 240], 256)
    for k in (-0.999, 0.999):
        q = undistort_points(points, size, k)
        assert np.all(np.diff(q[:, 0]) > 0)
    for bad in (-1, 1, np.nan, np.inf, False, "1"):
        with pytest.raises(ValueError, match="invalid_distortion"):
            undistort_points(points, size, bad)


def test_malformed_inputs():
    size = (320, 240)
    curves = _curves(size, 0.1)
    with pytest.raises(ValueError, match="invalid_curve_count"):
        fit_distortion(size, curves[:3])
    with pytest.raises(ValueError, match="duplicate_curve"):
        fit_distortion(size, [*curves, curves[0][::-1]])
    with pytest.raises(ValueError, match="invalid_frame_size"):
        fit_distortion((0, 5), curves)
    for bad in (curves[0][:2], np.ones((8, 2)), np.linspace([10, 0], [11, 1], 10)):
        with pytest.raises(ValueError, match="invalid_curve_samples"):
            fit_distortion(size, [*curves, bad])
    for bad in ([[3, np.nan]], [[-1, 0]], [[320, 240]], [0, 2]):
        with pytest.raises(ValueError, match="invalid_image_points"):
            undistort_points(bad, size, 0.1)
    with pytest.raises(ValueError, match="invalid_image"):
        undistort_image(np.zeros((40, 60)), 0)


def test_compare_new_edges_without_refit():
    size = (960, 540)
    training = _curves(size, -0.2, noise=0.1)
    report = fit_distortion(size, training)
    assert straightness_rms(size, training, 0) == pytest.approx(report["before_rms_px"])
    assert straightness_rms(size, training, report["k"]) == pytest.approx(
        report["after_rms_px"]
    )
    fresh = _curves(size, 0.2)[:1]
    assert straightness_rms(size, fresh, report["k"]) > straightness_rms(size, fresh, 0)
    assert straightness_rms(size, fresh, 0.2) < 1e-8


def test_small_span_can_hide_sign_reversal():
    size = (960, 540)
    edges = _curves(size, 0.012)
    edges[0] = _curves(size, -0.018)[0]
    report = fit_distortion(size, edges)
    assert report["k_span"] < 0.05
    assert min(report["held_out_k"]) < 0 < max(report["held_out_k"])
    assert report["reason"] == "unstable_omissions"


def test_input_ends_at_last_pixel_centre():
    size = (320, 240)
    assert np.isfinite(undistort_points([[319, 239]], size, -0.999)).all()
    for point in [[319.1, 239], [319, 239.1]]:
        with pytest.raises(ValueError, match="invalid_image_points"):
            undistort_points([point], size, -0.999)
