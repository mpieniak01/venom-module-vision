"""Synthetic tests for offline low-light correction. No model or camera."""

import json

import cv2
import numpy as np
import pytest

from venom_module_vision import quality
from venom_module_vision.mission_surface import surface_masks
from venom_module_vision.mission_visibility import improve_visibility


def _frame(start=12, end=76):
    gray = np.tile(np.arange(start, end, dtype=np.uint8), (64, 1))
    return np.repeat(gray[:, :, None], 3, axis=2)


def test_deterministic_separate_rgb_and_original_diagnostics():
    rgb = _frame()
    rgb[20:35, 40:48] = (85, 40, 20)
    before = rgb.copy()
    rgb.flags.writeable = False
    output, report = improve_visibility(rgb)
    repeated, again = improve_visibility(rgb)
    np.testing.assert_array_equal(rgb, before)
    np.testing.assert_array_equal(repeated, output)
    assert not np.shares_memory(rgb, output)
    assert output.shape == rgb.shape and output.dtype == np.uint8
    assert output[26, 44, 0] > output[26, 44, 1] > output[26, 44, 2]
    assert report == again
    assert report["state"] == "low_light"
    assert report["applied"] and report["method"] == "bilateral_tone_curve"
    assert report["output_luma_median"] > report["luma_median"]
    assert report.items() >= quality.prepare(rgb)[1].items()
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize(
    "start, end, state",
    [
        (0, 14, "too_dark"),
        (240, 256, "overexposed"),
        (40, 50, "low_contrast"),
        (32, 132, "ok"),
    ],
)
def test_ineligible_frames_are_unmodified_copies(start, end, state):
    rgb = _frame(start, end)
    output, report = improve_visibility(rgb)
    assert report["state"] == state
    assert not report["applied"] and report["method"] == "identity"
    assert report["output_luma_median"] == report["luma_median"]
    np.testing.assert_array_equal(output, rgb)
    assert not np.shares_memory(rgb, output)


def test_original_exposure_veto_and_clipped_regions_remain_excluded():
    rgb = _frame()
    rgb[20:22, 20:25] = 8
    rgb[22:25, 20:25] = 247
    rgb[25:28, 20:25] = (255, 140, 50)
    output, report = improve_visibility(rgb)
    assert report["applied"]
    np.testing.assert_array_equal(output[20:28, 20:25], rgb[20:28, 20:25])
    assert not np.any((output >= 247) & (rgb < 247))
    segmentation = (np.ones((8, 8), np.uint8), np.ones((8, 8)), {0: "floor", 1: "rug"})
    mask = surface_masks(rgb, segmentation)["rug"]
    assert not mask[20:25, 20:25].any() and mask[30:35, 20:25].all()
    rgb[:38] = 0
    output, report = improve_visibility(rgb)
    assert report["state"] == "low_light" and report["limited_view"]
    assert not report["applied"] and not surface_masks(rgb, segmentation)["rug"].any()
    np.testing.assert_array_equal(output, rgb)


def test_denoising_observed_flat_region_without_moving_an_edge():
    rgb = _frame()
    rgb[:, :32] = 25
    rgb[:, 32:] = 70
    noise = np.random.default_rng(42).integers(-3, 4, rgb.shape)
    rgb = (rgb + noise).astype(np.uint8)
    output, report = improve_visibility(rgb)
    assert report["applied"]
    gray = cv2.cvtColor(output, cv2.COLOR_RGB2GRAY)
    assert gray[:, :27].std() < cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)[:, :27].std()
    assert gray[:, :32].max() < gray[:, 32:].min()
    assert (np.diff(gray.astype(int), axis=1).argmax(axis=1) == 31).all()


@pytest.mark.parametrize(
    "invalid",
    [None, np.zeros((2, 2)), np.zeros((20, 20, 3)), np.empty((0, 5, 3), np.uint8)],
)
def test_invalid_inputs_use_existing_validation(invalid):
    with pytest.raises(ValueError, match="HWC RGB"):
        improve_visibility(invalid)
