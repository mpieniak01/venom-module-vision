from dataclasses import replace

import cv2
import numpy as np
import pytest
from test_foreground_search import mount
from test_handoff_geometry import bbox, pattern

from venom_module_vision import adaptive_masks as v18
from venom_module_vision.budgeted_handoff import estimate_budgeted_mask
from venom_module_vision.instance_masks import (
    _boundary_candidates,
    _mask_iou,
    estimate_instance_mask,
)


def gradient(side):
    y, x = np.indices((side, side))
    return np.stack(
        (
            30 + 180 * x / (side - 1),
            50 + 120 * y / (side - 1),
            30 + 100 * (y + x) / (2 * side - 2),
        ),
        axis=2,
    ).astype(np.uint8)


def spatial_example(kind, side=360):
    rgb = gradient(side)
    truth = np.zeros(rgb.shape[:2], np.uint8)

    if kind == "open":
        cv2.ellipse(
            truth, (side // 18, side // 2), (side // 3, side // 4), 30, 0, 360, 1, -1
        )
    elif kind == "two":
        for x in (100, 260):
            cv2.circle(truth, (x, 180), 64, 1, -1)
    elif kind == "polygon":
        polygon = np.asarray(
            [[100, 100], [230, 70], [300, 150], [250, 270], [100, 280], [60, 180]],
            np.int32,
        )
        cv2.fillPoly(truth, [polygon], 1)
    elif kind != "empty":
        cv2.ellipse(
            truth,
            (side // 2, side // 2),
            (side // 3, side // 4),
            30,
            0,
            360,
            1,
            -1,
        )
    if kind == "split":
        rgb[:, : side // 2] = (30, 60, 90)
        rgb[:, side // 2 :] = (180, 180, 60)
    if kind == "weak":
        rgb[truth > 0] = np.clip(rgb[truth > 0].astype(np.int16) + 5, 0, 255)
    else:
        rgb[truth > 0] = (230, 15, 160)
    return rgb, truth


@pytest.mark.parametrize("kind", ["ellipse", "polygon", "split"])
def test_spatial_model_recovers_nonuniform_closed_regions(kind, monkeypatch):
    image, truth = spatial_example(kind)
    baseline = estimate_budgeted_mask(image, bbox(image))
    assert baseline.status == "unavailable" and baseline.fallback_attempted

    def unexpected(*_args, **_kwargs):
        pytest.fail("the adaptive stage must not use GrabCut")

    monkeypatch.setattr(cv2, "grabCut", unexpected)
    first = v18.estimate_adaptive_mask(image, bbox(image))
    second = v18.estimate_adaptive_mask(image, bbox(image))
    assert first.adaptive_attempted and first.adaptive_work_pixels == 360**2
    assert first.fallback_attempted == baseline.fallback_attempted
    assert first.fallback_work_pixels == baseline.fallback_work_pixels
    assert first.status == "estimated" and first.strategy == "spatial_color"
    assert first.reason == "stable_spatial_color"
    assert _mask_iou(first.mask, truth) == 1
    assert np.array_equal(first.mask, second.mask)
    assert not first.mask.flags.writeable


@pytest.mark.parametrize("kind", ["empty", "open", "weak", "two"])
def test_spatial_model_abstains_without_unique_visible_closed_region(kind):
    image, _ = spatial_example(kind)
    previous = estimate_budgeted_mask(image, bbox(image))
    result = v18.estimate_adaptive_mask(image, bbox(image))
    assert result.mask is None
    if kind == "two":
        assert previous.status == result.status == "ambiguous"
        assert not result.adaptive_attempted
    else:
        assert result.status == "unavailable"
        assert result.adaptive_attempted


def test_expanded_geometry_recovers_development_regression():
    image, truth = mount(pattern(40001), 42001, 10, 10)
    previous = estimate_budgeted_mask(image, bbox(image))
    assert previous.mask is None
    result = v18.estimate_adaptive_mask(image, bbox(image))
    assert result.status == "estimated" and result.strategy == "expanded_boundary"
    assert result.adaptive_attempted and _mask_iou(result.mask, truth) == 1


@pytest.mark.parametrize(
    "image",
    [
        mount(pattern(11), 93, 10, 10)[0],
        mount(pattern(40001), 42001, 10, 10)[0],
        spatial_example("ellipse")[0],
        spatial_example("two")[0],
        np.full((32, 32, 3), 127, np.uint8),
    ],
)
def test_vectorized_boundary_same_as_original_expanded_search(image):
    expected, reason, _ = _boundary_candidates(image, v18.ADAPTIVE_PEAKS)
    actual, candidate_reason = v18._expanded_boundary(image)
    assert candidate_reason == (
        "expanded_closed_boundary" if expected is not None else reason
    )
    assert np.array_equal(actual, expected)


def test_preserve_v17_acceptance_ambiguity_and_ineligible_input(monkeypatch):
    image = np.full((220, 220, 3), 30, np.uint8)
    cv2.circle(image, (110, 110), 73, (190, 190, 190), -1)
    cheap = estimate_instance_mask(image, bbox(image))
    baseline = estimate_budgeted_mask(image, bbox(image), cheap)
    assert baseline.strategy == "stable_border_color"

    def unexpected(*_args, **_kwargs):
        pytest.fail("accepted, ambiguous and ineligible inputs must skip adaptive work")

    monkeypatch.setattr(v18, "_recover", unexpected)
    accepted = v18.estimate_adaptive_mask(image, bbox(image), cheap)
    assert np.array_equal(accepted.mask, baseline.mask)
    assert accepted.strategy == baseline.strategy
    assert accepted.fallback_attempted and not accepted.adaptive_attempted

    ambiguous = v18.estimate_adaptive_mask(
        image,
        bbox(image),
        replace(cheap, status="ambiguous", mask=None, reason="multiple_boundaries"),
    )
    assert ambiguous.reason == "multiple_boundaries"
    assert ambiguous.status == "ambiguous" and not ambiguous.adaptive_attempted

    invalid = v18.estimate_adaptive_mask(image, (0, 0, 31, 220))
    assert invalid.reason == "invalid_input"
    assert not invalid.adaptive_attempted and invalid.adaptive_work_pixels == 0

    rectangle = image.copy()
    rectangle[40:180, 40:180] = 190
    accepted_cheap = estimate_instance_mask(rectangle, bbox(rectangle))
    assert accepted_cheap.status == "estimated"
    retained = v18.estimate_adaptive_mask(rectangle, bbox(rectangle), accepted_cheap)
    assert retained.mask is accepted_cheap.mask
    assert not retained.fallback_attempted and not retained.adaptive_attempted


def test_work_limit_native_mask_and_failed_attempt_receipt(monkeypatch):
    image, truth = spatial_example("split", side=720)
    result = v18.estimate_adaptive_mask(image, bbox(image))
    assert result.adaptive_attempted and result.adaptive_work_pixels == 384**2
    assert result.fallback_work_pixels == 384**2
    assert result.mask.shape == truth.shape
    assert _mask_iou(result.mask, truth) >= 0.97

    def fail(_work):
        raise cv2.error("injected")

    monkeypatch.setattr(v18, "_recover", fail)
    failed = v18.estimate_adaptive_mask(image, bbox(image))
    assert failed.reason == "adaptive_failed" and failed.mask is None
    assert failed.adaptive_attempted and failed.adaptive_work_pixels == 384**2

    narrow = np.zeros((32, 900, 3), np.uint8)
    unsupported = v18.estimate_adaptive_mask(narrow, bbox(narrow))
    assert unsupported.reason == "work_shape_unsupported"
    assert not unsupported.adaptive_attempted


def test_candidate_geometry_ambiguity_prevents_spatial_retry(monkeypatch):
    image, _ = spatial_example("ellipse")
    monkeypatch.setattr(
        v18, "_expanded_boundary", lambda _: (None, "multiple_boundaries")
    )

    def unexpected(_work):
        pytest.fail("a competing expanded boundary cannot be overridden")

    monkeypatch.setattr(v18, "_spatial_color", unexpected)
    result = v18.estimate_adaptive_mask(image, bbox(image))
    assert result.status == "ambiguous" and result.reason == "multiple_boundaries"
    assert result.mask is None and result.adaptive_attempted


def test_spatial_disagreement_is_retained_as_ambiguity(monkeypatch):
    image, truth = spatial_example("ellipse")
    mask = np.roll(truth, 100, axis=1)
    outcomes = iter([(truth, "single_component"), (mask, "single_component")])
    monkeypatch.setattr(v18, "_closed_color_component", lambda *_args: next(outcomes))
    result = v18.estimate_adaptive_mask(image, bbox(image))
    assert result.status == "ambiguous"
    assert result.reason == "spatial_threshold_disagreement"
    assert result.mask is None
