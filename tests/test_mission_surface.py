"""Separate offline surface evidence without loading weights or devices."""

import numpy as np
import pytest

from venom_module_vision import inference
from venom_module_vision.mission_floor import assess_floor
from venom_module_vision.mission_surface import surface_masks


@pytest.fixture
def rgb():
    gradient = np.tile(np.arange(32, 128, dtype=np.uint8), (64, 1))
    return np.repeat(gradient[:, :, None], 3, axis=2)


@pytest.fixture
def segmentation():
    classes = np.full((8, 8), 3, np.uint8)
    classes[:, 4:] = 28
    return (
        classes,
        np.ones(classes.shape, np.float32),
        {3: "floor", 28: "rug", 2: "wall"},
    )


def test_disjoint_masks_use_original_dimensions_and_exclude_edges(rgb, segmentation):
    labels = segmentation[2].copy()
    masks = surface_masks(rgb, segmentation)
    assert set(masks) == {"floor", "rug"}
    for surface, left in (("floor", 12), ("rug", 60)):
        expected = np.zeros(rgb.shape[:2], dtype=bool)
        expected[8:56, left : left + 24] = True
        assert masks[surface].dtype == np.bool_
        np.testing.assert_array_equal(masks[surface], expected)
    assert not (masks["rug"] & masks["floor"]).any()
    assert masks["floor"].mean() == assess_floor(rgb, segmentation).candidate_fraction
    assert segmentation[2] == labels


def test_rejects_weak_and_other_class_neighbours(rgb, segmentation):
    classes, scores, _ = segmentation
    scores[:, 1] = 0.79
    classes[:, 6] = 2
    assert all(not mask.any() for mask in surface_masks(rgb, segmentation).values())


def test_clipped_regions_excluded_from_both_surfaces(rgb, segmentation):
    rgb[24:27] = 0
    rgb[27:30] = 255
    for mask in surface_masks(rgb, segmentation).values():
        assert not mask[24:30].any()
        assert mask[:24].any()


@pytest.mark.parametrize("value", [0, 100, 255])
def test_bad_exposure_vetoes_both_classes(rgb, segmentation, value):
    rgb.fill(value)
    assert all(not mask.any() for mask in surface_masks(rgb, segmentation).values())


@pytest.mark.parametrize("label", ["wall", "floor"])
def test_missing_or_ambiguous_taxonomy(rgb, segmentation, label):
    segmentation[2][28] = label
    with pytest.raises(ValueError, match="missing_or_ambiguous"):
        surface_masks(rgb, segmentation)


def test_invalid_scores_are_rejected(rgb, segmentation):
    segmentation[1][0, 0] = np.nan
    with pytest.raises(ValueError, match="invalid_floor_segmentation"):
        surface_masks(rgb, segmentation)


def test_single_local_prediction_for_both_classes(rgb, segmentation, monkeypatch):
    calls = []

    def predict(image, key, size, device):
        calls.append((key, size, device))
        return segmentation

    monkeypatch.setattr(inference, "_available", lambda key: True)
    monkeypatch.setattr(inference, "_predict", predict)
    masks = surface_masks(rgb)
    assert all(mask.any() for mask in masks.values())
    assert calls == [("segformer", (512, 512), "cpu")]


def test_no_download_when_weights_are_missing(rgb, monkeypatch):
    monkeypatch.setattr(inference, "_available", lambda key: False)
    with pytest.raises(ValueError, match="local_segformer_unavailable"):
        surface_masks(rgb)
