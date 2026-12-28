import cv2
import numpy as np
import pytest

from venom_module_vision.handoff_features import Reference
from venom_module_vision.handoff_normalized import (
    enroll_normalized,
    normalized_candidate_features,
)


@pytest.fixture
def sample():
    rgb = np.full((100, 160, 3), (40, 100, 130), dtype=np.uint8)
    rng = np.random.default_rng(42)
    texture = rng.integers(30, 180, size=(60, 60), dtype=np.uint8)
    rgb[20:80, 10:70] = cv2.cvtColor(texture, cv2.COLOR_GRAY2RGB)
    bbox = (10, 20, 70, 80)
    patch = (10, 10, 50, 50)
    reference = enroll_normalized(
        label="target", rgb=rgb, bbox=bbox, distinguishing_bbox=patch
    )
    return rgb, bbox, patch, reference


def test_enrollment_matches_fixed_crop_local_luminance_transform(sample):
    rgb, bbox, patch, reference = sample
    before = rgb.copy()
    x, y, right, bottom = bbox
    crop = rgb[y:bottom, x:right]
    lab = cv2.cvtColor(crop, cv2.COLOR_RGB2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(
        lab[:, :, 0]
    )
    transformed = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    expected = Reference.enroll(
        label="target",
        rgb=transformed,
        bbox=(0, 0, 60, 60),
        distinguishing_bbox=patch,
    )
    np.testing.assert_array_equal(reference.histogram, expected.histogram)
    np.testing.assert_array_equal(reference.patch, expected.patch)
    np.testing.assert_array_equal(rgb, before)
    assert not reference.histogram.flags.writeable
    assert not reference.patch.flags.writeable


def test_exact_candidate_retains_original_detection(sample):
    rgb, bbox, _, reference = sample
    target = {"label": "target", "bbox": bbox, "track_id": "local"}
    candidate, features = normalized_candidate_features(
        rgb, [{"label": "other", "bbox": (0, 0, 1, 1)}, target], reference
    )
    assert candidate is target
    assert features == pytest.approx(
        {
            "appearance_match": 1.0,
            "distinguishing_match": 1.0,
            "candidate_count": 1.0,
            "competitor_match": 0.0,
            "continuity": 0.0,
        }
    )


def test_competing_crops_preserve_v05_ambiguity_evidence(sample):
    rgb, bbox, _, reference = sample
    rgb[20:80, 90:150] = rgb[20:80, 10:70]
    target = {"label": "target", "bbox": bbox}
    twin = {"label": "target", "bbox": (90, 20, 150, 80)}
    candidate, features = normalized_candidate_features(rgb, [target, twin], reference)
    assert candidate is target
    assert features["candidate_count"] == 2.0
    assert features["competitor_match"] == pytest.approx(1.0)


@pytest.mark.parametrize(
    "invalid_bbox", [(0, 0, 5, 5), (0, 0, 161, 60), (0, 0, 50.5, 60), None]
)
def test_invalid_target_competitor_refuses_entire_frame(sample, invalid_bbox):
    rgb, bbox, _, reference = sample
    target = {"label": "target", "bbox": bbox}
    competitor = {"label": "target", "bbox": invalid_bbox}
    assert normalized_candidate_features(rgb, [target, competitor], reference) == (
        None,
        {},
    )


def test_invalid_image_and_enrollment_refuse(sample):
    rgb, bbox, patch, reference = sample
    target = {"label": "target", "bbox": bbox}
    assert normalized_candidate_features(rgb.astype(float), [target], reference) == (
        None,
        {},
    )
    assert normalized_candidate_features(rgb, [], reference) == (None, {})
    with pytest.raises(ValueError, match="invalid candidate rectangle"):
        enroll_normalized(
            label="target", rgb=rgb, bbox=bbox, distinguishing_bbox=(0, 0, 61, 60)
        )
    with pytest.raises(ValueError, match="lacks texture"):
        enroll_normalized(
            label="target",
            rgb=np.full_like(rgb, 128),
            bbox=bbox,
            distinguishing_bbox=patch,
        )


def test_detector_object_limit_is_unchanged(sample):
    rgb, bbox, _, reference = sample
    with pytest.raises(ValueError, match="too many detector objects"):
        normalized_candidate_features(
            rgb, [{"label": "target", "bbox": bbox}] * 65, reference
        )


def test_oversized_target_competitor_refuses_entire_frame(sample):
    rgb, bbox, patch, reference = sample
    large = np.zeros((1081, 1920, 3), dtype=np.uint8)
    large[: rgb.shape[0], : rgb.shape[1]] = rgb
    oversized = (0, 0, 1920, 1081)
    target = {"label": "target", "bbox": bbox}
    competitor = {"label": "target", "bbox": oversized}
    assert normalized_candidate_features(large, [target, competitor], reference) == (
        None,
        {},
    )
    with pytest.raises(ValueError, match="input_work_limit"):
        enroll_normalized(
            label="target", rgb=large, bbox=oversized, distinguishing_bbox=patch
        )
