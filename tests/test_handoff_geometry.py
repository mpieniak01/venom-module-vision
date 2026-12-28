import cv2
import numpy as np
import pytest

from venom_module_vision.handoff_geometry import (
    GeometryReference,
    geometry_candidates,
    match_geometry,
)


def pattern(seed):
    rng = np.random.default_rng(seed)
    gray = np.full((160, 200), 208, dtype=np.uint8)
    for _ in range(75):
        x, y = map(int, rng.integers([5, 5], [195, 155]))
        value = int(rng.integers(10, 160))
        radius = int(rng.integers(3, 10))
        cv2.circle(gray, (x, y), radius, value, -1)
        if rng.random() < 0.6:
            end = (min(199, x + radius * 2), min(159, y + radius))
            cv2.line(gray, (x, y), end, 245, 2)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


def bbox(rgb):
    return 0, 0, rgb.shape[1], rgb.shape[0]


@pytest.fixture
def enrolled():
    rgb = pattern(11)
    reference = GeometryReference.enroll(
        label="target", rgb=rgb, bbox=bbox(rgb), distinguishing_bbox=bbox(rgb)
    )
    return rgb, reference


def test_reference_is_read_only_and_rejects_flat_patch(enrolled):
    _, reference = enrolled
    assert not reference.features.points.flags.writeable
    assert not reference.features.descriptors.flags.writeable
    flat = np.full((100, 100, 3), 127, np.uint8)
    with pytest.raises(ValueError, match="weak_texture"):
        GeometryReference.enroll(
            label="target", rgb=flat, bbox=bbox(flat), distinguishing_bbox=bbox(flat)
        )


@pytest.mark.parametrize("factor", [0.65, 1.6])
def test_scale_shift_and_illumination(enrolled, factor):
    rgb, reference = enrolled
    resized = cv2.resize(rgb, None, fx=factor, fy=factor)
    lit = np.clip(resized.astype(float) * 0.67 + 31, 0, 255).astype(np.uint8)
    result = match_geometry(reference, lit, bbox(lit))
    assert result.status == "matched", result
    assert result.inliers >= 10
    assert result.reference_coverage >= 0.18
    assert result.projected_coverage >= 0.13
    assert result.median_error_px is not None
    assert result.inverse_median_error_px is not None
    assert 0 < result.score <= 1


def test_perspective_in_larger_candidate(enrolled):
    rgb, reference = enrolled
    matrix = cv2.getPerspectiveTransform(
        np.float32([[0, 0], [199, 0], [199, 159], [0, 159]]),
        np.float32([[22, 31], [219, 14], [196, 184], [56, 144]]),
    )
    warped = cv2.warpPerspective(rgb, matrix, (250, 220), borderValue=(125, 125, 125))
    result = match_geometry(reference, warped, bbox(warped))
    assert result.status == "matched", result
    assert result.inliers >= 10
    assert result.median_error_px is not None
    assert result.candidate_coverage < result.reference_coverage


def test_similar_colours_and_texture_are_not_identity(enrolled):
    _, reference = enrolled
    unrelated = pattern(31)
    result = match_geometry(reference, unrelated, bbox(unrelated))
    assert result.status == "abstain"


def test_mirrored_patch_does_not_confirm(enrolled):
    rgb, reference = enrolled
    flipped = cv2.flip(rgb, 1)
    assert match_geometry(reference, flipped, bbox(flipped)).status == "abstain"


def test_conservative_refusals(enrolled):
    rgb, reference = enrolled
    flat = np.full(rgb.shape, 127, np.uint8)
    assert match_geometry(reference, flat, bbox(flat)).reason == "weak_texture"
    assert match_geometry(reference, rgb, (0, 0, 10, 10)).reason == "invalid_candidate"
    assert (
        match_geometry(reference, rgb, (0, 0, 201, 160)).reason == "invalid_candidate"
    )


def target(rectangle):
    return {"label": "target", "bbox": rectangle}


def test_competing_candidates_and_invalid_candidate_are_ambiguous(enrolled):
    rgb, reference = enrolled
    h, w = rgb.shape[:2]
    twin = np.hstack((rgb, rgb))
    left = target((0, 0, w, h))
    right = target((w, 0, 2 * w, h))
    result = geometry_candidates(twin, [left, right], reference)
    assert result.status == "abstain"
    assert result.reason == "ambiguous_candidates"
    assert all(match.status == "matched" for match in result.matches)

    flat = np.hstack((rgb, np.full_like(rgb, 128)))
    result = geometry_candidates(flat, [left, right], reference)
    assert result.status == "abstain"
    assert result.reason == "uncertain_competitor"
    assert result.candidate is None


def test_duplicate_patch_within_one_detection_refuses(enrolled):
    rgb, reference = enrolled
    twin = np.hstack((rgb, rgb))
    result = match_geometry(reference, twin, bbox(twin))
    assert result.status == "abstain"


def test_alternative_location_blocks_even_a_strong_primary_match(enrolled):
    rgb, reference = enrolled
    twin = np.hstack((rgb, cv2.GaussianBlur(rgb, (5, 5), 0)))
    result = match_geometry(reference, twin, bbox(twin))
    assert result.inliers >= 10
    assert result.score >= 0.65
    assert (result.status, result.reason) == ("abstain", "ambiguous_feature_location")


def test_invalid_image_type_is_not_candidate_evidence(enrolled):
    rgb, reference = enrolled
    assert (
        match_geometry(reference, rgb.astype(float), bbox(rgb)).reason
        == "invalid_candidate"
    )
    assert (
        match_geometry(reference, rgb[:, :, 0], bbox(rgb)).reason == "invalid_candidate"
    )
    assert (
        match_geometry(reference, rgb, (0.0, 0, 100, 100)).reason == "invalid_candidate"
    )


@pytest.mark.parametrize(
    "shape,reason",
    [
        ((24, 26000, 3), "candidate_shape_unsupported"),
        ((2000, 2000, 3), "input_work_limit"),
    ],
)
def test_pre_description_bounds(enrolled, monkeypatch, shape, reason):
    _, reference = enrolled
    rgb = np.broadcast_to(np.uint8(127), shape)

    def unexpected_conversion(*_args, **_kwargs):
        pytest.fail("unbounded input reached the colour conversion")

    monkeypatch.setattr(cv2, "cvtColor", unexpected_conversion)
    result = match_geometry(reference, rgb, bbox(rgb))
    assert (result.status, result.reason) == ("abstain", reason)
    assert result.projected_coverage is None
    assert result.inverse_median_error_px is None


def test_single_candidate_selection(enrolled):
    rgb, reference = enrolled
    right = target(bbox(rgb))
    result = geometry_candidates(
        rgb, [{"label": "other", "bbox": (0, 0, 1, 1)}, right], reference
    )
    assert result.status == "matched"
    assert result.candidate is right
    assert len(result.matches) == 1
    empty = geometry_candidates(rgb, [], reference)
    assert empty.status == "abstain"
    assert not empty.matches
