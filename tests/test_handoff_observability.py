import cv2
import numpy as np
import pytest

from test_handoff_geometry import bbox, pattern, target
from venom_module_vision.handoff_observability import (
    enroll_observability,
    observability_candidates,
)


@pytest.fixture
def enrolled():
    rgb = pattern(11)
    enrollment = enroll_observability(label="target", rgb=rgb, bbox=bbox(rgb))
    assert enrollment.reference is not None
    return rgb, enrollment


def test_whole_region_support_and_exact_copy(enrolled):
    rgb, enrollment = enrolled
    support = enrollment.support
    assert (support.native_width, support.native_height) == (200, 160)
    assert (support.described_width, support.described_height) == (200, 160)
    assert support.luminance_std >= 12
    assert 4 / 255 <= support.edge_density <= 1
    assert support.keypoints >= support.distinct_locations >= 10
    assert 0.18 <= support.feature_spread <= 1
    assert support.observable
    assert not enrollment.reference.features.points.flags.writeable
    assert not enrollment.reference.features.descriptors.flags.writeable
    candidate = target(bbox(rgb))
    selected = observability_candidates(rgb, [candidate], enrollment)
    assert selected.status == "matched", selected
    assert selected.candidate is candidate
    assert selected.supports == (support,)
    assert selected.matches[0].inliers >= 10
    assert selected.matches[0].reference_coverage >= 0.18


def test_perspective_and_luminance_change(enrolled):
    rgb, enrollment = enrolled
    matrix = cv2.getPerspectiveTransform(
        np.float32([[0, 0], [199, 0], [199, 159], [0, 159]]),
        np.float32([[22, 31], [219, 14], [196, 184], [56, 144]]),
    )
    warped = cv2.warpPerspective(rgb, matrix, (250, 220), borderValue=(125, 125, 125))
    lit = np.clip(warped.astype(float) * 0.83 + 25, 0, 255).astype(np.uint8)
    selected = observability_candidates(lit, [target(bbox(lit))], enrollment)
    assert selected.status == "matched", selected
    assert selected.supports[0].observable
    assert selected.matches[0].inliers >= 10


def test_blank_reference_reports_native_quality(enrolled):
    rgb, _ = enrolled
    flat = np.full_like(rgb, 127)
    invalid = enroll_observability(label="target", rgb=flat, bbox=bbox(flat))
    assert invalid.reference is None
    assert not invalid.support.observable
    assert invalid.support.reason == "weak_texture"
    assert invalid.support.luminance_std == 0
    assert invalid.support.edge_density == 0
    selected = observability_candidates(rgb, [target(bbox(rgb))], invalid)
    assert selected.reason == "reference_unavailable"
    assert selected.matches[0].reason == "reference_unavailable"
    assert selected.supports[0].observable


def test_small_region_remains_unobservable_without_interpolation(enrolled, monkeypatch):
    rgb, enrollment = enrolled
    small = rgb[:47, :47]

    def unexpected_resize(*_args, **_kwargs):
        pytest.fail("small crop reached interpolation")

    monkeypatch.setattr(cv2, "resize", unexpected_resize)
    tiny = enroll_observability(label="target", rgb=small, bbox=bbox(small))
    assert tiny.reference is None
    assert tiny.support.reason == "native_region_too_small"
    assert (tiny.support.native_width, tiny.support.native_height) == (47, 47)
    assert tiny.support.keypoints is None
    selected = observability_candidates(small, [target(bbox(small))], enrollment)
    assert selected.reason == "no_supported_candidate"
    assert selected.matches[0].reason == "native_region_too_small"


def test_repeated_texture_refuses_geometry(enrolled):
    rgb, enrollment = enrolled
    twin = np.hstack((rgb, rgb))
    selected = observability_candidates(twin, [target(bbox(twin))], enrollment)
    assert selected.status == "abstain"
    blurred_twin = np.hstack((rgb, cv2.GaussianBlur(rgb, (5, 5), 0)))
    selected = observability_candidates(
        blurred_twin, [target(bbox(blurred_twin))], enrollment
    )
    assert selected.status == "abstain"
    assert selected.matches[0].reason == "ambiguous_feature_location"


def test_competing_candidates_are_not_resolved_by_observability(enrolled):
    rgb, enrollment = enrolled
    h, w = rgb.shape[:2]
    twin = np.hstack((rgb, rgb))
    candidates = [target((0, 0, w, h)), target((w, 0, 2 * w, h))]
    selected = observability_candidates(twin, candidates, enrollment)
    assert selected.reason == "ambiguous_candidates"
    assert all(match.status == "matched" for match in selected.matches)
    assert selected.candidate is None
    blank = np.hstack((rgb, np.full_like(rgb, 127)))
    selected = observability_candidates(blank, candidates, enrollment)
    assert selected.reason == "uncertain_competitor"
    assert selected.supports[1].reason == "weak_texture"
    assert selected.candidate is None


def test_unrelated_detection_does_not_match_and_other_class_is_ignored(enrolled):
    rgb, enrollment = enrolled
    unrelated = pattern(31)
    selected = observability_candidates(
        unrelated, [target(bbox(unrelated))], enrollment
    )
    assert selected.status == "abstain"
    candidate = target(bbox(rgb))
    selected = observability_candidates(
        rgb, [{"label": "other"}, candidate], enrollment
    )
    assert selected.candidate is candidate
    assert len(selected.supports) == 1
    empty = observability_candidates(rgb, [], enrollment)
    assert empty.status == "abstain"
    assert not empty.matches
    assert not empty.supports


@pytest.mark.parametrize("rectangle", [None, (0, 0, 300, 160), (0.0, 0, 100, 100)])
def test_invalid_or_missing_crop(enrolled, rectangle):
    rgb, enrollment = enrolled
    invalid = enroll_observability(label="target", rgb=rgb, bbox=rectangle)
    assert invalid.reference is None
    assert invalid.support.reason == "invalid_candidate"
    candidate = {"label": "target"}
    if rectangle is not None:
        candidate["bbox"] = rectangle
    selected = observability_candidates(rgb, [candidate], enrollment)
    assert selected.matches[0].reason == "invalid_candidate"
    assert selected.supports[0].native_width is None


@pytest.mark.parametrize(
    "shape,reason",
    [
        ((48, 26000, 3), "candidate_shape_unsupported"),
        ((2000, 2000, 3), "input_work_limit"),
    ],
)
def test_region_limits_before_colour_conversion(enrolled, monkeypatch, shape, reason):
    _, enrollment = enrolled
    rgb = np.broadcast_to(np.uint8(127), shape)

    def unexpected_conversion(*_args, **_kwargs):
        pytest.fail("unbounded input reached the colour conversion")

    monkeypatch.setattr(cv2, "cvtColor", unexpected_conversion)
    selected = observability_candidates(rgb, [target(bbox(rgb))], enrollment)
    assert selected.matches[0].reason == reason
    assert selected.supports[0].native_width == shape[1]
    assert selected.supports[0].native_height == shape[0]


def test_detection_limit(enrolled):
    rgb, enrollment = enrolled
    with pytest.raises(ValueError, match="too many detector objects"):
        observability_candidates(rgb, [target(bbox(rgb))] * 65, enrollment)


def test_large_region_is_described_at_bounded_resolution():
    rgb = cv2.resize(pattern(11), (800, 640))
    enrollment = enroll_observability(label="target", rgb=rgb, bbox=bbox(rgb))
    assert enrollment.reference is not None
    assert enrollment.support.native_width == 800
    assert enrollment.support.described_width == 512
    assert enrollment.support.described_height == 410


def test_concentrated_features_report_spread():
    rgb = np.full((180, 180, 3), 200, np.uint8)
    rgb[:70, :70] = cv2.resize(pattern(11), (70, 70), interpolation=cv2.INTER_AREA)
    enrollment = enroll_observability(label="target", rgb=rgb, bbox=bbox(rgb))
    assert enrollment.reference is None
    assert enrollment.support.reason == "insufficient_feature_spread"
    assert enrollment.support.distinct_locations >= 10
    assert enrollment.support.feature_spread < 0.18


def checkerboard(cell):
    gray = np.repeat(
        np.repeat(np.indices((16, 16)).sum(0) % 2 * 255, cell, 0), cell, 1
    ).astype(np.uint8)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


def test_texture_without_sift_features_reports_count():
    rgb = checkerboard(4)
    enrollment = enroll_observability(label="target", rgb=rgb, bbox=bbox(rgb))
    assert enrollment.reference is None
    assert enrollment.support.reason == "insufficient_features"
    assert enrollment.support.luminance_std > 12
    assert enrollment.support.edge_density > 4 / 255
    assert enrollment.support.keypoints < 10


def test_repeated_keypoint_ties_above_budget_are_refused():
    rgb = checkerboard(8)
    enrollment = enroll_observability(label="target", rgb=rgb, bbox=bbox(rgb))
    assert enrollment.reference is None
    assert enrollment.support.reason == "feature_work_limit"
    assert enrollment.support.keypoints > 640


def test_duplicate_orientations_are_not_distinct_locations(monkeypatch):
    class CoincidentSift:
        def detectAndCompute(self, _gray, _mask):
            keypoints = [cv2.KeyPoint(20.0, 20.0, 2.0) for _ in range(12)]
            return keypoints, np.zeros((12, 128), np.float32)

    monkeypatch.setattr(cv2, "SIFT_create", lambda **_kwargs: CoincidentSift())
    rgb = pattern(11)
    enrollment = enroll_observability(label="target", rgb=rgb, bbox=bbox(rgb))
    assert enrollment.reference is None
    assert enrollment.support.reason == "insufficient_distinct_locations"
    assert enrollment.support.keypoints == 12
    assert enrollment.support.distinct_locations == 1
