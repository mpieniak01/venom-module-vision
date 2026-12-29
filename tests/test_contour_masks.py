import cv2
import numpy as np
import pytest
from test_handoff_geometry import bbox

from venom_module_vision import contour_masks as v19
from venom_module_vision.adaptive_masks import AdaptiveMask, estimate_adaptive_mask
from venom_module_vision.instance_masks import _mask_iou


def concave_scene(side=240, kind="foreground"):
    y, x = np.indices((side, side))
    xx, yy = 239 * x / (side - 1), 239 * y / (side - 1)
    rgb = np.stack(
        (30 + 180 * xx / 239, 50 + 140 * yy / 239, 50 + 100 * (xx + yy) / 478),
        axis=2,
    )
    variation = np.sin(yy / 38) * 40 + np.sin(xx / 47) * 30
    rgb = np.clip(rgb + variation[:, :, None], 0, 255).astype(np.uint8)
    truth = np.zeros((side, side), np.uint8)
    if kind == "foreground":
        polygon = np.asarray(
            [
                [45, 45],
                [180, 50],
                [195, 105],
                [120, 105],
                [120, 188],
                [52, 180],
                [36, 116],
            ],
            dtype=np.float64,
        )
        cv2.fillPoly(truth, [np.rint(polygon * side / 240).astype(np.int32)], 1)
        textured = np.stack(
            (230 - 150 * xx / 239, 25 + 150 * yy / 239, 210 - 110 * yy / 239), axis=2
        ).astype(np.uint8)
        rgb[truth != 0] = textured[truth != 0]
    elif kind == "open":
        cv2.circle(truth, (side // 10, side // 2), side // 4, 1, -1)
    elif kind == "two":
        for center_x in (side // 4, 3 * side // 4):
            cv2.circle(truth, (center_x, side // 2), side // 5, 1, -1)
    if kind in ("open", "two"):
        rgb[truth != 0] = (240, 15, 50)
    return rgb, truth


def test_recover_concave_heterogeneous_region_after_unavailable_v18(monkeypatch):
    image, truth = concave_scene()
    baseline = estimate_adaptive_mask(image, bbox(image))
    assert (
        baseline.status == "unavailable"
        and baseline.reason == "spatial_region_unavailable"
    )

    def no_grabcut(*_args, **_kwargs):
        pytest.fail("the bounded contour stage must not use GrabCut")

    monkeypatch.setattr(cv2, "grabCut", no_grabcut)
    result = v19.estimate_contour_mask(image, bbox(image), adaptive_result=baseline)
    repeated = v19.estimate_contour_mask(image, bbox(image))
    assert result.status == "estimated"
    assert result.strategy == "stable_contour"
    assert result.reason == "stable_closed_contour"
    assert result.contour_attempted and result.contour_work_pixels == 240**2
    assert result.contour_stability >= v19.MIN_CONTOUR_AGREEMENT
    assert result.fallback_attempted == baseline.fallback_attempted
    assert result.fallback_work_pixels == baseline.fallback_work_pixels
    assert result.adaptive_attempted == baseline.adaptive_attempted
    assert result.adaptive_work_pixels == baseline.adaptive_work_pixels
    assert _mask_iou(result.mask, truth) >= 0.95
    assert result.mask[160, 170] == 0  # Concavity remains background.
    assert np.array_equal(result.mask, repeated.mask)
    assert not result.mask.flags.writeable


@pytest.mark.parametrize("kind", ["empty", "open", "two"])
def test_no_stable_unique_contour(kind):
    image, _ = concave_scene(kind=kind)
    mask, reason, agreement = v19._recover_contour(image)
    assert mask is None and agreement is None
    assert reason == (
        "multiple_contour_candidates" if kind == "two" else "closed_contour_unavailable"
    )
    # Start with a qualifying unavailable ROI to exercise the V19 decision
    # independently of the earlier V18 ambiguity detector.
    missing = AdaptiveMask(reason="spatial_region_unavailable")
    result = v19.estimate_contour_mask(image, bbox(image), adaptive_result=missing)
    assert result.contour_attempted and result.mask is None
    assert result.status == ("ambiguous" if kind == "two" else "unavailable")


def test_conflicting_perturbations_stay_ambiguous(monkeypatch):
    image, truth = concave_scene()
    shifted = np.roll(truth, 70, axis=1)
    responses = iter(
        ((truth, "single_closed_contour"), (shifted, "single_closed_contour"))
    )
    monkeypatch.setattr(v19, "_single_contour", lambda *_args: next(responses))
    result = v19.estimate_contour_mask(
        image,
        bbox(image),
        adaptive_result=AdaptiveMask(reason="spatial_region_unavailable"),
    )
    assert result.status == "ambiguous"
    assert result.reason == "contour_threshold_disagreement"
    assert result.contour_stability == _mask_iou(truth, shifted)
    assert result.mask is None


@pytest.mark.parametrize("state", ["estimated", "ambiguous", "unavailable"])
def test_preserve_previous_acceptance_ambiguity_and_ineligible_input(
    state, monkeypatch
):
    image, truth = concave_scene()
    truth.setflags(write=False)
    baseline = AdaptiveMask(
        mask=truth if state == "estimated" else None,
        status=state,
        reason="stable_spatial_color" if state == "estimated" else "invalid_input",
        strategy="spatial_color" if state == "estimated" else "none",
        fallback_attempted=True,
        fallback_work_pixels=240**2,
        adaptive_attempted=True,
        adaptive_work_pixels=240**2,
    )

    def unexpected(_work):
        pytest.fail("ineligible V18 result cannot be replaced")

    monkeypatch.setattr(v19, "_recover_contour", unexpected)
    retained = v19.estimate_contour_mask(image, bbox(image), adaptive_result=baseline)
    assert retained.mask is baseline.mask
    assert retained.status == baseline.status
    assert retained.reason == baseline.reason
    assert retained.strategy == baseline.strategy
    assert retained.fallback_work_pixels == baseline.fallback_work_pixels
    assert retained.adaptive_work_pixels == baseline.adaptive_work_pixels
    assert not retained.contour_attempted
    assert retained.contour_work_pixels == 0
    assert retained.contour_stability is None


def test_work_limit_and_failed_attempt_accounting(monkeypatch):
    image, truth = concave_scene(720)
    missing = AdaptiveMask(reason="spatial_region_unavailable")
    recovered = v19.estimate_contour_mask(image, bbox(image), adaptive_result=missing)
    assert recovered.contour_attempted and recovered.contour_work_pixels == 384**2
    assert (
        recovered.mask.shape == truth.shape and _mask_iou(recovered.mask, truth) >= 0.95
    )

    def fail(_work):
        raise cv2.error("injected")

    monkeypatch.setattr(v19, "_recover_contour", fail)
    failed = v19.estimate_contour_mask(image, bbox(image), adaptive_result=missing)
    assert failed.contour_attempted and failed.contour_work_pixels == 384**2
    assert failed.reason == "contour_failed" and failed.mask is None
    narrow = np.zeros((32, 900, 3), np.uint8)
    native_large = np.zeros((1024, 1024, 3), np.uint8)
    for invalid in (narrow, native_large):
        skipped = v19.estimate_contour_mask(
            invalid, bbox(invalid), adaptive_result=missing
        )
        assert not skipped.contour_attempted and skipped.contour_work_pixels == 0


@pytest.mark.parametrize(("side", "attempted"), [(40, False), (47, False), (48, True)])
def test_frozen_contour_native_short_side_limit(side, attempted):
    image = np.zeros((side, side, 3), np.uint8)
    result = v19.estimate_contour_mask(
        image,
        bbox(image),
        adaptive_result=AdaptiveMask(reason="spatial_region_unavailable"),
    )
    assert result.contour_attempted is attempted
    assert result.contour_work_pixels == (side**2 if attempted else 0)
    assert result.status == "unavailable"


def test_identical_and_rotated_scaled_silhouette_are_consistent():
    _, truth = concave_scene(180)
    first = v19.compare_mask_stability(truth, truth)
    assert first == v19.MaskStability("consistent", 1.0)
    rotated = np.rot90(truth).copy()
    scaled = cv2.resize(rotated, (240, 240), interpolation=cv2.INTER_NEAREST)
    second = v19.compare_mask_stability(truth, scaled)
    assert second.status == "consistent" and second.score >= 0.90
    assert second == v19.compare_mask_stability(scaled, truth)


def test_frozen_rotation_grid_can_reject_thin_off_grid_silhouette():
    stripe = np.zeros((48, 220), np.uint8)
    cv2.rectangle(stripe, (20, 18), (199, 29), 1, -1)
    rotation = cv2.getRotationMatrix2D((109.5, 23.5), 7.5, 1.0)
    rotated = cv2.warpAffine(stripe, rotation, (220, 48), flags=cv2.INTER_NEAREST)
    assert v19.compare_mask_stability(stripe, stripe).score == 1.0
    assert v19.compare_mask_stability(rotated, rotated).score == 1.0
    comparison = v19.compare_mask_stability(stripe, rotated)
    assert comparison.status == "inconsistent"
    assert comparison.score < v19.MIN_SILHOUETTE_AGREEMENT
    assert comparison == v19.compare_mask_stability(rotated, stripe)


def test_disparate_silhouettes_are_inconsistent():
    _, truth = concave_scene()
    stripe = np.zeros_like(truth)
    cv2.rectangle(stripe, (25, 100), (210, 135), 1, -1)
    result = v19.compare_mask_stability(truth, stripe)
    assert result.status == "inconsistent"
    assert 0.0 <= result.score < v19.MIN_SILHOUETTE_AGREEMENT


@pytest.mark.parametrize(
    "invalid",
    [
        "missing",
        "nonbinary",
        "nan",
        "infinite",
        "integer",
        "clipped",
        "tiny",
        "two",
        "oversized",
    ],
)
def test_unavailable_silhouette(invalid):
    _, truth = concave_scene()
    if invalid == "missing":
        other = None
    elif invalid == "oversized":
        other = np.zeros((1024, 1024), np.uint8)
    elif invalid in ("nan", "infinite", "integer"):
        other = truth.astype(float if invalid != "integer" else np.int32)
        if invalid in ("nan", "infinite"):
            other[2, 2] = np.nan if invalid == "nan" else np.inf
    else:
        other = truth.copy()
        if invalid == "nonbinary":
            other[2, 2] = 9
        elif invalid == "clipped":
            other[0, 100] = 1
        elif invalid == "tiny":
            other = np.zeros((12, 12), np.uint8)
        else:
            _, other = concave_scene(kind="two")
    assert v19.compare_mask_stability(truth, other) == v19.MaskStability()


def test_invalid_crop_after_trusted_unavailable_receipt():
    image, _ = concave_scene()
    missing = AdaptiveMask(reason="spatial_region_unavailable")
    result = v19.estimate_contour_mask(
        image, (-1, 0, 220, 220), adaptive_result=missing
    )
    assert result.reason == "contour_failed"
    assert not result.contour_attempted and result.contour_work_pixels == 0


def test_too_many_contours_abstain(monkeypatch):
    image, _ = concave_scene()
    monkeypatch.setattr(
        v19, "_interior_contours", lambda _closed: [None] * (v19.MAX_CONTOURS + 1)
    )
    mask, reason = v19._single_contour(image, v19.CONTOUR_THRESHOLDS[0])
    assert mask is None and reason == "multiple_contour_candidates"
