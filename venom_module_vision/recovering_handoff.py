"""Offline recovery of missing instance masks and selective target/context checks."""

from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from time import perf_counter

import cv2
import numpy as np

from . import contrastive_handoff as v15
from .cross_view_calibration import _inspect_described_views
from .handoff_geometry import _crop
from .instance_masks import (
    CHEAP_SIDE,
    MAX_INSTANCE_INPUT_PIXELS,
    MIN_NATIVE_SIDE,
    InstanceMaskResult,
    MaskStatus,
    _binary,
    _boundary_contrast,
    _component,
    _mask_iou,
    _resize_crop,
    estimate_instance_mask,
)

MIN_RECOVERY_AGREEMENT = 0.72
MAX_BORDER_SPREAD = 30.0
MIN_BORDER_DIFFERENCE = 12.0
BORDER_THRESHOLD_MARGIN = 8.0
BORDER_THRESHOLD_STEP = 6.0


@dataclass(frozen=True)
class RecoveredMask:
    mask: np.ndarray | None = None
    status: MaskStatus = "unavailable"
    reason: str = "unavailable"
    strategy: str = "none"
    elapsed_ms: float = 0.0
    recovery_attempted: bool = False


@dataclass(frozen=True)
class TargetContextHandoff(v15.ContrastiveHandoff):
    context_evaluated: bool = False


def _color_component(work, distances, threshold):
    binary = (distances >= threshold).astype(np.uint8)
    # A border-colour model cannot establish the extent of an object that
    # reaches the sampled image boundary.
    if binary[0].any() or binary[-1].any() or binary[:, 0].any() or binary[:, -1].any():
        return None, "color_boundary_open"
    component, reason = _component(binary)
    if component is not None and not _boundary_contrast(work, component):
        return None, "color_boundary_unobservable"
    return component, reason


def _border_color(crop):
    """Two region thresholds plus an observed boundary support a colour region."""
    work = _resize_crop(crop, CHEAP_SIDE)
    height, width = work.shape[:2]
    band = max(2, min(height, width) // 20)
    lab = cv2.cvtColor(work, cv2.COLOR_RGB2LAB).astype(np.float32)
    border = np.concatenate(
        (
            lab[:band].reshape(-1, 3),
            lab[-band:].reshape(-1, 3),
            lab[band:-band, :band].reshape(-1, 3),
            lab[band:-band, -band:].reshape(-1, 3),
        )
    )
    center = np.median(border, axis=0)
    distances = np.linalg.norm(lab - center, axis=2)
    spread = float(np.quantile(np.linalg.norm(border - center, axis=1), 0.9))
    if spread > MAX_BORDER_SPREAD:
        return None, "color_border_heterogeneous"
    threshold = max(MIN_BORDER_DIFFERENCE, spread + BORDER_THRESHOLD_MARGIN)
    first, first_reason = _color_component(work, distances, threshold)
    second, second_reason = _color_component(
        work, distances, threshold + BORDER_THRESHOLD_STEP
    )
    if first_reason.startswith("multiple") or second_reason.startswith("multiple"):
        return None, "multiple_color_components"
    if first is None or second is None:
        return None, "color_region_unavailable"
    if _mask_iou(first, second) < MIN_RECOVERY_AGREEMENT:
        return None, "color_threshold_disagreement"
    # Both component estimates must agree on substantial native support.
    recovered, reason = _component(first & second)
    if recovered is None:
        return None, "multiple_color_components" if reason.startswith(
            "multiple"
        ) else f"color_{reason}"
    if recovered.shape != crop.shape[:2]:
        recovered = cv2.resize(
            recovered,
            (crop.shape[1], crop.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )
    return recovered, "color_region_supported"


def _recovery_result(crop, rgb, bbox, semantic_hint):
    refined = estimate_instance_mask(rgb, bbox, semantic_hint, refine=True)
    if refined.status == "ambiguous":
        return RecoveredMask(
            reason=refined.reason, status="ambiguous", recovery_attempted=True
        )
    if refined.reason in (
        "invalid_semantic_hint",
        "invalid_crop",
        "input_work_limit",
        "segmentation_failed",
    ):
        return RecoveredMask(reason=refined.reason, recovery_attempted=True)
    color, color_reason = _border_color(crop)
    if (
        color_reason.startswith("multiple")
        or color_reason == "color_threshold_disagreement"
    ):
        return RecoveredMask(
            status="ambiguous", reason=color_reason, recovery_attempted=True
        )
    if refined.mask is not None and color is not None:
        if _mask_iou(refined.mask, color) < MIN_RECOVERY_AGREEMENT:
            return RecoveredMask(
                status="ambiguous",
                reason="recovery_region_disagreement",
                recovery_attempted=True,
            )
        mask, reason = _component(refined.mask & color)
        if mask is None:
            return RecoveredMask(
                status="ambiguous", reason=f"recovery_{reason}", recovery_attempted=True
            )
        strategy = "refined_color_agreement"
        reason = "independent_regions_agree"
    elif color is not None:
        mask, reason, strategy = color, color_reason, "stable_border_color"
    elif refined.mask is not None and refined.strategy != "semantic_component":
        mask, reason, strategy = refined.mask, refined.reason, refined.strategy
    else:
        return RecoveredMask(
            reason=f"recovery_unavailable:{refined.reason}:{color_reason}",
            recovery_attempted=True,
        )
    mask.setflags(write=False)
    return RecoveredMask(mask, "estimated", reason, strategy, recovery_attempted=True)


def recover_instance_mask(
    rgb: np.ndarray,
    bbox,
    cheap_result: InstanceMaskResult,
    semantic_hint: np.ndarray | None = None,
) -> RecoveredMask:
    """Preserve cheap decisions, attempting bounded recovery only when unavailable."""
    started = perf_counter()
    attempted = False
    try:
        # Never reinterpret explicit ambiguity even if another prior is supplied.
        if cheap_result.status == "ambiguous":
            result = RecoveredMask(
                status="ambiguous",
                reason=cheap_result.reason,
                strategy=cheap_result.strategy,
            )
        elif cheap_result.status not in ("estimated", "unavailable"):
            result = RecoveredMask(reason="invalid_cheap_result")
        else:
            crop = _crop(rgb, bbox, min_side=MIN_NATIVE_SIDE)
            if crop.shape[0] * crop.shape[1] > MAX_INSTANCE_INPUT_PIXELS:
                result = RecoveredMask(reason="input_work_limit")
            elif cheap_result.status == "estimated":
                binary = _binary(cheap_result.mask, crop.shape[:2])
                if binary is None or not binary.any():
                    result = RecoveredMask(reason="invalid_cheap_mask")
                else:
                    result = RecoveredMask(
                        cheap_result.mask,
                        "estimated",
                        cheap_result.reason,
                        cheap_result.strategy,
                    )
            elif cheap_result.reason in (
                "invalid_crop",
                "invalid_semantic_hint",
                "input_work_limit",
                "work_shape_unsupported",
            ):
                result = RecoveredMask(reason=cheap_result.reason)
            else:
                attempted = True
                result = _recovery_result(crop, rgb, bbox, semantic_hint)
    except (AttributeError, TypeError, ValueError, cv2.error, OverflowError):
        result = RecoveredMask(
            reason="recovery_failed" if attempted else "invalid_input",
            recovery_attempted=attempted,
        )
    return replace(result, elapsed_ms=(perf_counter() - started) * 1000)


def _as_selective(result, *, evaluated=False):
    return TargetContextHandoff(
        **{
            field.name: getattr(result, field.name)
            for field in fields(v15.ContrastiveHandoff)
        },
        context_evaluated=evaluated,
    )


def _winner_context(row, first, second, first_context, second_context):
    """Cross-channel target evidence only; global background matches are unused."""
    target_context = _inspect_described_views(first, second_context)
    context_target = _inspect_described_views(first_context, second)
    veto_reason = None
    if v15._competing_geometry(target_context) or v15._competing_geometry(
        context_target
    ):
        veto_reason = "target_repeated_in_context"
    elif (
        first[0] is None
        or second[0] is None
        or first_context[0] is None
        or second_context[0] is None
    ):
        veto_reason = "context_not_evaluable"
    return replace(
        row,
        target_context_inliers=v15._inliers(target_context),
        target_context_reason=target_context.reason,
        context_target_inliers=v15._inliers(context_target),
        context_target_reason=context_target.reason,
        context_veto=veto_reason is not None,
        context_veto_reason=veto_reason,
    )


def _evaluate_winner(
    row,
    reference_rgb,
    reference_bbox,
    candidate_rgb,
    candidate_bbox,
    reference_mask,
    candidate_mask,
):
    try:
        reference = _crop(reference_rgb, reference_bbox, min_side=v15.MIN_NATIVE_SIDE)
        candidate = _crop(candidate_rgb, candidate_bbox, min_side=v15.MIN_NATIVE_SIDE)
        mask, _, first = v15._describe_input(reference, reference_mask)
        other_mask, _, second = v15._describe_input(candidate, candidate_mask)
        if mask is None or other_mask is None:
            return replace(
                row, context_veto=True, context_veto_reason="context_not_evaluable"
            )
        first_context = v15._context(reference_rgb, reference_bbox, mask)
        second_context = v15._context(candidate_rgb, candidate_bbox, other_mask)
        return _winner_context(row, first, second, first_context, second_context)
    except (TypeError, ValueError, cv2.error, OverflowError):
        return replace(
            row, context_veto=True, context_veto_reason="context_geometry_unavailable"
        )


def inspect_target_context_candidates(
    reference_rgb: np.ndarray,
    reference_bbox,
    candidate_rgb: np.ndarray,
    candidates,
    reference_mask: np.ndarray | None = None,
    candidate_masks: Mapping[str, np.ndarray | None] | None = None,
    *,
    use_context_veto: bool = True,
) -> TargetContextHandoff:
    """Evaluate target/context evidence solely for a unique V15 local proposal.

    An unavailable context cannot promote or select a different candidate.
    Context-free results use the unchanged V15 local path.
    """
    started = perf_counter()
    local = v15.inspect_contrastive_candidates(
        reference_rgb,
        reference_bbox,
        candidate_rgb,
        candidates,
        reference_mask,
        candidate_masks,
        use_context_veto=False,
    )
    if not use_context_veto or local.status != "proposal_supported":
        result = _as_selective(local)
    else:
        candidate_id = local.candidate_id
        candidate_bbox = dict(candidates)[candidate_id]
        rows = []
        for row in local.candidates:
            if row.candidate_id == candidate_id:
                row = _evaluate_winner(
                    row,
                    reference_rgb,
                    reference_bbox,
                    candidate_rgb,
                    candidate_bbox,
                    reference_mask,
                    candidate_masks.get(candidate_id)
                    if candidate_masks is not None
                    else None,
                )
            rows.append(row)
        result = _as_selective(v15._select(rows, True), evaluated=True)
    return replace(result, elapsed_ms=(perf_counter() - started) * 1000)
