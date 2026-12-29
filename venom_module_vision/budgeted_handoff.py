"""Offline bounded-mask proposals and selective full negative context (V17).

The mask and feature paths preserve native resolution limits. The output is
appearance evidence only, not a sensor handoff or a physical identity claim.
"""

from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from time import perf_counter

import cv2
import numpy as np

from . import contrastive_handoff as v15
from .handoff_geometry import MIN_DESCRIBED_SIDE, _crop
from .instance_masks import (
    CHEAP_SIDE,
    MAX_INSTANCE_INPUT_PIXELS,
    MIN_NATIVE_SIDE,
    InstanceMaskResult,
    MaskStatus,
    _binary,
    estimate_instance_mask,
)
from .recovering_handoff import _border_color


@dataclass(frozen=True)
class BudgetedMask:
    mask: np.ndarray | None = None
    status: MaskStatus = "unavailable"
    reason: str = "unavailable"
    strategy: str = "none"
    elapsed_ms: float = 0.0
    fallback_attempted: bool = False
    fallback_work_pixels: int = 0


@dataclass(frozen=True)
class BudgetedHandoff(v15.ContrastiveHandoff):
    context_evaluated: bool = False


def _fallback_mask(crop, cheap):
    # The V15 mask rejects crops <48px. V17 accepts a native short side of
    # at least 32px, which is already the V15 descriptor minimum. Neither
    # candidate is upsampled to manufacture feature support.
    small = min(crop.shape[:2]) < MIN_NATIVE_SIDE
    if cheap.reason != "no_closed_boundary" and not (
        small and cheap.reason == "invalid_crop"
    ):
        return BudgetedMask(reason=cheap.reason)
    height, width = crop.shape[:2]
    scale = min(1.0, CHEAP_SIDE / max(height, width))
    work_height, work_width = round(height * scale), round(width * scale)
    if min(work_height, work_width) < MIN_DESCRIBED_SIDE:
        return BudgetedMask(reason="work_shape_unsupported")
    pixels = work_height * work_width
    try:
        # Reuse the two-threshold closed-colour estimate from V16 without
        # its expanded rectangle search or any GrabCut iterations.
        mask, reason = _border_color(crop)
    except (ValueError, cv2.error, OverflowError):
        return BudgetedMask(
            reason="fallback_failed",
            fallback_attempted=True,
            fallback_work_pixels=pixels,
        )
    if mask is None:
        ambiguous = (
            reason.startswith("multiple") or reason == "color_threshold_disagreement"
        )
        return BudgetedMask(
            status="ambiguous" if ambiguous else "unavailable",
            reason=reason,
            fallback_attempted=True,
            fallback_work_pixels=pixels,
        )
    mask.setflags(write=False)
    return BudgetedMask(
        mask=mask,
        status="estimated",
        reason=reason,
        strategy="stable_border_color",
        fallback_attempted=True,
        fallback_work_pixels=pixels,
    )


def estimate_budgeted_mask(
    rgb: np.ndarray, bbox, cheap_result: InstanceMaskResult | None = None
) -> BudgetedMask:
    """Retain the cheap mask or attempt one bounded, closed-colour estimate.

    No fallback is allowed for known ambiguous regions or any invalid input.
    The optional cheap result must belong to this ROI, as for the V16 API.
    """
    started = perf_counter()
    try:
        crop = _crop(rgb, bbox, min_side=v15.MIN_NATIVE_SIDE)
        if crop.shape[0] * crop.shape[1] > MAX_INSTANCE_INPUT_PIXELS:
            result = BudgetedMask(reason="input_work_limit")
        else:
            cheap = (
                cheap_result
                if cheap_result is not None
                else estimate_instance_mask(rgb, bbox, refine=False)
            )
            if cheap.status == "ambiguous":
                result = BudgetedMask(status="ambiguous", reason=cheap.reason)
            elif cheap.status == "estimated":
                binary = _binary(cheap.mask, crop.shape[:2])
                if binary is None or not binary.any():
                    result = BudgetedMask(reason="invalid_cheap_mask")
                else:
                    # Preserve the accepted pixels, with an immutable result.
                    if cheap.mask.flags.writeable:
                        mask = cheap.mask.copy()
                        mask.setflags(write=False)
                    else:
                        mask = cheap.mask
                    result = BudgetedMask(
                        mask, "estimated", cheap.reason, cheap.strategy
                    )
            elif cheap.status == "unavailable":
                result = _fallback_mask(crop, cheap)
            else:
                result = BudgetedMask(reason="invalid_cheap_result")
    except (AttributeError, TypeError, ValueError, cv2.error, OverflowError):
        result = BudgetedMask(reason="invalid_input")
    return replace(result, elapsed_ms=(perf_counter() - started) * 1000)


def _as_budgeted(result, *, evaluated=False):
    return BudgetedHandoff(
        **{
            field.name: getattr(result, field.name)
            for field in fields(v15.ContrastiveHandoff)
        },
        context_evaluated=evaluated,
    )


def _winner_context(
    row,
    first,
    second,
    reference_rgb,
    reference_bbox,
    candidate_rgb,
    candidate_bbox,
    reference_mask,
    candidate_mask,
):
    try:
        # Context uses exactly the V15 three-way negative evidence, including
        # matching background to background. The target descriptions are
        # reused from the local pass, so a proposal cannot change on re-fit.
        first_context = v15._context(reference_rgb, reference_bbox, reference_mask)
        second_context = v15._context(candidate_rgb, candidate_bbox, candidate_mask)
        return v15._negative_evidence(row, first, second, first_context, second_context)
    except (TypeError, ValueError, cv2.error, OverflowError):
        return replace(
            row, context_veto=True, context_veto_reason="context_geometry_unavailable"
        )


def inspect_budgeted_candidates(
    reference_rgb: np.ndarray,
    reference_bbox,
    candidate_rgb: np.ndarray,
    candidates,
    reference_mask: np.ndarray | None = None,
    candidate_masks: Mapping[str, np.ndarray | None] | None = None,
    *,
    use_context_veto: bool = True,
) -> BudgetedHandoff:
    """Use V15 geometry and run its full contextual veto only on a unique winner.

    Target features are described once per ROI. A veto or unavailable context
    can only remove the local proposal, never select another object.
    """
    started = perf_counter()
    try:
        candidate_rows = v15._candidate_id_rows(candidates)
        if candidate_masks is not None and not isinstance(candidate_masks, Mapping):
            raise ValueError("invalid_candidate_masks")
        reference = _crop(reference_rgb, reference_bbox, min_side=v15.MIN_NATIVE_SIDE)
        mask, mode, first = v15._describe_input(reference, reference_mask)
        rows = []
        described = {}
        for candidate_id, bbox in candidate_rows:
            candidate = _crop(candidate_rgb, bbox, min_side=v15.MIN_NATIVE_SIDE)
            supplied = candidate_masks.get(candidate_id) if candidate_masks else None
            other_mask, other_mode, second = v15._describe_input(candidate, supplied)
            rows.append(v15._local_row(candidate_id, first, second, mode, other_mode))
            described[candidate_id] = (bbox, other_mask, second)

        local = v15._select(rows, False)
        if not use_context_veto or local.status != "proposal_supported":
            result = _as_budgeted(local)
        else:
            winner = local.candidate_id
            bbox, other_mask, second = described[winner]
            checked = [
                _winner_context(
                    row,
                    first,
                    second,
                    reference_rgb,
                    reference_bbox,
                    candidate_rgb,
                    bbox,
                    mask,
                    other_mask,
                )
                if row.candidate_id == winner
                else row
                for row in rows
            ]
            result = _as_budgeted(v15._select(checked, True), evaluated=True)
    except (TypeError, ValueError, cv2.error, OverflowError):
        result = BudgetedHandoff(reason="invalid_input_or_geometry")
    return replace(result, elapsed_ms=(perf_counter() - started) * 1000)
