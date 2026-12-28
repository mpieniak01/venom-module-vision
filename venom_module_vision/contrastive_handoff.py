"""Bounded offline RootSIFT handoff proposals with contrastive context vetoes."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from time import perf_counter
from typing import Literal

import cv2
import numpy as np

from .cross_view_calibration import CrossViewProposal, _inspect_described_views
from .foreground_search import _support_distance
from .handoff_geometry import (
    MAX_FEATURES,
    MAX_INPUT_PIXELS,
    MAX_SIDE,
    MIN_DESCRIBED_SIDE,
    MIN_INLIERS,
    _crop,
    _Features,
)
from .region_search import MAX_CANDIDATES

Status = Literal["proposal_supported", "abstain", "ambiguous", "unavailable"]
MIN_NATIVE_SIDE = 32
MIN_TEXTURE_STD = 8.0
SUPPORT_RADIUS_FACTOR = 2.0
CONTEXT_DOMINANCE = 0.8


@dataclass(frozen=True)
class ContrastiveCandidate:
    candidate_id: str
    local_status: Status = "unavailable"
    reason: str = "unavailable"
    reference_mask_mode: str = "unavailable"
    candidate_mask_mode: str = "unavailable"
    reference_features: int | None = None
    candidate_features: int | None = None
    mutual_matches: int = 0
    fit_inliers: int = 0
    heldout_inliers: int = 0
    fit_source_coverage: float = 0.0
    fit_target_coverage: float = 0.0
    heldout_source_coverage: float = 0.0
    heldout_target_coverage: float = 0.0
    context_matches: int | None = None
    context_inliers: int | None = None
    context_reason: str | None = None
    target_context_inliers: int | None = None
    context_target_inliers: int | None = None
    target_context_reason: str | None = None
    context_target_reason: str | None = None
    context_veto: bool = False
    context_veto_reason: str | None = None


@dataclass(frozen=True)
class ContrastiveHandoff:
    status: Status = "unavailable"
    reason: str = "unavailable"
    candidate_id: str | None = None
    candidates: tuple[ContrastiveCandidate, ...] = ()
    elapsed_ms: float = 0.0


def _mask(crop, mask):
    height, width = crop.shape[:2]
    if mask is None:
        proxy = np.zeros((height, width), dtype=bool)
        x, y = width // 4, height // 4
        proxy[y : height - y, x : width - x] = True
        return proxy, "bbox_proxy"
    if (
        not isinstance(mask, np.ndarray)
        or mask.shape != (height, width)
        or mask.dtype not in (np.dtype(bool), np.dtype(np.uint8))
    ):
        return None, "unavailable"
    if mask.dtype == np.uint8 and not (
        np.all((mask == 0) | (mask == 1)) or np.all((mask == 0) | (mask == 255))
    ):
        return None, "unavailable"
    binary = mask.astype(bool)
    return (binary, "provided_mask") if binary.any() else (None, "unavailable")


def _describe_input(crop, mask):
    height, width = crop.shape[:2]
    # Preserve the work-limit reason and stop before validating or allocating
    # a mask at an unsupported size.
    if height * width > MAX_INPUT_PIXELS:
        return None, "unavailable", (None, None, "input_work_limit")
    mask, mode = _mask(crop, mask)
    description = (
        _describe(crop, mask) if mask is not None else (None, None, "invalid_mask")
    )
    return mask, mode, description


def _describe(rgb, mask):
    height, width = rgb.shape[:2]
    if height * width > MAX_INPUT_PIXELS:
        return None, None, "input_work_limit"
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    pixels = gray[mask]
    if not pixels.size or pixels.std() < MIN_TEXTURE_STD:
        return None, 0, "weak_texture"
    scale = min(1.0, MAX_SIDE / max(width, height))
    size = round(width * scale), round(height * scale)
    if min(size) < MIN_DESCRIBED_SIDE:
        return None, None, "candidate_shape_unsupported"
    if scale < 1:
        gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
        mask = (
            cv2.resize(mask.astype(np.uint8) * 255, size, interpolation=cv2.INTER_AREA)
            == 255
        )
    mask_u8 = mask.astype(np.uint8) * 255
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    sift = cv2.SIFT_create(nfeatures=MAX_FEATURES, contrastThreshold=0.025)
    keypoints, descriptors = sift.detectAndCompute(gray, mask_u8)
    if len(keypoints) > MAX_FEATURES:
        return None, len(keypoints), "feature_work_limit"
    if descriptors is None:
        return None, 0, "insufficient_features"
    distance = _support_distance(mask_u8)
    # This allows partial descriptor spill beyond the estimated mask. Context
    # matching below is an additional conservative test of that contamination.
    keep = []
    for index, keypoint in enumerate(keypoints):
        x, y = map(round, keypoint.pt)
        if distance[y + 1, x + 1] >= SUPPORT_RADIUS_FACTOR * keypoint.size + 1:
            keep.append(index)
    if len(keep) < MIN_INLIERS:
        return None, len(keep), "insufficient_features"
    descriptors = descriptors[keep]
    descriptors = np.sqrt(
        descriptors / np.maximum(descriptors.sum(axis=1, keepdims=True), 1e-12)
    )
    points = np.float32([keypoints[index].pt for index in keep])
    return _Features(points, descriptors, size[0], size[1]), len(keep), "described"


def _context_description(rgb, bbox, mask):
    left, top, right, bottom = map(int, bbox)
    height, width = rgb.shape[:2]
    dx, dy = (right - left) // 2, (bottom - top) // 2
    x, y = max(0, left - dx), max(0, top - dy)
    right_edge, bottom_edge = min(width, right + dx), min(height, bottom + dy)
    crop = rgb[y:bottom_edge, x:right_edge]
    if crop.shape[0] * crop.shape[1] > MAX_INPUT_PIXELS:
        return None, None, "input_work_limit"
    context = np.ones(crop.shape[:2], dtype=bool)
    context[top - y : bottom - y, left - x : right - x] = ~mask
    return _describe(crop, context)


def _context(rgb, bbox, mask):
    try:
        return _context_description(rgb, bbox, mask)
    except (ValueError, cv2.error, OverflowError):
        return None, None, "context_description_unavailable"


def _inliers(proposal: CrossViewProposal):
    return proposal.fit_inliers + proposal.heldout_inliers


def _competing_geometry(proposal: CrossViewProposal):
    return (
        proposal.status == "proposal_supported"
        or proposal.reason == "ambiguous_feature_location"
    )


def _negative_evidence(row, first, second, first_context, second_context):
    try:
        return _compare_context(row, first, second, first_context, second_context)
    except (ValueError, cv2.error, OverflowError):
        return replace(
            row, context_veto=True, context_veto_reason="context_geometry_unavailable"
        )


def _compare_context(row, first, second, first_context, second_context):
    background = _inspect_described_views(first_context, second_context)
    target_context = _inspect_described_views(first, second_context)
    context_target = _inspect_described_views(first_context, second)
    veto_reason = None
    if _competing_geometry(target_context) or _competing_geometry(context_target):
        veto_reason = "target_repeated_in_context"
    elif _competing_geometry(background) and _inliers(background) >= (
        CONTEXT_DOMINANCE * (row.fit_inliers + row.heldout_inliers)
    ):
        veto_reason = "context_dominates_target"
    elif first_context[0] is None or second_context[0] is None:
        veto_reason = "context_not_evaluable"
    return replace(
        row,
        context_matches=background.matches,
        context_inliers=_inliers(background),
        context_reason=background.reason,
        target_context_inliers=_inliers(target_context),
        target_context_reason=target_context.reason,
        context_target_inliers=_inliers(context_target),
        context_target_reason=context_target.reason,
        context_veto=veto_reason is not None,
        context_veto_reason=veto_reason,
    )


def _candidate_id_rows(candidates):
    if (
        not isinstance(candidates, Sequence)
        or isinstance(candidates, (str, bytes))
        or not 1 <= len(candidates) <= MAX_CANDIDATES
    ):
        raise ValueError("invalid_candidate_cohort")
    rows = []
    seen = set()
    for candidate_id, bbox in candidates:
        if (
            not isinstance(candidate_id, str)
            or not candidate_id
            or candidate_id in seen
        ):
            raise ValueError("invalid_candidate_id")
        seen.add(candidate_id)
        rows.append((candidate_id, bbox))
    return sorted(rows, key=lambda row: row[0])


def _local_row(candidate_id, first, second, first_mode, second_mode):
    proposal = _inspect_described_views(first, second)
    status: Status = proposal.status
    reason = proposal.reason
    if "input_work_limit" in (first[2], second[2]):
        status, reason = "unavailable", "input_work_limit"
    elif first_mode != "provided_mask" or second_mode != "provided_mask":
        status, reason = "unavailable", "foreground_mask_unavailable"
    elif proposal.reason == "ambiguous_feature_location":
        status = "ambiguous"
    elif any(
        item[2]
        in ("input_work_limit", "candidate_shape_unsupported", "feature_work_limit")
        for item in (first, second)
    ):
        status = "unavailable"
    return ContrastiveCandidate(
        candidate_id,
        status,
        reason,
        first_mode,
        second_mode,
        proposal.first_features,
        proposal.second_features,
        proposal.matches,
        proposal.fit_inliers,
        proposal.heldout_inliers,
        proposal.fit_source_coverage,
        proposal.fit_target_coverage,
        proposal.heldout_source_coverage,
        proposal.heldout_target_coverage,
    )


def _select(rows, use_context_veto):
    diagnostics = tuple(rows)
    if any(row.local_status == "unavailable" for row in rows):
        return ContrastiveHandoff(
            "unavailable", "candidate_cohort_unavailable", candidates=diagnostics
        )
    supported = [row for row in rows if row.local_status == "proposal_supported"]
    if len(supported) > 1 or any(row.local_status == "ambiguous" for row in rows):
        return ContrastiveHandoff(
            "ambiguous", "competing_candidate_support", candidates=diagnostics
        )
    if not supported:
        return ContrastiveHandoff(
            "abstain", "no_supported_candidate", candidates=diagnostics
        )
    selected = supported[0]
    if any(
        row.candidate_id != selected.candidate_id
        and (row.candidate_features is None or row.candidate_features < MIN_INLIERS)
        for row in rows
    ):
        return ContrastiveHandoff(
            "abstain", "unresolved_competitor", candidates=diagnostics
        )
    if use_context_veto and selected.context_veto:
        return ContrastiveHandoff(
            "abstain",
            selected.context_veto_reason or "context_veto",
            candidates=diagnostics,
        )
    return ContrastiveHandoff(
        "proposal_supported",
        "unique_target_proposal",
        selected.candidate_id,
        diagnostics,
    )


def _candidate_row(
    candidate_rgb,
    bbox,
    mask,
    row_id,
    first,
    first_mode,
    first_context,
    use_context_veto,
):
    candidate = _crop(candidate_rgb, bbox, min_side=MIN_NATIVE_SIDE)
    mask, mode, second = _describe_input(candidate, mask)
    row = _local_row(row_id, first, second, first_mode, mode)
    if use_context_veto and mask is not None and first_context is not None:
        return _negative_evidence(
            row, first, second, first_context, _context(candidate_rgb, bbox, mask)
        )
    return row


def inspect_contrastive_candidates(
    reference_rgb: np.ndarray,
    reference_bbox,
    candidate_rgb: np.ndarray,
    candidates,
    reference_mask: np.ndarray | None = None,
    candidate_masks: Mapping[str, np.ndarray | None] | None = None,
    *,
    use_context_veto: bool = True,
) -> ContrastiveHandoff:
    """Compare a bounded candidate cohort with optional negative context evidence.

    Masks must be ROI-local binary arrays. A missing mask permits diagnostics
    from a bbox proxy, but cannot support a proposal. A context veto can only
    reject a unique local proposal, never select another candidate.
    """
    started = perf_counter()
    try:
        candidate_rows = _candidate_id_rows(candidates)
        if candidate_masks is not None and not isinstance(candidate_masks, Mapping):
            raise ValueError("invalid_candidate_masks")
        reference = _crop(reference_rgb, reference_bbox, min_side=MIN_NATIVE_SIDE)
        mask, mode, first = _describe_input(reference, reference_mask)
        first_context = (
            _context(reference_rgb, reference_bbox, mask)
            if use_context_veto and mask is not None
            else None
        )
        rows = [
            _candidate_row(
                candidate_rgb,
                bbox,
                candidate_masks.get(candidate_id)
                if candidate_masks is not None
                else None,
                candidate_id,
                first,
                mode,
                first_context,
                use_context_veto,
            )
            for candidate_id, bbox in candidate_rows
        ]
        result = _select(rows, use_context_veto)
    except (TypeError, ValueError, cv2.error, OverflowError):
        result = ContrastiveHandoff(reason="invalid_input_or_geometry")
    return replace(result, elapsed_ms=(perf_counter() - started) * 1000)
