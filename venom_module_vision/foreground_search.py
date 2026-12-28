"""Offline I6 feature proposals constrained by explicitly supplied foreground masks.

The mask is a caller-provided spatial prior, never proof of physical identity.
A central bbox proxy is available only for diagnostic measurements. Raw masks,
keypoints and descriptors stay in the local call and are omitted from results.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from time import perf_counter
from typing import Literal

import cv2
import numpy as np

from .cross_view_calibration import MIN_NATIVE_SIDE
from .handoff_geometry import (
    MAX_FEATURES,
    MAX_INPUT_PIXELS,
    MAX_SIDE,
    MIN_DESCRIBED_SIDE,
    MIN_INLIERS,
    _crop,
    _Features,
)
from .region_search import MAX_HYPOTHESES as REGION_MAX_HYPOTHESES
from .region_search import (
    Box,
    CandidateStatus,
    RegionCandidateDiagnostic,
    SearchStatus,
    _inspect_descriptions,
    _prepare_candidates,
    _windows,
)

MAX_HYPOTHESES = 2 * REGION_MAX_HYPOTHESES
MaskMode = Literal["provided_mask", "bbox_proxy", "unavailable"]


@dataclass(frozen=True)
class ForegroundCandidateDiagnostic:
    candidate_id: str
    status: CandidateStatus
    reason: str
    mask_mode: MaskMode
    foreground: RegionCandidateDiagnostic
    background: RegionCandidateDiagnostic


@dataclass(frozen=True)
class ForegroundSearchResult:
    status: SearchStatus = "abstain"
    reason: str = "no_supported_candidate"
    candidate_id: str | None = None
    hypotheses_planned: int = 0
    hypotheses_executed: int = 0
    descriptions_attempted: int = 0
    candidates: tuple[ForegroundCandidateDiagnostic, ...] = ()
    elapsed_ms: float = 0.0
    reference_mask_mode: MaskMode = "unavailable"


def _prepare_mask(rgb, bbox, mask):
    crop = _crop(rgb, bbox, min_side=MIN_NATIVE_SIDE)
    height, width = crop.shape[:2]
    # Bound allocation and validation before constructing a proxy or inspecting
    # a caller-provided mask. The two channels share the same bounded input.
    if height * width > MAX_INPUT_PIXELS:
        return None, "unavailable"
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
    mask = mask.astype(bool)
    return (mask, "provided_mask") if mask.any() else (None, "unavailable")


def _support_distance(mask_u8):
    return cv2.distanceTransform(np.pad(mask_u8, 1), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)


def _has_strict_support(distance, keypoint):
    # OpenCV SIFT's descriptor sampling radius is about 5.3 times its
    # keypoint size. Exclude support near mask/window boundaries with an
    # additional pixel of margin.
    x, y = map(round, keypoint.pt)
    return distance[y + 1, x + 1] >= 5.4 * keypoint.size + 1.0


def _masked_description(rgb, mask):
    """Describe only keypoints with descriptor support safely inside the mask."""
    height, width = mask.shape
    if width * height > MAX_INPUT_PIXELS:
        return None, None, "input_work_limit"
    if min(width, height) < MIN_NATIVE_SIDE:
        return None, None, "candidate_shape_unsupported"
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    pixels = gray[mask]
    if pixels.size == 0 or pixels.std() < 12:
        return None, None, "weak_texture"

    scale = min(1.0, MAX_SIDE / max(width, height))
    if scale < 1:
        size = round(width * scale), round(height * scale)
        if min(size) < MIN_DESCRIBED_SIDE:
            return None, None, "candidate_shape_unsupported"
        gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
        mask = (
            cv2.resize(mask.astype(np.uint8) * 255, size, interpolation=cv2.INTER_AREA)
            == 255
        )
    if not mask.any():
        return None, None, "weak_texture"

    mask_u8 = mask.astype(np.uint8) * 255
    sift = cv2.SIFT_create(nfeatures=MAX_FEATURES, contrastThreshold=0.025)
    keypoints, descriptors = sift.detectAndCompute(gray, mask_u8)
    if len(keypoints) > MAX_FEATURES:
        return None, len(keypoints), "feature_work_limit"
    if descriptors is None:
        return None, 0, "insufficient_features"

    # Detection uses the original image, so synthetic edges at mask
    # boundaries cannot supply descriptors.
    distance = _support_distance(mask_u8)
    keep = [
        index
        for index, keypoint in enumerate(keypoints)
        if _has_strict_support(distance, keypoint)
    ]
    if len(keep) < MIN_INLIERS:
        return None, len(keep), "insufficient_features"
    points = np.float32([keypoints[index].pt for index in keep])
    descriptors = descriptors[keep]
    for array in (points, descriptors):
        array.setflags(write=False)
    features = _Features(points, descriptors, gray.shape[1], gray.shape[0])
    return features, len(keep), "described"


def _channel_windows(rgb, bbox, windows, mask):
    """Keep the geometry normalization native to each masked support extent."""
    rows = []
    origin_x, origin_y = bbox[:2]
    for left, top, right, bottom in windows:
        local_mask = mask[
            top - origin_y : bottom - origin_y,
            left - origin_x : right - origin_x,
        ]
        x, y, width, height = cv2.boundingRect(local_mask.astype(np.uint8))
        if not width or not height:
            rows.append(((left, top, right, bottom), (None, None, "weak_texture")))
            continue
        bounds = (left + x, top + y, left + x + width, top + y + height)
        try:
            description = _masked_description(
                rgb[bounds[1] : bounds[3], bounds[0] : bounds[2]],
                local_mask[y : y + height, x : x + width],
            )
        except cv2.error:
            description = (None, None, "description_failed")
        rows.append((bounds, description))
    return rows


def _describe_channels(rgb, bbox, windows, mask):
    return (
        _channel_windows(rgb, bbox, windows, mask),
        _channel_windows(rgb, bbox, windows, ~mask),
    )


def _candidate_status(reference_mode, candidate_mode, foreground, background):
    if reference_mode != "provided_mask" or candidate_mode != "provided_mask":
        return "unavailable", "foreground_mask_unverified"
    if foreground.status == "ambiguous":
        return "ambiguous", "ambiguous_foreground_location"
    if foreground.status == "unavailable":
        return "unavailable", "foreground_not_evaluable"
    if background.status in ("ambiguous", "unavailable") and any(
        reason == "geometry_failed"
        or reason.endswith(("description_failed", "work_limit"))
        for reason, _ in background.hypothesis_reasons
    ):
        return "unavailable", "background_control_incomplete"
    if foreground.status == "proposal_supported":
        return "proposal_supported", "foreground_features_supported"
    if background.status == "proposal_supported":
        return "abstain", "background_only_support"
    return "abstain", "no_foreground_support"


def _evaluate_candidate(
    candidate_id,
    reference_rgb,
    references,
    reference_mode,
    candidate_rgb,
    candidate_bbox,
    candidate_windows,
    candidate_mask,
    candidate_mode,
):
    candidate_channels = _describe_channels(
        candidate_rgb, candidate_bbox, candidate_windows, candidate_mask
    )
    foreground, background = (
        _inspect_descriptions(candidate_id, reference_rgb, first, candidate_rgb, second)
        for first, second in zip(references, candidate_channels, strict=True)
    )
    status, reason = _candidate_status(
        reference_mode, candidate_mode, foreground, background
    )
    return ForegroundCandidateDiagnostic(
        candidate_id, status, reason, candidate_mode, foreground, background
    )


def _select(diagnostics):
    supported = [diag for diag in diagnostics if diag.status == "proposal_supported"]
    if len(supported) > 1 or any(diag.status == "ambiguous" for diag in diagnostics):
        return "ambiguous", "competing_foreground_proposals", None
    if any(diag.status == "unavailable" for diag in diagnostics):
        return "abstain", "candidate_not_evaluable", None
    if supported:
        return (
            "proposal_supported",
            "single_supported_candidate",
            supported[0].candidate_id,
        )
    return "abstain", "no_supported_candidate", None


def _unavailable_candidate(candidate_id, hypotheses_planned, mask_mode):
    channel = RegionCandidateDiagnostic(
        candidate_id, "unavailable", "not_executed", hypotheses_planned
    )
    return ForegroundCandidateDiagnostic(
        candidate_id,
        "unavailable",
        "candidate_unavailable",
        mask_mode,
        channel,
        channel,
    )


def inspect_foreground_candidates(
    reference_rgb: np.ndarray,
    reference_bbox: Box,
    candidate_rgb: np.ndarray,
    candidates: Sequence[tuple[str, Box]],
    *,
    reference_mask: np.ndarray | None = None,
    candidate_masks: Mapping[str, np.ndarray] | None = None,
    max_hypotheses: int = MAX_HYPOTHESES,
) -> ForegroundSearchResult:
    """Compare foreground and exterior features separately across every candidate.

    Use native half-open xyxy boxes. Masks are bbox-local binary bool or uint8
    arrays. Missing masks produce bbox_proxy diagnostics, which cannot select
    candidates or eliminate competitors. Supplied masks may be estimated and
    their accuracy is the caller's responsibility. Background coincidence may
    coexist with genuine foreground support; background alone never supports
    a selection. This is a geometric proposal, not identity or calibration.
    """
    started = perf_counter()
    if type(max_hypotheses) is not int or not 1 <= max_hypotheses <= MAX_HYPOTHESES:
        return ForegroundSearchResult(reason="invalid_hypothesis_budget")
    reference_windows = _windows(reference_rgb, reference_bbox)
    if not reference_windows:
        return ForegroundSearchResult(reason="reference_unavailable")
    error, prepared = _prepare_candidates(candidate_rgb, candidates)
    if error:
        return ForegroundSearchResult(reason=error)

    planned = 2 * sum(len(reference_windows) * len(windows) for _, windows in prepared)
    if planned > max_hypotheses:
        return ForegroundSearchResult(
            reason="hypothesis_budget_exceeded", hypotheses_planned=planned
        )
    boxes = dict(candidates)
    if candidate_masks is None:
        candidate_masks = {}
    if not isinstance(candidate_masks, Mapping) or set(candidate_masks) - set(boxes):
        return ForegroundSearchResult(
            reason="invalid_candidate_masks", hypotheses_planned=planned
        )

    reference_mask, reference_mode = _prepare_mask(
        reference_rgb, reference_bbox, reference_mask
    )
    if reference_mask is None:
        return ForegroundSearchResult(reason="reference_unavailable")
    candidate_inputs = [
        (
            candidate_id,
            windows,
            *(
                _prepare_mask(
                    candidate_rgb,
                    boxes[candidate_id],
                    candidate_masks.get(candidate_id),
                )
                if windows
                else (None, "unavailable")
            ),
        )
        for candidate_id, windows in prepared
    ]
    if any(mask is None for _, _, mask, _ in candidate_inputs):
        return ForegroundSearchResult(
            reason="candidate_unavailable",
            hypotheses_planned=planned,
            reference_mask_mode=reference_mode,
            candidates=tuple(
                _unavailable_candidate(
                    candidate_id, len(reference_windows) * len(windows), mode
                )
                for candidate_id, windows, _, mode in candidate_inputs
            ),
        )

    references = _describe_channels(
        reference_rgb, reference_bbox, reference_windows, reference_mask
    )
    diagnostics = tuple(
        _evaluate_candidate(
            candidate_id,
            reference_rgb,
            references,
            reference_mode,
            candidate_rgb,
            boxes[candidate_id],
            windows,
            mask,
            mode,
        )
        for candidate_id, windows, mask, mode in candidate_inputs
    )
    status, reason, selected = _select(diagnostics)
    return ForegroundSearchResult(
        status=status,
        reason=reason,
        candidate_id=selected,
        hypotheses_planned=planned,
        hypotheses_executed=sum(
            diag.foreground.hypotheses_executed + diag.background.hypotheses_executed
            for diag in diagnostics
        ),
        descriptions_attempted=2
        * (len(reference_windows) + sum(len(windows) for _, windows in prepared)),
        candidates=diagnostics,
        elapsed_ms=(perf_counter() - started) * 1000,
        reference_mask_mode=reference_mode,
    )
