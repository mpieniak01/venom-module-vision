"""Offline I5 bounded region proposals using the V10 geometric diagnostic."""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from time import perf_counter
from typing import Literal

import cv2
import numpy as np

from .cross_view_calibration import (
    MIN_NATIVE_SIDE,
    _describe_view,
    _inspect_described_views,
)
from .handoff_geometry import _crop

MAX_CANDIDATES = 4
MAX_WINDOWS = 5
MAX_HYPOTHESES = MAX_CANDIDATES * MAX_WINDOWS**2
Box = tuple[int, int, int, int]
NormalizedBox = tuple[float, float, float, float]
CandidateStatus = Literal["proposal_supported", "ambiguous", "abstain", "unavailable"]
SearchStatus = Literal["proposal_supported", "ambiguous", "abstain"]


@dataclass(frozen=True)
class RegionCandidateDiagnostic:
    candidate_id: str
    status: CandidateStatus
    reason: str
    hypotheses_planned: int
    hypotheses_executed: int = 0
    hypotheses_evaluable: int = 0
    supported_hypotheses: int = 0
    reference_roi: NormalizedBox | None = None
    candidate_roi: NormalizedBox | None = None
    hypothesis_reasons: tuple[tuple[str, int], ...] = ()


@dataclass(frozen=True)
class RegionSearchResult:
    status: SearchStatus = "abstain"
    reason: str = "no_supported_candidate"
    candidate_id: str | None = None
    hypotheses_planned: int = 0
    hypotheses_executed: int = 0
    descriptions_attempted: int = 0
    candidates: tuple[RegionCandidateDiagnostic, ...] = ()
    elapsed_ms: float = 0.0


def _windows(rgb, bbox) -> tuple[Box, ...]:
    try:
        _crop(rgb, bbox, min_side=MIN_NATIVE_SIDE)
    except (ValueError, TypeError):
        return ()
    left, top, right, bottom = map(int, bbox)
    width = (3 * (right - left) + 3) // 4
    height = (3 * (bottom - top) + 3) // 4
    full = (left, top, right, bottom)
    if min(width, height) < MIN_NATIVE_SIDE:
        return (full,)
    corners = (
        (left, top, left + width, top + height),
        (right - width, top, right, top + height),
        (left, bottom - height, left + width, bottom),
        (right - width, bottom - height, right, bottom),
    )
    return (full, *corners)


def _normalize(rgb, box: Box) -> NormalizedBox:
    left, top, right, bottom = box
    height, width = rgb.shape[:2]
    return (left / width, top / height, right / width, bottom / height)


def _describe_windows(rgb, windows):
    descriptions = []
    for window in windows:
        try:
            description = _describe_view(_crop(rgb, window))
        except cv2.error:
            description = (None, None, "description_failed")
        descriptions.append((window, description))
    return descriptions


def _status_for_candidate(supported, reasons, evaluable, incomplete):
    # A distinct plausible mapping or another supported candidate cannot be
    # dismissed by a stronger score. Keep searching even after finding support.
    if reasons["ambiguous_feature_location"]:
        return "ambiguous", "ambiguous_feature_location"
    if incomplete or not evaluable:
        return "unavailable", "region_not_evaluable"
    if supported:
        return "proposal_supported", "heldout_features_supported"
    return "abstain", "no_supported_hypothesis"


def _uncovered_budget(descriptions):
    """Tiles can cover an over-budget full crop, but never skip a failed tile."""
    reasons = [description[2] for _, description in descriptions]
    if "description_failed" in reasons:
        return True
    work_limits = {"input_work_limit", "feature_work_limit"}
    required_regions = reasons[1:] if len(reasons) == MAX_WINDOWS else reasons
    return any(reason in work_limits for reason in required_regions)


def _inspect_candidate(
    candidate_id, reference_rgb, references, candidate_rgb, candidate_windows
):
    candidate_descriptions = _describe_windows(candidate_rgb, candidate_windows)
    return _inspect_descriptions(
        candidate_id, reference_rgb, references, candidate_rgb, candidate_descriptions
    )


def _inspect_descriptions(
    candidate_id, reference_rgb, references, candidate_rgb, candidate_descriptions
):
    """Reuse complete V10 fit/holdout enumeration for independently described channels."""
    reasons = Counter()
    first_support = None
    supported = evaluable = 0
    incomplete = False
    for reference_window, first in references:
        for candidate_window, second in candidate_descriptions:
            try:
                result = _inspect_described_views(first, second)
            except cv2.error:
                reasons["geometry_failed"] += 1
                incomplete = True
                continue
            if first[0] is not None and second[0] is not None:
                evaluable += 1
            reasons[result.reason] += 1
            if result.status == "proposal_supported":
                supported += 1
                if first_support is None:
                    first_support = (
                        _normalize(reference_rgb, reference_window),
                        _normalize(candidate_rgb, candidate_window),
                    )

    incomplete = incomplete or any(
        _uncovered_budget(descriptions)
        for descriptions in (references, candidate_descriptions)
    )
    status, reason = _status_for_candidate(supported, reasons, evaluable, incomplete)
    return RegionCandidateDiagnostic(
        candidate_id=candidate_id,
        status=status,
        reason=reason,
        hypotheses_planned=len(references) * len(candidate_descriptions),
        hypotheses_executed=sum(reasons.values()),
        hypotheses_evaluable=evaluable,
        supported_hypotheses=supported,
        reference_roi=first_support[0] if first_support else None,
        candidate_roi=first_support[1] if first_support else None,
        hypothesis_reasons=tuple(sorted(reasons.items())),
    )


def _prepare_candidates(candidate_rgb, candidates):
    if not isinstance(candidates, Sequence) or isinstance(candidates, (str, bytes)):
        return "invalid_candidates", ()
    if not candidates or len(candidates) > MAX_CANDIDATES:
        return "candidate_count_out_of_bounds", ()
    seen = set()
    prepared = []
    for item in candidates:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            return "invalid_candidates", ()
        candidate_id, bbox = item
        if not isinstance(candidate_id, str) or not candidate_id:
            return "invalid_candidate_id", ()
        if candidate_id in seen:
            return "duplicate_candidate_id", ()
        seen.add(candidate_id)
        prepared.append((candidate_id, _windows(candidate_rgb, bbox)))
    return None, tuple(sorted(prepared))


def _select(diagnostics):
    supported = [diag for diag in diagnostics if diag.status == "proposal_supported"]
    if len(supported) > 1 or any(diag.status == "ambiguous" for diag in diagnostics):
        return "ambiguous", "competing_region_proposals", None
    if any(diag.status == "unavailable" for diag in diagnostics):
        return "abstain", "candidate_not_evaluable", None
    if supported:
        return (
            "proposal_supported",
            "single_supported_candidate",
            supported[0].candidate_id,
        )
    return "abstain", "no_supported_candidate", None


def inspect_region_candidates(
    reference_rgb: np.ndarray,
    reference_bbox: Box,
    candidate_rgb: np.ndarray,
    candidates: Sequence[tuple[str, Box]],
    *,
    max_hypotheses: int = MAX_HYPOTHESES,
) -> RegionSearchResult:
    """Propose shared textured subregions from complete same-class bbox sets.

    Uses half-open native xyxy rectangles and searches all predeclared windows.
    A proposal does not establish identity, visibility, freshness or calibration.
    """
    started = perf_counter()
    if type(max_hypotheses) is not int or not 1 <= max_hypotheses <= MAX_HYPOTHESES:
        return RegionSearchResult(reason="invalid_hypothesis_budget")
    reference_windows = _windows(reference_rgb, reference_bbox)
    if not reference_windows:
        return RegionSearchResult(reason="reference_unavailable")
    error, prepared = _prepare_candidates(candidate_rgb, candidates)
    if error:
        return RegionSearchResult(reason=error)
    planned = sum(len(reference_windows) * len(windows) for _, windows in prepared)
    if any(not windows for _, windows in prepared):
        diagnostics = tuple(
            RegionCandidateDiagnostic(
                candidate_id=candidate_id,
                status="abstain" if windows else "unavailable",
                reason="not_executed" if windows else "candidate_unavailable",
                hypotheses_planned=len(reference_windows) * len(windows),
            )
            for candidate_id, windows in prepared
        )
        return RegionSearchResult(
            reason="candidate_unavailable",
            hypotheses_planned=planned,
            candidates=diagnostics,
        )
    if planned > max_hypotheses:
        return RegionSearchResult(
            reason="hypothesis_budget_exceeded", hypotheses_planned=planned
        )
    references = _describe_windows(reference_rgb, reference_windows)
    diagnostics = tuple(
        _inspect_candidate(
            candidate_id, reference_rgb, references, candidate_rgb, windows
        )
        for candidate_id, windows in prepared
    )
    status, reason, selected = _select(diagnostics)
    return RegionSearchResult(
        status=status,
        reason=reason,
        candidate_id=selected,
        hypotheses_planned=planned,
        hypotheses_executed=sum(diag.hypotheses_executed for diag in diagnostics),
        descriptions_attempted=len(reference_windows)
        + sum(len(windows) for _, windows in prepared),
        candidates=diagnostics,
        elapsed_ms=(perf_counter() - started) * 1000,
    )
