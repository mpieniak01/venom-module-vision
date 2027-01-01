"""Read-only review of submitted static occupancy changes against immutable maps."""

from collections import defaultdict
from math import hypot, isclose
from typing import Annotated, Literal

from pydantic import Field

from .map_catalog import CatalogError, MapCatalog, MapRef
from .mobile_transforms import MobileTransformRecord, TransformCatalog, TransformRef
from .sources import Contract, Millis
from .spatial_map import Coordinate, Digest, GridLayer, Identifier, Status

CellIndex = tuple[
    Annotated[int, Field(ge=0, lt=2048)], Annotated[int, Field(ge=0, lt=2048)]
]
Point = tuple[Coordinate, Coordinate]
ObservationState = Literal[
    "static_occupied", "static_free", "dynamic", "occluded", "unobserved"
]
MAX_REVIEW_CELLS = 1024
MAX_OBSERVATIONS = 4096


class MapObservation(Contract):
    source_id: Identifier
    session_sha256: Digest
    evidence_sha256: Digest
    capture_clock_id: Identifier
    captured_ms: Millis
    uncertainty_ms: Millis
    transform: TransformRef
    cell: CellIndex
    local_xy: Point
    position_error_bound_m: float = Field(gt=0, le=100)
    state: ObservationState


class MapMaintenanceRequest(Contract):
    schema_version: Literal[1] = 1
    baseline: MapRef
    candidate: MapRef
    layer_id: Identifier
    evaluation_mode: Literal["measured", "synthetic"] = "measured"
    observations: tuple[MapObservation, ...] = Field(
        default=(), max_length=MAX_OBSERVATIONS
    )
    regression_controls: tuple[MapObservation, ...] = Field(
        default=(), max_length=MAX_OBSERVATIONS
    )


class ObservationReview(Contract):
    evidence_sha256: Digest
    cell: CellIndex
    state: ObservationState
    status: Literal["usable", "rejected"]
    reason: str
    transform_status: str | None = None
    transform_reason: str | None = None
    projected_xy: tuple[float, float] | None = None
    combined_bound_m: float | None = None


class CellReview(Contract):
    cell: CellIndex
    baseline_value: int
    candidate_value: int
    proposed_value: int
    supporting_sources: int
    supporting_sessions: int
    reason: str


class MapMaintenanceResult(Contract):
    schema_version: Literal[1] = 1
    mode: Literal["dry_run"] = "dry_run"
    evidence_basis: Literal["submitted"] = "submitted"
    effects: Literal["none"] = "none"
    status: Literal["blocked", "diagnostic_consistent", "no_change"]
    reasons: tuple[str, ...]
    baseline: MapRef
    candidate: MapRef
    layer_id: Identifier
    evaluation_mode: Literal["measured", "synthetic"]
    baseline_status: Status | None = None
    candidate_status: Status | None = None
    changed_cell_count: int | None = None
    proposed_change_count: int | None = None
    declared_matches_proposal: bool | None = None
    control_count: int = 0
    cells: tuple[CellReview, ...] = ()
    observations: tuple[ObservationReview, ...] = ()
    regression_controls: tuple[ObservationReview, ...] = ()
    qualified_geometry: Literal[False] = False
    map_update_allowed: Literal[False] = False
    fusion_allowed: Literal[False] = False
    world_pose_available: Literal[False] = False


def _cross(a: Point, b: Point, p: Point) -> float:
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def _within_support(points: list[Point], point: Point, bound: float) -> bool:
    """Require the entire submitted position envelope inside control support."""
    ordered = sorted(set(points))
    hull: list[Point] = []
    for sequence in (ordered, list(reversed(ordered))):
        start = len(hull)
        for value in sequence:
            while len(hull) >= start + 2 and _cross(hull[-2], hull[-1], value) <= 0:
                hull.pop()
            hull.append(value)
        hull.pop()
    return len(hull) >= 3 and all(
        _cross(a, b, point) > bound * hypot(b[0] - a[0], b[1] - a[1])
        for a, b in zip(hull, hull[1:] + hull[:1], strict=True)
    )


def _observation(
    row: MapObservation,
    request: MapMaintenanceRequest,
    grid: GridLayer,
    transforms: TransformCatalog | None,
    verified_records: dict[TransformRef, MobileTransformRecord],
) -> ObservationReview:
    review = ObservationReview(
        evidence_sha256=row.evidence_sha256,
        cell=row.cell,
        state=row.state,
        status="rejected",
        reason="transform_catalog_unavailable",
    )
    x, y = row.cell
    if x >= grid.width or y >= grid.height:
        return review.model_copy(update={"reason": "cell_outside_grid"})
    if transforms is None:
        return review
    assessed = transforms.assess(
        row.transform,
        map_ref=request.baseline,
        source_id=row.source_id,
        session_sha256=row.session_sha256,
        capture_clock_id=row.capture_clock_id,
        captured_ms=row.captured_ms,
        uncertainty_ms=row.uncertainty_ms,
        verified_records=verified_records,
    )
    review = review.model_copy(
        update={
            "transform_status": assessed.status,
            "transform_reason": assessed.reason,
        }
    )
    required = "qualified" if request.evaluation_mode == "measured" else "synthetic"
    record = assessed.record
    if assessed.status != required or record is None:
        return review.model_copy(update={"reason": "transform_not_eligible"})
    registration = record.registration
    rotation, translation, scale = (
        registration.rotation,
        registration.translation_m,
        registration.scale,
    )
    if (
        rotation is None
        or translation is None
        or scale is None
        or not isclose(scale, 1, abs_tol=1e-12)
    ):
        return review.model_copy(update={"reason": "rigid_transform_required"})
    tolerance = max(record.request.max_fit_error_m, record.request.max_check_error_m)
    bound = row.position_error_bound_m + tolerance
    controls = record.request.fit + record.request.check
    if not _within_support(
        [control.source_xy for control in controls], row.local_xy, bound
    ):
        return review.model_copy(
            update={"reason": "outside_control_support", "combined_bound_m": bound}
        )
    a, b = row.local_xy
    projected = (
        rotation[0][0] * a + rotation[0][1] * b + translation[0],
        rotation[1][0] * a + rotation[1][1] * b + translation[1],
    )
    assert grid.origin is not None and grid.step is not None
    dx = projected[0] - (grid.origin[0] + x * grid.step)
    dy = projected[1] - (grid.origin[1] + y * grid.step)
    review = review.model_copy(
        update={"projected_xy": projected, "combined_bound_m": bound}
    )
    if min(dx, dy, grid.step - dx, grid.step - dy) <= bound:
        return review.model_copy(update={"reason": "position_not_contained_in_cell"})
    return review.model_copy(
        update={"status": "usable", "reason": "submitted_position_contained"}
    )


def _independent(rows: list[MapObservation]) -> bool:
    return (
        len({row.source_id for row in rows}) >= 2
        and len({row.session_sha256 for row in rows}) >= 2
    )


def _static_value(state: ObservationState) -> int | None:
    if state == "static_occupied":
        return 1
    if state == "static_free":
        return 0
    return None


def _review_cell(
    cell: CellIndex, old: int, new: int, rows: list[MapObservation]
) -> CellReview:
    static = [row for row in rows if _static_value(row.state) is not None]
    values = {_static_value(row.state) for row in static}
    proposed = old
    if any(row.state == "dynamic" for row in rows):
        reason = "dynamic_observation"
    elif len(values) > 1:
        reason = "conflicting_static_observations"
    elif not static and any(row.state == "occluded" for row in rows):
        reason = "occluded_geometry_retained"
    elif not static:
        reason = "unobserved_geometry_retained"
    elif not _independent(static):
        reason = "insufficient_independent_static_observations"
    else:
        value = _static_value(static[0].state)
        assert value is not None
        proposed, reason = value, "independent_static_agreement"
    return CellReview(
        cell=cell,
        baseline_value=old,
        candidate_value=new,
        proposed_value=proposed,
        supporting_sources=len({row.source_id for row in static}),
        supporting_sessions=len({row.session_sha256 for row in static}),
        reason=reason,
    )


def review_map_maintenance(
    request: MapMaintenanceRequest,
    maps: MapCatalog,
    transforms: TransformCatalog | None = None,
) -> MapMaintenanceResult:
    """Compare a pending successor with submitted observations; never persist a change."""
    result = MapMaintenanceResult(
        status="blocked",
        reasons=(),
        baseline=request.baseline,
        candidate=request.candidate,
        layer_id=request.layer_id,
        evaluation_mode=request.evaluation_mode,
    )
    try:
        baseline = maps.get(request.baseline.map_id, request.baseline.revision)
        candidate = maps.get(request.candidate.map_id, request.candidate.revision)
        active = maps.active()
    except (CatalogError, OSError):
        return result.model_copy(update={"reasons": ("map_catalog_unavailable",)})
    old, new = baseline.document, candidate.document
    result = result.model_copy(
        update={"baseline_status": old.status, "candidate_status": new.status}
    )
    if (
        baseline.reference() != request.baseline
        or candidate.reference() != request.candidate
    ):
        return result.model_copy(update={"reasons": ("map_reference_mismatch",)})
    if (
        old.status != "validated"
        or active is None
        or active.reference() != request.baseline
    ):
        return result.model_copy(
            update={"reasons": ("active_validated_baseline_required",)}
        )
    if (
        new.status != "pending"
        or new.map_id != old.map_id
        or new.previous_revision != old.revision
    ):
        return result.model_copy(
            update={"reasons": ("pending_direct_successor_required",)}
        )
    if (
        old.frame.unit != "m"
        or old.frame.handedness != "right"
        or old.frame != new.frame
        or (old.building, old.level, old.room) != (new.building, new.level, new.room)
    ):
        return result.model_copy(
            update={"reasons": ("matching_metric_scope_required",)}
        )
    if old.metadata != new.metadata:
        return result.model_copy(update={"reasons": ("map_metadata_changed",)})
    old_layers = {layer.layer_id: layer for layer in old.layers}
    new_layers = {layer.layer_id: layer for layer in new.layers}
    grid, successor = (
        old_layers.pop(request.layer_id, None),
        new_layers.pop(request.layer_id, None),
    )
    if not isinstance(grid, GridLayer) or not isinstance(successor, GridLayer):
        return result.model_copy(
            update={"reasons": ("metric_occupancy_grid_required",)}
        )
    if old_layers != new_layers:
        return result.model_copy(update={"reasons": ("unrelated_layer_changed",)})
    old_sources = {
        (source.source_id, source.revision): source for source in old.sources
    }
    new_sources = {
        (source.source_id, source.revision): source for source in new.sources
    }
    if any(new_sources.get(key) != source for key, source in old_sources.items()):
        return result.model_copy(
            update={"reasons": ("existing_source_revision_changed",)}
        )
    if (
        successor.status != "pending"
        or grid.origin is None
        or grid.step is None
        or (
            grid.width,
            grid.height,
            grid.origin,
            grid.step,
            grid.semantic,
            grid.legend,
            grid.metadata,
        )
        != (
            successor.width,
            successor.height,
            successor.origin,
            successor.step,
            successor.semantic,
            successor.legend,
            successor.metadata,
        )
    ):
        return result.model_copy(update={"reasons": ("unchanged_grid_basis_required",)})
    if grid.raw_cells_base64 is not None or successor.raw_cells_base64 is not None:
        return result.model_copy(
            update={"reasons": ("raw_provider_grid_requires_separate_review",)}
        )

    changed_count = 0
    changed_cells: set[CellIndex] = set()
    for index, (before, after) in enumerate(
        zip(grid.cells, successor.cells, strict=True)
    ):
        if before != after:
            changed_count += 1
            if changed_count <= MAX_REVIEW_CELLS:
                changed_cells.add((index % grid.width, index // grid.width))
    result = result.model_copy(update={"changed_cell_count": changed_count})
    all_rows = request.observations + request.regression_controls
    if len({row.evidence_sha256 for row in all_rows}) != len(all_rows):
        return result.model_copy(update={"reasons": ("reused_evidence",)})
    observed_cells = {
        row.cell
        for row in request.observations
        if row.cell[0] < grid.width and row.cell[1] < grid.height
    }
    if (
        changed_count > MAX_REVIEW_CELLS
        or len(changed_cells | observed_cells) > MAX_REVIEW_CELLS
    ):
        return result.model_copy(update={"reasons": ("review_cell_limit_exceeded",)})

    verified_records: dict[TransformRef, MobileTransformRecord] = {}
    reviews = [
        _observation(row, request, grid, transforms, verified_records)
        for row in all_rows
    ]
    registration_evidence = {
        control.evidence_sha256
        for record in verified_records.values()
        for control in record.request.fit + record.request.check
    }
    reviews = [
        review.model_copy(
            update={"status": "rejected", "reason": "registration_evidence_reused"}
        )
        if review.evidence_sha256 in registration_evidence
        else review
        for review in reviews
    ]
    observation_reviews = tuple(reviews[: len(request.observations)])
    control_reviews = reviews[len(request.observations) :]
    by_cell: dict[CellIndex, list[MapObservation]] = defaultdict(list)
    for row, review in zip(request.observations, observation_reviews, strict=True):
        if review.status == "usable":
            by_cell[row.cell].append(row)
    cells = tuple(
        _review_cell(
            cell,
            grid.cells[cell[1] * grid.width + cell[0]],
            successor.cells[cell[1] * grid.width + cell[0]],
            by_cell[cell],
        )
        for cell in sorted(changed_cells | observed_cells)
    )
    proposed_count = sum(cell.proposed_value != cell.baseline_value for cell in cells)
    matches = all(cell.candidate_value == cell.proposed_value for cell in cells)
    reasons = []
    if any(review.status != "usable" for review in observation_reviews):
        reasons.append("observation_rejected")
    if not matches:
        reasons.append("candidate_differs_from_proposal")
    observation_sessions = {row.session_sha256 for row in request.observations}
    valid_controls = []
    for review_index, (row, review) in enumerate(
        zip(request.regression_controls, control_reviews, strict=True)
    ):
        if review.status != "usable":
            continue
        index = row.cell[1] * grid.width + row.cell[0]
        value = _static_value(row.state)
        if row.session_sha256 in observation_sessions:
            reason = "regression_session_reused"
        elif value != grid.cells[index] or value != successor.cells[index]:
            reason = "regression_static_cell_mismatch"
        else:
            valid_controls.append(row)
            continue
        control_reviews[review_index] = review.model_copy(
            update={"status": "rejected", "reason": reason}
        )
    if len(valid_controls) != len(request.regression_controls):
        reasons.append("regression_control_rejected")
    if (changed_count or proposed_count) and (
        len({row.cell for row in valid_controls}) < 2
        or not _independent(valid_controls)
    ):
        reasons.append("insufficient_independent_regression_controls")
    # The active pointer can change while submitted evidence is reviewed.
    try:
        current = maps.active()
        if current is None or current.reference() != request.baseline:
            reasons.append("active_baseline_changed")
    except (CatalogError, OSError):
        reasons.append("map_catalog_unavailable")
    if transforms is not None and not transforms.records_current(verified_records):
        reasons.append("transform_records_changed")
    status = (
        "blocked"
        if reasons
        else "diagnostic_consistent"
        if changed_count
        else "no_change"
    )
    return result.model_copy(
        update={
            "status": status,
            "reasons": tuple(reasons),
            "proposed_change_count": proposed_count,
            "declared_matches_proposal": matches,
            "control_count": len(valid_controls),
            "cells": cells,
            "observations": observation_reviews,
            "regression_controls": tuple(control_reviews),
        }
    )
