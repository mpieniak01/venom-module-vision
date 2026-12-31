"""Replay inspected viewpoints against a frozen Vision catalogue, offline.

Input is the metadata subset of each Vision Frame, plus an independent review
of visible regions and tracks in that exact preview. One row per visit, with
times aligned to the mission clock. The mission start pose is the current pose.
Neither a remembered box nor a catalogue placement locates an object today.
"""

from itertools import combinations, pairwise
from typing import Literal

from pydantic import ConfigDict, Field, model_validator

from .mission import Mission, Preview, preview
from .mission_search import (
    SearchCandidate,
    SearchFrame,
    SearchRequest,
    SearchVisit,
    _evidence,
    _fresh,
    search_source_allowed,
)
from .object_contracts import ObjectId, ObjectRecord, Revision
from .object_memory import ObjectMemory
from .object_observations import Box, FrameRef, ObservationBuffer, Track
from .object_taxonomy import resolve_label
from .sources import Contract, Id, Millis
from .spatial_map import Identifier, Label


def _inside(box, bounds):
    x, y, u, v = box
    return bounds[0] <= x < u <= bounds[2] and bounds[1] <= y < v <= bounds[3]


def _overlap(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _covered_area(boxes):
    """Union of occluders, without allocating an image or counting overlaps twice."""
    area = 0
    edges = sorted({x for box in boxes for x in (box[0], box[2])})
    for left, right in pairwise(edges):
        bottom = 0
        for top, end in sorted((y, v) for x, y, u, v in boxes if x <= left < u):
            area += (right - left) * max(0, end - max(top, bottom))
            bottom = max(bottom, end)
    return area


class Region(Contract):
    id: Id
    place: Label
    bbox: Box
    occluded: list[Box] = Field(default_factory=list, max_length=32)
    reviewed: bool = False  # Entire named region was inspected for this target.


class Review(Contract):
    """Independent confirmation on this frame. Selection IDs are never inferred."""

    track_id: Track
    description: Label | None = None
    selection_id: Identifier | None = None


class VisionRow(Contract):
    # Project actual Vision metadata, discarding presentation fields.
    model_config = ConfigDict(extra="ignore")


class Detection(VisionRow):
    track_id: Track
    label: Label
    score: float = Field(ge=0, le=1)
    bbox: Box
    category_id: Identifier | None = None
    catalog_object_id: ObjectId | None = None
    catalog_revision: Revision | None = None
    association_status: str = "unknown"


class Quality(VisionRow):
    state: Id
    limited_view: bool = False


class Camera(VisionRow):
    state: Id


class Inspection(Contract):
    view_id: Id
    frame_ref: FrameRef
    profile: Id
    quality: Quality
    camera: Camera
    objects: list[Detection] = Field(max_length=64)
    assessed_ms: Millis
    uncertainty_ms: Millis | None = None
    regions: list[Region] = Field(max_length=32)
    reviews: list[Review] = Field(default_factory=list, max_length=64)

    @model_validator(mode="after")
    def check_pixels(self):
        ref = self.frame_ref
        bounds = [0, 0, ref.width, ref.height]
        tracks = {o.track_id for o in self.objects}
        reviewed = {o.track_id for o in self.reviews}
        if (
            len(tracks) != len(self.objects)
            or len(reviewed) != len(self.reviews)
            or not reviewed <= tracks
        ):
            raise ValueError("explore_invalid_track")
        if len({tuple(o.bbox) for o in self.objects}) != len(self.objects) or any(
            not _inside(o.bbox, bounds) for o in self.objects
        ):
            raise ValueError("explore_invalid_detection")
        if len({r.id for r in self.regions}) != len(self.regions) or any(
            _overlap(a.bbox, b.bbox) for a, b in combinations(self.regions, 2)
        ):
            raise ValueError("explore_ambiguous_region")
        for r in self.regions:
            if not _inside(r.bbox, bounds) or any(
                not _inside(b, r.bbox) for b in r.occluded
            ):
                raise ValueError("explore_invalid_mask")
        return self


class ExploreRequest(Contract):
    mission: Mission
    catalog: list[ObjectRecord] = Field(default_factory=list, max_length=128)
    observations: list[Inspection] = Field(min_length=1, max_length=48)

    @model_validator(mode="after")
    def check_log(self):
        search = self.mission.search
        if not search or search.frames or search.history:
            raise ValueError("explore_empty_search_log_required")
        catalog = {o.object_id: o for o in self.catalog}
        if len(catalog) != len(self.catalog):
            raise ValueError("explore_duplicate_record")
        if search.target.object_id:
            record = catalog.get(search.target.object_id)
            if (
                not record
                or record.state != "active"
                or search.target.category not in (None, record.category_id)
            ):
                raise ValueError("explore_invalid_target")
        views = {v.id: v for v in search.views}
        previous = {}
        last = search.started_ms
        for row in self.observations:
            ref = row.frame_ref
            if not search_source_allowed(self.mission.robot, ref.source_id):
                raise ValueError("explore_source")
            if row.view_id not in views or any(
                r.id not in views[row.view_id].regions for r in row.regions
            ):
                raise ValueError("explore_region_scope")
            if not last <= ref.captured_ms <= row.assessed_ms <= search.now_ms:
                raise ValueError("explore_clock")
            last = row.assessed_ms
            prev = previous.get(ref.source_id)
            if prev and (
                prev.profile != row.profile
                or ObservationBuffer._stream(ref)
                != ObservationBuffer._stream(prev.frame_ref)
                or ref.sequence <= prev.frame_ref.sequence
                or ref.captured_ms <= prev.frame_ref.captured_ms
                or (
                    ref.source_frame
                    and prev.frame_ref.source_frame
                    and ref.source_frame.sequence
                    <= prev.frame_ref.source_frame.sequence
                )
            ):
                raise ValueError("explore_stream_changed")
            previous[ref.source_id] = row
        return self


class Coverage(Contract):
    view_id: Id
    region: Id
    visible_pixels: int
    total_pixels: int
    checked: bool


class Observation(Contract):
    view_id: Id
    frame_ref: FrameRef
    qualified: bool
    observed_tracks: list[Track]
    candidates: list[SearchCandidate]


class ExploreResult(Contract):
    mode: Literal["offline"] = "offline"
    preview: Preview
    coverage: list[Coverage]
    observations: list[Observation]


def _candidate(row, obj, region, observed, catalog):
    review = next((r for r in row.reviews if r.track_id == obj.track_id), None)
    mapped = resolve_label("vision", row.profile, obj.label)
    category = obj.category_id or (mapped.category_id if mapped else None)
    visible = _inside(obj.bbox, region.bbox) and not any(
        _overlap(obj.bbox, b) for b in region.occluded
    )
    verified = (
        visible
        and review is not None
        and observed
        and obj.association_status not in {"revoked", "ambiguous"}
    )
    record = catalog.get(obj.catalog_object_id)
    linked = (
        verified
        and record is not None
        and record.state == "active"
        and obj.association_status == "confirmed"
        and obj.catalog_revision == record.revision
        and record.category_id == category
    )
    selected = review.selection_id if review else None
    ambiguous = obj.association_status == "ambiguous" or not observed
    return SearchCandidate(
        bbox=obj.bbox,
        region=region.id,
        place=region.place if visible else None,
        category=category,
        description=review.description if review else None,
        selection_id=selected,
        # A selection confirms only that selection, never an unrelated catalogue ID.
        catalog_object_id=obj.catalog_object_id if linked or not selected else None,
        association_status="confirmed"
        if linked or (selected and verified)
        else ("ambiguous" if ambiguous else "unknown"),
        verified=verified,
    )


def _inspect(row, search, memory, catalog, previous_assessment, target):
    ref = row.frame_ref
    states = memory.update(
        sequence=ref.sequence,
        captured_ms=ref.captured_ms,
        quality="limited_view" if row.quality.limited_view else row.quality.state,
        camera_state=row.camera.state,
        objects=[o.model_dump() for o in row.objects],
    )
    observed = [s["track_id"] for s in states if s["status"] == "observed"]
    frame = SearchFrame(
        frame_ref=ref,
        uncertainty_ms=row.uncertainty_ms,
        qualified=row.quality.state == "ok"
        and not row.quality.limited_view
        and row.camera.state == "stable",
    )
    # History may supersede evidence from another camera only when
    # the whole exposure follows the previous inspection.
    ordered = previous_assessment is None or (
        row.uncertainty_ms is not None
        and ref.captured_ms - row.uncertainty_ms > previous_assessment
    )
    qualified = ordered and _fresh(
        search.model_copy(update={"now_ms": row.assessed_ms}), frame
    )
    candidates = []
    partial = set()
    coverage = []
    for region in row.regions:
        x, y, u, v = region.bbox
        total = (u - x) * (v - y)
        visible = total - _covered_area(region.occluded)
        checked = qualified and region.reviewed and visible == total
        for obj in row.objects:
            if not _overlap(obj.bbox, region.bbox):
                continue
            if not _inside(obj.bbox, region.bbox):
                checked = False
                # A cut-off object can reopen a region but has no reliable
                # location. Do not emit it as a candidate for either side.
                if (
                    _evidence(target, _candidate(row, obj, region, False, catalog))
                    != "irrelevant"
                ):
                    partial.add(region.id)
                continue
            # An uncertain frame can invalidate an old claim, never verify one.
            candidates.append(
                _candidate(
                    row, obj, region, qualified and obj.track_id in observed, catalog
                )
            )
        coverage.append(
            Coverage(
                view_id=row.view_id,
                region=region.id,
                visible_pixels=visible,
                total_pixels=total,
                checked=checked,
            )
        )
    return (
        Observation(
            view_id=row.view_id,
            frame_ref=ref,
            qualified=qualified,
            observed_tracks=observed,
            candidates=candidates,
        ),
        coverage,
        partial,
    )


def _active_frames(request, frames, last_exclusion, sightings):
    search = request.mission.search
    assert search is not None
    # Remember the time of discarded evidence, never its position. Replacing
    # a camera frame or clearing a region cannot revive a prior location.
    retained = {i for i, _ in frames.values()}
    disputed_until = -1
    for i, region_id in sightings:
        if region_id and i in retained and last_exclusion.get(region_id, -1) <= i:
            continue
        row = request.observations[i]
        captured = row.frame_ref.captured_ms
        if search.now_ms - captured <= search.max_age_ms:
            end = (
                search.now_ms
                if row.uncertainty_ms is None
                else captured + row.uncertainty_ms
            )
            disputed_until = max(disputed_until, end)

    active = []
    for i, frame in frames.values():
        newer = (
            frame.uncertainty_ms is not None
            and frame.frame_ref.captured_ms - frame.uncertainty_ms > disputed_until
        )
        candidates = [
            c if newer else c.model_copy(update={"verified": False})
            for c in frame.candidates
            if last_exclusion.get(c.region, -1) <= i
        ]
        active.append(
            frame.model_copy(
                update={
                    "checked_regions": [
                        r
                        for r in frame.checked_regions
                        if last_exclusion.get(r, -1) <= i
                    ],
                    "candidates": candidates,
                }
            )
        )
    return active


def explore(request: ExploreRequest) -> ExploreResult:
    search = request.mission.search
    assert search is not None
    catalog = {o.object_id: o for o in request.catalog}
    target = search.target
    if target.object_id:
        target = target.model_copy(
            update={"category": catalog[target.object_id].category_id}
        )
    memory = {}
    frames = {}
    last_exclusion = {}
    sightings = []
    observations = []
    coverage = []
    history = []
    cleared = {}
    hint = search.last_region
    for i, row in enumerate(request.observations):
        ref = row.frame_ref
        if ref.source_id not in memory:
            memory[ref.source_id] = ObjectMemory(
                source_id=ref.source_id,
                session_id=ref.session_id,
                profile=row.profile,
                epoch=ref.epoch,
            )
        observation, measured, partial = _inspect(
            row,
            search,
            memory[ref.source_id],
            catalog,
            history[-1].checked_ms if history else None,
            target,
        )
        observations.append(observation)
        coverage.extend(measured)
        frames[ref.source_id] = (
            i,
            SearchFrame(
                frame_ref=ref,
                qualified=observation.qualified,
                uncertainty_ms=row.uncertainty_ms,
                candidates=observation.candidates,
                checked_regions=[r.region for r in measured if r.checked],
            ),
        )
        for region in measured:
            if region.checked:
                cleared[region.region] = i
        # A previous hit is a hint, never a current match or a negative search.
        confirmed = set()
        for region_id in partial:
            cleared.pop(region_id, None)
        if partial:
            sightings.append((i, None))
        for candidate in observation.candidates:
            strength = _evidence(target, candidate)
            if strength != "irrelevant":
                cleared.pop(candidate.region, None)
                sightings.append((i, candidate.region))
            if strength == "confirmed":
                confirmed.add(candidate.region)
                hint = candidate.region
        for region in measured:
            if region.region not in confirmed:
                last_exclusion[region.region] = i
        history.append(SearchVisit(view_id=row.view_id, checked_ms=row.assessed_ms))
    visits = [
        visit.model_copy(
            update={"checked_regions": [r for r, j in cleared.items() if j == i]}
        )
        for i, visit in enumerate(history)
    ]
    active = _active_frames(request, frames, last_exclusion, sightings)
    mission_search = SearchRequest.model_validate(
        {
            **search.model_dump(),
            "target": target,
            "frames": active,
            "history": visits,
            "last_region": hint,
        }
    )
    plan = preview(request.mission.model_copy(update={"search": mission_search}))
    return ExploreResult(preview=plan, coverage=coverage, observations=observations)
