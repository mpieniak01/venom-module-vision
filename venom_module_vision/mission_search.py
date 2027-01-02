"""One offline object-search decision for a bounded, named set of regions.

Callers supply the active frames, calibrated coverage and target-specific
verification, all in one mission clock and map revision. The selector neither
classifies images nor treats a detection label as proof of identity. An
'observe' result names a viewpoint for the route planner, never an actuator.
"""

from math import isfinite
from typing import Annotated, Literal

from pydantic import Field, model_validator

from .mission_route import MAX_GRID_SIDE
from .object_contracts import ObjectId
from .object_observations import Box, FrameRef
from .sources import Contract, Id, Millis
from .spatial_map import Identifier, Label

Regions = Annotated[list[Id], Field(max_length=128)]


def search_source_allowed(robot: str, source_id: str) -> bool:
    return source_id == "xiaomi" or source_id == {
        "rider-pi": "rider",
        "loona": "loona",
    }.get(robot)


class SearchTarget(Contract):
    description: Label | None = None
    category: Identifier | None = None
    object_id: ObjectId | None = None
    selection_id: Identifier | None = None

    @model_validator(mode="after")
    def check_target(self):
        if not (
            self.description or self.category or self.object_id or self.selection_id
        ):
            raise ValueError("search_target_required")
        if self.object_id and self.selection_id:
            raise ValueError("search_single_identity_required")
        return self


class SearchView(Contract):
    """Expected visibility from a feasible pose, not verified coverage."""

    id: Id
    x: int = Field(ge=0, le=MAX_GRID_SIDE - 1)
    y: int = Field(ge=0, le=MAX_GRID_SIDE - 1)
    heading: int = Field(ge=0, le=7)
    regions: Regions = Field(min_length=1)


class SearchVisit(Contract):
    """Actual coverage after a visit. An occluded view can cover nothing."""

    view_id: Id
    checked_ms: Millis
    checked_regions: Regions = Field(default_factory=list)


class SearchCandidate(Contract):
    bbox: Box
    region: Id
    place: Label | None = None
    description: Label | None = None
    category: Identifier | None = None
    catalog_object_id: ObjectId | None = None
    selection_id: Identifier | None = None
    association_status: Literal["confirmed", "unknown", "ambiguous"] = "unknown"
    verified: bool = False


class SearchFrame(Contract):
    """Only qualified, fresh frames can add coverage or confirm a match."""

    frame_ref: FrameRef
    qualified: bool = False
    uncertainty_ms: Millis | None = None
    checked_regions: Regions = Field(default_factory=list)
    candidates: list[SearchCandidate] = Field(default_factory=list, max_length=64)

    @model_validator(mode="after")
    def check_frame(self):
        ref = self.frame_ref
        if ref.source_id not in {"xiaomi", "loona", "rider"}:
            raise ValueError("search_source_invalid")
        boxes = set()
        for candidate in self.candidates:
            x1, y1, x2, y2 = candidate.bbox
            if not (x1 < x2 <= ref.width and y1 < y2 <= ref.height):
                raise ValueError("search_bbox_invalid")
            key = tuple(candidate.bbox)
            if key in boxes:
                raise ValueError("search_duplicate_detection")
            boxes.add(key)
        return self


class SearchRequest(Contract):
    target: SearchTarget
    regions: Regions = Field(min_length=1)
    views: list[SearchView] = Field(default_factory=list, max_length=12)
    history: list[SearchVisit] = Field(default_factory=list, max_length=48)
    frames: list[SearchFrame] = Field(default_factory=list, max_length=3)
    last_region: Id | None = None
    now_ms: Millis
    started_ms: Millis
    timeout_ms: int = Field(default=60_000, ge=1, le=3_600_000)
    max_visits: int = Field(default=12, ge=1, le=48)
    max_age_ms: int = Field(default=1000, ge=1, le=5000)

    @model_validator(mode="after")
    def check_scope(self):
        regions = set(self.regions)
        if len(regions) != len(self.regions) or (
            self.last_region and self.last_region not in regions
        ):
            raise ValueError("search_regions_invalid")

        def check_subset(subset):
            if len(set(subset)) != len(subset) or not regions.issuperset(subset):
                raise ValueError("search_region_out_of_scope")

        views = {v.id: v for v in self.views}
        if len(views) != len(self.views):
            raise ValueError("search_duplicate_view")
        for view in self.views:
            check_subset(view.regions)
        if self.started_ms > self.now_ms:
            raise ValueError("search_clock_invalid")
        previous = self.started_ms
        for visit in self.history:
            if (
                visit.view_id not in views
                or not set(visit.checked_regions).issubset(views[visit.view_id].regions)
                or not previous <= visit.checked_ms <= self.now_ms
            ):
                raise ValueError("search_history_invalid")
            check_subset(visit.checked_regions)
            previous = visit.checked_ms
        if len({f.frame_ref.source_id for f in self.frames}) != len(self.frames):
            raise ValueError("search_one_frame_per_source")
        for frame in self.frames:
            check_subset(frame.checked_regions)
            if any(c.region not in regions for c in frame.candidates):
                raise ValueError("search_candidate_out_of_scope")
        return self


class SearchMatch(Contract):
    frame_ref: FrameRef
    candidate: SearchCandidate


class SearchResult(Contract):
    status: Literal[
        "observe",
        "found",
        "ambiguous",
        "unconfirmed",
        "incomplete",
        "not_found",
        "limit",
    ]
    reason: Id
    view_id: Id | None = None
    match: SearchMatch | None = None
    checked_regions: Regions
    unseen_regions: Regions


def _normalized(text: str | None) -> str:
    return " ".join((text or "").casefold().split())


def _evidence(target: SearchTarget, item: SearchCandidate) -> str:
    """A matching class alone never authenticates a specific instance."""
    wanted = target.object_id or target.selection_id
    actual = item.catalog_object_id if target.object_id else item.selection_id
    confirmed = item.association_status == "confirmed"
    if wanted and actual and confirmed and actual != wanted:
        return "irrelevant"
    category = target.category and target.category == item.category
    description = target.description and _normalized(target.description) == _normalized(
        item.description
    )
    identity = wanted and actual == wanted
    if not (category or description or identity):
        return "irrelevant"
    if not identity and (
        (target.category and item.category and not category)
        or (target.description and item.description and not description)
    ):
        return "irrelevant"
    if item.association_status == "ambiguous":
        return "ambiguous"
    if (
        item.verified
        and item.place
        and (not wanted or (identity and confirmed))
        and (not target.category or category)
        and (not target.description or description)
    ):
        return "confirmed"
    return "possible"


def _fresh(request: SearchRequest, frame: SearchFrame) -> bool:
    captured = frame.frame_ref.captured_ms
    return (
        frame.qualified
        and frame.uncertainty_ms is not None
        and request.started_ms <= captured - frame.uncertainty_ms
        and captured + frame.uncertainty_ms <= request.now_ms
        and request.now_ms - captured + frame.uncertainty_ms <= request.max_age_ms
    )


def _next_view(
    request: SearchRequest,
    costs: dict[str, float],
    unseen: set[str],
    clues: dict[str, float],
    remaining_ms: float,
) -> tuple[str, str, str | None] | None:
    visited = {visit.view_id: visit.checked_ms for visit in request.history}
    options = []
    over_budget = False
    for view in request.views:
        cost = costs.get(view.id)
        if type(cost) not in (int, float) or not isfinite(cost) or cost < 0:
            continue
        last = visited.get(view.id, -1)
        evidence = sum(clues.get(region, -1) > last for region in view.regions)
        new = len(unseen.intersection(view.regions))
        if not evidence and (not new or view.id in visited):
            continue
        if cost * 1000 >= remaining_ms:
            over_budget = True
            continue
        # Gain per travel second, with a nominal second for observation.
        hint = request.last_region in view.regions and request.last_region in unseen
        gain = new + evidence + int(hint)
        options.append((-gain / (1 + cost), cost, view.id))
    if options:
        return "observe", "inspect_view", min(options)[2]
    if over_budget:
        return "limit", "travel_time_exceeds_budget", None
    return None


def _assess_frames(request: SearchRequest):
    """Separate full negative inspections from positive or uncertain evidence.

    Compare exposure intervals, independent of input order. A later empty
    review retires an older claim. Overlap leaves the claim unresolved.
    """
    target = request.target
    if (
        (target.object_id or target.selection_id)
        and not target.category
        and not target.description
    ):
        # Even with an ID-only request, compare unresolved lookalikes to the
        # class of the identified item. This cannot authenticate a new ID.
        categories = {
            c.category
            for frame in request.frames
            if _fresh(request, frame)
            for c in frame.candidates
            if _evidence(target, c) == "confirmed"
        }
        if len(categories) == 1 and None not in categories:
            target = target.model_copy(update={"category": categories.pop()})
    empty = {
        region: (visit.checked_ms, visit.checked_ms)
        for visit in request.history
        for region in visit.checked_regions
    }
    checked = set(empty)
    observations = []
    disputed = {}
    for frame in request.frames:
        captured = frame.frame_ref.captured_ms
        evidence = [
            (item, strength)
            for item in frame.candidates
            if (strength := _evidence(target, item)) != "irrelevant"
        ]
        if not _fresh(request, frame):
            # A recent disputed sighting cannot add coverage or a clue for
            # travel. Nor is it safe to return an older location as current.
            if (
                evidence
                and max(request.started_ms, request.now_ms - request.max_age_ms)
                <= captured
                <= request.now_ms
            ):
                # Without a clock bound a different source cannot prove
                # its observation was later. Do not invent a zero error.
                upper = (
                    request.now_ms
                    if frame.uncertainty_ms is None
                    else captured + frame.uncertainty_ms
                )
                for item, _ in evidence:
                    disputed[item.region] = max(disputed.get(item.region, -1), upper)
            continue
        assert frame.uncertainty_ms is not None
        lower = captured - frame.uncertainty_ms
        upper = captured + frame.uncertainty_ms
        checked.update(frame.checked_regions)
        for region in set(frame.checked_regions) - {
            item.region for item, _ in evidence
        }:
            earliest, latest = empty.get(region, (-1, -1))
            empty[region] = max(earliest, lower), max(latest, upper)
        observations.append((frame.frame_ref, lower, upper, evidence))
    # Only a definitely later complete inspection can retire a disputed
    # sighting in this region. A stale negative cannot prove absence.
    disputed_absence = any(
        empty.get(region, (-1, -1))[0] <= end for region, end in disputed.items()
    )
    # A later empty review in one region cannot re-confirm a location
    # elsewhere that predates the disputed observation.
    uncertain_until = max(disputed.values(), default=-1)
    return checked, empty, observations, uncertain_until, disputed_absence


def decide_search(request: SearchRequest, costs: dict[str, float]) -> SearchResult:
    """Decide on current evidence. Missing route costs mean unreachable views."""
    checked, empty, observations, uncertain_until, disputed_absence = _assess_frames(
        request
    )
    matches = []
    clues: dict[str, float] = {}
    ambiguous = False
    for ref, lower, upper, evidence in observations:
        relevant = 0
        for candidate, strength in evidence:
            earliest, latest = empty.get(candidate.region, (-1, -1))
            if earliest > upper:
                # The inspection rules out this location. It does not revive
                # any earlier sighting, even one from another region.
                uncertain_until = max(uncertain_until, upper)
                continue
            relevant += 1
            clues[candidate.region] = max(clues.get(candidate.region, -1), lower)
            if strength == "confirmed" and lower > latest:
                matches.append((lower, SearchMatch(frame_ref=ref, candidate=candidate)))
            else:
                uncertain_until = max(uncertain_until, upper)
            ambiguous |= strength == "ambiguous"
        if relevant > 1:
            ambiguous = True
            uncertain_until = max(uncertain_until, upper)
    unseen = set(request.regions) - checked

    def result(status, reason, view_id=None, match=None):
        return SearchResult(
            status=status,
            reason=reason,
            view_id=view_id,
            match=match,
            checked_regions=sorted(checked),
            unseen_regions=sorted(unseen),
        )

    remaining_ms = request.timeout_ms - (request.now_ms - request.started_ms)
    if remaining_ms <= 0:
        return result("limit", "timeout")
    specific = request.target.object_id or request.target.selection_id
    locations = {
        (m.candidate.region, _normalized(m.candidate.place)) for _, m in matches
    }
    conflicting = len(locations) > 1
    if matches and not conflicting:
        current = [match for lower, match in matches if lower > uncertain_until]
        if current:
            match = min(
                current,
                key=lambda m: (
                    -m.frame_ref.captured_ms,
                    m.frame_ref.source_id,
                    m.candidate.bbox,
                ),
            )
            return result("found", "confirmed_observation", match=match)
    if not unseen and not clues:
        if disputed_absence:
            return result("unconfirmed", "insufficient_evidence")
        return result("not_found", "all_regions_checked")
    if len(request.history) >= request.max_visits:
        return result("limit", "visit_limit")
    next_step = _next_view(request, costs, unseen, clues, remaining_ms)
    if next_step:
        return result(*next_step)
    if conflicting or ambiguous or (specific and len(clues) > 1):
        return result("ambiguous", "identity_unresolved")
    if clues:
        return result("unconfirmed", "insufficient_evidence")
    return result("incomplete", "no_reachable_new_view")
