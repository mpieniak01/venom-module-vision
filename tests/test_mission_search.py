"""Offline object search. No contact with cameras, maps, or motor controllers."""

import pytest
from pydantic import ValidationError

from venom_module_vision.mission_search import SearchRequest, decide_search

OBJECT_ID = "c" * 32
DESCRIPTION = "czerwony kubek"
FIRST = {"id": "a", "x": 1, "y": 2, "heading": 0, "regions": ["table"]}
SECOND = {"id": "b", "x": 3, "y": 4, "heading": 7, "regions": ["window"]}
VISIT = {"view_id": "a", "checked_ms": 1800, "checked_regions": ["table"]}


def request(**changes):
    defaults = {
        "target": {"description": DESCRIPTION},
        "regions": ["table", "window"],
        "started_ms": 500,
        "now_ms": 2000,
    }
    return SearchRequest.model_validate(defaults | changes)


def frame(*candidates, source="xiaomi", captured=1900, **changes):
    return {
        "frame_ref": {
            "source_id": source,
            "device_id": "dev",
            "session_id": "s1",
            "epoch": "epoch1",
            "sequence": 42,
            "captured_ms": captured,
            "sha256": "0" * 64,
            "width": 640,
            "height": 360,
        },
        "candidates": list(candidates),
        "qualified": True,
        "uncertainty_ms": 20,
    } | changes


def item(**changes):
    return {
        "description": " CZERWONY   Kubek ",
        "category": "cup",
        "bbox": [20, 10, 30, 60],
        "region": "table",
        "place": "na stole",
        "verified": True,
    } | changes


@pytest.mark.parametrize("source", ["xiaomi", "loona", "rider"])
def test_found_without_travel_requires_frame_and_location(source):
    current = frame(item(), source=source)
    req = request(views=[FIRST], frames=[current], last_region="window")
    result = decide_search(req, {"a": 0.1})
    assert result.status == "found"
    assert result.view_id is None
    assert (
        result.match.frame_ref.model_dump(exclude_none=True, exclude_defaults=True)
        == current["frame_ref"]
    )
    assert result.match.candidate.bbox == [20, 10, 30, 60]
    assert result.match.candidate.place == "na stole"


@pytest.mark.parametrize(
    "target,evidence",
    [
        ({"category": "cup"}, {}),
        ({"object_id": OBJECT_ID}, {"catalog_object_id": OBJECT_ID}),
        ({"selection_id": "picked-42"}, {"selection_id": "picked-42"}),
    ],
)
def test_exact_confirmed_match_and_freshest_evidence(target, evidence):
    candidate = item(**evidence, association_status="confirmed")
    result = decide_search(
        request(
            target=target,
            frames=[frame(candidate), frame(candidate, source="loona", captured=1950)],
        ),
        {},
    )
    assert result.status == "found"
    assert result.match.frame_ref.source_id == "loona"


@pytest.mark.parametrize(
    "unusable",
    [
        frame(item(), qualified=False),
        frame(item(), uncertainty_ms=None),
        frame(item(), uncertainty_ms=901),
        frame(item(), captured=490),
        frame(item(), captured=2001),
        frame(item(), captured=1990, uncertainty_ms=20),
        frame(item(), captured=900),
    ],
)
def test_unqualified_evidence_cannot_add_coverage_or_success(unusable):
    req = request(frames=[unusable | {"checked_regions": ["table", "window"]}])
    result = decide_search(req, {})
    assert result.status == "incomplete"
    assert result.unseen_regions == ["table", "window"]
    assert result.match is None


@pytest.mark.parametrize(
    "target,candidate,expected",
    [
        ({"category": "chair"}, item(), "not_found"),
        ({"description": DESCRIPTION}, item(place=None), "unconfirmed"),
        ({"description": DESCRIPTION}, item(verified=False), "unconfirmed"),
        (
            {"category": "cup", "description": DESCRIPTION},
            item(description=None),
            "unconfirmed",
        ),
        (
            {"category": "cup", "description": DESCRIPTION},
            item(description="blue cup"),
            "not_found",
        ),
        ({"category": "cup", "object_id": OBJECT_ID}, item(), "unconfirmed"),
        ({"object_id": OBJECT_ID}, item(catalog_object_id=OBJECT_ID), "unconfirmed"),
        (
            {"category": "cup", "object_id": OBJECT_ID},
            item(catalog_object_id="a" * 32, association_status="confirmed"),
            "not_found",
        ),
        (
            {"selection_id": "selected", "category": "cup"},
            item(association_status="ambiguous"),
            "ambiguous",
        ),
    ],
)
def test_unconfirmed_or_negative_evidence(target, candidate, expected):
    req = request(
        target=target, frames=[frame(candidate, checked_regions=["table", "window"])]
    )
    result = decide_search(req, {})
    assert result.status == expected
    assert result.match is None


@pytest.mark.parametrize("confirmed", [True, False])
def test_similar_objects_in_same_region_do_not_confirm_unique_identity(confirmed):
    proof = (
        {"catalog_object_id": OBJECT_ID, "association_status": "confirmed"}
        if confirmed
        else {}
    )
    first = item(**proof)
    second = item(**proof, bbox=[34, 10, 44, 60])
    req = request(
        target={"object_id": OBJECT_ID, "category": "cup"},
        frames=[frame(first, second)],
    )
    assert decide_search(req, {}).status == "ambiguous"


def test_conflicting_locations_request_another_look_before_reporting():
    proof = item(catalog_object_id=OBJECT_ID, association_status="confirmed")
    req = request(
        target={"object_id": OBJECT_ID},
        views=[FIRST, SECOND],
        frames=[
            frame(proof, checked_regions=["table", "window"]),
            frame(
                proof | {"region": "window", "place": "na parapecie"}, source="rider"
            ),
        ],
    )
    assert decide_search(req, {}).status == "ambiguous"
    result = decide_search(req, {"b": 3, "a": 2})
    assert result.status == "observe" and result.view_id == "a"


def test_coverage_cost_hint_and_deterministic_tie():
    req = request(views=[SECOND, FIRST])
    assert decide_search(req, {"a": 1, "b": 1}).view_id == "a"
    assert (
        decide_search(
            request(views=[FIRST, SECOND], last_region="window"), {"a": 1, "b": 1}
        ).view_id
        == "b"
    )
    wide = SECOND | {"regions": ["table", "window"]}
    req = request(views=[FIRST, wide])
    assert decide_search(req, {"b": 2, "a": 1}).view_id == "b"
    assert decide_search(req, {"b": 4, "a": 1}).view_id == "a"
    assert decide_search(req, {"a": 2}).view_id == "a"


def test_only_actual_coverage_counts_and_revisit_requires_fresh_clue():
    occluded = VISIT | {"checked_regions": []}
    params = {"views": [FIRST, SECOND], "history": [occluded]}
    result = decide_search(request(**params), {"a": 0, "b": 1})
    assert result.checked_regions == [] and result.view_id == "b"
    old = frame(item(verified=False), captured=1750)
    assert decide_search(request(**params, frames=[old]), {"a": 1}).view_id is None
    uncertain = frame(item(verified=False), captured=1810)
    assert (
        decide_search(request(**params, frames=[uncertain]), {"a": 1}).view_id is None
    )
    new = frame(item(verified=False))
    result = decide_search(request(**params, frames=[new]), {"a": 0, "b": 1})
    assert result.view_id == "a" and result.match is None


def test_repeated_search_reaches_moved_object_then_can_report_missing():
    params = {"views": [FIRST, SECOND], "last_region": "table"}
    assert decide_search(request(**params), {"a": 1, "b": 1}).view_id == "a"
    params["history"] = [VISIT]
    next_view = decide_search(request(**params), {"a": 0, "b": 1})
    assert next_view.view_id == "b" and next_view.unseen_regions == ["window"]
    moved = frame(item(region="window", place="na parapecie"), source="rider")
    assert (
        decide_search(request(**params, frames=[moved]), {}).match.candidate.region
        == "window"
    )
    assert decide_search(request(**params), {}).status == "incomplete"
    absent = frame(checked_regions=["window"], source="loona")
    result = decide_search(request(**params, frames=[absent]), {})
    assert result.status == "not_found" and result.unseen_regions == []


def test_timeout_and_visit_limits_do_not_trigger_motion():
    req = request(views=[FIRST], timeout_ms=2000)
    assert decide_search(req, {"a": 0.5}).reason == "travel_time_exceeds_budget"
    assert (
        decide_search(request(timeout_ms=1500, frames=[frame(item())]), {}).reason
        == "timeout"
    )
    final = request(views=[FIRST, SECOND], history=[VISIT], max_visits=1)
    assert decide_search(final, {"b": 0}).reason == "visit_limit"
    assert (
        decide_search(
            request(
                views=[FIRST], history=[VISIT], max_visits=1, frames=[frame(item())]
            ),
            {},
        ).status
        == "found"
    )


@pytest.mark.parametrize("cost", [float("inf"), float("nan"), -1, True])
def test_invalid_route_cost_rejected(cost):
    assert decide_search(request(views=[FIRST]), {"a": cost}).status == "incomplete"


@pytest.mark.parametrize(
    "params",
    [
        {"target": {}},
        {"target": {"object_id": OBJECT_ID, "selection_id": "other"}},
        {"target": {"description": " "}},
        {"frames": [frame(source="usb")]},
        {"frames": [frame(), frame()]},
        {"frames": [frame(item(bbox=[5, 4, 0, 9]))]},
        {"frames": [frame(item(bbox=[0, 0, 648, 200]))]},
        {"frames": [frame(item(region="other"))]},
        {"frames": [frame(item(), item())]},
        {"regions": ["table", "table"]},
        {"last_region": "other"},
        {"views": [FIRST, FIRST]},
        {"views": [FIRST | {"regions": ["unknown"]}]},
        {"views": [FIRST | {"heading": 8}]},
        {"views": [FIRST | {"x": 128}]},
        {"views": [FIRST] * 13},
        {"views": [FIRST], "history": [VISIT | {"checked_ms": 2100}]},
        {"views": [SECOND], "history": [VISIT]},
        {"started_ms": 2100},
    ],
)
def test_invalid_inputs(params):
    with pytest.raises(ValidationError):
        request(**params)


@pytest.mark.parametrize("robot,peer", [("rider-pi", "loona"), ("loona", "rider")])
def test_mission_rejects_another_robots_frames(robot, peer):
    from venom_module_vision.mission import Mission

    mission = dict(
        robot=robot,
        cell_m=0.25,
        profile=dict(radius_m=0.08, margin_m=0.02, speed_m_s=0.25, turn_s_45=0.3),
        grid=["..."],
        start=dict(x=1, y=0, heading=0),
    )
    with pytest.raises(ValidationError, match="search_source_mismatch"):
        Mission(**mission, search=request(frames=[frame(item(), source=peer)]))


@pytest.mark.parametrize("reverse", [True, False])
def test_newer_negative_review_supersedes_still_fresh_claim(reverse):
    hit = frame(item(), captured=1700)
    absence = frame(source="rider", checked_regions=["table", "window"])
    req = request(frames=[absence, hit] if reverse else [hit, absence])
    result = decide_search(req, {})
    assert result.status == "not_found" and result.match is None


def test_history_suppresses_an_older_claim_without_hiding_new_sightings():
    params = dict(views=[FIRST], history=[VISIT])
    for time, expected in [
        (1750, "incomplete"),
        (1810, "unconfirmed"),
        (1850, "found"),
    ]:
        result = decide_search(
            request(**params, frames=[frame(item(), captured=time)]), {}
        )
        assert result.status == expected


@pytest.mark.parametrize(
    "change",
    [{"verified": False}, {"place": None}, {"association_status": "ambiguous"}],
)
@pytest.mark.parametrize("time,found", [(1800, True), (1880, False), (1950, False)])
def test_doubt_only_resolved_by_definitely_newer_independent_evidence(
    change, time, found
):
    proof = item(catalog_object_id=OBJECT_ID, association_status="confirmed")
    evidence = [frame(proof), frame(proof | change, source="rider", captured=time)]
    result = decide_search(
        request(target={"object_id": OBJECT_ID}, frames=evidence), {}
    )
    assert (result.status == "found") is found
    assert (result.match is not None) is found


def test_camera_disagreement_about_place_within_same_region():
    proof = item(catalog_object_id=OBJECT_ID, association_status="confirmed")
    frames = [frame(proof), frame(proof | {"place": "pod stołem"}, source="rider")]
    result = decide_search(request(target={"object_id": OBJECT_ID}, frames=frames), {})
    assert result.status == "ambiguous" and result.match is None


def test_unresolved_lookalike_does_not_need_an_explicit_category_in_request():
    proof = item(catalog_object_id=OBJECT_ID, association_status="confirmed")
    other = item(bbox=[35, 10, 55, 60], verified=False)
    target = {"object_id": OBJECT_ID}
    result = decide_search(request(target=target, frames=[frame(proof, other)]), {})
    assert result.status == "ambiguous" and result.match is None
    other.update(
        catalog_object_id="a" * 32, association_status="confirmed", verified=True
    )
    assert (
        decide_search(request(target=target, frames=[frame(proof, other)]), {}).status
        == "found"
    )


@pytest.mark.parametrize("change", [{"qualified": False}, {"uncertainty_ms": None}])
def test_bad_recent_claim_cannot_confirm_or_restore_older_location(change):
    frames = [frame(item(), captured=1700), frame(item(), source="loona", **change)]
    result = decide_search(request(frames=frames), {})
    assert result.status == "unconfirmed" and result.match is None


def test_visits_cannot_inspect_another_views_regions():
    visit = VISIT | {"checked_regions": ["table", "window"]}
    with pytest.raises(ValidationError, match="search_history_invalid"):
        request(views=[FIRST, SECOND], history=[visit])


@pytest.mark.parametrize("reverse", [True, False])
def test_disputed_sighting_needs_later_negative_coverage(reverse):
    hit = frame(item(), source="loona", captured=1800, qualified=False)
    for time, status in [
        (1700, "unconfirmed"),
        (1840, "unconfirmed"),
        (1841, "not_found"),
    ]:
        negative = frame(checked_regions=["table", "window"], captured=time)
        frames = [hit, negative] if reverse else [negative, hit]
        result = decide_search(request(frames=frames), {})
        assert result.status == status and result.match is None


@pytest.mark.parametrize("negative", [True, False])
def test_missing_clock_bound_cannot_establish_a_later_observation(negative):
    disputed = frame(item(), source="rider", captured=1820, uncertainty_ms=None)
    other = frame(checked_regions=["table", "window"]) if negative else frame(item())
    result = decide_search(request(frames=[disputed, other]), {})
    assert result.status == "unconfirmed" and result.match is None


@pytest.mark.parametrize(
    "qualified,verified", [(False, True), (True, True), (True, False)]
)
@pytest.mark.parametrize("reverse", [True, False])
def test_later_negative_does_not_restore_location_before_disputed_move(
    qualified, verified, reverse
):
    def lookup(time):
        frames = [
            frame(item(), captured=time),
            frame(
                item(region="window", verified=verified),
                captured=1850,
                source="loona",
                qualified=qualified,
            ),
        ]
        req = request(
            views=[SECOND],
            history=[
                VISIT
                | {"view_id": "b", "checked_regions": ["window"], "checked_ms": 1950}
            ],
            frames=frames[::-1] if reverse else frames,
        )
        return decide_search(req, {})

    assert lookup(1700).status == "unconfirmed"
    assert lookup(1890).status == "unconfirmed"
    result = lookup(1975)
    assert result.status == "found" and result.match.frame_ref.captured_ms == 1975
