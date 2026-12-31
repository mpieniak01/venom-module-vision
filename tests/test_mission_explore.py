"""Synthetic Vision metadata only. No cameras, models, catalogue DB or motion."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from venom_module_vision.mission_explore import ExploreRequest, explore

EXAMPLE = Path(__file__).parents[1] / "docs/examples/mission-explore.json"


@pytest.fixture
def data():
    return json.loads(EXAMPLE.read_text())


def run(data):
    return explore(ExploreRequest.model_validate(data))


@pytest.mark.parametrize("robot", ["rider-pi", "loona"])
def test_moved_target_confirmed_in_current_frame(data, robot):
    data["mission"]["robot"] = robot
    for row in data["observations"]:
        row["frame_ref"]["source_id"] = "rider" if robot == "rider-pi" else "loona"
    frame = data["observations"][-1]
    frame["objects"][0].update(
        motion="moving", distance_m=None, object_display_name="Butelka A"
    )
    result = run(data)
    outcome = result.preview.search
    assert result.preview.robot == robot and result.mode == "offline"
    assert result.preview.route is None and outcome.status == "found"
    assert outcome.checked_regions == ["okno", "stol"]
    assert outcome.match.candidate.place == "na parapecie"
    assert outcome.match.candidate.catalog_object_id == data["catalog"][0]["object_id"]
    assert outcome.match.frame_ref.sha256 == frame["frame_ref"]["sha256"]
    assert result.observations[-1].observed_tracks == [42]


def test_empty_review_requires_new_view_then_allows_a_negative_result(data):
    last = data["observations"].pop()
    data["mission"]["start"] = {"x": 3, "y": 2, "heading": 0}
    plan = run(data).preview
    assert plan.route and plan.search.view_id == "v2"
    assert plan.search.unseen_regions == ["okno"]
    last.update(objects=[], reviews=[])
    data["observations"].append(last)
    assert run(data).preview.search.status == "not_found"
    last["regions"][0]["reviewed"] = False
    assert run(data).preview.search.status == "incomplete"


def test_overlapping_masks_count_union_and_never_clear_or_confirm(data):
    row = data["observations"][-1]
    row["regions"][0]["occluded"] = [[150, 100, 250, 200], [200, 100, 300, 200]]
    result = run(data)
    coverage = result.coverage[-1]
    assert coverage.total_pixels == 60000 and coverage.visible_pixels == 45000
    assert not coverage.checked and result.preview.search.status == "unconfirmed"
    row.update(objects=[], reviews=[])
    assert run(data).preview.search.status == "incomplete"


def test_partial_box_across_region_boundary_is_not_clear(data):
    data["observations"][-1]["objects"][0]["bbox"] = [90, 120, 160, 230]
    assert run(data).preview.search.status == "incomplete"


@pytest.mark.parametrize(
    "change",
    [
        {"association_status": "unknown"},
        {"association_status": "revoked"},
        {"catalog_revision": 1},
        {"catalog_object_id": None},
        {"category_id": "chair"},
    ],
)
def test_track_label_and_stale_catalogue_binding_cannot_identify_instance(data, change):
    row = data["observations"][-1]
    row["objects"][0].update(change)
    assert run(data).preview.search.status == "unconfirmed"


def test_selection_proof_cannot_promote_an_unconfirmed_catalogue_link(data):
    row = data["observations"][-1]
    row["objects"][0].update(association_status="unknown")
    row["reviews"][0].update(selection_id="pick")
    assert run(data).preview.search.status == "unconfirmed"
    data["mission"]["search"]["target"] = {"selection_id": "pick"}
    match = run(data).preview.search.match
    assert (
        match.candidate.selection_id == "pick"
        and match.candidate.catalog_object_id is None
    )


def test_no_label_only_verification_and_independent_description(data):
    row = data["observations"][-1]
    data["mission"]["search"]["target"] = {"category": "bottle"}
    row["reviews"] = []
    assert run(data).preview.search.status == "unconfirmed"
    data["mission"]["search"]["target"] = {"description": "niebieska butelka"}
    row["reviews"] = [{"track_id": 42, "description": "Niebieska butelka"}]
    assert run(data).preview.search.status == "found"


@pytest.mark.parametrize("left", [185, 260])
def test_similar_objects_and_tracker_overlap(data, left):
    row = data["observations"][-1]
    obj = row["objects"][0]
    obj.update(association_status="unknown")
    row["objects"].append(obj | {"track_id": 43, "bbox": [left, 120, left + 50, 245]})
    result = run(data)
    assert result.preview.search.status == "ambiguous"
    assert result.observations[-1].observed_tracks == ([] if left == 185 else [42, 43])


@pytest.mark.parametrize(
    "change",
    [
        {"quality": {"state": "low_light"}},
        {"quality": {"state": "ok", "limited_view": True}},
        {"camera": {"state": "moving"}},
        {"uncertainty_ms": None},
        {"uncertainty_ms": 1000},
    ],
)
def test_poor_frames_do_not_count_as_coverage_or_success(data, change):
    data["observations"][-1].update(change)
    result = run(data)
    assert not result.coverage[-1].checked
    assert not result.observations[-1].qualified
    assert result.preview.search.status == "incomplete"


def test_expired_hit_is_only_a_hint(data):
    data["mission"]["search"]["now_ms"] = 4000
    status = run(data).preview.search
    assert status.status == "incomplete" and status.unseen_regions == ["okno"]


def test_newer_full_inspection_supersedes_still_fresh_old_camera(data):
    row = data["observations"][-1]
    again = row | {
        "frame_ref": row["frame_ref"] | {"source_id": "xiaomi", "captured_ms": 1980},
        "objects": [],
        "reviews": [],
        "assessed_ms": 2000,
    }
    data["observations"].append(again)
    assert run(data).preview.search.status == "not_found"


def test_sequence_gap_breaks_object_memory(data):
    data["observations"][-1]["frame_ref"]["sequence"] = 4
    result = run(data)
    assert result.observations[-1].observed_tracks == []
    assert result.preview.search.status == "ambiguous"


@pytest.mark.parametrize(
    "bad",
    [
        lambda d, r: d["catalog"].append(d["catalog"][0]),
        lambda d, r: d["catalog"][0].update(state="archived"),
        lambda d, r: d["mission"]["search"].update(
            history=[{"view_id": "v1", "checked_ms": 900}]
        ),
        lambda d, r: r["frame_ref"].update(source_id="usb"),
        lambda d, r: r["frame_ref"].update(captured_ms=1999),
        lambda d, r: r["frame_ref"].update(epoch="changed"),
        lambda d, r: r.update(view_id="wrong"),
        lambda d, r: r["reviews"][0].update(track_id=7),
        lambda d, r: r["objects"][0].update(bbox=[5, 5, 700, 17]),
        lambda d, r: r["regions"].append(r["regions"][0]),
        lambda d, r: r["regions"][0].update(occluded=[[0, 0, 10, 10]]),
    ],
)
def test_inconsistent_inputs_are_rejected(data, bad):
    bad(data, data["observations"][-1])
    with pytest.raises(ValidationError):
        run(data)


def test_unrelated_detection_outside_inspected_region_is_not_a_match(data):
    row = data["observations"][-1]
    row["objects"][0]["bbox"] = [450, 120, 470, 240]
    outcome = run(data).preview.search
    assert outcome.status == "not_found" and outcome.match is None


def test_conflicting_locations_from_independent_cameras_are_ambiguous(data):
    first, second = data["observations"]
    first["frame_ref"].update(source_id="xiaomi", captured_ms=1700)
    first.update(assessed_ms=1750, objects=second["objects"], reviews=second["reviews"])
    outcome = run(data).preview.search
    assert outcome.status == "ambiguous" and outcome.match is None


def test_confirmed_track_cannot_transfer_to_another_frame_without_evidence(data):
    first, second = data["observations"]
    first["frame_ref"].update(captured_ms=1700)
    first.update(assessed_ms=1750, objects=second["objects"], reviews=second["reviews"])
    second.update(reviews=[])
    outcome = run(data).preview.search
    assert outcome.status == "unconfirmed" and outcome.match is None


@pytest.mark.parametrize("robot,peer", [("rider-pi", "loona"), ("loona", "rider")])
def test_other_robot_cannot_supply_inspection_even_when_fresh(data, robot, peer):
    data["mission"]["robot"] = robot
    first, last = data["observations"]
    first["frame_ref"]["source_id"] = "xiaomi"
    last["frame_ref"]["source_id"] = peer
    with pytest.raises(ValidationError, match="explore_source"):
        run(data)
    last["frame_ref"]["source_id"] = "xiaomi"
    assert run(data).preview.search.status == "found"


@pytest.mark.parametrize(
    "kind", ["masked", "partial", "low_light", "missing_clock", "no_review"]
)
def test_newer_uncertain_inspection_invalidates_old_confirmation(data, kind):
    row = data["observations"][-1]
    later = row | {
        "frame_ref": row["frame_ref"] | {"source_id": "xiaomi", "captured_ms": 1980},
        "assessed_ms": 2000,
        "regions": [row["regions"][0].copy()],
    }
    if kind == "masked":
        later["regions"][0]["occluded"] = [[160, 105, 250, 260]]
        later.update(objects=[], reviews=[])
    if kind == "partial":
        later["objects"] = [row["objects"][0] | {"bbox": [90, 120, 160, 230]}]
    if kind == "low_light":
        later.update(quality={"state": "low_light"})
    if kind == "missing_clock":
        later.update(uncertainty_ms=None)
    if kind == "no_review":
        later.update(reviews=[])
    data["observations"].append(later)
    result = run(data).preview.search
    assert result.status in {"incomplete", "unconfirmed"}
    assert result.match is None


def test_newer_unverified_location_in_another_region_blocks_old_claim(data):
    first, second = data["observations"]
    first["frame_ref"].update(source_id="xiaomi", captured_ms=1700)
    first.update(assessed_ms=1750, objects=second["objects"], reviews=second["reviews"])
    second.update(reviews=[])
    result = run(data).preview.search
    assert result.status == "ambiguous" and result.match is None


def test_two_similar_objects_one_review_does_not_resolve_uncertain_track(data):
    row = data["observations"][-1]
    row["objects"].append(
        row["objects"][0]
        | {
            "track_id": 43,
            "bbox": [260, 120, 310, 245],
            "association_status": "unknown",
        }
    )
    result = run(data).preview.search
    assert result.status == "ambiguous" and result.match is None


def test_current_review_of_moved_track_supersedes_its_previous_location(data):
    first, second = data["observations"]
    first["frame_ref"].update(captured_ms=1700)
    first.update(assessed_ms=1750, objects=second["objects"], reviews=second["reviews"])
    result = run(data).preview.search
    assert result.status == "found" and result.match.candidate.region == "okno"
    assert result.match.frame_ref.sequence == 2


def test_independent_positive_claims_disagree_about_same_region(data):
    row = data["observations"][-1]
    later = row | {
        "frame_ref": row["frame_ref"] | {"source_id": "xiaomi", "captured_ms": 1980},
        "assessed_ms": 2000,
        "regions": [row["regions"][0] | {"place": "pod parapetem"}],
    }
    data["observations"].append(later)
    result = run(data).preview.search
    assert result.status == "ambiguous" and result.match is None


def test_overlapping_camera_exposures_cannot_prove_disappearance(data):
    row = data["observations"][-1]
    data["mission"]["search"]["now_ms"] = 2100
    data["observations"].append(
        row
        | {
            "frame_ref": row["frame_ref"]
            | {"source_id": "xiaomi", "captured_ms": 1980},
            "objects": [],
            "reviews": [],
            "assessed_ms": 2080,
            "uncertainty_ms": 95,
        }
    )
    result = run(data)
    assert not result.coverage[-1].checked
    assert result.preview.search.status == "incomplete"


def test_partial_target_reopens_previously_checked_region(data):
    row = data["observations"][-1]
    data["observations"].insert(
        1,
        row
        | {
            "frame_ref": row["frame_ref"] | {"captured_ms": 1500},
            "objects": [],
            "reviews": [],
            "assessed_ms": 1550,
        },
    )
    row["frame_ref"]["sequence"] = 3
    row["objects"][0]["bbox"] = [90, 120, 160, 230]
    result = run(data)
    assert result.coverage[1].checked and not result.coverage[2].checked
    assert not result.observations[-1].candidates
    assert result.preview.search.status == "incomplete"
    assert result.preview.search.unseen_regions == ["okno"]


@pytest.mark.parametrize(
    "kind", ["low_light", "unverified", "confirmed", "partial", "missing_clock"]
)
def test_empty_frame_after_possible_move_cannot_restore_an_old_location(data, kind):
    table, window = data["observations"]
    table["frame_ref"].update(source_id="xiaomi", captured_ms=1600)
    table.update(assessed_ms=1650, objects=window["objects"], reviews=window["reviews"])
    window["frame_ref"].update(captured_ms=1800)
    window.update(assessed_ms=1850)
    if kind == "low_light":
        window["quality"] = {"state": "low_light"}
    elif kind == "unverified":
        window["reviews"] = []
    elif kind == "missing_clock":
        window["uncertainty_ms"] = None
    elif kind == "partial":
        window["objects"] = [window["objects"][0] | {"bbox": [90, 120, 160, 230]}]
    assert run(data).preview.search.match is None
    data["observations"].append(
        window
        | {
            "frame_ref": window["frame_ref"] | {"sequence": 3, "captured_ms": 1950},
            "quality": {"state": "ok"},
            "assessed_ms": 1980,
            "objects": [],
            "reviews": [],
        }
    )
    result = run(data).preview.search
    assert result.status == "unconfirmed" and result.match is None
    data["mission"]["search"]["now_ms"] = 2100
    data["observations"].append(
        table
        | {
            "frame_ref": table["frame_ref"]
            | {"sequence": 2, "captured_ms": 2030, "sha256": "4" * 64},
            "assessed_ms": 2060,
        }
    )
    result = run(data).preview.search
    if kind == "missing_clock":
        # No bound on the disputed exposure means one cannot prove order.
        assert result.status == "unconfirmed" and result.match is None
    else:
        assert result.status == "found" and result.match.frame_ref.captured_ms == 2030
