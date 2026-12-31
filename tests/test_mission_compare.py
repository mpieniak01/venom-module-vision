"""Registered patch replay. All dimensions and detections are synthetic."""

import json
from pathlib import Path

import pytest

from venom_module_vision.mission import preview
from venom_module_vision.mission_compare import CompareRequest, compare

EXAMPLE = Path(__file__).resolve().parents[1] / "docs/examples/mission-compare.json"


@pytest.fixture
def scene():
    return json.loads(EXAMPLE.read_text(encoding="utf-8"))


def test_example_is_replayable_and_isolates_both_changes():
    request = CompareRequest.model_validate_json(EXAMPLE.read_bytes())
    original = request.model_dump()
    report = compare(request)
    assert request.model_dump() == original
    assert report.local == preview(request.mission)
    assert report.local.start.xy == (3, 4)
    assert report.pose_only.start.xy == (4, 4)
    assert report.pose_delta.start_changed and report.pose_delta.route_changed
    assert report.pose_delta.cost_s == pytest.approx(-1.1)
    assert report.pose_delta.distance_m == pytest.approx(-0.22)
    assert not report.obstacles_delta.start_changed
    assert report.obstacles_delta.route_changed
    assert not report.obstacles_delta.status_changed
    assert report.obstacles_delta.cost_s > 0
    assert report.obstacles_delta.distance_m > 0
    assert report.newly_blocked_cells == 2
    assert (5, 4) in report.pose_only.route.cells
    assert (5, 4) not in report.pose_and_obstacles.route.cells
    assert (5, 3) not in report.pose_and_obstacles.route.cells
    for variant in (report.local, report.pose_only, report.pose_and_obstacles):
        assert variant.mode == "offline"
        assert variant.route.cells[-1] == (7, 4)
        assert variant.route.final_heading == 0


@pytest.mark.parametrize("blocked", ["?", "#"])
@pytest.mark.parametrize("source", ["local", "xiaomi"])
def test_either_source_can_block_goal(scene, blocked, source):
    local, external = scene["mission"]["grid"], scene["xiaomi_grid"]
    (local if source == "local" else external)[4] = "......." + blocked + "."
    result = compare(CompareRequest.model_validate(scene))
    assert result.pose_and_obstacles.status == "blocked"
    assert result.obstacles_delta.cost_s is None
    assert result.obstacles_delta.distance_m is None
    assert result.obstacles_delta.status_changed == (source == "xiaomi")
    assert result.obstacles_delta.route_changed == (source == "xiaomi")
    if source == "local":
        assert result.local.status == result.pose_only.status == "blocked"


def test_same_grid_pose_preserves_route_and_accounts_for_snap_error(scene):
    scene["mission"]["start"]["x"] = 4
    scene["xiaomi_grid"] = scene["mission"]["grid"]
    report = compare(CompareRequest.model_validate(scene))
    assert report.newly_blocked_cells == 0
    # The metric pose is (1, 1) and the centre of (4, 4) is (0.99, 0.99).
    assert report.local.effective_radius_m == pytest.approx(0.09)
    assert report.pose_only.effective_radius_m == pytest.approx(0.09 + 0.01 * 2**0.5)
    assert report.pose_only == report.pose_and_obstacles
    assert report.local.start == report.pose_only.start
    assert report.local.route == report.pose_only.route
    assert report.local.status == report.pose_only.status == "route"
    assert not report.pose_delta.route_changed
    assert report.pose_delta.cost_s == report.obstacles_delta.cost_s == 0


def test_no_localization_substitution_when_camera_is_stale(scene):
    scene["pose"]["now_ms"] += 500
    with pytest.raises(ValueError, match="pose_unqualified_exposure"):
        compare(CompareRequest.model_validate(scene))


@pytest.mark.parametrize("rows", [["."], ["........."] * 8, ["........"] * 9])
def test_rejects_mismatched_registration_size(scene, rows):
    scene["xiaomi_grid"] = rows
    with pytest.raises(ValueError, match="comparison_grid_mismatch"):
        CompareRequest.model_validate(scene)


def test_wrong_robot(scene):
    scene["pose"]["robot"] = "loona"
    with pytest.raises(ValueError, match="robot_mismatch"):
        CompareRequest.model_validate(scene)


def test_local_start_must_be_independent(scene):
    del scene["mission"]["start"]
    scene["mission"]["pose"] = scene["pose"]
    with pytest.raises(ValueError, match="comparison_requires_start_and_goal"):
        CompareRequest.model_validate(scene)


def test_obstacle_identified_in_already_unseen_goal(scene):
    scene["mission"]["grid"][4] = ".......?."
    scene["xiaomi_grid"][4] = ".......#."
    report = compare(CompareRequest.model_validate(scene))
    assert report.pose_only.reason == "no_corridor"
    assert report.pose_and_obstacles.reason == "goal_occupied"
    assert report.newly_blocked_cells == 1
