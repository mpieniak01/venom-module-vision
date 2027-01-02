import json
from pathlib import Path

import pytest
from pydantic import ValidationError
from test_mission_search import frame, item

from venom_module_vision.mission import Dispatch, Mission, allocate, preview
from venom_module_vision.mission_replay import ReplayRequest, replay


def example(name="preview"):
    path = Path(__file__).parents[1] / "docs" / "examples" / f"mission-{name}.json"
    return json.loads(path.read_text())


def test_independent_search_mission_uses_reachable_view_and_stops_on_evidence():
    data = example("search")
    result = preview(Mission(**data))
    assert result.search.view_id == "v1" and result.route.cells[-1] == (3, 2)
    data["start"]["x"] = 3
    assert preview(Mission(**data)).status == "observe_here"
    data["grid"][2] = "...#..."
    data["start"]["x"] = 1
    assert preview(Mission(**data)).search.view_id == "v2"
    data["search"]["frames"] = [frame(item(region="stol"))]
    result = preview(Mission(**data))
    assert result.search.status == "found" and result.route is None


@pytest.mark.parametrize(
    "changes",
    [
        {"start": None},
        {"pose": example("compare")["pose"]},
        {"goal": None},
        {"search": example("search")["search"]},
        {"grid": ["....", "..."]},
        {"goal": {"x": 7, "y": 1}},
        {"robot": "loona", "start": None, "pose": example("compare")["pose"]},
        {
            "goal": None,
            "start": None,
            "pose": example("compare")["pose"],
            "search": example("search")["search"],
        },
    ],
)
def test_bad_mission(changes):
    with pytest.raises(ValidationError):
        Mission(**(example() | changes))


def test_room_model_mission_preserves_five_centimetre_resolution():
    data = example()
    data.update(
        grid=["." * 84] * 112,
        cell_m=0.05,
        start={"x": 55, "y": 75, "heading": 0},
        goal={"x": 55, "y": 83},
    )
    for robot, radius in (("rider-pi", 0.14), ("loona", 0.11)):
        data.update(
            robot=robot, profile=dict(data["profile"], radius_m=radius, margin_m=0.03)
        )
        route = preview(Mission(**data)).route
        assert route.cells[0] == (55, 75)
        assert route.cells[-1] == (55, 83)
        assert route.distance_m == pytest.approx(0.4)


def test_different_reasons_for_no_path():
    for char, reason in [("#", "goal_occupied"), ("?", "no_corridor")]:
        data = example()
        data["grid"][2] = "....." + char + "."
        assert preview(Mission(**data)).reason == reason


def test_allocation_requires_known_poses_and_respects_passage():
    data = example("dispatch")

    def decide():
        return allocate(Dispatch(**data))

    assert decide().selected.robot == "rider-pi"
    data["passage_state"] = "unknown"
    assert decide().status == "blocked"
    data["passage_state"] = "loona"
    assert decide().selected.robot == "loona"
    data["members"][1]["ready"] = False
    assert decide().status == "blocked"
    data["passage_state"] = "free"
    data["members"][1]["start"] = data["goal"] | dict(heading=0)
    assert decide().status == "blocked"
    data["members"][1]["pose_confirmed"] = False
    assert decide().status == "unknown_position"


def test_dispatch_battery_breaks_tie_and_no_invalid_scene():
    data = example("dispatch")
    data["members"][0]["start"]["y"] = 0
    data["members"][0]["battery_pct"] = 20
    assert allocate(Dispatch(**data)).selected.robot == "loona"
    for patch in (
        dict(grid=[".", ".."]),
        dict(passage=[dict(x=9, y=1)]),
        dict(members=[data["members"][0]] * 2),
    ):
        with pytest.raises(ValidationError):
            Dispatch(**(data | patch))


def audit(data):
    return replay(ReplayRequest(**data))


@pytest.mark.parametrize("robot", ["loona", "rider-pi"])
def test_observed_detour_reaches_same_goal_with_confirmed_stop(robot):
    data = example("replay")
    data["mission"]["robot"] = robot
    for obs in data["observations"]:
        obs["robot"] = robot
    result = audit(data)
    assert result.status == "arrived" and result.mode == "offline"
    first, second = result.plans
    assert (3, 2) in first.route.cells and (3, 2) not in second.route.cells
    assert first.route.cells[-1] == second.route.cells[-1] == (5, 2)
    data["mission"]["goal"]["heading"] = 3
    assert audit(data).status == "incomplete"
    data["mission"]["goal"]["heading"] = 1
    data["observations"].pop()
    assert audit(data).status == "incomplete"


@pytest.mark.parametrize(
    "change,reason",
    [({"local": s}, s) for s in ("stop", "manual", "disconnected", "unknown")]
    + [
        ({"robot": "loona"}, "lost_pose"),
        ({"observed": None}, "lost_pose"),
        ({"uncertainty_ms": 990}, "stale"),
        ({"observed": {"x": 5, "y": 2, "heading": 0}}, "outside_corridor"),
        ({"grid": [".....#."] * 5}, "goal_occupied"),
        ({"grid": ["...?..."] * 5}, "no_corridor"),
    ],
)
def test_interruptions_are_terminal_despite_later_observations(change, reason):
    data = example("replay")
    data["observations"][0].update(change)
    result = audit(data)
    assert (
        result.status == "halted" and result.reason == reason and result.last_index == 0
    )


def test_replay_rejects_unverified_initial_path_or_gap():
    data = example("replay")
    data["max_gap_ms"] = 200
    assert audit(data).reason == "stale"
    data["mission"]["grid"] = ["...#..."] * 5
    assert audit(data).last_index == -1


def test_replay_rejects_scope_clock_and_size_changes():
    data = example("replay")
    first = data["observations"][0]
    for patch in [
        dict(mission=example("search")),
        dict(observations=[first, first]),
        dict(observations=[first | dict(grid=["."])]),
        dict(observations=[first | dict(observed=dict(x=8, y=0, heading=0))]),
        dict(
            observations=[
                first
                | dict(
                    captured_ms=i,
                    now_ms=i + 1,
                    grid=["......." if i % 2 else "...?..."] * 5,
                )
                for i in range(13)
            ]
        ),
    ]:
        with pytest.raises(ValidationError):
            audit(data | patch)


def test_stall_and_generation_change_invalidate_trial():
    data = example("replay")
    assert audit(data | dict(max_stall_ms=1600)).reason == "no_progress"
    data["observations"][1]["generation"] = "run-2"
    assert audit(data).reason == "generation_changed"


def test_replay_requires_same_tag_view_and_fresh_exposure():
    sample = example("compare")
    task = sample["mission"]
    del task["start"]
    task["pose"] = sample["pose"]
    start = preview(Mission(**task)).start
    obs = example("replay")["observations"][0]
    obs.update(
        observed=start.model_dump(),
        now_ms=200,
        captured_ms=170,
        grid=None,
        view=sample["pose"]["frame"],
        tag_id=sample["pose"]["tag_id"],
    )
    data = dict(mission=task, generation=obs["generation"], observations=[obs])
    assert audit(data).status == "incomplete"
    for patch in [dict(view=None), dict(tag_id=None), dict(tag_id=32)]:
        assert audit(data | dict(observations=[obs | patch])).reason == "lost_pose"
    obs.update(now_ms=500)
    assert audit(data | dict(max_gap_ms=1000)).reason == "stale"


def test_search_reaches_second_view_then_observes_object():
    mission = example("search")
    search = mission["search"]
    for i, view in enumerate(search["views"]):
        recommendation = preview(Mission(**mission))
        assert recommendation.search.view_id == view["id"]
        mission["start"] = {k: view[k] for k in ("x", "y", "heading")}
        search["now_ms"] += 5000
        assert preview(Mission(**mission)).status == "observe_here"
        if i == 0:
            search["history"] = [
                dict(
                    view_id=view["id"],
                    checked_regions=["stol"],
                    checked_ms=search["now_ms"],
                )
            ]
        else:
            search["frames"] = [
                frame(
                    item(region="okno", place="przy oknie"),
                    source="loona",
                    captured=search["now_ms"] - 100,
                )
            ]
    result = preview(Mission(**mission))
    assert result.route is None and result.search.status == "found"
    assert result.search.match.candidate.place == "przy oknie"
