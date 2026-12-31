from concurrent.futures import ThreadPoolExecutor

import pytest

from venom_module_vision.mission_coordination import (
    FleetEvent,
    FleetState,
    _advance,
    coordinate,
    read_state,
)
from test_mission import example


def event(version=0, action="reserve", **changes):
    return FleetEvent.model_validate(
        example("reserve")
        | dict(
            expected_version=version,
            action=action,
            now_ms=100 * (version + 1),
            captured_ms=100 * (version + 1) - 10,
        )
        | changes
    )


@pytest.fixture
def ledger(tmp_path):
    path = tmp_path / "offline.db"
    first = coordinate(path, event())
    assert first.selection.robot == first.owner == "rider-pi"
    return lambda *args, **kw: coordinate(path, event(*args, **kw))


def test_competing_sessions(tmp_path):
    def acquire(i):
        try:
            return coordinate(tmp_path / "race.db", event(session_id=f"s{i}")).status
        except ValueError as exc:
            return str(exc)

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(acquire, range(6)))
    assert results.count("reserved") == 1
    assert results.count("version_conflict") == 5


def test_replay_owner_epoch_and_clock(ledger):
    for changes in (
        dict(session_id="other"),
        dict(clock_id="another"),
        dict(now_ms=100),
    ):
        with pytest.raises(ValueError, match="conflict"):
            ledger(1, "observe", **changes)
    with pytest.raises(ValueError, match="reservation_conflict"):
        ledger(1)
    assert ledger(1, "observe", stopped=["loona"]).status == "reserved"
    assert ledger(2, "lost", scene=None).status == "held"
    assert ledger(3, "observe").status == "held"
    assert ledger(4, "release").status == "verifying"
    assert ledger(5, "release").status == "free"
    s = example("dispatch")
    s["members"][0]["ready"] = False
    assert ledger(6, scene=s, session_id="other").owner == "loona"


@pytest.mark.parametrize(
    "changes,reason",
    [
        (dict(scene=None), "unverified_scene"),
        (dict(captured_ms=101), "unverified_scene"),
        (dict(now_ms=600, captured_ms=540), "continuity_lost"),
        (dict(stopped=["rider-pi"]), "peer_stop_unconfirmed"),
        (dict(scene=example("dispatch") | dict(revision="new")), "scene_changed"),
        (
            dict(scene=example("dispatch") | dict(passage_state="unknown")),
            "passage_conflict",
        ),
    ],
)
def test_hold_does_not_transfer(ledger, changes, reason):
    assert ledger(1, "observe", **changes).reason == reason
    with pytest.raises(ValueError, match="reservation_conflict"):
        ledger(2, now_ms=700, captured_ms=690)


def test_lost_id_and_unverified_exit(ledger):
    scene = example("dispatch")
    scene["members"][1]["pose_confirmed"] = False
    assert ledger(1, "observe", scene=scene).status == "held"
    scene["members"][1]["pose_confirmed"] = True
    scene["members"][0]["start"]["x"] = 3
    assert ledger(2, "release", scene=scene).reason == "release_unconfirmed"
    assert ledger(3, "release").status == "verifying"
    assert ledger(4, "release", captured_ms=390).status == "held"
    assert ledger(5, "release").status == "verifying"
    scene["members"][0]["start"]["x"] = 5
    assert ledger(6, "release", scene=scene).reason == "impossible_displacement"
    assert ledger(7, "release", scene=scene).status == "verifying"
    assert ledger(8, "release", scene=scene).status == "free"


def test_invalid_reservations(tmp_path, ledger):
    scene = example("dispatch")
    for changes in (
        dict(stopped=[]),
        dict(uncertainty_ms=None),
        dict(captured_ms=105),
        dict(now_ms=500),
    ):
        with pytest.raises(ValueError, match="unverified"):
            coordinate(tmp_path / "invalid.db", event(**changes))
    for member in scene["members"]:
        member["battery_pct"] = 0
    with pytest.raises(ValueError, match="no_route"):
        coordinate(tmp_path / "invalid.db", event(scene=scene))
    assert ledger(1, "observe", scene=scene).reason == "owner_unavailable"
    scene["members"][1]["start"] = scene["members"][0]["start"]
    assert ledger(2, "release", scene=scene).reason == "unverified_scene"


def test_release_compares_exposures_and_preserves_state(tmp_path, ledger):
    assert ledger(1, "release", now_ms=350, captured_ms=103).status == "verifying"
    result = ledger(2, "release", now_ms=600, captured_ms=598)
    assert result.status == "verifying"
    assert read_state(tmp_path / "offline.db") == result
    assert ledger(3, "release", now_ms=700, captured_ms=690).status == "free"


def test_owner_cannot_jump_across_passage(ledger):
    scene = example("dispatch")
    scene["members"][0]["start"]["x"] = 5
    assert ledger(1, "observe", scene=scene).reason == "impossible_displacement"
    assert ledger(2, "observe", scene=scene).status == "held"


def test_adjacent_steps_cannot_accumulate_an_impossible_jump(ledger):
    scene = example("dispatch")
    scene["members"][0]["start"]["x"] = 2
    assert ledger(1, "observe", scene=scene).status == "reserved"
    scene["members"][0]["start"]["x"] = 3
    scene["passage_state"] = "rider-pi"
    assert ledger(2, "observe", scene=scene).reason == "impossible_displacement"


@pytest.mark.parametrize("exclude", [{"bounds"}, {"bounds": {"history"}}])
def test_legacy_state_still_uses_prior_cell_for_displacement(exclude):
    reserved = _advance(FleetState(), event())
    old = FleetState.model_validate_json(reserved.model_dump_json(exclude=exclude))
    assert _advance(old, event(1, "observe")).bounds is not None
    scene = example("dispatch")
    scene["members"][0]["start"]["x"] = 5
    assert (
        _advance(old, event(1, "observe", scene=scene)).reason
        == "impossible_displacement"
    )


@pytest.mark.parametrize("uncertainty,expected", [(0, "held"), (13, "reserved")])
def test_owner_diagonal_displacement_uses_persisted_history(
    tmp_path, uncertainty, expected
):
    scene = example("dispatch")
    scene.update(grid=["." * 11] * 11, goal=dict(x=9, y=9), passage=[])
    owner, peer = scene["members"]
    owner["profile"]["speed_m_s"] = 2.5
    peer["ready"] = False
    path = tmp_path / "diagonal.db"
    for i in range(5):
        owner["start"].update(x=i + 1, y=i + 1, heading=1)
        result = coordinate(
            path,
            event(
                i,
                "observe" if i else "reserve",
                scene=scene,
                now_ms=100 * i + 120,
                uncertainty_ms=uncertainty,
            ),
        )
        assert result.status == (expected if i == 4 else "reserved")
    if expected == "held":
        assert result.reason == "impossible_displacement"


def test_stationary_samples_keep_only_latest_constraint_for_each_cell(ledger):
    for i in range(1, 5):
        state = ledger(i, "observe")
        assert state.bounds.history == [(1, 2, i * 100 + 88)]
