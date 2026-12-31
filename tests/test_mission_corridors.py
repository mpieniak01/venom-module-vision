"""Offline corridor tests using independent source frames."""

import json
from math import dist

import numpy as np
import pytest

from venom_module_vision import mission_corridors as corridors
from venom_module_vision.mission_corridors import room_corridors

_PREVIEW = {"status": "preview", "map_status": "pending", "layer_status": "pending"}
_FLOOR = [[0, 0], [2, 0], [2, 2], [0, 2]]


def _quest(outline=None):
    return {
        **_PREVIEW,
        "kind": "quest",
        "outline": _FLOOR if outline is None else outline,
    }


def _vacuum(grid=None, occupied=None):
    if grid is None:
        grid = ["ooooooo"] * 7
    if occupied is None:
        occupied = ["?" * len(grid[0])] * len(grid)
    return {
        **_PREVIEW,
        "kind": "h40",
        "origin": [31, 59],
        "grid": grid,
        "occupied": occupied,
    }


def _profiles(*args, **kwargs):
    result = room_corridors(*args, **kwargs)
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert not result["traversability_confirmed"] and not result["fusion_allowed"]
    rider, loona = result["profiles"]
    assert rider["robot"] == "rider-pi" and loona["robot"] == "loona"
    assert rider["radius_m"] == 0.14 and loona["radius_m"] == 0.11
    assert rider["margin_m"] == loona["margin_m"] == 0.03
    assert rider["cells"] <= loona["cells"]
    for row1, row2 in zip(rider["mask"], loona["mask"], strict=True):
        assert all(c == "?" or d == "o" for c, d in zip(row1, row2, strict=True))
    return rider, loona


def test_vacuum_hypothesis_without_points():
    result = room_corridors(_vacuum(), h40_cell_m=0.1)
    assert result["origin"] == [31, 59] and result["step"] == 1
    assert result["occupied"] == ["???????"] * 7
    rider, loona = result["profiles"]
    assert rider["cells"] == 9 and loona["cells"] == 25
    assert rider["mask"][2] == "??ooo??"
    assert loona["mask"][2] == "?ooooo?"
    for profile in rider, loona:
        assert profile["status"] == "mask" and profile["reason"] == "hypothesis"
        assert profile["distance_m"] is None and profile["path"] == []


def test_vacuum_separate_islands_do_not_connect_diagonally():
    doc = _vacuum(["oo??", "oo??", "??++", "??++"])
    for preview in _profiles(doc, [32, 60], [33, 61], h40_cell_m=0.5):
        assert preview["status"] == "blocked" and preview["reason"] == "no_corridor"
    for preview in _profiles(doc, [33, 61], [34, 62], h40_cell_m=0.5):
        assert preview["status"] == "route" and preview["distance_m"] == pytest.approx(
            0.5 * 2**0.5
        )


def test_vacuum_excludes_occupied_even_inside_room_label():
    doc = _vacuum(occupied=["???????"] * 3 + ["???#???"] + ["???????"] * 3)
    for result in _profiles(doc, [32, 62], [36, 62], h40_cell_m=0.2):
        assert result["mask"][3][3] == "?"
        assert result["status"] == "route" and result["distance_m"] > 0.8
        assert result["path"][0] == [32, 62] and result["path"][-1] == [36, 62]
        # Independent dense sample against the closed, occupied square.
        for a, b in zip(result["path"], result["path"][1:]):
            offsets = np.maximum(0, np.abs(np.linspace(a, b, 500) - [34, 62]) - 0.5)
            assert (
                np.linalg.norm(offsets, axis=1).min() * 0.2 > result["radius_m"] + 0.03
            )
    for result in _profiles(doc, [32, 62], [34, 62], h40_cell_m=0.2):
        assert result["reason"] == "goal_clearance"


def test_vacuum_exact_tangency_and_narrow_corridor():
    doc = _vacuum(["ooooooo"] * 3)
    rider, loona = _profiles(doc, [32, 60], [36, 60], h40_cell_m=0.1)
    assert rider["status"] == "blocked" and rider["reason"] == "start_clearance"
    assert loona["path"] == [[32, 60], [36, 60]] and loona[
        "distance_m"
    ] == pytest.approx(0.4)
    for result in _profiles(doc, h40_cell_m=0.14 / 1.5):
        assert result["status"] == "blocked" and result["cells"] == 0


def test_quest_centres_and_native_unsnapped_endpoints():
    result = room_corridors(_quest())
    assert (
        result["origin"] == [0.025, 0.025]
        and result["cell_m"] == result["step"] == 0.05
    )
    assert result["occupied"] is None and result["profiles"][0]["cells"] == 34**2
    a, b = [0.241, 1.832], [1.8, 0.31]
    rider, loona = _profiles(_quest(), a, b)
    assert rider["reason"] == "start_clearance"
    assert loona["path"] == [a, b] and loona["distance_m"] == pytest.approx(dist(a, b))
    for profile in _profiles(_quest(), b, b):
        assert profile["path"] == [b] and profile["distance_m"] == 0


def test_quest_corner_clearance_along_entire_path():
    # Direct segment passes within a footprint of the inner corner.
    doc = _quest([[0, 0], [2, 0], [2, 1], [1, 1], [1, 2], [0, 2]])
    a, b = [1.6, 0.24], [0.24, 1.6]
    for result in _profiles(doc, a, b):
        assert result["status"] == "route" and result["distance_m"] > dist(a, b)
        assert result["path"][0] == a and result["path"][-1] == b
        for p, q in zip(result["path"], result["path"][1:]):
            offsets = np.maximum(0, 1 - np.linspace(p, q, 501))
            assert np.linalg.norm(offsets, axis=1).min() > result["radius_m"] + 0.03
    for result in _profiles(doc, [0.3, 0.3], [1.4, 1.5]):
        assert result["reason"] == "goal_clearance"


def test_quest_no_teleport_across_notch():
    doc = _quest(
        [[0, 0], [0.9, 0], [0.9, 1.67], [1.1, 1.67], [1.1, 0], [2, 0], [2, 2], [0, 2]]
    )
    rider, loona = _profiles(doc, [0.5, 0.4], [1.5, 0.4])
    assert rider["reason"] == "no_corridor"
    assert loona["status"] == "route" and max(y for _, y in loona["path"]) >= 1.81


def test_quest_both_ends_clear_but_midpoint_hits_corner():
    # Corner at the origin, shifted to lie between lattice centres.
    doc = _quest([[-1, -1], [1, -1], [1, 0], [0, 0], [0, 1], [-1, 1]])
    a, b = [-0.075, -0.125], [-0.125, -0.075]
    rider, loona = _profiles(doc, a, b)
    assert rider["status"] == "blocked"
    assert loona["status"] == "route"
    # This first pair clears the 14 cm envelope along the whole edge.
    assert loona["path"] == [a, b]
    doc["outline"][2][1] = doc["outline"][3][1] = -0.004
    doc["outline"][3][0] = doc["outline"][4][0] = -0.004
    _, loona = _profiles(doc, a, b)
    assert loona["status"] == "route"
    assert loona["distance_m"] > dist(a, b)


def test_quest_mesh_is_closed_and_does_not_move_endpoints(monkeypatch):
    cells = np.zeros((40, 40), bool)
    cells[5:35, 20] = True

    def obstacles(source, origin, step, width, height):
        assert (origin, step, width, height) == ((0.025, 0.025), 0.05, 40, 40)
        return cells

    monkeypatch.setattr(corridors, "quest_obstacles", obstacles)
    result = room_corridors(_quest(), [0.32, 1.01], [1.68, 1.2])
    assert result["occupied"][5][20] == "#"
    assert all(p["reason"] == "no_corridor" for p in result["profiles"])
    cells[5:16, 20] = False
    for p in _profiles(_quest(), [0.32, 1.01], [1.68, 1.2]):
        assert p["status"] == "route"
        for a, b in zip(p["path"], p["path"][1:]):
            pts = np.linspace(a, b, 501)
            min_dist = np.linalg.norm(
                pts - np.clip(pts, [1, 0.8], [1.05, 1.75]), axis=1
            ).min()
            assert min_dist > p["radius_m"] + 0.03
    for p in _profiles(_quest(), [0.89, 1.1], [0.3, 0.3]):
        assert p["reason"] == "start_clearance"


@pytest.mark.parametrize(
    ("source", "a", "b", "scale", "error"),
    [
        (_vacuum(), None, None, None, "invalid_h40_scale"),
        (_vacuum(), None, None, True, "invalid_h40_scale"),
        (_vacuum(), None, None, 0.009, "invalid_h40_scale"),
        (_vacuum(), [31.5, 59], [32, 60], 0.1, "invalid_point"),
        (_vacuum(["ooo", "oo"]), None, None, 0.1, "invalid_grid"),
        (_vacuum(occupied=["#"]), None, None, 0.1, "invalid_grid"),
        (_quest(), [0.4, 0.4], None, None, "point_pair_required"),
        (_quest(), [float("nan"), 1], [0, 0], None, "invalid_point"),
        (_quest(), None, None, 0.1, "unexpected_h40_scale"),
        (_quest([]), None, None, None, "invalid_outline"),
        (_quest([[0, 0], [0, 0], [1, 1]]), None, None, None, "invalid_outline"),
        (
            _quest([[0, 0], [0, 100], [100, 100]]),
            None,
            None,
            None,
            "invalid_quest_extent",
        ),
        (dict(_quest(), status="rejected"), None, None, None, "invalid_source"),
        (dict(_quest(), layer_status="invalid"), None, None, None, "invalid_source"),
    ],
)
def test_bad_input(source, a, b, scale, error):
    with pytest.raises(ValueError, match=error):
        room_corridors(source, a, b, h40_cell_m=scale)


def test_narrow_recess_between_lattice_rows_is_not_a_certified_edge():
    # 31 cm recess, centred exactly between rows. The continuous endpoint
    # fits Loona but neither 5 cm lattice row has sufficient clearance.
    doc = _quest(
        [[0, 0], [1, 0], [1, 0.845], [2, 0.845], [2, 1.155], [1, 1.155], [1, 2], [0, 2]]
    )
    rider, loona = _profiles(doc, [0.4, 0.4], [1.8, 1])
    assert rider["reason"] == "goal_clearance"
    assert loona["reason"] == "no_corridor"


def test_mesh_near_miss_requires_detour_and_shape_must_match(monkeypatch):
    cells = np.zeros((40, 40), bool)
    cells[20, 20] = True
    monkeypatch.setattr(corridors, "quest_obstacles", lambda *args: cells)
    a, b = [0.3, 0.9], [1.7, 0.9]
    for profile in _profiles(_quest(), a, b):
        assert profile["status"] == "route" and profile["distance_m"] > dist(a, b)
    cells = cells[:20]
    with pytest.raises(ValueError, match="invalid_grid"):
        room_corridors(_quest())


def test_reject_sanitized_quest_source_when_mesh_required():
    source = dict(_quest(), mesh_band_m=[0.02, 0.40])
    with pytest.raises(ValueError, match="missing_mesh"):
        room_corridors(source)
