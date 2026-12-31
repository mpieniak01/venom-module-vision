"""One-pixel evidence must survive conservative patch projection."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from venom_module_vision.mission_patch import PatchRequest, project_patch


@pytest.fixture
def scene():
    example = Path(__file__).resolve().parents[1] / "docs/examples/mission-compare.json"
    data = json.loads(example.read_bytes())
    del data["xiaomi_grid"]
    data.update(
        mask_frame=dict(data["pose"]["frame"]),
        mask_captured_ms=100,
        mask=["." * 960] * 720,
    )
    return data


def _mark(scene, u, v, mark):
    row = scene["mask"][v]
    scene["mask"][v] = row[:u] + mark + row[u + 1 :]


def _project(data):
    return project_patch(PatchRequest.model_validate(data))


def test_pixel_obstacle_and_missing_evidence_are_preserved(scene):
    _mark(scene, 550, 345, "#")
    _mark(scene, 730, 80, "?")
    result = _project(scene)
    assert result.xiaomi_grid == [
        "........?",
        *(["........."] * 3),
        ".....#...",
        *(["........."] * 4),
    ]
    report = result.comparison
    assert (5, 4) in report.pose_only.route.cells
    assert (5, 4) not in report.pose_and_obstacles.route.cells
    assert report.newly_blocked_cells == 2


def test_unknown_floor_under_robot_cannot_be_assumed_clear(scene):
    _mark(scene, 480, 360, "?")
    result = _project(scene)
    assert result.xiaomi_grid[4][4] == "?"
    assert result.comparison.pose_and_obstacles.status == "blocked"


def test_one_boundary_pixel_affects_all_touching_cells(scene):
    _mark(scene, 510, 390, "?")
    _mark(scene, 550, 425, "#")
    result = _project(scene)
    assert result.xiaomi_grid[4][4:6] == "??"
    assert result.xiaomi_grid[5][4:6] == "?#"


def test_no_extrapolation_near_image_edge(scene):
    # Shift principal point and all observations. The first patch column
    # now reaches x=1 px, leaving no room for reprojection uncertainty.
    pose = scene["pose"]
    pose["camera"]["cx"] -= 179
    for row in pose["fit"] + pose["controls"] + pose["corners"]:
        row[-2] -= 179
    result = _project(scene)
    assert result.xiaomi_grid == ["?........"] * 9


def test_distorted_projection_checks_interior_of_curved_edge(scene):
    pose = scene["pose"]
    camera = np.array([[600.0, 0, 480], [0, 600.0, 360], [0, 0, 1]])
    coefficients = np.array([-0.12, 0.02, -0.003, 0.002, 0.0])
    pose["camera"]["distortion"] = coefficients.tolist()

    def distort(u, v):
        point = np.array([[(u - 480) / 600, (v - 360) / 600, 1.0]])
        return cv2.projectPoints(point, np.zeros(3), np.zeros(3), camera, coefficients)[
            0
        ].ravel()

    for row in pose["fit"] + pose["controls"] + pose["corners"]:
        row[-2:] = distort(*row[-2:]).tolist()
    # Pixel on the bottom edge of (6, 3) and top edge of (6, 4).
    u, v = np.rint(distort(609, 324)).astype(int)
    _mark(scene, u, v, "#")
    result = _project(scene)
    assert result.xiaomi_grid[3][6] == result.xiaomi_grid[4][6] == "#"
    assert result.xiaomi_grid[4][4] == "."


@pytest.mark.parametrize("field", ["epoch", "ptz_revision", "calibration"])
def test_mask_view_mismatch(scene, field):
    scene["mask_frame"][field] = "changed"
    with pytest.raises(ValueError, match="mask_exposure_mismatch"):
        _project(scene)


def test_mask_from_previous_frame(scene):
    scene["mask_captured_ms"] -= 1
    with pytest.raises(ValueError, match="mask_exposure_mismatch"):
        _project(scene)


@pytest.mark.parametrize(
    "key, value, reason",
    [
        ("now_ms", 500, "pose_unqualified_exposure"),
        ("tag_id", 9, "pose_unexpected_tag"),
    ],
)
def test_pose_must_be_qualified(scene, key, value, reason):
    scene["pose"][key] = value
    with pytest.raises(ValueError, match=reason):
        _project(scene)


def test_mask_dimension_mismatch(scene):
    scene["mask"][3] = "." * 959
    with pytest.raises(ValueError, match="mask_size_mismatch"):
        _project(scene)


def test_missing_pixels_cannot_be_encoded_as_space(scene):
    _mark(scene, 0, 0, " ")
    with pytest.raises(ValueError, match="string_pattern_mismatch"):
        _project(scene)


def test_larger_patch_than_calibration(scene):
    scene["mission"]["cell_m"] = 0.25
    with pytest.raises(ValueError, match="outside_calibration"):
        _project(scene)


def test_oblique_view_projects_floor_independently_of_tag_height(scene):
    pose = scene["pose"]
    camera = np.array([[600.0, 0, 480], [0, 600.0, 360], [0, 0, 1]])
    rotation = cv2.Rodrigues(np.array([0.45, 0.0, 0.0]))[0]
    centre = np.array([1.0, 1.0 - 2.5 * np.tan(0.45), -2.5])

    def pixel(x, y, z=0.0):
        xyz = np.array([[x, y, z]])
        return cv2.projectPoints(xyz, rotation, -rotation @ centre, camera, None)[
            0
        ].ravel()

    for point in pose["fit"] + pose["controls"]:
        point[2:] = pixel(*point[:2]).tolist()
    pose["corners"] = [
        pixel(x, y, -0.2).tolist()
        for x, y in ((0.94, 0.94), (1.06, 0.94), (1.06, 1.06), (0.94, 1.06))
    ]
    u, v = np.rint(pixel(1.21, 0.99)).astype(int)
    _mark(scene, u, v, "#")
    result = _project(scene)
    assert result.xiaomi_grid[4] == ".....#..."
    assert result.comparison.pose_and_obstacles.start.xy == (4, 4)


def test_failed_mask_projection_returns_no_comparison(scene, monkeypatch):
    def fail(*args):
        raise cv2.error()

    monkeypatch.setattr(cv2, "integral", fail)
    with pytest.raises(ValueError, match="pose_calculation_failed"):
        _project(scene)
