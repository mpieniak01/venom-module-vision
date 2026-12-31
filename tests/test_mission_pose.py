"""Offline measured-patch fixtures. No camera, registry, robot or network."""

import cv2
import numpy as np
import pytest

from venom_module_vision.frames import encoded
from venom_module_vision.mission_pose import PoseRequest, estimate_pose


def sample():
    # Optical centre is 2 m above (1,1) and tag plane is 20 cm high.
    view = {"epoch": "s1", "ptz_revision": "fixed", "calibration": "c1"}
    return {
        "robot": "rider-pi",
        "camera": {
            "width": 960,
            "height": 720,
            "fx": 600,
            "fy": 600,
            "cx": 480,
            "cy": 360,
        },
        "reference": dict(view),
        "frame": dict(view),
        "fit": [[0, 0, 180, 60], [2, 0, 780, 60], [2, 2, 780, 660], [0, 2, 180, 660]],
        "controls": [[0.5, 0.5, 330, 210], [1.5, 0.5, 630, 210], [1, 1.5, 480, 510]],
        "mount": {"tag_id": 7, "size_m": 0.12, "height_m": 0.2},
        "tag_id": 7,
        "corners": [[460, 340], [500, 340], [500, 380], [460, 380]],
        "captured_ms": 100,
        "uncertainty_ms": 10,
        "now_ms": 150,
    }


def estimate(data):
    return estimate_pose(PoseRequest.model_validate(data))


@pytest.mark.parametrize("turns", range(4))
def test_rotated_mount_offsets_and_canonical_heading(turns):
    data = sample()
    data["mount"].update(forward_m=0.1, right_m=0.03)
    data["corners"] = data["corners"][turns:] + data["corners"][:turns]
    result = estimate(data)
    assert result.age_ms == 60
    assert result.max_error_m < 1e-6
    assert result.tag_error_px < 1e-5
    assert ((result.yaw_deg - 90 * turns + 180) % 360) - 180 == pytest.approx(
        0, abs=1e-4
    )
    expected = [(0.90, 0.97), (1.03, 0.90), (1.10, 1.03), (0.97, 1.10)]
    assert (result.x_m, result.y_m) == pytest.approx(expected[turns], abs=1e-4)


def test_tilted_camera_distorted_lens_and_tilted_base():
    data = sample()
    data["robot"] = "loona"
    data["mount"].update(forward_m=0.06, right_m=0.04, yaw_deg=30)
    data["camera"]["distortion"] = [-0.1, 0.01, 0.001, -0.002, 0.0]
    k = np.array([[600.0, 0, 480], [0, 600.0, 360], [0, 0, 1.0]])
    d = np.array(data["camera"]["distortion"])
    tilt = 0.45
    camera = cv2.Rodrigues(np.array([tilt, 0.0, 0.0]))[0]
    centre = np.array([1.0, 1.0 - 2.5 * np.tan(tilt), -2.5])

    def project(xyz):
        return (
            cv2.projectPoints(
                np.array(xyz, dtype=float), camera, -camera @ centre, k, d
            )[0]
            .reshape(-1, 2)
            .tolist()
        )

    for points in (data["fit"], data["controls"]):
        for row in points:
            row[2:] = project([[row[0], row[1], 0]])[0]
    base = np.array([1.37, 1.14, 0.0])
    body = (
        cv2.Rodrigues(np.array([0.0, 0.0, np.pi / 2]))[0]
        @ cv2.Rodrigues(np.array([0.0, -0.14, 0.0]))[0]
    )
    tag = base + body @ np.array([0.06, 0.04, -0.2])
    rotation = body @ cv2.Rodrigues(np.array([0.0, 0.0, np.pi / 6]))[0]
    points = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]]) * 0.06
    data["corners"] = project(points @ rotation.T + tag)
    result = estimate(data)
    assert result.robot == "loona"
    assert (result.x_m, result.y_m, result.yaw_deg) == pytest.approx(
        (1.37, 1.14, 90), abs=1e-4
    )


def _with_image(centres):
    data = sample()
    del data["corners"], data["tag_id"]
    image = np.full((720, 960), 255, np.uint8)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    tag = cv2.aruco.generateImageMarker(dictionary, 7, 41)
    for x in centres:
        image[340:381, x - 20 : x + 21] = tag
    data["image"] = encoded(cv2.cvtColor(image, cv2.COLOR_GRAY2RGB))
    return data


def test_apriltag_detection_from_png():
    result = estimate(_with_image([480]))
    assert result.tag_id == 7
    assert (result.x_m, result.y_m) == pytest.approx((1.0, 1.0), abs=1e-5)


@pytest.mark.parametrize("centres", [[], [280, 680]])
def test_missing_or_duplicate_tag(centres):
    with pytest.raises(ValueError, match="pose_missing_or_duplicate_tag"):
        estimate(_with_image(centres))


@pytest.mark.parametrize("field", ["epoch", "ptz_revision", "calibration"])
def test_changed_reference(field):
    data = sample()
    data["frame"][field] = "other"
    with pytest.raises(ValueError, match="pose_view_changed"):
        estimate(data)


@pytest.mark.parametrize(
    "changes,reason",
    [
        ({"now_ms": 341}, "pose_unqualified_exposure"),
        ({"captured_ms": 141}, "pose_unqualified_exposure"),
        ({"tag_id": 8}, "pose_unexpected_tag"),
        ({"tag_id": None}, "pose_requires_one_detection_source"),
        ({"image": "ab12"}, "pose_requires_one_detection_source"),
        (
            {"corners": [[10, 12], [20, 12], [20, 22], [10, 22]]},
            "pose_invalid_tag_polygon",
        ),
        (
            {"corners": [[460, 340], [460, 380], [500, 380], [500, 340]]},
            "pose_invalid_tag_polygon",
        ),
        (
            {"corners": [[960, 340], [500, 340], [500, 380], [460, 380]]},
            "pose_pixel_outside_frame",
        ),
        (
            {"corners": [[440, 320], [520, 320], [520, 400], [440, 400]]},
            "pose_inconsistent_tag",
        ),
        (
            {"corners": [[840, 340], [880, 340], [880, 380], [840, 380]]},
            "pose_outside_calibration",
        ),
        (
            {"controls": [[0, 0, 180, 60], [1.5, 0.5, 630, 210], [1, 1.5, 480, 510]]},
            "pose_repeated_landmark",
        ),
        (
            {
                "controls": [
                    [0.5, 0.5, 330, 210],
                    [1.5, 0.5, 630, 210],
                    [1, 0.5, 480, 210],
                ]
            },
            "pose_landmarks_degenerate",
        ),
        (
            {
                "controls": [
                    [0.5, 0.5, 330, 210],
                    [1.5, 0.5, 630, 210],
                    [1, 1.5, 480, 530],
                ]
            },
            "pose_floor_error",
        ),
    ],
)
def test_unqualified_evidence(changes, reason):
    with pytest.raises(ValueError, match=reason):
        estimate({**sample(), **changes})


def test_camera_intrinsics_must_match_image():
    data = _with_image([480])
    data["camera"]["width"] = 900
    with pytest.raises(ValueError, match="pose_image_size_mismatch"):
        estimate(data)


def test_rejects_competing_planar_hypotheses():
    # A small off-axis tag can support two plausible but distinct base poses.
    data = sample()
    for corner in data["corners"]:
        corner[0] += 80
    with pytest.raises(ValueError, match="pose_ambiguous_tag"):
        estimate(data)


def test_invalid_floor_view_below_tag():
    data = sample()
    data["mount"]["height_m"] = 2.0
    data["camera"].update(fx=540, fy=540)
    with pytest.raises(ValueError, match="pose_invalid_floor_view"):
        estimate(data)


def test_camera_solver_failure_is_a_rejected_sample(monkeypatch):
    def fail(*args):
        raise cv2.error()

    monkeypatch.setattr(cv2, "solvePnP", fail)
    with pytest.raises(ValueError, match="pose_calculation_failed"):
        estimate(sample())
