"""Two synthetic cameras, a flat floor and a known relative rotation."""

from hashlib import sha256
import json

import numpy as np
import pytest
from test_mission_joint import _posture_sidecar
from test_mission_pairs import ANCHORS, _burst, _manifest
from test_mission_rider_tilt import reference, scene
from test_mission_vanishing import _scene

from scripts import mission_ground as cli
from scripts.mission_joint import StaticReview, _with_posture
from venom_module_vision.mission_ground import floor_xy, ground_review, _rigid


@pytest.fixture
def setup():
    xiaomi = _scene(pitch=15, roll=0)
    v, e = scene(0, 0)
    lines = dict(
        xiaomi=xiaomi,
        rider=dict(verticals=v, parallel_edges=e),
        xiaomi_height_cm=80,
        rider_sha256="a" * 64,
        xiaomi_sha256="b" * 64,
    )
    angle = np.deg2rad(30)
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    marks = []
    for i, (x, y) in enumerate(
        [(-10, 30), (10, 32), (13, 60), (-14, 62), (4, 47), (-6, 42)]
    ):
        u, w = np.array([x, y]) @ rot + [-25, 120]
        p = np.deg2rad(15)
        z = w * np.cos(p) + 80 * np.sin(p)
        marks.append(
            dict(
                group=str(i),
                rider=[160 + 180 * x / y, 120 + 180 * 14 / y],
                xiaomi=[
                    479.5 + 550 * u / z,
                    269.5 + 550 * (80 * np.cos(p) - w * np.sin(p)) / z,
                ],
            )
        )
    review = StaticReview(
        landmarks=marks,
        rider_exclude=[],
        xiaomi_exclude=[],
        rider=dict(reference_sha256=lines["rider_sha256"], anchors=ANCHORS),
        xiaomi=dict(reference_sha256=lines["xiaomi_sha256"], anchors=ANCHORS),
    )
    labels = np.zeros((540, 960), np.uint8)
    x, y = np.rint(marks[-1]["xiaomi"]).astype(int)
    labels[y, x : x + 4] = [6, 7, 8, 1]
    return review, reference(), labels, lines


def test_known_rotation_and_no_free_space(setup):
    g, layers = ground_review(*setup)
    json.dumps(g, allow_nan=False)
    assert g["heading_right_from_xiaomi_forward_deg"] == pytest.approx(30)
    assert g["rider_origin_in_xiaomi_cm"] == pytest.approx([-25, 120])
    assert g["held_out_max_cm"] < 1e-6 and g["max_difference_cm"] < 1e-4
    assert g["free_height_check"]["height_cm"] == pytest.approx(14)
    assert not g["free_height_check"]["used_for_map"]
    assert g["shared_pixels"] == 2 and not g["metric_verified"]
    assert (
        g["confirmed_free_pixels"] == 0 and "rider_height_unconfirmed" in g["blockers"]
    )
    for values in layers.values():
        np.testing.assert_equal(np.isfinite(values), np.isin(setup[2], [6, 7]))


def test_rejections_do_not_create_support(setup):
    review, ref, labels, lines = setup
    lines["xiaomi"]["vertical"] = _scene(pitch=30, roll=0)["vertical"]
    review.landmarks[0].rider[0] += 9
    labels.fill(0)
    g, layers = ground_review(*setup)
    assert "overlap_rejected" in g["blockers"]
    assert "xiaomi_inconsistent_vertical" in g["blockers"]
    assert g["median_difference_cm"] is None and np.isnan(layers["difference_cm"]).all()


def test_input_limits(setup):
    review, ref, labels, lines = setup
    with pytest.raises(ValueError, match="line_reference"):
        ground_review(review, ref, labels, dict(lines, xiaomi_sha256="c" * 64))
    with pytest.raises(ValueError, match="invalid_joint"):
        ground_review(review, ref, labels.T, lines)
    with pytest.raises(ValueError, match="invalid_xiaomi_height"):
        ground_review(review, ref, labels, dict(lines, xiaomi_height_cm=True))
    labels[0, 0] = 6
    with pytest.raises(ValueError, match="outside_shared"):
        ground_review(*setup)


def test_horizon_and_reflection():
    camera = dict(pitch_deg=0, roll_deg=0, principal_px=[100, 50], focal_px=100)
    for y in (40, 50):
        with pytest.raises(ValueError, match="invalid_ground"):
            floor_xy([[100, y]], camera, 14)
    points = floor_xy([[100, 100], [120, 100], [100, 150]], camera, 14)
    np.testing.assert_allclose(points, [[0, 28], [5.6, 28], [0, 14]])
    rot, _ = _rigid(points, points * [-1, 1])
    assert np.linalg.det(rot) == pytest.approx(1)


@pytest.mark.parametrize(
    "yaw, expected",
    [
        ([-179, -179, 179, 179], -180),
        ([181, 181, 179, 179], -180),
        ([179, -179, -179], -179),
        ([359, 1, 1, 359], 0),
    ],
)
def test_stable_imu_yaw_wraps_across_the_boundary(yaw, expected):
    frames = [dict(yaw_deg=y, pitch_deg=3, roll_deg=-2) for y in yaw]
    assert cli._imu_median(frames) == dict(yaw=expected, pitch=3, roll=-2)


def test_cli_checks_provenance(tmp_path, setup, monkeypatch, capsys):
    review, ref, labels, lines = setup
    samples, _ = _burst(tmp_path)
    for sample in samples:
        if sample["source"] == "xiaomi/rgb":
            sample.update(width=960, height=540)
    _manifest(tmp_path, samples)
    manifest = tmp_path / "manifest.json"
    digest = sha256(manifest.read_bytes()).hexdigest()
    posture = _posture_sidecar(tmp_path)
    (tmp_path / "p").write_bytes(posture)
    pairs = [
        dict(rider=samples[i]["file"], xiaomi=samples[i + 3]["file"]) for i in range(3)
    ]
    _, extra = _with_posture(posture, digest, pairs, {s["file"]: s for s in samples})
    review_dict = review.model_dump()
    for key, i in (("rider", 0), ("xiaomi", 3)):
        review_dict[key]["reference_sha256"] = lines[key + "_sha256"] = samples[i][
            "sha256"
        ]
    np.savez(tmp_path / "j.npz", labels=labels)
    joint = dict(
        pairs=pairs,
        manifest_sha256=digest,
        review=review_dict,
        layers_sha256=sha256((tmp_path / "j.npz").read_bytes()).hexdigest(),
        reference=ref.model_dump(),
        **extra,
    )
    (tmp_path / "j").write_text(json.dumps(joint))
    (tmp_path / "l").write_text(json.dumps(lines))
    monkeypatch.setattr(
        "sys.argv",
        [
            "ground",
            str(manifest),
            *[str(tmp_path / i) for i in ("j", "j.npz", "p", "l", "out")],
        ],
    )
    cli.main()
    g = json.loads(capsys.readouterr().out)
    assert (
        g["pair_count"] == 3
        and g["layers_sha256"] == sha256((tmp_path / "out").read_bytes()).hexdigest()
    )
    assert g["imu_median_deg"] == dict(yaw=179.5, pitch=2, roll=1)
    lines["xiaomi_sha256"] = "0" * 64
    (tmp_path / "l").write_text(json.dumps(lines))
    with pytest.raises(ValueError, match="wrong_reference_frame"):
        cli.main()
    joint["posture"]["stable"] = False
    (tmp_path / "j").write_text(json.dumps(joint))
    with pytest.raises(ValueError, match="posture_mismatch"):
        cli.main()
    (tmp_path / "p").write_bytes(b"")
    with pytest.raises(ValueError, match="archive_mismatch"):
        cli.main()
