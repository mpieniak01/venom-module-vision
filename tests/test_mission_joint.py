import json
import sys
from hashlib import sha256

import numpy as np
import pytest
from test_mission_pairs import _burst, _manifest
from venom_module_vision.mission_joint_map import CODES
from venom_module_vision.mission_range import RangeReference, distance_layers

from scripts import mission_joint as cli


@pytest.fixture
def burst(tmp_path):
    return _burst(tmp_path)


def reference():
    return dict(
        purpose="visual_reference_only",
        version=1,
        revision=3,
        values=dict(
            reference_pose="lowest",
            frame_size=[320, 240],
            camera_height_cm=15,
            robot_width_cm=12,
            track_width_cm=18,
            visible=True,
            left_edge=[[0.25, 0.25], [0.25, 1]],
            right_edge=[[0.75, 0.25], [0.75, 1]],
            markers=[[10, 1], [12.5, 0.8], [20, 0.5], [40, 0.25]],
        ),
    )


@pytest.fixture
def setup(tmp_path, burst, monkeypatch):
    frames, review = burst
    _manifest(tmp_path, frames)
    review = cli.StaticReview(
        **review,
        rider_exclude=[[[130, 95], [140, 95], [140, 115], [130, 115]]],
        xiaomi_exclude=[],
    )

    def fake(rgb):
        rug = np.ones(rgb.shape[:2], bool)
        if rgb[100, 160, 0] == 2:
            rug[100, 160] = False
        return dict(rug=rug, floor=np.zeros_like(rug))

    monkeypatch.setattr(cli, "surface_masks", fake)
    return review, RangeReference(**reference())


def test_calibrated_rows_and_missing_support(tmp_path, setup):
    report, layers = cli.analyze(tmp_path, *setup)
    assert report["confirmed_free_pixels"] == 0 and not report["posture_verified"]
    assert report["range"]["max_held_out_error_cm"] < 1e-8
    assert not report["range"]["metric_verified"]
    assert report["range"]["both_views_estimated_pixels"] > 0
    assert layers["labels"][100, 160] == CODES["unknown"]
    assert layers["labels"][100, 135] == CODES["excluded"]
    for field in ("forward_cm", "sensitivity_min_cm", "sensitivity_max_cm"):
        a = layers[field]
        assert a[120, 160] == pytest.approx(20)
        assert a[150, 160] == pytest.approx(16)
        assert np.isnan(a[100, 135]) and np.isnan(a[100, 160])
        assert np.isnan(a[45, 150]) and np.isnan(a[115, 50])
        assert np.isnan(a[0, 0])


def test_no_extrapolation_for_conflicting_pixels(setup):
    r, ref = setup
    labels = np.full((240, 320), CODES["conflict"], np.uint8)
    report, layers = distance_layers(r, ref, labels)
    assert report["estimated_pixels"] == 0 and report["forward_span_cm"] is None
    assert np.isnan(layers["forward_cm"]).all()


def test_exclude_pixels_outside_lane_in_one_projection(monkeypatch, setup):
    r, ref = setup
    labels = np.zeros((240, 320), np.uint8)
    labels[120, 160] = CODES["both_floor"]
    monkeypatch.setattr(
        "venom_module_vision.mission_range.rider_projections",
        lambda s, p: iter([p, p + [100, 0]]),
    )
    assert distance_layers(r, ref, labels)[0]["estimated_pixels"] == 0


@pytest.mark.parametrize(
    "key,value",
    [
        ("reference_pose", "unknown"),
        ("robot_width_cm", 50),
        ("left_edge", [[0.8, 0.25], [0.9, 1]]),
        ("markers", [[10, 1], [20, 0.9], [20, 0.7], [40, 0.3]]),
        ("markers", [[10, 1], [20, 0.9], [30, 0.7], [40]]),
        ("markers", [[10, 1], [20, 0.9], [30, 0.7], [40, -0.1]]),
    ],
)
def test_bad_reference(key, value):
    raw = reference()
    raw["values"][key] = value
    with pytest.raises(ValueError):
        RangeReference(**raw)


def test_nonphysical_sensitivity(setup):
    raw = reference()
    raw["values"]["markers"] = [[10, 1], [50, 0.95], [100, 0.90], [200, 0.35]]
    with pytest.raises(ValueError, match="nonphysical"):
        distance_layers(setup[0], RangeReference(**raw), np.zeros((240, 320)))


def test_transform_and_frame_mismatch(tmp_path, setup, burst):
    frames, _ = burst
    for sample in frames[:3]:
        sample["frame_metadata"]["image_transform"]["flip_v"] = True
    _manifest(tmp_path, frames)
    with pytest.raises(ValueError, match="reference_frame_mismatch"):
        cli.analyze(tmp_path, *setup)


def test_wrong_dimensions(tmp_path, setup):
    raw = reference()
    raw["values"]["frame_size"] = [640, 480]
    with pytest.raises(ValueError, match="reference_frame_mismatch"):
        cli.analyze(tmp_path, setup[0], RangeReference(**raw))


def test_too_few_pairs(tmp_path, setup, burst):
    _manifest(tmp_path, burst[0][:-1])
    with pytest.raises(ValueError, match="insufficient_pairs"):
        cli.analyze(tmp_path, *setup)


def test_changed_manifest(tmp_path, setup, monkeypatch):
    def replace(directory, spec):
        (directory / "manifest.json").write_text("{}")

    monkeypatch.setattr(cli, "pair_archive", replace)
    with pytest.raises(ValueError, match="archive_changed"):
        cli.analyze(tmp_path, *setup)


def test_cli(tmp_path, setup, monkeypatch, capsys):
    review, ref = setup
    r, g, out = (tmp_path / s for s in ("review.json", "geometry.json", "output.npz"))
    r.write_text(review.model_dump_json())
    g.write_text(ref.model_dump_json())
    monkeypatch.setattr(sys, "argv", ["joint", str(tmp_path), str(r), str(g), str(out)])
    cli.main()
    result = json.loads(capsys.readouterr().out)
    assert result["layers_sha256"] == sha256(out.read_bytes()).hexdigest()
    with np.load(out) as layers:
        assert layers["labels"].shape == (240, 320)
    with pytest.raises(FileExistsError):
        cli.main()


def _posture_sidecar(tmp_path, times=(220, 470, 720)):
    from test_mission_posture import obs

    observations = [obs(t) for t in times]
    for row in observations:
        for field in ("sent_ns", "received_ns"):
            row[field] -= 5_000_000_000
    return json.dumps(
        dict(
            observations=observations,
            manifest_sha256=sha256(
                (tmp_path / "manifest.json").read_bytes()
            ).hexdigest(),
        )
    ).encode()


def test_sidecar_compares_same_pairs_without_granting_motion(tmp_path, setup):
    sidecar = _posture_sidecar(tmp_path)
    report, layers = cli.analyze(
        tmp_path, *setup, posture=sidecar, compare_visibility=True
    )
    assert report["posture_sha256"] == sha256(sidecar).hexdigest()
    assert report["posture"]["stable"] and report["posture"]["matched_count"] == 3
    assert [f["file"] for f in report["posture"]["frames"]] == [
        p["rider"] for p in report["pairs"]
    ]
    assert not report["posture_verified"] and not report["confirmed_free_pixels"]
    assert report["visibility"]["applied_count"] == 0
    assert report["baseline"]["surface"] == report["surface"]
    for field in ("labels", "forward_cm", "sensitivity_min_cm", "sensitivity_max_cm"):
        np.testing.assert_equal(layers[field], layers["baseline_" + field])


def test_posture_rejects_mismatch_and_missing_or_unstable_samples(tmp_path, setup):
    records = json.loads(_posture_sidecar(tmp_path))
    records["manifest_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="posture_manifest_mismatch"):
        cli.analyze(tmp_path, *setup, posture=json.dumps(records).encode())
    with pytest.raises(ValueError, match="insufficient_posture_pairs"):
        cli.analyze(tmp_path, *setup, posture=_posture_sidecar(tmp_path, (220, 470)))
    records = json.loads(_posture_sidecar(tmp_path))
    records["observations"][1]["xgo"]["sensor_quality"]["sensors"]["yaw"]["value"] = 90
    with pytest.raises(ValueError, match="unstable_posture"):
        cli.analyze(tmp_path, *setup, posture=json.dumps(records).encode())


def test_low_light_inference_sees_correction_but_masks_check_raw(monkeypatch):
    raw = np.full((32, 32, 3), 40, np.uint8)
    raw[:5] = 10
    raw[:2] = 0
    original = raw.copy()
    seen = []

    def predict(rgb, *args):
        seen.append(rgb)
        return "prediction"

    monkeypatch.setattr(cli.inference, "_available", lambda name: False)
    with pytest.raises(ValueError, match="local_segformer_unavailable"):
        cli._improved(raw, {"file": "sample"}, [])
    monkeypatch.setattr(cli.inference, "_available", lambda name: True)
    monkeypatch.setattr(cli.inference, "_predict", predict)
    monkeypatch.setattr(cli, "surface_masks", lambda rgb, seg: (rgb, seg))
    diagnostics = []
    frame, seg = cli._improved(raw, {"file": "sample"}, diagnostics)
    assert diagnostics[0]["applied"] and seg == "prediction"
    assert np.median(seen[0]) > np.median(raw)
    assert np.array_equal(frame, original) and not seen[0][:2].any()


def test_unmatched_frame_removes_corresponding_xiaomi(tmp_path, setup, burst):
    frames, _ = burst
    records = _posture_sidecar(tmp_path)
    samples = {f["file"]: f for f in frames}
    pairs = [
        {"rider": r["file"], "xiaomi": x["file"]}
        for r, x in zip(frames[:3], frames[3:], strict=True)
    ]
    samples["late"] = {**frames[2], "file": "late", "host_monotonic_ns": 1_500_000_000}
    retained, extra = cli._with_posture(
        records,
        json.loads(records)["manifest_sha256"],
        pairs + [{"rider": "late", "xiaomi": "other"}],
        samples,
    )
    assert retained == pairs and extra["posture"]["stable"]
    assert extra["rejected_posture"][0]["file"] == "late"
