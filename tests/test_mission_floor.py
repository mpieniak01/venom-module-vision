"""Model-free floor visibility and archive checks on synthetic RGB."""

from hashlib import sha256
import json

import cv2
import numpy as np
import pytest

from scripts import mission_reference
from venom_module_vision import inference
from venom_module_vision.mission_floor import assess_floor


@pytest.fixture
def rgb():
    return np.repeat(
        np.tile(np.arange(32, 96, dtype=np.uint8), (64, 1))[:, :, None], 3, 2
    )


@pytest.fixture
def semantic():
    return (
        np.full((8, 8), 3, np.uint8),
        np.ones((8, 8), np.float32),
        {3: "floor", 4: "rug"},
    )


def test_high_score_floor_is_only_a_candidate(rgb, semantic):
    result = assess_floor(rgb, semantic)
    assert result.predicted_fraction == 1
    assert result.candidate_fraction == result.largest_candidate_fraction == 36 / 64
    assert result.confirmed_free_pixels == 0
    assert "mask" not in result.model_dump()


@pytest.mark.parametrize("reason", ["rug", "weak", "isolated"])
def test_exclude_weak_or_nonfloor_labels(rgb, semantic, reason):
    classes, scores, _ = semantic
    if reason == "weak":
        scores.fill(0.79)
    else:
        classes.fill(4)
        if reason == "isolated":
            classes[2, 2] = 3
    assert assess_floor(rgb, semantic).candidate_fraction == 0


@pytest.mark.parametrize("level", [0, 100, 255])
def test_bad_exposure_vetoes_even_unanimous_predictions(rgb, semantic, level):
    rgb.fill(level)
    result = assess_floor(rgb, semantic)
    assert result.limited_view and result.candidate_fraction == 0


def test_clipped_strip_splits_connected_candidates(rgb, semantic):
    rgb[:, 30:34] = 255
    result = assess_floor(rgb, semantic)
    assert result.candidate_fraction == 33 / 64
    assert result.largest_candidate_fraction == 33 / 128


@pytest.mark.parametrize("fault", ["shape", "nan", "label", "range", "taxonomy"])
def test_invalid_segmentation(rgb, semantic, fault):
    classes, scores, names = semantic
    if fault == "shape":
        scores = scores[:-1]
    elif fault == "nan":
        scores[0, 0] = np.nan
    elif fault == "range":
        scores[0, 0] = 1.1
    elif fault == "label":
        classes[1, 1] = 42
    else:
        names[3] = "carpet"
    with pytest.raises(ValueError, match="floor"):
        assess_floor(rgb, (classes, scores, names))


def test_missing_weights_cannot_start_remote_fallback(rgb, monkeypatch):
    monkeypatch.setattr(inference, "_available", lambda key: False)
    with pytest.raises(ValueError, match="local_segformer_unavailable"):
        assess_floor(rgb)


@pytest.fixture
def archive(tmp_path, rgb):
    data = cv2.imencode(".png", rgb)[1].tobytes()
    (tmp_path / "frame.png").write_bytes(data)
    return {
        "source": "test/rgb",
        "file": "frame.png",
        "bytes": len(data),
        "sha256": sha256(data).hexdigest(),
        "received_utc": "2026-01-01T10:00:00+00:00",
        "width": 64,
        "height": 64,
        "frame_metadata": {"frame_age_seconds_at_request": 0.8},
    }


def test_archived_rgb_has_no_exposure_clock_claim(
    tmp_path, archive, monkeypatch, semantic
):
    def predict(rgb, model, size, device):
        assert (model, size, device) == ("segformer", (512, 512), "cpu")
        return semantic

    monkeypatch.setattr(inference, "_available", lambda key: True)
    monkeypatch.setattr(inference, "_predict", predict)
    (tmp_path / "manifest.json").write_text(json.dumps({"samples": [archive]}))
    report = mission_reference.analyze(tmp_path)["test/rgb"]
    assert report["verified_rgb"] == report["analyzed"] == 1
    assert report["reported_age_above_limit"] == 1
    assert report["rows"][0]["confirmed_free_pixels"] == 0


@pytest.mark.parametrize(
    "change,reason",
    [
        ({"width": 65}, "invalid_archive_frame"),
        ({"sha256": "bad"}, "checksum_mismatch"),
        ({"source_headers": {"x-rider-stale": "true"}}, "invalid_archive_metadata"),
        ({"file": "../escape.png"}, "invalid_input_path"),
    ],
)
def test_rejects_unreliable_archive_inputs(tmp_path, archive, change, reason):
    with pytest.raises(ValueError, match=reason):
        mission_reference._rgb(tmp_path, {**archive, **change})


def test_archive_name_collision_fails_before_analysis(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["mission_reference", "a/burst", "b/burst"])
    monkeypatch.setattr(mission_reference, "analyze", lambda _: pytest.fail("analysis"))
    with pytest.raises(SystemExit) as exc:
        mission_reference.main()
    assert exc.value.code == 2
    assert "duplicate archive name" in capsys.readouterr().err


def test_verify_whole_window_before_reporting_quartile_sample(
    tmp_path, archive, monkeypatch, semantic, capsys
):
    frames = []
    for i in range(4):
        raw = cv2.imencode(".png", np.full((64, 64, 3), 85 + i, np.uint8))[1].tobytes()
        name = f"synthetic-{i}.png"
        (tmp_path / name).write_bytes(raw)
        frames.append(
            {
                **archive,
                "file": name,
                "bytes": len(raw),
                "sha256": sha256(raw).hexdigest(),
                "received_utc": f"2026-01-01T10:00:0{i}+00:00",
            }
        )
    pairs = [{"test": row["file"]} for row in frames]
    manifest = json.dumps({"frames": {"test": frames}, "pairs": pairs}).encode()
    (tmp_path / "window.json").write_bytes(manifest)
    index = {
        "windows": [
            {"manifest": "window.json", "manifest_sha256": sha256(manifest).hexdigest()}
        ]
    }
    (tmp_path / "summary.json").write_text(json.dumps(index))
    monkeypatch.setattr(inference, "_available", lambda key: True)
    monkeypatch.setattr(inference, "_predict", lambda *args: semantic)
    monkeypatch.setattr("sys.argv", ["mission_reference", str(tmp_path)])
    monkeypatch.setattr(cv2, "setNumThreads", lambda threads: None)
    mission_reference.main()
    report = json.loads(capsys.readouterr().out)
    result = report["archives"][tmp_path.name]["test"]
    assert result["verified_rgb"] == 4 and result["analyzed"] == 3
    assert report["exposure_clock_verified"] is report["ground_truth"] is False
    (tmp_path / frames[0]["file"]).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum_mismatch"):
        mission_reference.analyze(tmp_path)


@pytest.mark.parametrize(
    "stamp,reason",
    [
        ("2026-01-01T10:00:00+00:00", "non_increasing_receipt_time"),
        ("2026-01-01T10:01:00+00:00", "duplicate_rgb"),
    ],
)
def test_duplicate_receipt_or_pixels_rejected(
    tmp_path, archive, monkeypatch, stamp, reason
):
    samples = [archive, {**archive, "received_utc": stamp}]
    (tmp_path / "manifest.json").write_text(json.dumps({"samples": samples}))
    monkeypatch.setattr(mission_reference, "_measurement", lambda *args: {})
    with pytest.raises(ValueError, match=reason):
        mission_reference.analyze(tmp_path)
