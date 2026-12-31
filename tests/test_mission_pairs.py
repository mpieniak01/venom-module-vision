"""Integration with synthetic RGB bursts only, including failed alignment."""

from hashlib import sha256
import json

import cv2
import numpy as np
import pytest

from scripts import mission_pairs
from venom_module_vision.mission_overlap import PairReview

ANCHORS = [[40, 40], [155, 40], [270, 40], [40, 190], [155, 190], [270, 190]]


def _sample(directory, source, image, i):
    raw = cv2.imencode(".png", image)[1].tobytes()
    digest = sha256(raw).hexdigest()
    filename = f"{source}-{i}.png"
    (directory / filename).write_bytes(raw)
    rider = source == "rider"
    meta = {
        "camera_session": "s1",
        "sequence": i,
        "frame_id": f"s1-{i}",
        "sha256": digest,
        "contract_version": 1,
        "transport_epoch": 1,
        "pipeline_revision": 5,
        "image_transform": {"rotation": 0, "flip_v": False, "flip_h": False},
        "captured_monotonic_ns": i * 250_000_000,
        "encoded_width": 320,
        "encoded_height": 240,
        "host_observed_frame_age_ms": 52.3,
        "frame_age_ms": 32.2,
    }
    return {
        "file": filename,
        "bytes": len(raw),
        "sha256": digest,
        "source": source + "/rgb",
        "received_utc": f"2026-01-02T00:00:0{i}+00:00",
        "host_monotonic_ns": i * 250_000_000 + (20_000_001 if rider else 0),
        "width": 320,
        "height": 240,
        "frame_metadata": meta if rider else {},
        "source_headers": {"x-rider-stale": "false", "x-rider-placeholder": "false"}
        if rider
        else {},
    }


@pytest.fixture
def burst(tmp_path):
    return _burst(tmp_path)


def _burst(tmp_path):
    rng = np.random.default_rng(42)
    samples = []
    review = {}
    for source in ("rider", "xiaomi"):
        image = rng.integers(30, 200, (240, 320), np.uint8)
        image = cv2.GaussianBlur(image, (3, 3), 0.6)
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        for i in range(1, 4):
            current = image.copy()
            current[90:110, 150:190] = i
            sample = _sample(tmp_path, source, current, i)
            samples.append(sample)
            if i == 1:
                review[source] = {
                    "reference_sha256": sample["sha256"],
                    "anchors": ANCHORS,
                }
    points = [[30, 20], [280, 40], [290, 190], [15, 170], [124, 84]]
    review["landmarks"] = [
        {"group": str(i), "rider": p, "xiaomi": p} for i, p in enumerate(points)
    ]
    return samples, review


def _manifest(directory, samples):
    (directory / "manifest.json").write_text(
        json.dumps(
            {
                "created_utc": "2026-01-02T00:00:00+00:00",
                "samples": samples,
                "exposure_clock_verified": False,
            }
        )
    )


def _analyze(directory, burst, gap=100):
    samples, review = burst
    _manifest(directory, samples)
    return mission_pairs.analyze(directory, PairReview.model_validate(review), gap)


def test_cli_returns_receipt_pairs_and_separate_overlap(
    tmp_path, burst, monkeypatch, capsys
):
    samples, review = burst
    _manifest(tmp_path, samples)
    path = tmp_path / "review.json"
    path.write_text(json.dumps(review))
    monkeypatch.setattr("sys.argv", ["mission_pairs", str(tmp_path), str(path)])
    mission_pairs.main()
    report = json.loads(capsys.readouterr().out)
    assert report["confirmed_free_pixels"] == 0
    assert report["exposure_clock_verified"] is False
    assert report["pair_count"] == 3
    assert report["pairs"][1] == {
        "rider": "rider-2.png",
        "xiaomi": "xiaomi-2.png",
        "gap_ms": 20.000001,
    }
    assert report["rider"]["quality"] == {"ok": 3}
    assert report["xiaomi"]["max_accepted_shift_px"] < 0.1
    assert report["overlap"]["within_pixel_tolerance"] is True


def test_too_large_receipt_gap_cannot_be_rounded_down(tmp_path, burst):
    report = _analyze(tmp_path, burst, gap=20)
    assert report["pairs"] == []
    assert report["max_receipt_gap_ms"] is report["median_receipt_gap_ms"] is None


def test_drift_excluded_before_matching_and_measured_against_first(tmp_path, burst):
    rows, _ = burst
    reference = cv2.imread(str(tmp_path / rows[0]["file"]))
    for index, shift in [(1, 1), (2, 3)]:
        rows[index] = _sample(
            tmp_path, "rider", np.roll(reference, shift, axis=1), index + 1
        )
    report = _analyze(tmp_path, burst)
    assert report["rider"]["rejected"] == [
        {"file": "rider-3.png", "reason": "shift_exceeded"}
    ]
    assert [row["rider"] for row in report["pairs"]] == ["rider-1.png", "rider-2.png"]


@pytest.mark.parametrize(
    "key,value,reason",
    [
        ("transport_epoch", 2, "rider_stream_changed"),
        ("pipeline_revision", 6, "rider_stream_changed"),
        (
            "image_transform",
            {"rotation": 90, "flip_h": False, "flip_v": False},
            "rider_stream_changed",
        ),
        ("captured_monotonic_ns", 1, "rider_order"),
        ("encoded_width", 321, "rider_size_mismatch"),
        ("camera_session", "s2", "rider_stream_changed"),
        ("sequence", 1, "rider_order"),
    ],
)
def test_rider_metadata_continuity(tmp_path, burst, key, value, reason):
    meta = burst[0][1]["frame_metadata"]
    meta[key] = value
    meta["frame_id"] = f"{meta['camera_session']}-{meta['sequence']}"
    with pytest.raises(ValueError, match=reason):
        _analyze(tmp_path, burst)


@pytest.mark.parametrize("key", ["host_monotonic_ns", "received_utc", "sha256", "file"])
def test_duplicates_are_rejected_even_for_unpaired_frames(tmp_path, burst, key):
    rows, _ = burst
    rows[-1][key] = rows[-2][key]
    with pytest.raises(ValueError, match="duplicate_frame|invalid_receipt_order"):
        _analyze(tmp_path, burst, gap=0)


def test_stale_or_missing_rider_flags(tmp_path, burst):
    burst[0][2]["source_headers"].pop("x-rider-stale")
    with pytest.raises(ValueError, match="invalid_rider_flags"):
        _analyze(tmp_path, burst)


def test_wrong_reference_hash(tmp_path, burst):
    rows, review = burst
    review["xiaomi"]["reference_sha256"] = rows[-1]["sha256"]
    with pytest.raises(ValueError, match="wrong_reference"):
        _analyze(tmp_path, burst)


def test_checksum_on_unpaired_sample(tmp_path, burst):
    (tmp_path / burst[0][-1]["file"]).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum_mismatch"):
        _analyze(tmp_path, burst, gap=0)


def test_unusable_first_frame_cannot_be_silently_substituted(tmp_path, burst):
    burst[1]["rider"]["anchors"] = [[12, 12]] * 6
    with pytest.raises(ValueError, match="unusable_reference"):
        _analyze(tmp_path, burst)


def test_more_than_300_samples_rejected_before_decoding(tmp_path, burst):
    rows, _ = burst
    rows.extend({**rows[0], "file": str(i), "sha256": f"{i:064x}"} for i in range(298))
    with pytest.raises(ValueError, match="invalid_stream_size"):
        _analyze(tmp_path, burst)


def test_resolution_change_invalidates_stream(tmp_path, burst):
    burst[0][-1]["width"] = 310
    with pytest.raises(ValueError, match="stream_size_changed"):
        _analyze(tmp_path, burst)
