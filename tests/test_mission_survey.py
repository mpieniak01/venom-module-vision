"""Burst review uses synthetic frames, no camera or model."""

from hashlib import sha256
import json

import cv2
import numpy as np
import pytest

from scripts import mission_survey as cli
from venom_module_vision import mission_survey as review


@pytest.fixture
def spec(monkeypatch):
    def masks(frame):
        return {"floor": frame[:, :, 0] == 1, "rug": frame[:, :, 0] == 2}

    monkeypatch.setattr(review, "surface_masks", masks)
    monkeypatch.setattr(review, "check_alignment", lambda *_: {"aligned": True})
    return review.Survey(
        reference_sha256="0" * 64,
        anchors=[[12, 12], [12, 48], [32, 12], [32, 48], [52, 12], [52, 48]],
        region=[[1, 1], [62, 1], [62, 62], [1, 62]],
        exclude={"leg": [[43, 36], [50, 36], [50, 50], [43, 50]]},
        probes={"test": [[10, 15], [50, 15]], "blocked": [[10, 40], [55, 40]]},
    )


def frames():
    return [np.full((64, 64, 3), 2, np.uint8) for _ in range(3)]


def test_exclusions_precede_semantics_and_shrink_support(spec):
    result, masks = review.survey(spec, frames())
    assert result["confirmed_free_pixels"] == 0
    assert result["excluded_overlap_px"]["leg"]["rug"] == 120
    assert not masks["rug"][40, 41] and masks["rug"][40, 40]
    assert not masks["floor"].any()
    assert result["probes"]["test"]["support"] == "rug"
    assert result["probes"]["test"]["min_distance_to_mask_boundary_px"] == 8
    assert result["probes"]["blocked"]["support"] is None
    assert result["probes"]["blocked"]["outside_or_excluded_px"] == 12


@pytest.mark.parametrize("pixels", [0, 1])
def test_one_missing_or_different_observation_breaks_probe(spec, pixels):
    burst = frames()
    burst[1][15, 35, 0] = pixels
    record = review.survey(spec, burst)[0]["probes"]["test"]
    assert record["support"] is None and record["missing_px"]["rug"] == 5
    assert record["outside_or_excluded_px"] == 0


def test_reject_view_change(spec, monkeypatch):
    monkeypatch.setattr(
        review, "check_alignment", lambda *_: {"aligned": False, "reason": "shift"}
    )
    with pytest.raises(ValueError, match="view_changed:2:shift"):
        review.survey(spec, frames())


@pytest.mark.parametrize("count", [0, 1, 2])
def test_insufficient(spec, count):
    with pytest.raises(ValueError, match="insufficient"):
        review.survey(spec, frames()[:count])


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"probes": {"a": [[0, 0], [0, 0]]}}, "empty_probe"),
        ({"probes": {"a": [[0, 0], [3, 64]]}}, "outside_image"),
        ({"region": [[1, 2], [9, 9], [7, 1], [2, 9]]}, "expected_convex"),
    ],
)
def test_bad_annotation(spec, change, reason):
    with pytest.raises(ValueError, match=reason):
        review.survey(spec.model_copy(update=change), frames())


@pytest.mark.parametrize(
    "case",
    ["valid", "wrong_reference", "reordered", "duplicate", "other_camera", "corrupt"],
)
def test_binds_archive_to_review(tmp_path, spec, case):
    samples = []
    for i, frame in enumerate(frames()):
        frame[:, :, 1] = i
        data = cv2.imencode(".png", frame)[1].tobytes()
        filename = f"{i}.png"
        (tmp_path / filename).write_bytes(data)
        samples.append(
            dict(
                source="xiaomi/rgb",
                file=filename,
                width=64,
                height=64,
                received_utc=f"2026-01-01T00:00:0{i}+00:00",
                sha256=sha256(data).hexdigest(),
                bytes=len(data),
            )
        )
    if case != "wrong_reference":
        spec = spec.model_copy(update={"reference_sha256": samples[0]["sha256"]})
    if case == "reordered":
        samples[1], samples[2] = samples[2], samples[1]
    if case == "duplicate":
        samples[1]["sha256"] = samples[0]["sha256"]
    if case == "other_camera":
        samples[2]["source"] = "other"
    if case == "corrupt":
        (tmp_path / "1.png").write_bytes(b"corrupt")
    (tmp_path / "manifest.json").write_text(json.dumps({"samples": samples}))
    if case == "valid":
        report, _ = cli.analyze(tmp_path, spec)
        assert not report["exposure_clock_verified"] and len(report["hashes"]) == 3
        assert report["probes"]["test"]["support"] == "rug"
    else:
        with pytest.raises(ValueError):
            cli.analyze(tmp_path, spec)
