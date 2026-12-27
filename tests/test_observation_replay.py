import json
from base64 import b64decode
from hashlib import sha256
from io import BytesIO, TextIOWrapper

import cv2
import numpy as np
import pytest

from venom_module_vision.frames import encoded
from venom_module_vision.observation_replay import Setup, main, replay
from venom_module_vision.tabletop import DisplayClock, Table, marker, read_marker


def setup(source="rider", **changes):
    corners = ((10, 30), (310, 30), (310, 150), (10, 150))
    controls = ((60, 90), (160, 90), (260, 90))
    if source == "xiaomi":
        corners = ((30, 30), (290, 30), (310, 150), (10, 150))
    if source == "loona":
        corners = ((310, 150), (10, 150), (30, 30), (290, 30))
        controls = ((260, 90), (160, 90), (60, 90))
    data = {
        "source": source,
        "calibration_id": source + "_1",
        "width": 320,
        "height": 160,
        "corners": corners,
        "controls": controls,
        "margin": 0.04,
        "pose_tolerance_px": 2.0,
        "marker_xywh": (0, 0, 160, 20),
    }
    table = Table(**(data | changes))
    clock = DisplayClock(
        clock="host_monotonic",
        first_code=40,
        swaps_ms=(1000, 1050, 1100, 1150),
        period_ms=50,
        tolerance_ms=2,
        delay_min_ms=3,
        delay_max_ms=8,
        uncertainty_ms=5,
    )
    return Setup(table=table, display=clock, max_age_ms=100)


def sample(config, code=40, seq=1, dark=False, **changes):
    rgb = np.zeros((160, 320, 3), np.uint8)
    if not dark:
        rgb[:] = np.arange(320, dtype=np.uint8)[None, :, None]
    if dark == "flat":
        rgb[:] = 128
    if code is not None:
        rgb[:20, :160] = cv2.resize(
            marker(code), (160, 20), interpolation=cv2.INTER_NEAREST
        )[:, :, None]
    jpeg = encoded(rgb, jpeg=True)
    rider = config.table.source == "rider"
    obs = {
        "version": 1,
        "episode_id": "e",
        "source": config.table.source,
        "session_id": "s",
        "epoch": "1",
        "pipeline_revision": "2",
        "frame_id": f"f{seq}",
        "origin_id": sha256(b64decode(jpeg)).hexdigest(),
        "sequence": seq,
        "clock": "pi_monotonic" if rider else "host_monotonic",
        "time_kind": "capture" if rider else "publication",
        "source_ms": 50000 if rider else 1070,
        "received_ms": 1080,
        "age_floor_ms": 10,
        "exposure": None,
        "quality": "unknown",
        "profile": None,
        "model_version": None,
        "calibration_id": None,
        "track_id": None,
        "zone": None,
        "features": {},
    }
    return {
        "observation": obs | changes,
        "jpeg": jpeg,
        "references": config.table.corners,
        "point": config.table.controls[0],
    }


def lines(*records):
    return BytesIO(b"".join(json.dumps(r).encode() + b"\n" for r in records))


@pytest.mark.parametrize("source", ["rider", "loona", "xiaomi"])
def test_distinct_calibrations_and_age(source):
    cfg = setup(source)
    for point, zone in zip(cfg.table.controls, "ABC", strict=True):
        row = next(replay(lines(sample(cfg) | {"point": point}), cfg))
        out = row["observation"]
        assert row["reason"] == "ok" and row["marker_read_ns"] >= 0
        assert out["zone"] == zone and out["quality"] == "good"
        assert out["exposure"] == {
            "min_ms": 998,
            "max_ms": 1063,
            "method": "optical",
            "uncertainty_ms": 5,
        }
        assert out["calibration_id"] == source + "_1" and out["features"] == {}
        assert "jpeg" not in row


@pytest.mark.parametrize(
    "point", [(110, 90), (220, 90), (64, 22), None, (320, 45), (12, 90), (310, 150)]
)
def test_boundaries_and_missing_point(point):
    cfg = setup()
    result = next(replay(lines(sample(cfg) | {"point": point}), cfg))
    assert (
        result["observation"]["zone"] is None and result["reason"] == "uncertain_zone"
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"marker_xywh": (0, 0, 160, 6)},
        {"width": 300},
        {"corners": ((1, 2),) * 4},
        {"controls": ((60, 90),) * 3},
        {"marker_xywh": (0, 0, 160, 100)},
    ],
)
def test_bad_calibration(changes):
    with pytest.raises(ValueError):
        setup(**changes)


@pytest.mark.parametrize("code", [0, 1, 255, 12345, 65535])
def test_complement_and_transition(code):
    rgb = np.repeat(np.repeat(marker(code), 5, axis=0), 7, axis=1)
    rgb = cv2.cvtColor(rgb, cv2.COLOR_GRAY2RGB)
    assert read_marker(rgb) == code
    rgb[:5, :7] = 128
    assert read_marker(rgb) is None
    with pytest.raises(ValueError):
        marker(65536)


@pytest.mark.parametrize(
    "changes",
    [
        {"clock": "unknown"},
        {"swaps_ms": (1000, 1051, 1102, 1153)},
        {"swaps_ms": (1000, 1070)},
        {"first_code": 65535},
        {"delay_min_ms": 20},
        {"tolerance_ms": 50},
    ],
)
def test_bad_log(changes):
    with pytest.raises(ValueError):
        DisplayClock(**(setup().display.model_dump() | changes))


@pytest.mark.parametrize(
    "changes,reason",
    [
        ({"code": None}, "unverified_time"),
        ({"code": 43}, "unverified_time"),
        ({"received_ms": 1200}, "too_old"),
        ({"quality": "poor"}, "poor_view"),
        ({"dark": True}, "poor_view"),
        ({"dark": "flat"}, "poor_view"),
        ({"clock": "unknown"}, "unverified_time"),
        ({"age_floor_ms": 90}, "unverified_time"),
        ({"source_ms": None}, "unverified_time"),
    ],
)
def test_abstain(changes, reason):
    cfg = setup()
    row = next(replay(lines(sample(cfg, **changes)), cfg))
    assert row["reason"] == reason and row["observation"]["zone"] is None


@pytest.mark.parametrize("source", ["loona", "xiaomi"])
def test_publication_upper_bound_and_missing_pose(source):
    cfg = setup(source)
    for refs in (None, ((1, 1),) * 4):
        row = next(
            replay(lines(sample(cfg, source_ms=1030) | {"references": refs}), cfg)
        )
        assert row["reason"] == "unverified_pose"
        assert row["observation"]["exposure"]["max_ms"] == 1030
        assert row["observation"]["zone"] is None
    row = next(replay(lines(sample(cfg, source_ms=1090)), cfg))
    assert row["observation"]["exposure"] is None


@pytest.mark.parametrize(
    "changes,reason",
    [
        ({"code": 40}, "record_discontinuity"),
        ({"epoch": "2"}, "record_discontinuity"),
        ({"profile": "other"}, "record_discontinuity"),
        ({"seq": 1}, "record_discontinuity"),
        ({"source_ms": 90000}, "inconsistent_capture_clock"),
        ({"source_ms": 49000}, "time_reversal"),
        ({"origin_id": "f" * 64}, "unmatched_export"),
    ],
)
def test_discontinuity(changes, reason):
    cfg = setup()
    later = sample(
        cfg,
        **({"code": 41, "seq": 2, "source_ms": 50050, "received_ms": 1130} | changes),
    )
    it = replay(lines(sample(cfg), later), cfg)
    assert next(it)["reason"] == "ok"
    with pytest.raises(ValueError, match=reason):
        next(it)


def test_cli(monkeypatch, capsys):
    cfg = setup()
    stream = lines(
        cfg.model_dump(),
        sample(cfg),
        sample(cfg, code=41, seq=2, source_ms=50050, received_ms=1130),
    )
    monkeypatch.setattr("sys.stdin", TextIOWrapper(stream))
    main()
    assert [json.loads(s)["reason"] for s in capsys.readouterr().out.splitlines()] == [
        "ok",
        "ok",
    ]
    with pytest.raises(ValueError, match="calibration_size"):
        next(replay(lines(sample(cfg)), setup(width=321)))


@pytest.mark.parametrize("source", ["rider", "xiaomi"])
def test_candidate_enrichment_respects_calibration(source):
    from venom_module_vision.frames import decode
    from venom_module_vision.handoff_features import Reference

    cfg = setup(source)
    record = sample(cfg)
    rgb = decode(record["jpeg"], "rgb")
    rgb[40:105, 35:85] = np.random.default_rng(42).integers(
        0, 256, (65, 50, 3), dtype=np.uint8
    )
    record["jpeg"] = encoded(rgb, jpeg=True)
    record["observation"]["origin_id"] = sha256(b64decode(record["jpeg"])).hexdigest()
    bbox = [35, 40, 85, 105]
    ref = Reference.enroll(
        label="box",
        rgb=decode(record["jpeg"], "rgb"),
        bbox=bbox,
        distinguishing_bbox=[5, 5, 35, 40],
    )
    seen = []

    def candidates(image, native):
        seen.append(native.origin_id)
        return [{"label": "box", "bbox": bbox, "track_id": 5}]

    args = {"candidate_provider": candidates, "reference": ref, "model_version": "test"}
    output = next(replay(lines(record | {"point": None}), cfg, **args))
    obs = output["observation"]
    assert seen == [record["observation"]["origin_id"]]
    assert output["reason"] == "ok" and obs["zone"] == "A" and obs["track_id"] == "5"
    assert obs["features"]["distinguishing_match"] > 0.99
    assert obs["model_version"] == "test"
    assert obs["source"] == source and obs["calibration_id"] == source + "_1"
    assert obs["origin_id"] == record["observation"]["origin_id"]
    row = next(replay(lines(record | {"references": None}), cfg, **args))
    assert len(seen) == 1
    assert row["reason"] == "unverified_pose" and row["observation"]["features"] == {}
    with pytest.raises(ValueError):
        next(replay(lines(record), cfg, candidate_provider=candidates))
    with pytest.raises(ValueError):
        next(replay(lines(record), cfg, reference=ref))
    out = next(
        replay(lines(record), cfg, **(args | {"candidate_provider": lambda *_: []}))
    )
    assert out["reason"] == "uncertain_zone" and out["observation"]["zone"] is None


def test_nonconsecutive_frame_id_replay():
    cfg = setup()
    stream = lines(
        sample(cfg),
        sample(cfg, code=41, seq=2, source_ms=50050, received_ms=1130),
        sample(cfg, code=42, seq=3, source_ms=50100, received_ms=1180, frame_id="f1"),
    )
    with pytest.raises(ValueError, match="record_discontinuity"):
        list(replay(stream, cfg))


def test_low_light_cannot_promote_a_handoff_candidate():
    from venom_module_vision.frames import decode
    from venom_module_vision.handoff_features import Reference
    from venom_module_vision.quality import prepare

    cfg = setup("loona")
    record = sample(cfg)
    rgb = decode(record["jpeg"], "rgb")
    rgb[20:] = np.random.default_rng(42).integers(
        18, 76, rgb[20:].shape, dtype=np.uint8
    )
    record["jpeg"] = encoded(rgb, jpeg=True)
    record["observation"]["origin_id"] = sha256(b64decode(record["jpeg"])).hexdigest()
    rgb = decode(record["jpeg"], "rgb")
    assert prepare(rgb)[1]["state"] == "low_light"
    ref = Reference.enroll(
        label="box",
        rgb=rgb,
        bbox=[220, 50, 266, 106],
        distinguishing_bbox=[2, 2, 38, 43],
    )
    output = next(
        replay(
            lines(record),
            cfg,
            candidate_provider=lambda *_: pytest.fail("low light"),
            reference=ref,
            model_version="test",
        )
    )
    assert output["reason"] == "poor_view"
    assert output["observation"]["quality"] == "poor"
    assert not output["observation"]["features"]


@pytest.mark.parametrize(
    "bbox",
    [
        [24, 30, 96, 101],  # Both ends in A, but marker inside the edge.
        [122, 30, 172, 101],  # Left endpoint exactly on B's inner margin.
        [90, 30, 145, 101],  # Crosses A and B.
    ],
)
def test_uncertain_ground_contact_cannot_assign_zone(bbox):
    from venom_module_vision.handoff_features import Reference, enrich_observation

    cfg = setup(marker_xywh=(28, 96, 64, 16))
    rgb = np.random.default_rng(42).integers(0, 256, (160, 320, 3), dtype=np.uint8)
    obj = {"label": "box", "track_id": 1, "bbox": bbox}
    ref = Reference.enroll(
        label="box", rgb=rgb, bbox=bbox, distinguishing_bbox=[3, 3, 33, 33]
    )
    result = enrich_observation(rgb, {}, "uncertain_zone", cfg.table, [obj], ref)
    assert result["zone"] is None


@pytest.mark.parametrize(
    "changes",
    [
        {"code": None},
        {"clock": "pi_monotonic"},
        {"time_kind": "capture"},
        {"time_kind": "unknown"},
        {"source_ms": None},
        {"source_ms": 997},
        {"source_ms": 1081},
    ],
)
def test_xiaomi_publication_cannot_establish_exposure(changes):
    cfg = setup("xiaomi")
    row = next(replay(lines(sample(cfg, **changes)), cfg))
    assert row["reason"] == "unverified_time"
    assert row["observation"]["exposure"] is None
    assert row["observation"]["zone"] is None


def test_xiaomi_delayed_publication_keeps_original_optical_age():
    cfg = setup("xiaomi")
    row = next(replay(lines(sample(cfg, source_ms=1190, received_ms=1200)), cfg))
    obs = row["observation"]
    assert row["reason"] == "too_old" and obs["zone"] is None
    assert obs["time_kind"] == "publication" and obs["source_ms"] == 1190
    assert obs["exposure"]["min_ms"] == 998
    assert obs["exposure"]["max_ms"] == 1063
    no_clock = cfg.model_copy(update={"display": None})
    row = next(replay(lines(sample(cfg)), no_clock))
    assert row["reason"] == "unverified_time"
    assert row["observation"]["exposure"] is None


def test_xiaomi_rejects_foreign_calibration_mixed_sources_and_reused_time():
    cfg = setup("xiaomi")
    first = sample(cfg)
    with pytest.raises(ValueError, match="unmatched_export"):
        next(replay(lines(first), setup("loona")))
    for changes in ({"source": "loona"}, {"epoch": "new"}, {"session_id": "other"}):
        second = sample(
            cfg, code=41, seq=2, source_ms=1120, received_ms=1130, **changes
        )
        with pytest.raises(ValueError, match="record_discontinuity"):
            list(replay(lines(first, second), cfg))
    blind = sample(cfg, code=None, seq=2, source_ms=1120, received_ms=1130)
    repeated = sample(cfg, code=41, seq=3, source_ms=1120, received_ms=1140)
    with pytest.raises(ValueError, match="time_reversal"):
        list(replay(lines(first, blind, repeated), cfg))


def test_tracked_candidates_cannot_carry_history_into_another_camera(monkeypatch):
    from venom_module_vision.handoff_features import TrackedCandidates
    from venom_module_vision.observation_replay import Native

    provider = TrackedCandidates(device="cpu")
    processed = []

    def infer(_image, profile):
        processed.append(profile)
        return {"objects": []}

    monkeypatch.setattr(provider.engine, "analyze", infer)
    rgb = np.zeros((160, 320, 3), dtype=np.uint8)
    first = Native(**sample(setup("loona"))["observation"])
    other = Native(**sample(setup("xiaomi"), seq=2, source_ms=1075)["observation"])
    provider(rgb, first)
    with pytest.raises(ValueError, match="candidate_stream_changed"):
        provider(rgb, other)
    assert processed == ["segformer"]
