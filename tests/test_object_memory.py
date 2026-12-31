"""Synthetic tracker traces and actual Xiaomi-adapter replay without a camera."""

from base64 import b64decode
from io import BytesIO
from json import dumps

import pytest

from venom_module_vision import pipeline
from venom_module_vision.adapters import Capture
from venom_module_vision.adapters import replay as replay_packets
from venom_module_vision.frames import encoded, scene
from venom_module_vision.object_memory import ObjectMemory, replay
from venom_module_vision.pipeline import Pipeline, StaleFrame
from venom_module_vision.sources import SOURCES, Packet

STREAM = {
    "source_id": "xiaomi",
    "session_id": "run",
    "profile": "segformer",
    "epoch": "a",
}


def box(track=1, x=10):
    return {
        "track_id": track,
        "label": "cup",
        "bbox": [x, 20, x + 20, 40],
        "score": 0.9,
    }


def event(seq, *objects, **changes):
    return {
        "sequence": seq,
        "captured_ms": 100 * seq,
        "objects": list(objects),
        "quality": "ok",
        **changes,
    }


def trace(*frames):
    data = "\n".join(dumps(line) for line in (STREAM, *frames))
    return list(replay(BytesIO(data.encode())))


def test_separated_instances_reordered_miss_return_and_offscreen_reentry():
    a, b = box("left"), box("right", 80)
    events = [
        event(1, a, b),
        event(2, b, box("left", 12)),
        event(3, b),
        event(4, box("left", 15), b),
        event(5, b),
        event(6, b),
        event(7, b, box("returned", 140)),
    ]
    rows = trace(*events)
    assert rows == trace(*events)
    first, second = rows[0]
    assert first["instance_id"] != second["instance_id"]
    assert (
        rows[1][0]["instance_id"] == rows[2][1]["instance_id"] == second["instance_id"]
    )
    missed = rows[2][0]
    assert missed["instance_id"] == first["instance_id"]
    assert missed["status"] == "unobserved" and missed["reason"] == "not_detected"
    assert missed["last_seen_ms"] == 200 and missed["last_sequence"] == 2
    assert missed["age_ms"] == 100 and missed["bbox"] == [12, 20, 32, 40]
    assert rows[3][0]["instance_id"] == first["instance_id"]
    assert rows[3][0]["reason"] == "tracker_recovered"
    assert rows[-1][-1]["instance_id"] not in (
        first["instance_id"],
        second["instance_id"],
    )
    assert rows[-1][0]["status"] == "unobserved"
    assert rows[-1][0]["last_seen_ms"] == 400


@pytest.mark.parametrize(
    "overlap", [[box(3, 25)], [box(1, 25), box(2, 27)], [box(1, 40), box(2, 10)]]
)
def test_same_class_merge_cross_or_swapped_labels_fail_closed(overlap):
    first, merged, split = trace(
        event(1, box(1), box(2, 40)),
        event(2, *overlap),
        event(3, box(1), box(2, 40)),
    )
    assert all(
        row["status"] == "uncertain" and row["reason"] == "ambiguous" for row in merged
    )
    assert [row["bbox"] for row in merged] == [row["bbox"] for row in first]
    assert {row["instance_id"] for row in first}.isdisjoint(
        row["instance_id"] for row in split
    )


@pytest.mark.parametrize(
    "quality", ["too_dark", "low_light", "low_contrast", "limited_view", "unknown"]
)
def test_quality_limits_do_not_move_or_renew_confirmed_state(quality):
    memory = ObjectMemory(**STREAM)
    obj = box()
    (first,) = memory.update(**event(1, obj))
    first["bbox"][0] = 77
    obj["bbox"][0] = 66
    (row,) = memory.update(**event(2, box(1, 60), quality=quality))
    assert row["bbox"] == [10, 20, 30, 40] and row["last_seen_ms"] == 100
    assert row["quality"] == "ok" and row["score"] == 0.9
    assert row["reason"] == "poor_quality" and row["status"] == "uncertain"
    assert memory.update(**event(3, box()))[0]["instance_id"] != first["instance_id"]


@pytest.mark.parametrize(
    "tail",
    (
        [event(2, box(), captured_ms=1101)],
        [event(2), event(3), event(4, box())],
        [event(2, {**box(), "label": "glass"})],
        [event(2, box(), camera_state="lost"), event(3, box())],
    ),
)
def test_reused_tracker_id_alone_does_not_confirm_identity(tail):
    first, *rest = trace(event(1, box()), *tail)
    last = rest[-1][0]
    assert last["instance_id"] != first[0]["instance_id"]
    assert last["reason"] == "new_track"


def test_time_and_capacity_bound_state_without_claiming_absence():
    memory = ObjectMemory(**STREAM, capacity=2)
    memory.update(**event(1, box(), box(2, 60)))
    states = memory.update(**event(2, box(2, 60), box(3, 120)))
    assert [row["track_id"] for row in states] == [2, 3]
    assert memory.snapshot(at_ms=201)[0]["reason"] == "no_frame"
    assert memory.snapshot(at_ms=1200)[0]["status"] == "uncertain"
    assert memory.snapshot(at_ms=1201)[0]["reason"] == "stale"
    assert memory.snapshot(at_ms=10200)[0]["status"] == "unknown"
    expired = memory.update(**event(3, captured_ms=10200))
    assert all(row["status"] == "unknown" for row in expired)
    assert memory.update(**event(4, captured_ms=10300)) == []
    with pytest.raises(ValueError, match="capacity"):
        ObjectMemory(**STREAM, capacity=129)


def test_bad_input_and_stale_replay_cannot_mutate_the_cursor():
    memory = ObjectMemory(**STREAM)
    before = memory.update(**event(1, box()))
    for bad in (
        event(1),
        event(2, captured_ms=100),
        event(2, box(), camera_state="initial"),
        event(3, captured_ms=float("nan")),
        event(2, box(), box()),
        event(2, {**box(), "bbox": [5, 1, 4, 3]}),
        event(2, {**box(), "score": float("inf")}),
        event(2, *[box()] * 129),
    ):
        with pytest.raises(ValueError):
            memory.update(**bad)
    with pytest.raises(ValueError, match="snapshot_before_frame"):
        memory.snapshot(at_ms=99)
    assert memory.snapshot(at_ms=100) == before
    assert memory.update(**event(3, box()))[0]["reason"] == "sequence_gap"
    assert (
        memory.update(**event(4, box(), camera_state="lost"))[0]["reason"]
        == "camera_lost"
    )
    with pytest.raises(ValueError, match="stale_frame"):
        trace(event(1), event(1))


def test_tracker_recovery_does_not_add_overlay_detections(monkeypatch):
    pipe = Pipeline(object_memory=True)
    rgb = scene(SOURCES["xiaomi"], 1).rgb
    jpeg = b64decode(encoded(rgb, jpeg=True))
    packets = [
        Capture("run", seq, seq * 100, "segformer").snapshot("xiaomi", jpeg)
        for seq in range(1, 4)
    ]
    detections = iter([[box()], [], [box()]])

    def infer(*_):
        return {
            "depth": None,
            "segmentation": None,
            "quality": {"state": "ok"},
            "objects": [
                {k: v for k, v in obj.items() if k != "track_id"}
                for obj in next(detections)
            ],
        }

    monkeypatch.setattr(pipe.engine, "analyze", infer)
    original = [sample.model_dump_json() for sample in packets]
    results = [pipe.analyze(sample) for sample in packets]
    assert [sample.model_dump_json() for sample in packets] == original
    assert [len(row["objects"]) for row in results] == [1, 0, 1]
    states = [row["diagnostics"]["object_states"][0] for row in results]
    assert [row["status"] for row in states] == ["observed", "unobserved", "observed"]
    assert len({row["instance_id"] for row in states}) == 1
    assert states[2]["reason"] == "tracker_recovered"
    assert pipe.object_states(packets[-1], at_ms=500)[0]["reason"] == "no_frame"
    with pytest.raises(StaleFrame):
        pipe.analyze(packets[-1])
    assert pipe.object_states(packets[-1], at_ms=300) == states[-1:]


def test_opt_in_and_session_boundaries_on_replayed_packets(monkeypatch):
    sample = Packet(source_id="xiaomi", session_id="run", sequence=1, captured_ms=100)
    assert "object_states" not in Pipeline().analyze(sample)["diagnostics"]
    pipe = Pipeline(object_memory=True)

    def epoch(packet, channel="offline"):
        return pipe.analyze(packet, channel)["diagnostics"]["object_states"][0]["epoch"]

    first = epoch(sample)
    assert pipe.object_states(sample, at_ms=100, channel="panel") == []
    image = encoded(scene(SOURCES["xiaomi"], 1).rgb)
    upload = sample.model_copy(update={"rgb": image})
    (replayed,) = replay_packets(
        BytesIO(upload.model_dump_json().encode()), session_id="run"
    )
    epochs = {
        first,
        epoch(sample, "panel"),
        epoch(upload),
        epoch(replayed),
        epoch(sample.model_copy(update={"session_id": "next"})),
        epoch(sample.model_copy(update={"source_id": "usb"})),
    }
    infer = pipe.engine.analyze

    def fake_hog(rgb, profile):
        assert profile == "hog"
        return {**infer(rgb, "demo"), "quality": {"state": "ok"}}

    monkeypatch.setattr(pipe.engine, "analyze", fake_hog)
    epochs.add(epoch(sample.model_copy(update={"profile": "hog"})))
    monkeypatch.setattr(pipe.engine, "analyze", infer)
    assert len(epochs) == 7
    raw = pipe.analyze(sample.model_copy(update={"profile": "raw"}), channel="panel")
    assert "object_states" not in raw["diagnostics"]
    monkeypatch.setattr(pipeline, "IDLE_SECONDS", 0)
    assert pipe.object_states(sample, at_ms=100) == []
    assert epoch(sample) not in epochs


@pytest.mark.parametrize(
    "event_fields", ({"quality": "low_light"}, {"camera_state": "lost"})
)
def test_between_frame_reads_preserve_existing_uncertainty(event_fields):
    memory = ObjectMemory(**STREAM)
    memory.update(**event(1, box()))
    (uncertain,) = memory.update(**event(2, box(), **event_fields))
    (short,) = memory.snapshot_after(1)
    assert short["status"] == "uncertain" and short["reason"] == uncertain["reason"]
    assert memory.snapshot(at_ms=201) == [short]
    assert memory.snapshot_after(900)[0]["reason"] == uncertain["reason"]
    assert memory.snapshot_after(901)[0]["reason"] == "stale"
    assert memory.snapshot_after(9900)[0]["reason"] == "expired"


@pytest.mark.parametrize("reason", ["skipped", "occluded", "incomplete"])
def test_unavailable_analysis_preserves_history_but_breaks_identity(reason):
    original, gap, returned = trace(
        event(1, box()),
        event(2, analysis_state=reason),
        event(3, box()),
    )
    assert gap == [
        {**original[0], "age_ms": 100, "status": "uncertain", "reason": reason}
    ]
    assert returned[0]["reason"] == "new_track"
    assert returned[0]["instance_id"] != original[0]["instance_id"]


def test_analysis_state_invalid_input_is_atomic():
    memory = ObjectMemory(**STREAM)
    first = memory.update(**event(1, box()))
    for reason in ("occluded", "skipped", "incomplete", "absent", None):
        with pytest.raises(ValueError):
            memory.update(**event(2, box(), analysis_state=reason))
        assert memory.snapshot(at_ms=100) == first
    row = memory.update(**event(2, analysis_state="analyzed"))[0]
    assert (row["status"], row["reason"]) == ("unobserved", "not_detected")


def test_skips_advance_clock_without_renewal_or_false_absence():
    memory = ObjectMemory(**STREAM)
    assert memory.update(**event(1, analysis_state="skipped")) == []
    memory.update(**event(2, box()))
    for seq, ms, reason in [
        (3, 300, "skipped"),
        (4, 1201, "stale"),
        (5, 10200, "expired"),
    ]:
        row = memory.update(**event(seq, captured_ms=ms, analysis_state="skipped"))[0]
        assert row["last_seen_ms"] == 200 and row["reason"] == reason
        assert row["status"] == ("unknown" if reason == "expired" else "uncertain")
    assert memory.update(**event(6, captured_ms=10300, analysis_state="skipped")) == []


def test_unavailable_analysis_does_not_hide_transport_or_quality_problems():
    rows = trace(
        event(1, box()),
        event(3, analysis_state="skipped"),
        event(4, analysis_state="occluded", camera_state="lost"),
        event(5, analysis_state="incomplete", quality="low_light"),
    )
    assert [r[0]["reason"] for r in rows[1:]] == [
        "sequence_gap",
        "camera_lost",
        "poor_quality",
    ]
