import json
import sys
from io import BytesIO

import pytest

from scripts import w1_replay

HEADER = dict(source_id="xiaomi", session_id="s", profile="segformer", epoch="e")
A = [0, 0, 20, 20]
B = [50, 0, 70, 20]


def stream(*rows):
    return BytesIO("\n".join(map(json.dumps, rows)).encode())


def trial(*events):
    frames, labels = [HEADER], [HEADER]
    for i, (detections, visible) in enumerate(events, 1):
        key = dict(sequence=i, captured_ms=i * 100)
        frames.append(
            dict(
                **key,
                quality="ok",
                objects=[
                    dict(track_id=k, label="cup", score=0.9, bbox=box)
                    for k, box in detections.items()
                ],
            )
        )
        labels.append(dict(**key, visible=visible))
    return frames, labels


def score(*events):
    frames, labels = trial(*events)
    return w1_replay.evaluate(stream(*frames), stream(*labels), "cup")["counts"]


def test_wrong_owner_never_relearned_from_mistake():
    seen = ({1: A, 2: B}, {"a": A, "b": B})
    swapped = ({1: A, 2: B}, {"a": B, "b": A})
    c = score(seen, swapped, swapped, seen)
    assert (c["incorrect"], c["id_switches"], c["correct"], c["initial"]) == (
        4,
        4,
        2,
        2,
    )


def test_separate_miss_recovery_fragment_and_ambiguity():
    c = score(
        ({1: A}, {"a": A}),
        ({}, {"a": A}),
        ({1: A}, {"a": A}),
        ({}, {}),
        ({}, {}),
        ({2: B}, {"a": B}),
        ({2: B}, {"a": B, "b": B}),
    )
    assert (c["missed"], c["correct"], c["fragmentation"], c["id_switches"]) == (
        1,
        1,
        1,
        0,
    )
    assert c["uncertain"] == 2 and c["unmatched_observed"] == 1


def test_new_tracks_on_continuous_detection_are_switches():
    c = score(({1: A}, {"a": A}), ({2: B}, {"a": B}))
    assert c["id_switches"] == 1 and not c["correct"] and not c["incorrect"]


def test_bad_streams_and_unaligned_metadata():
    f, t = trial(({1: A}, {"a": A}), ({2: B}, {"b": B}))
    for frames, refs, msg in [
        (f, t[:-1], "invalid_frame_count"),
        (f[:-1], t, "invalid_frame_count"),
        (f[:1], t[:1], "empty_trial"),
        (f, [HEADER, t[2], t[1]], "wrong_frame"),
        (f, [HEADER | {"epoch": "other"}, *t[1:]], "wrong_stream"),
        (f, [HEADER, t[1], t[2] | {"visible": {"b": B, "c": A}}], "too_many_targets"),
        (
            f,
            [HEADER, t[1], t[2] | {"visible": {"b": [0, 0, 0, 3]}}],
            "invalid_reference_box",
        ),
        ([HEADER, f[1], f[1]], [HEADER, t[1], t[1]], "stale_frame"),
    ]:
        with pytest.raises(ValueError, match=msg):
            w1_replay.evaluate(stream(*frames), stream(*refs), "cup")


def test_cli(tmp_path, monkeypatch, capsys):
    paths = [tmp_path / "trace", tmp_path / "truth"]
    for path, rows in zip(paths, trial(({1: A}, {"a": A})), strict=True):
        path.write_bytes(stream(*rows).getvalue())
    monkeypatch.setattr(sys, "argv", ["w1_replay", *map(str, paths), "--label", "cup"])
    w1_replay.main()
    assert json.loads(capsys.readouterr().out)["targets_seen"] == 1
