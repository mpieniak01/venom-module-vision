import json
from base64 import b64decode
from hashlib import sha256

import numpy as np
import pytest

from venom_module_vision.episode_export import (
    MemoryEvent,
    MemoryRow,
    Request,
    StreamBinding,
    export_episode,
)
from venom_module_vision.frames import decode, encoded
from venom_module_vision.handoff_features import Reference
from venom_module_vision.object_memory import ObjectMemory


def _record(config, code, sequence, box, **changes):
    from test_observation_replay import sample

    record = sample(config, code=code, seq=sequence, **changes)
    rgb = decode(record["jpeg"], "rgb")
    x, y, u, v = box
    rgb[y:v, x:u] = np.random.default_rng(42).integers(
        0, 256, (v - y, u - x, 3), dtype=np.uint8
    )
    record["jpeg"] = encoded(rgb, jpeg=True)
    record["observation"]["origin_id"] = sha256(b64decode(record["jpeg"])).hexdigest()
    return record


def _episode():
    from test_observation_replay import setup

    configs = {source: setup(source) for source in ("rider", "loona")}
    box = [35, 40, 85, 105]
    partner_box = [235, 40, 285, 105]
    seed = _record(configs["rider"], 40, 1, box, profile="p")
    missing = _record(
        configs["rider"], 41, 2, box, source_ms=50050, received_ms=1130, profile="p"
    )
    partner = _record(
        configs["loona"], 42, 1, partner_box, source_ms=1155, received_ms=1180
    )
    memory = ObjectMemory(source_id="rider", session_id="s", profile="p", epoch="mem")
    seen_row = memory.update(
        sequence=1,
        captured_ms=50000,
        quality="good",
        objects=[{"track_id": 5, "bbox": box, "label": "box", "score": 0.9}],
    )[0]
    missing_row = memory.update(
        sequence=2, captured_ms=50050, quality="good", objects=[]
    )[0]
    seen = MemoryEvent(
        host_ms=1081,
        sequence=1,
        captured_ms=50000,
        row=MemoryRow.from_memory(seen_row),
    )
    lost = MemoryEvent(
        host_ms=1131,
        sequence=2,
        captured_ms=50050,
        row=MemoryRow.from_memory(missing_row),
    )
    request = Request(
        episode_id="e",
        request_id="q",
        target_id=seen.row.instance_id,
        target_epoch="mem",
        streams={
            source: StreamBinding(session_id="s", epoch="1", pipeline_revision="2")
            for source in configs
        },
        lost_ms=1131,
        deadline_ms=1300,
        max_frames=4,
        max_cost=5,
        max_age_ms=100,
        reason="target_unobserved",
    )
    reference = Reference.enroll(
        label="box",
        rgb=decode(seed["jpeg"], "rgb"),
        bbox=box,
        distinguishing_bbox=[5, 5, 35, 40],
    )

    def rider_provider(rgb, frame):
        if frame.sequence == 1:
            return [{"label": "box", "bbox": box, "track_id": 5}]
        return []

    def partner_provider(rgb, frame):
        return [{"label": "box", "bbox": partner_box, "track_id": 1}]

    return (
        {
            "request": request,
            "seen": seen,
            "missing": lost,
            "setups": configs,
            "providers": {"rider": rider_provider, "loona": partner_provider},
            "reference": reference,
            "revision": "test",
            "mode": "synthetic",
        },
        seed,
        missing,
        partner,
    )


def _export(args, rider, partner):
    from test_observation_replay import lines

    return export_episode(
        **args, streams={"rider": lines(*rider), "loona": lines(*partner)}
    )


def test_episode_replays_w1_seed_and_loss_with_both_native_clocks():
    args, seed, missing, partner = _episode()
    result = _export(args, (seed, missing), (partner,))
    trial = result["trial"]
    assert trial["seen"]["status"] == "observed"
    assert trial["missing"]["status"] == "unobserved"
    assert trial["host_seen_ms"] == 1063
    assert trial["zone"] == "A"
    assert trial["rider"] == []
    assert trial["loona"][0]["received_ms"] == 1180
    assert trial["loona"][0]["exposure"] is not None
    assert [row["source_ms"] for row in result["pre_loss_observations"]] == [
        50000,
        50050,
    ]
    assert "jpeg" not in json.dumps(result)
    assert "truth" not in trial
    assert result == _export(args, (seed, missing), (partner,))


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"session_id": "reset"}, "record_discontinuity"),
        ({"origin_id": "duplicate"}, "record_discontinuity"),
        ({"source_ms": None}, "unexpected pre-loss observation"),
        ({"profile": None}, "record_discontinuity"),
    ],
)
def test_episode_rejects_broken_native_recording(changes, message):
    args, seed, missing, partner = _episode()
    if "origin_id" in changes:
        changes = {"origin_id": seed["observation"]["origin_id"]}
    missing["observation"].update(changes)
    with pytest.raises(ValueError, match=message):
        _export(args, (seed, missing), (partner,))


def test_missing_partner_clock_does_not_invent_exposure():
    args, seed, missing, partner = _episode()
    partner["observation"]["source_ms"] = None
    result = _export(args, (seed, missing), (partner,))
    assert result["trial"]["loona"][0]["exposure"] is None
    assert result["trial"]["loona"][0]["zone"] is None


def test_camera_unavailable_and_w1_gap():
    args, seed, _, partner = _episode()
    args["request"] = args["request"].model_copy(
        update={"reason": "camera_unavailable"}
    )
    outcome = _export(args | {"missing": None}, (seed,), (partner,))
    assert outcome["trial"]["missing"] is None
    event = args["missing"].model_copy(update={"sequence": 3})
    with pytest.raises(ValueError, match="discontinuous W1 loss"):
        _export(args | {"missing": event}, (seed,), (partner,))


def test_invalid_request_and_recording_parameters():
    args, seed, missing, partner = _episode()
    request = args["request"]
    with pytest.raises(ValueError, match="two bound streams"):
        Request.model_validate(
            request.model_dump() | {"streams": {"rider": request.streams["rider"]}}
        )
    with pytest.raises(ValueError, match="incomplete bound recording"):
        _export(
            args | {"providers": {"rider": args["providers"]["rider"]}},
            (seed, missing),
            (partner,),
        )
    for changes in (
        {"mode": "unknown"},
        {"revision": ""},
        {"cancelled_ms": 1000},
    ):
        with pytest.raises(ValueError, match="invalid mode, revision or cancellation"):
            _export(args | changes, (seed, missing), (partner,))
    with pytest.raises(ValueError, match="unbound W1"):
        _export(
            args | {"seen": args["seen"].model_copy(update={"sequence": 2})},
            (seed, missing),
            (partner,),
        )
    with pytest.raises(ValueError, match="loss reason mismatch"):
        invalid = request.model_copy(update={"reason": "camera_unavailable"})
        _export(args | {"request": invalid}, (seed, missing), (partner,))


def test_unqualified_seed_and_unbound_partner():
    args, seed, missing, partner = _episode()
    partner["observation"]["session_id"] = "reset"
    with pytest.raises(ValueError, match="discontinuous or oversized episode"):
        _export(args, (seed, missing), (partner,))
    partner["observation"]["session_id"] = "s"
    args["providers"]["rider"] = lambda *_: []
    with pytest.raises(ValueError, match="missing W1 observation or qualified clock"):
        _export(args, (seed, missing), (partner,))


def test_cancellation_and_partner_pre_loss_evidence():
    args, seed, missing, partner = _episode()
    early = _record(
        args["setups"]["loona"],
        41,
        1,
        [235, 40, 285, 105],
        source_ms=1100,
        received_ms=1110,
    )
    partner["observation"]["sequence"] = 2
    partner["observation"]["frame_id"] = "f2"
    result = _export(args | {"cancelled_ms": 1160}, (seed, missing), (early, partner))
    assert result["trial"]["cancelled_ms"] == 1160
    assert [row["source"] for row in result["pre_loss_observations"]] == [
        "rider",
        "loona",
        "rider",
    ]
    assert len(result["trial"]["loona"]) == 1
