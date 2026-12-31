"""Synthetic DEV masks are independent of historical detections and tracks."""

import json

import numpy as np
import pytest

from scripts import i09b_identity as identity

pytest.importorskip("venom_module_cooperation_lab")


def control(root, name="A"):
    from test_i09_campaign import setup_dev, write

    setup_dev(root, name)
    (root / "hidden").rename(root / "labels.jsonl")
    q = json.loads((root / "queries.jsonl").read_bytes())
    q.update(tracked=False, detected_mask=None)
    plan = json.loads((root / "draft.json").read_bytes())
    plan["queries_sha256"] = write(root / "queries.jsonl", q)
    write(root / "draft.json", plan)
    write(
        root / "cases.jsonl",
        dict(
            episode_id="frame1",
            origin_id=q["origin_id"],
            case="plain",
            side=0,
            swap=None,
        ),
    )
    binary = np.zeros((96, 96), np.uint8)
    binary[12:84, 12:84] = 1
    return {"frame1": binary}


@pytest.mark.parametrize("name", ["A", "other"])
def test_native_mask_ignores_old_track_and_target_label(tmp_path, name):
    report = identity.evaluate(tmp_path, control(tmp_path, name))
    json.dumps(report, allow_nan=False)
    assert report["mean_iou"] == report["masks"] == report["episodes"] == 1
    assert report["rows"][0]["rgb444"]["instance_id"] == "A"
    assert report["rgb444"]["correct"] == int(name == "A")
    assert report["rgb444"]["unknown"]["wrong"] == int(name == "other")
    assert report["v21"]["refusal"] == 1
    assert all(x["lost_track"] == 1 for x in report["archived_track"].values())


def test_no_mask_is_miss(tmp_path):
    control(tmp_path)
    report = identity.evaluate(tmp_path, {"frame1": None})
    assert report["mean_iou"] is None
    assert report["v21"]["miss"] == report["rgb444"]["miss"] == 1
    assert report["v21"]["latency_p95_ms"] is None


def test_reject_unpaired_or_modified_inputs(tmp_path):
    masks = control(tmp_path)
    with pytest.raises(ValueError, match="incomplete"):
        identity.evaluate(tmp_path, {})
    with pytest.raises(ValueError, match="binary"):
        identity.evaluate(tmp_path, {"frame1": masks["frame1"] * 2})
    (tmp_path / "labels.jsonl").write_text("{}")
    with pytest.raises(ValueError, match="digest"):
        identity.evaluate(tmp_path, masks)


def test_swaps_require_both_correct():
    row = dict(
        after_swap=1,
        side=0,
        unknown=False,
        archived_track=True,
        v21=dict(outcome="correct", latency_ms=3),
    )
    with pytest.raises(ValueError, match="incomplete"):
        identity._summary([row], "v21")
    with pytest.raises(ValueError, match="side"):
        identity._summary([row, row], "v21")
    other = dict(row, side=1)
    assert identity._summary([row, other], "v21")["pairs_recovered"] == 1
    other.update(v21=dict(outcome="wrong", latency_ms=2))
    assert identity._summary([row, other], "v21")["pairs_recovered"] == 0


@pytest.mark.parametrize(
    ("file", "changes", "message"),
    [
        ("queries", {"origin_id": "a" * 64}, "unpaired query"),
        ("queries", None, "missing query"),
        ("labels", {"origin_id": "a" * 64}, "inconsistent evidence"),
        ("labels", {"episode_id": "not-paired"}, "unexpected label"),
        ("labels", None, "missing labels"),
        ("cases", None, "unpaired cases"),
    ],
)
def test_incomplete_or_unpaired_study(tmp_path, file, changes, message):
    import hashlib

    masks = control(tmp_path)
    path = tmp_path / (file + ".jsonl")
    row = json.loads(path.read_bytes())
    data = b"" if changes is None else json.dumps(row | changes).encode()
    path.write_bytes(data)
    if file != "cases":
        draft = tmp_path / "draft.json"
        plan = json.loads(draft.read_bytes())
        plan[file + "_sha256"] = hashlib.sha256(data).hexdigest()
        draft.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match=message):
        identity.evaluate(tmp_path, masks)
