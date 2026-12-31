"""Cross-repository I09 CLI contract. Lab is optional for Vision runtime."""

import hashlib
import json

import pytest

from scripts import i09_campaign as campaign

pytest.importorskip("venom_module_cooperation_lab")


def write(path, obj):
    data = (json.dumps(obj) + "\n").encode()
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def setup_dev(root, identity="A"):
    stream = dict(session_id="test-dev", epoch="first", pipeline_revision="control")
    key = dict(episode_id="frame1", origin_id="9" * 64)
    trial = dict(
        mode="export",
        request=dict(
            episode_id="frame1", streams={"rider": stream}, lost_ms=0, deadline_ms=10
        ),
        cancelled_ms=None,
        rider=[dict(**stream, **key, source="rider", received_ms=5)],
    )
    mask = dict(
        width=96,
        height=96,
        pixels=[i * 96 + j for i in range(12, 84) for j in range(12, 84)],
    )

    def image(color, n):
        return f"{n:06x}" + color * (96 * 96 - 1)

    views = [
        dict(
            origin_id=str(i) * 64,
            session_id="gallery",
            instance_id=name,
            mask=mask,
            rgb_hex=image(color, i),
        )
        for i, (name, color) in enumerate(
            [("A", "ff0000"), ("A", "fe0000"), ("B", "0000ff"), ("B", "0000fe")], 1
        )
    ]
    label = dict(
        version=1,
        **key,
        conditions=["similar"],
        instance_id=identity,
        verified_mask=mask,
    )
    query = dict(
        version=1,
        **key,
        tracked=True,
        detected_mask=mask,
        verified_mask=mask,
        rgb_hex=image("ff0000", 5),
    )
    draft = dict(
        version=1,
        partition="dev",
        dev_sessions=["test-dev", "gallery"],
        reserved_sessions=["sealed"],
        minimum=0.5,
        margin=0.1,
        views=views,
        trials_sha256=write(root / "trials.jsonl", trial),
        labels_sha256=write(root / "hidden", label),
        queries_sha256=write(root / "queries.jsonl", query),
    )
    write(root / "draft.json", draft)
    return ["--root", str(root)]


def test_blind_then_reveal(tmp_path):
    args = setup_dev(tmp_path)
    campaign.main(args + ["predict", "--kind", "control"])
    assert not (tmp_path / "labels.jsonl").exists()
    (tmp_path / "hidden").rename(tmp_path / "labels.jsonl")
    campaign.main(args + ["score"])
    result = json.loads((tmp_path / "paired.json").read_text())
    assert result["episodes"]["frame1"]["multiview"] == ["correct", "correct"]
    with pytest.raises(SystemExit):
        campaign.main(args + ["score"])
    with pytest.raises(ValueError, match="baseline"):
        campaign.predict(tmp_path, "control", False)


def test_review_and_freeze(tmp_path):
    args = setup_dev(tmp_path, "absent")
    campaign.main(args + ["predict", "--kind", "observational"])
    truth = (tmp_path / "hidden").read_bytes()
    (tmp_path / "labels.jsonl").write_bytes(truth)
    review = tmp_path / "review.jsonl"
    review.write_bytes(truth.replace(b"absent", b"A"))
    with pytest.raises(ValueError, match="disagreements"):
        campaign.score(tmp_path)
    assert not (tmp_path / "paired.json").exists()
    review.write_bytes(truth)
    campaign.score(tmp_path)
    result = json.loads((tmp_path / "paired.json").read_text())
    assert result["automatic_to_verified"]["multiview"]["unseen"] == {
        "wrong -> wrong": 1
    }
    (tmp_path / "queries.jsonl").write_bytes(b"")
    with pytest.raises(ValueError, match="changed"):
        campaign.score(tmp_path)


def test_unbacked_owner():
    from types import SimpleNamespace as Row

    decision = Row(instance_id="B")
    row = Row(
        episode_id="e", gallery_origins=["a"], automatic=decision, verified=decision
    )
    with pytest.raises(ValueError, match="evidence"):
        campaign._audit({"e": None}, [row], [Row(origin_id="a", instance_id="A")])


def pack_inputs(root):
    from PIL import Image

    data = root / "seed"
    data.mkdir()
    setup_dev(data)
    study = json.loads((data / "draft.json").read_bytes())
    del study["queries_sha256"]

    def source(row, episode):
        path = root / (episode + ".png")
        Image.frombytes("RGB", (96, 96), bytes.fromhex(row["rgb_hex"])).save(path)
        return dict(
            version=1,
            partition="dev",
            privacy_review=False,
            file=path.name,
            target="cup",
            episode_id=episode,
            origin_id=hashlib.sha256(path.read_bytes()).hexdigest(),
        )

    for i, view in enumerate(study["views"]):
        view["request"] = source(view, "view" + str(i))
        del view["rgb_hex"], view["origin_id"]
    q = json.loads((data / "queries.jsonl").read_bytes())
    request = source(q, q["episode_id"])
    trial = json.loads((data / "trials.jsonl").read_bytes())
    trial["rider"][0]["origin_id"] = request["origin_id"]
    study["trials_sha256"] = write(root / "trials.jsonl", trial)
    label = json.loads((data / "hidden").read_bytes())
    label["origin_id"] = request["origin_id"]
    study["labels_sha256"] = write(root / "labels.jsonl", label)
    write(root / "study.json", study)
    write(root / "requests.jsonl", request)
    key = dict(episode_id=q["episode_id"], origin_id=request["origin_id"])
    write(
        root / "regions.jsonl",
        dict(**key, verified_mask=q["verified_mask"], tracked=True),
    )
    write(
        root / "masks.jsonl",
        dict(**key, version=1, segformer_v21=q["detected_mask"], instance=None),
    )


def test_raw_to_report(tmp_path):
    pack_inputs(tmp_path)
    args = ["--root", str(tmp_path)]
    campaign.main(args + ["prepare", "--images", str(tmp_path)])
    campaign.main(args + ["predict", "--kind", "control", "--masks"])
    campaign.main(args + ["score"])
    result = json.loads((tmp_path / "paired.json").read_bytes())
    assert result["episodes"]["frame1"]["instance"][0] == "miss"


@pytest.mark.parametrize(
    "error",
    ["reserved", "duplicate", "label", "shape", "origin", "tracked", "size", "extra"],
)
def test_reject_crossed_inputs(tmp_path, error):
    pack_inputs(tmp_path)

    def change(file, **changes):
        path = tmp_path / file
        write(path, dict(json.loads(path.read_bytes()), **changes))

    if error == "reserved":
        change("study.json", reserved_sessions=["gallery"])
    if error == "duplicate":
        doc = json.loads((tmp_path / "study.json").read_bytes())
        change("study.json", views=doc["views"] * 2)
    if error == "label":
        change("regions.jsonl", instance_id="A")
    if error == "shape":
        change("regions.jsonl", verified_mask=dict(width=97, height=96, pixels=[1]))
    if error == "origin":
        change("regions.jsonl", origin_id="5" * 64)
    if error == "tracked":
        change("masks.jsonl", segformer_v21=None)
    if error == "size":
        change("masks.jsonl", instance=dict(width=97, height=96, pixels=[0]))
    if error == "extra":
        path = tmp_path / "regions.jsonl"
        with path.open("ab") as out:
            out.write(path.read_bytes().replace(b"frame1", b"other"))
    with pytest.raises(ValueError):
        campaign.prepare(tmp_path, tmp_path)
    assert not (tmp_path / "queries.jsonl").exists()
