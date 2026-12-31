import hashlib
import json
from io import BytesIO, StringIO

import numpy as np
import pytest
from PIL import Image

from scripts import i09b_detect as detect, i09b_inputs as inputs, i09b_score as score
from venom_module_vision import instance_policy as policy
from venom_module_vision import inference


def test_policy():
    assert policy.default_profile("cuda") == policy.RF
    assert policy.default_profile("cpu", "cup") == policy.RF
    assert policy.default_profile("cpu", "sofa") == policy.RF
    assert policy.default_profile("cpu", "door") == policy.OPEN
    assert policy.default_profile("cuda", scene=True) == policy.SEG
    for args in [("cpu", "unknown"), ("gpu",)]:
        with pytest.raises(ValueError):
            policy.default_profile(*args)


def test_selection():
    mask = np.ones((4, 5), np.uint8)
    item = ("bed", 0.8, mask, (0, 0, 5, 4))
    for model, target, rows, expected in [
        (policy.RF, "door", [], "unsupported"),
        (policy.RF, "sofa", [("couch", *item[1:])], "unique"),
        (policy.SEG, "table", [("dining table", *item[1:])], "unique"),
        (policy.OPEN, "toilet", [], "unsupported"),
        (policy.SEG, "cup", [], "unsupported"),
        (policy.RF, None, [item, item], "ambiguous"),
        (policy.RF, "bed", [("bed", 0.01, None, ())], "missing"),
        (policy.BOX, "bed", [("bed", 0.9, None, item[-1])], "box_only"),
        (policy.YOLO, "plant", [("potted plant", *item[1:])], "unique"),
    ]:
        result = detect.select(model, target, rows, mask.shape)
        assert result["reason"] == expected
    with pytest.raises(ValueError):
        detect.select(policy.RF, None, [item], (1, 1))
    with pytest.raises(ValueError):
        score.decode(dict(mask="ff", reason="unique"), mask.shape)
    with pytest.raises(ValueError):
        score.decode(dict(mask=None, reason="unique"), mask.shape)


def test_pipe_and_pairing(monkeypatch, tmp_path):
    rgb = np.zeros((80, 96, 3), np.uint8)
    classes = np.zeros(rgb.shape[:2], np.uint8)
    classes[10:30, 10:30] = 1
    monkeypatch.setattr(
        inference,
        "_predict",
        lambda *_: (classes, np.ones(classes.shape), {0: "wall", 1: "armchair"}),
    )
    batch = [
        ("pair-rider", "chair", rgb),
        ("pair-xiaomi", "chair", rgb),
        ("synth-1", None, rgb),
    ]
    stream, out = BytesIO(), StringIO()
    inputs.write(batch, stream)
    stream.seek(0)
    detect.run(
        stream, out, policy.SEG, "cpu", lambda x: detect.semantic(x, "cpu"), None
    )
    rows = list(map(json.loads, out.getvalue().splitlines()))
    archive, controls, masks = score.paired(batch, rows)
    assert np.array_equal(masks["synth-1"], classes)
    metrics = score.coverage(archive)
    assert metrics["common_unique_pairs"] == metrics["target_pairs"] == 1
    assert controls["synth-1"]["box"] == [10, 10, 30, 30]
    with pytest.raises(ValueError):
        score.paired(batch, rows[:-1])
    rows[-1]["sha256"] = "bad"
    with pytest.raises(ValueError):
        score.paired(batch, rows)
    rows[-1]["sha256"] = rows[0]["sha256"]
    monkeypatch.setattr(score, "inputs", lambda *_: batch)
    monkeypatch.setattr(
        score,
        "evaluate",
        lambda *_: dict(
            v21={},
            rgb444={},
            rows=[
                dict(
                    episode_id="synth-1",
                    v21=dict(latency_ms=1),
                    rgb444=dict(latency_ms=2),
                )
            ],
        ),
    )
    path = tmp_path / "receipts"
    path.write_text(out.getvalue())
    assert (
        score.score(tmp_path, tmp_path, path)["identity"]["v21"]["combined_p50_ms"] >= 1
    )
    with pytest.raises(ValueError):
        list(detect.frames(BytesIO(b'["id",null,[0,1,3]]\n')))


def test_approved_inputs(tmp_path, monkeypatch):
    from types import SimpleNamespace

    archive = tmp_path / "masks"
    archive.mkdir()
    img = tmp_path / "frame.png"
    Image.new("RGB", (96, 80)).save(img)
    row = dict(
        version=1,
        partition="dev",
        privacy_review=False,
        episode_id="pair-rider",
        origin_id=hashlib.sha256(img.read_bytes()).hexdigest(),
        file=img.name,
        target="chair",
    )
    path = archive / "requests.jsonl"
    path.write_text("")
    with pytest.raises(ValueError):
        list(inputs.requests(path, tmp_path))
    path.write_text((json.dumps(row) + "\n") * 2)
    with pytest.raises(ValueError):
        list(inputs.requests(path, tmp_path))
    path.write_text(json.dumps(row))
    controls = tmp_path / "controls"
    controls.mkdir()
    (controls / "draft.json").write_text("{}")
    raw = bytes(136 * 208 * 3)
    query = dict(
        episode_id="synth-1",
        origin_id=hashlib.sha256(raw).hexdigest(),
        rgb_hex=raw.hex(),
    )
    plan = SimpleNamespace(queries_sha256="bad")
    monkeypatch.setattr(inputs, "_plan", lambda *_: plan)
    data = controls / "queries.jsonl"
    data.write_text(json.dumps(query))
    with pytest.raises(ValueError):
        list(inputs.inputs(tmp_path, tmp_path))
    plan.queries_sha256 = hashlib.sha256(data.read_bytes()).hexdigest()
    assert len(list(inputs.inputs(tmp_path, tmp_path))) == 2
    data.write_text(json.dumps(dict(query, episode_id="test")))
    plan.queries_sha256 = hashlib.sha256(data.read_bytes()).hexdigest()
    with pytest.raises(ValueError):
        list(inputs.inputs(tmp_path, tmp_path))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_voyager_local_defaults(tmp_path, device):
    from scripts.voyager_detect import command, WEIGHTS

    output = tmp_path / "receipt.jsonl"
    with pytest.raises(FileNotFoundError):
        command(tmp_path, output, device)
    for name in (policy.RF, policy.OPEN, policy.YOLO):
        base = tmp_path / "checkpoints" / name
        base.mkdir(parents=True)
        (base / WEIGHTS[name]).touch()
        binary = tmp_path / name / "bin" / "python"
        binary.parent.mkdir(parents=True)
        binary.touch()
    for profile, target, expected in [
        ("auto", None, policy.RF),
        ("auto", "chair", policy.RF),
        ("auto", "door", policy.OPEN),
        (policy.YOLO, None, policy.YOLO),
    ]:
        cwd, argv = command(tmp_path, output, device, profile, target)
        assert cwd == tmp_path / "checkpoints" / expected
        assert argv[0] == str(tmp_path / expected / "bin" / "python")
        assert argv[3:] == [expected, device, str(cwd / WEIGHTS[expected]), str(output)]


def test_voyager_launch(monkeypatch, tmp_path):
    from scripts import voyager_detect as cli

    base = tmp_path / "checkpoints" / policy.RF
    base.mkdir(parents=True)
    (base / cli.WEIGHTS[policy.RF]).touch()
    binary = tmp_path / policy.RF / "bin" / "python"
    binary.parent.mkdir(parents=True)
    binary.touch()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli.sys, "argv", ["voyager_detect", ".", "result.jsonl"])
    calls = []
    monkeypatch.setattr(cli.os, "execve", lambda *args: calls.append(args))
    cli.main()
    ((exe, args, env),) = calls
    assert exe == str(binary)
    assert args[3:5] == [policy.RF, "cpu"]
    assert args[-1] == str(tmp_path / "result.jsonl")
    assert env["HF_HUB_OFFLINE"] == env["TRANSFORMERS_OFFLINE"] == "1"
    assert env["YOLO_OFFLINE"] == "true"
