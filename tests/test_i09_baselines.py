"""Offline baseline comparison. Integration tests need a separate Lab checkout."""

import hashlib
import json

import numpy as np
import pytest

from scripts import i09_baselines as runner


def scene():
    rgb = np.zeros((80, 80, 3), np.uint8)
    rgb[14:66, 14:66] = [230, 130, 100]
    mask = np.uint8(rgb[:, :, 0] > 0)
    rgb[18:37, 18:33] = [20, 35, 245]
    rgb[37:50, 25:48] = [90, 140, 200]
    rgb[29:47, 48:60] = [20, 240, 40]
    return rgb, mask


def test_v21_requires_unique_consistency_and_conflicting_competitor():
    rgb, mask = scene()
    catalog = {"a": (rgb, mask), "b": (255 - rgb, mask)}
    assert runner._match(rgb, mask, catalog) == "a"
    assert runner._match(255 - rgb, mask, catalog) == "b"
    catalog["b"] = catalog["a"]
    assert runner._match(rgb, mask, catalog) is None
    catalog["b"] = (np.zeros_like(rgb), mask)
    assert runner._match(rgb, mask, catalog) is None


def test_v13_padding_maps_back_to_original_frame_and_can_abstain():
    rgb, mask = scene()
    rgb[mask > 0] = 255
    assert np.array_equal(runner._estimate(rgb, mask), mask)
    assert runner._estimate(np.zeros_like(rgb), mask) is None


def encoded(row):
    return json.dumps(row).encode() + b"\n"


def digest(data):
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def study():
    pytest.importorskip("venom_module_cooperation_lab.perception.voyager_gallery")
    rgb, binary = scene()
    mask = dict(width=80, height=80, pixels=np.flatnonzero(binary).tolist())
    views = []
    for i, identity in enumerate("aabb"):
        sample = rgb.copy() if identity == "a" else 255 - rgb
        sample[0, 0] = i + 1
        views.append(
            dict(
                origin_id=str(i) * 64,
                session_id="gallery",
                instance_id=identity,
                mask=mask,
                rgb_hex=sample.tobytes().hex(),
            )
        )
    key = dict(episode_id="e", origin_id="5" * 64)
    stream = dict(session_id="q", epoch="one", pipeline_revision="v")
    trials = encoded(
        dict(
            mode="export",
            cancelled_ms=None,
            request=dict(
                episode_id="e", streams={"xiaomi": stream}, lost_ms=0, deadline_ms=10
            ),
            rider=[],
            xiaomi=[dict(**key, **stream, source="xiaomi", received_ms=1)],
        )
    )
    query = dict(
        version=1,
        **key,
        rgb_hex=rgb.tobytes().hex(),
        tracked=True,
        detected_mask=mask,
        verified_mask=mask,
    )
    draft = dict(
        version=1,
        partition="dev",
        dev_sessions=["q", "gallery"],
        reserved_sessions=["sealed"],
        minimum=0.6,
        margin=0.1,
        views=views,
        labels_sha256="b" * 64,
        trials_sha256=digest(trials),
    )
    sidecar = dict(version=1, **key, segformer_v21=mask, instance=None)
    return draft, trials, query, sidecar


def inputs(study):
    draft, trials, q, s = study
    queries = encoded(q)
    draft["queries_sha256"] = digest(queries)
    return encoded(draft), trials, queries, encoded(s)


def test_cli_full_pairing_without_labels(study, tmp_path):
    from venom_module_cooperation_lab.perception import voyager_gallery as g

    raw, trials, queries, sidecar = inputs(study)
    args = ["--root", str(tmp_path)]
    for name, file, data in (
        ("draft", "draft.json", raw),
        ("queries", "queries.jsonl", queries),
        ("masks", "masks.jsonl", sidecar),
        ("baselines", "out.jsonl", None),
        ("plan", "plan.json", None),
    ):
        path = tmp_path / file
        if data:
            path.write_bytes(data)
        args.extend(["--" + name, str(path)])
    (tmp_path / "trials.jsonl").write_bytes(trials)
    assert runner.main(args) == 0
    data = (tmp_path / "out.jsonl").read_bytes()
    plan = g.Plan.model_validate_json((tmp_path / "plan.json").read_bytes())
    assert plan.baselines_sha256 == digest(data)
    assert len(g.generate(plan, trials, queries, data)[1].splitlines()) == 3
    a, b = map(json.loads, data.splitlines())
    assert a["automatic"]["instance_id"] == "a"
    assert not b["automatic"]["tracked"]
    assert a["verified"]["instance_id"] == b["verified"]["instance_id"] == "a"
    assert a["gallery_origins"] == b["gallery_origins"] == ["0" * 64, "2" * 64]
    assert runner.main(args) == 2
    assert (tmp_path / "out.jsonl").read_bytes() == data


def test_default_and_no_track(study):
    draft, trials, q, s = study
    q["tracked"] = False
    _, data = runner.generate(*inputs(study)[:3])
    a, b = map(json.loads, data.splitlines())
    assert a["detected_mask"] and b["detected_mask"]
    assert not a["automatic"]["tracked"] and not b["automatic"]["tracked"]
    q["detected_mask"] = None
    _, data = runner.generate(*inputs(study)[:3])
    assert all(o["detected_mask"] is None for o in map(json.loads, data.splitlines()))


@pytest.mark.parametrize(
    "issue",
    [
        "duplicate",
        "missing",
        "extra",
        "origin",
        "semantic",
        "shape",
        "track",
        "gallery",
        "gallery_count",
        "test",
        "leak",
        "query",
        "digest",
        "refreeze",
        "rgb",
    ],
)
def test_rejects_bad_evidence(study, issue):
    draft, trials, q, s = study
    if issue == "origin":
        s["origin_id"] = "6" * 64
    if issue == "semantic":
        s["segformer_v21"] = None
    if issue == "shape":
        s["instance"] = dict(width=1, height=1, pixels=[0])
    if issue == "track":
        q["detected_mask"] = None
    if issue == "gallery":
        draft["views"][1]["origin_id"] = "0" * 64
    if issue == "gallery_count":
        draft["views"].pop()
    if issue == "test":
        draft["partition"] = "test"
    if issue == "leak":
        draft["reserved_sessions"] = ["q"]
    if issue == "query":
        q["episode_id"] = "no"
    if issue == "digest":
        draft["trials_sha256"] = "0" * 64
    if issue == "refreeze":
        draft["segformer_v21"] = "1" * 64
    if issue == "rgb":
        q["rgb_hex"] = draft["views"][0]["rgb_hex"]
    raw, t, queries, masks = inputs(study)
    if issue == "duplicate":
        masks *= 2
    if issue == "missing":
        masks = b""
    if issue == "extra":
        masks += encoded(dict(s, episode_id="extra"))
    with pytest.raises(ValueError):
        runner.generate(raw, t, queries, masks)


def test_v21_pixel_limit_applies_before_loading_gallery_or_queries():
    from types import SimpleNamespace
    from scripts import i09_prepare

    runner.check_v21_size(SimpleNamespace(width=1000, height=1000))
    mask = SimpleNamespace(width=1024, height=1024)
    with pytest.raises(ValueError, match="V21 pixel limit"):
        runner._rgb(None, mask, set())
    with pytest.raises(ValueError, match="V21 pixel limit"):
        i09_prepare._rgb(None, None, mask)
