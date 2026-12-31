import hashlib
import json
import sys
from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from scripts import i09_masks as masks


@pytest.fixture
def sample(tmp_path, monkeypatch):
    file = tmp_path / "original.png"
    Image.new("RGB", (96, 80)).save(file)
    request = dict(
        version=1,
        partition="dev",
        privacy_review=False,
        episode_id="e1",
        origin_id=hashlib.sha256(file.read_bytes()).hexdigest(),
        file=file.name,
        target="cup",
    )
    classes = np.zeros((80, 96), np.uint8)
    classes[12:68, 16:80] = 1

    def predict(rgb, key, size, device):
        assert (key, size, device) == ("segformer", (512, 512), "cpu")
        return (
            classes,
            np.ones_like(classes, dtype=float),
            {0: "wall", 1: "cup ", 2: "person"},
        )

    monkeypatch.setattr(masks.inference, "_predict", predict)
    return request, classes


def logits(rgb, box):
    left, top, right, bottom = box
    assert (right - left, bottom - top) == (64, 56)
    values = np.full((1, *rgb.shape[:2]), -3.0)
    values[0, top + 6 : bottom - 6, left + 4 : right - 4] = 3
    return values, np.array([0.85])


def run(root, *rows, backend=logits):
    stream = BytesIO("\n".join(map(json.dumps, rows)).encode())
    return list(masks.generate(root, stream, masks.PromptedMaskEstimator(backend)))


def test_crop_projection_and_cli(sample, tmp_path, monkeypatch):
    request, classes = sample
    source = tmp_path / "input"
    source.write_text(json.dumps(request))
    dst = tmp_path / "out"
    audit = tmp_path / "audit"
    monkeypatch.setattr(
        masks.PromptedMaskEstimator,
        "from_snapshot",
        lambda path, device: masks.PromptedMaskEstimator(logits),
    )
    monkeypatch.setattr(masks.cv2, "setNumThreads", lambda n: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "masks",
            "--requests",
            str(source),
            "--root",
            str(tmp_path),
            "--sam",
            "snapshot",
            "--masks",
            str(dst),
            "--audit",
            str(audit),
        ],
    )
    masks.main()
    pair = json.loads(dst.read_text())
    assert set(pair) == {
        "version",
        "origin_id",
        "episode_id",
        "segformer_v21",
        "instance",
    }
    assert pair["origin_id"] == request["origin_id"]
    assert pair["segformer_v21"]["pixels"] == np.flatnonzero(classes).tolist()
    assert pair["instance"] == dict(
        width=96,
        height=80,
        pixels=[y * 96 + x for y in range(18, 62) for x in range(20, 76)],
    )
    assert json.loads(audit.read_text())["model_calls"] == 1
    with pytest.raises(FileExistsError):
        masks.main()


@pytest.mark.parametrize("reason", ["ambiguous_target", "missing_target"])
def test_no_arbitrary_selection(sample, tmp_path, reason):
    request, classes = sample
    classes.fill(0)
    if reason == "ambiguous_target":
        classes[2:10, 2:10] = classes[20:35, 30:54] = 1
    data, audit = run(tmp_path, request)[0]
    assert audit["semantic_reason"] == reason
    assert audit["model_calls"] == 0
    assert json.loads(data)["segformer_v21"] is json.loads(data)["instance"] is None


def test_tiny_prompt_declined(sample, tmp_path):
    request, classes = sample
    classes.fill(0)
    classes[10:20, 10:20] = 1
    data, audit = run(tmp_path, request)[0]
    assert json.loads(data)["segformer_v21"] and json.loads(data)["instance"] is None
    assert audit["instance_reason"] == "invalid_candidate"


@pytest.mark.parametrize(
    "change",
    [
        dict(privacy_review=True),
        dict(partition="test"),
        dict(file="/tmp/wrong"),
        dict(file="../original.png"),
        dict(origin_id="f" * 64),
        dict(file="missing"),
        dict(verified_mask={}),
        dict(instance_id="A"),
        dict(target="person"),
        dict(target="unknown"),
    ],
)
def test_reject_ineligible_inputs(tmp_path, sample, change):
    with pytest.raises(ValueError):
        run(tmp_path, sample[0] | change)


def test_duplicate_origin_or_episode(sample, tmp_path):
    row = sample[0]
    for updates in (dict(episode_id="e2"), dict(origin_id="1" * 64)):
        with pytest.raises(ValueError, match="invalid_batch"):
            run(tmp_path, row, row | updates)
    with pytest.raises(ValueError, match="empty_batch"):
        run(tmp_path)


def test_backend_error_is_not_a_miss(sample, tmp_path):
    def broken(*args):
        raise RuntimeError()

    with pytest.raises(RuntimeError, match="model_backend_failed"):
        run(tmp_path, sample[0], backend=broken)


def test_projection_loses_small_component(sample, tmp_path, monkeypatch):
    labels = np.zeros((128, 128), np.uint8)
    labels[2, 10:38] = 1
    monkeypatch.setattr(
        masks.inference,
        "_predict",
        lambda *args: (labels, np.ones_like(labels, float), {1: "cup"}),
    )
    # Nearest-neighbor projection from 128 to 80 rows skips source row 2.
    data, audit = run(tmp_path, sample[0])[0]
    assert audit["semantic_reason"] == "empty_projection"
    assert json.loads(data)["segformer_v21"] is None


def test_output_limit(sample, tmp_path, monkeypatch):
    monkeypatch.setattr(masks, "MAX_MASK_BYTES", 10)
    with pytest.raises(ValueError, match="mask_file_too_large"):
        run(tmp_path, sample[0])
