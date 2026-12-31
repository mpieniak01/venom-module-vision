import hashlib
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from venom_module_vision import instance_embeddings as dino

RGB = np.arange(60, dtype=np.uint8).reshape((4, 5, 3))
MASK = np.eye(4, 5, k=1, dtype=bool)


def test_tight_rectangle_preserves_internal_background():
    np.testing.assert_array_equal(np.asarray(dino._crop(RGB, MASK)), RGB[:, 1:])
    single = np.zeros_like(MASK, dtype=np.uint8)
    single[-1, -1] = 255
    np.testing.assert_array_equal(np.asarray(dino._crop(RGB, single)), RGB[-1:, -1:])


@pytest.mark.parametrize(
    ("rgb", "mask", "message"),
    [
        (RGB[:, :, 0], MASK, "invalid_rgb"),
        (RGB, MASK.T, "invalid_instance_mask"),
        (RGB, MASK.astype(float), "invalid_instance_mask"),
        (RGB, np.zeros_like(MASK), "empty_instance_mask"),
    ],
)
def test_bad_input(rgb, mask, message):
    with pytest.raises(ValueError, match=message):
        dino._crop(rgb, mask)


def test_only_pinned_local_files(tmp_path):
    with pytest.raises(ValueError, match="unsupported_device"):
        dino.load_embedder(tmp_path, "unknown")
    with pytest.raises(FileNotFoundError):
        dino.load_embedder(tmp_path, "cpu")
    (tmp_path / "config.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="unexpected_checkpoint"):
        dino.load_embedder(tmp_path, "cpu")


def test_embed_cls_token_or_abstain(tmp_path, monkeypatch):
    for name in dino._FILES:
        (tmp_path / name).write_bytes(name.encode())
        monkeypatch.setitem(
            dino._FILES, name, hashlib.sha256(name.encode()).hexdigest()
        )
    torch = Mock()
    torch.inference_mode.return_value = lambda fn: fn
    vector = np.zeros(384, np.float32)
    vector[0] = 1
    tensor = Mock()
    tensor.cpu.return_value.numpy.return_value = vector[None, :]
    normalize = torch.nn.functional.normalize
    normalize.return_value = tensor
    model = Mock()
    processor = Mock()
    processor.return_value.to.return_value = {}
    model.return_value.last_hidden_state = np.array([[[1, 0], [0, 1]]])
    module = SimpleNamespace(AutoModel=Mock(), AutoImageProcessor=Mock())
    module.AutoImageProcessor.from_pretrained.return_value = processor
    module.AutoModel.from_pretrained.return_value.to.return_value.eval.return_value = (
        model
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", module)
    embed = dino.load_embedder(tmp_path, "cpu")
    module.AutoImageProcessor.from_pretrained.assert_called_once_with(
        tmp_path, local_files_only=True
    )
    module.AutoModel.from_pretrained.assert_called_once_with(
        tmp_path, local_files_only=True, use_safetensors=True
    )
    assert embed(RGB, None) is None
    model.assert_not_called()
    np.testing.assert_array_equal(embed(RGB, MASK), vector)
    np.testing.assert_array_equal(normalize.call_args.args[0], [[1, 0]])
    assert normalize.call_args.kwargs == {"dim": -1}
    encode = dino.load_crop_embedder(tmp_path, "cpu")
    crop = dino._crop(RGB, MASK)
    assert encode([]) == []
    with pytest.raises(ValueError, match="invalid_rgb"):
        encode([crop.convert("L")])
    with pytest.raises(ValueError, match="invalid_embedding_batch"):
        encode([crop, crop])
    tensor.cpu.return_value.numpy.return_value = np.stack([vector, -vector])
    model.reset_mock()
    first, second = encode([crop, crop.copy()])
    model.assert_called_once()
    np.testing.assert_array_equal(first, vector)
    np.testing.assert_array_equal(second, -vector)
    tensor.cpu.return_value.numpy.return_value = vector[None, :]
    vector[0] = np.nan
    with pytest.raises(ValueError, match="invalid_embedding"):
        embed(RGB, MASK)


def test_multiview_compares_distinct_candidates_and_inclusive_boundaries():
    a, b = np.eye(2, 384, dtype=np.float32)
    refs = [("B", b), ("A", a), ("A", a), ("A", -a)]
    match = dino.match_identity(a, refs, threshold=1.0, margin=1.0)
    assert match == ("A", 1.0, (("A", 1.0), ("B", 0.0)))
    assert (
        dino.match_identity(a, refs, threshold=1.000001, margin=0).candidate_id is None
    )
    assert (
        dino.match_identity(a, refs, threshold=0, margin=2.000001).candidate_id is None
    )
    assert dino.match_identity(a, [("B", b)], threshold=0, margin=2.000001) == (
        "B",
        0.5,
        (("B", 0.0),),
    )


def test_ties_and_missing_inputs():
    a = np.eye(1, 384, dtype=np.float32)[0]
    refs = [("B", a), ("A", a)]
    assert dino.match_identity(a, refs, threshold=-1, margin=0).candidate_id == "A"
    assert dino.match_identity(a, refs, threshold=-1, margin=0.1).candidate_id is None
    assert dino.match_identity(None, refs, threshold=-1, margin=0) == (None, 0.0, ())
    assert dino.match_identity(a, [], threshold=-1, margin=0) == (None, 0.0, ())


def test_invalid_match_input():
    a = np.eye(1, 384, dtype=np.float32)[0]
    with pytest.raises(ValueError, match="invalid_operating_point"):
        dino.match_identity(a, [], threshold=0, margin=np.nan)
    with pytest.raises(ValueError, match="empty_candidate"):
        dino.match_identity(a, [(" ", a)], threshold=0, margin=0)
    with pytest.raises(ValueError, match="invalid_embedding"):
        dino.match_identity(a, [("A", a * 3)], threshold=0, margin=0)
