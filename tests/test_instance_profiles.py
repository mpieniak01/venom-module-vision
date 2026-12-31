import hashlib
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

from venom_module_vision import instance_profiles as profiles

RGB = np.full((6, 8, 3), [17, 15, 2], dtype=np.uint8)
BOX = [-1.4, 1.7, 7.3, 10.1]
MASK = np.arange(48).reshape(6, 8) / 48


@pytest.fixture
def checkpoint(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    for name in profiles._DIGESTS:
        monkeypatch.setitem(
            profiles._DIGESTS, name, hashlib.sha256(b"model").hexdigest()
        )
    monkeypatch.setitem(
        sys.modules, "torch", SimpleNamespace(no_grad=lambda: lambda f: f)
    )
    path = tmp_path / "model.pt"
    path.write_bytes(b"model")
    return path


def test_weights_checked_before_backend_import(tmp_path):
    path = tmp_path / "model.pt"
    path.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="unexpected_checkpoint"):
        profiles.load_profile("rfdetr-seg-nano", path, "cpu")
    with pytest.raises(FileNotFoundError):
        profiles.load_profile("yolo26n-seg", tmp_path / "missing.pt", "cpu")
    with pytest.raises(ValueError, match="unsupported_profile"):
        profiles.load_profile("other", path, "cpu")


@pytest.mark.parametrize(
    ("score", "mask", "box", "error"),
    [
        (np.nan, MASK, BOX, "invalid_prediction"),
        (0.9, MASK, [0, 0, np.inf, 4], "invalid_prediction"),
        (0.8, MASK.T, BOX, "invalid_instance_mask"),
        (0.8, None, BOX, "invalid_instance_mask"),
    ],
)
def test_invalid_predictions(score, mask, box, error):
    with pytest.raises(ValueError, match=error):
        profiles._normalize(
            Image.fromarray(RGB), [("cup", score, mask, box)], boxes_only=False
        )


def test_rf_native_mask(checkpoint, monkeypatch):
    result = SimpleNamespace(
        class_id=[47, 1, 47],
        xyxy=[BOX, BOX, [8, 2, 9, 3]],
        confidence=[0.81, 0.9, 0.88],
        mask=[MASK] * 3,
    )
    model = Mock()
    model.predict.return_value = result
    monkeypatch.setitem(
        sys.modules, "rfdetr", SimpleNamespace(RFDETRSegNano=Mock(return_value=model))
    )
    monkeypatch.setitem(
        sys.modules,
        "rfdetr.assets.coco_classes",
        SimpleNamespace(COCO_CLASSES={47: "cup", 1: "person"}),
    )
    detect = profiles.load_profile("rfdetr-seg-nano", checkpoint, "cuda")
    with pytest.raises(ValueError, match="invalid_rgb"):
        detect(RGB[:, :, 0])
    ((label, score, mask, box),) = detect(RGB)
    assert (label, score, box) == ("cup", 0.81, (0, 1, 8, 6))
    np.testing.assert_array_equal(mask, MASK > 0.5)
    np.testing.assert_array_equal(np.asarray(model.predict.call_args.args[0]), RGB)
    result.mask = None
    with pytest.raises(ValueError, match="missing_instance_masks"):
        detect(RGB)
    result.xyxy = []
    assert detect(RGB) == []


class Tensor:
    def __init__(self, value):
        self.value = value

    def cpu(self):
        return self

    def numpy(self):
        return np.asarray(self.value)

    def tolist(self):
        return self.value


@pytest.mark.parametrize("name", ["yolo26n-seg", "yoloe-26s-seg"])
def test_yolo(name, checkpoint, monkeypatch):
    monkeypatch.setenv("YOLO_OFFLINE", "false")
    monkeypatch.setenv("YOLO_AUTOINSTALL", "true")
    boxes = SimpleNamespace(xyxy=Tensor([BOX]), cls=Tensor([2]), conf=Tensor([0.7]))
    result = SimpleNamespace(
        boxes=boxes,
        masks=SimpleNamespace(data=Tensor([MASK])),
        names={2: "potted_plant"},
    )
    model = Mock()
    model.predict.return_value = [result]
    cls = Mock(return_value=model)
    monkeypatch.setitem(
        sys.modules, "ultralytics", SimpleNamespace(YOLO=cls, YOLOE=cls)
    )
    if name == "yoloe-26s-seg":
        with pytest.raises(FileNotFoundError):
            profiles.load_profile(name, checkpoint, "cpu")
        (checkpoint.parent / "mobileclip2_b.ts").write_bytes(b"encoder")
        monkeypatch.setattr(
            profiles, "_ENCODER", hashlib.sha256(b"encoder").hexdigest()
        )
    detect = profiles.load_profile(name, checkpoint, "cpu")
    if name == "yoloe-26s-seg":
        model.set_classes.assert_called_once_with(list(profiles.OPEN_CLASSES))
    else:
        model.set_classes.assert_not_called()
    ((label, score, mask, box),) = detect(RGB)
    assert (label, score, box) == ("potted plant", 0.7, (0, 1, 8, 6))
    np.testing.assert_array_equal(mask, MASK > 0.5)
    result.masks = None
    with pytest.raises(ValueError):
        detect(RGB)
    result.boxes = None
    assert detect(RGB) == []


def test_omdet_only_boxes(checkpoint, monkeypatch):
    root = checkpoint.parent
    (root / "model.safetensors").write_bytes(b"model")
    processor = Mock()
    processor.return_value.to.return_value = {}
    processor.post_process_grounded_object_detection.return_value = [
        {
            "boxes": Tensor([BOX, BOX]),
            "scores": Tensor([0.8, 0.7]),
            "text_labels": ["door", 12],
        }
    ]
    module = SimpleNamespace(
        AutoProcessor=Mock(),
        OmDetTurboConfig=Mock(),
        OmDetTurboForObjectDetection=Mock(),
    )
    module.AutoProcessor.from_pretrained.return_value = processor
    monkeypatch.setitem(sys.modules, "transformers", module)
    monkeypatch.setitem(
        sys.modules, "safetensors.torch", SimpleNamespace(load_model=Mock())
    )
    detect = profiles.load_profile("omdet-turbo", root, "cpu")
    module.AutoProcessor.from_pretrained.assert_called_once_with(
        root, local_files_only=True
    )
    module.OmDetTurboConfig.from_pretrained.assert_called_once_with(
        root, local_files_only=True
    )
    assert detect(RGB) == [
        ("door", 0.8, None, (0, 1, 8, 6)),
        ("cup", 0.7, None, (0, 1, 8, 6)),
    ]
    assert processor.post_process_grounded_object_detection.call_args.kwargs[
        "target_sizes"
    ] == [(6, 8)]
