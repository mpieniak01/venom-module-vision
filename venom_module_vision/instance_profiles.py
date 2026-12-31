"""Local instance detectors for isolated offline workers, one profile per process.

Inputs are RGB. Boxes use exclusive right/bottom pixels. Scores are returned
before applying the caller's frozen operating point. OmDet supplies boxes only.
"""

import hashlib
import math
import os
from collections.abc import Callable
from pathlib import Path

import numpy as np
from PIL import Image

Detection = tuple[str, float, np.ndarray | None, tuple[int, int, int, int]]
Predictor = Callable[[np.ndarray], list[Detection]]

# Keep prompt ordering stable across all frames, including negative examples.
OPEN_CLASSES = (
    "bottle",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "tv",
    "book",
    "clock",
    "vase",
    "refrigerator",
    "sink",
    "cup",
    "remote",
    "laptop",
    "cell phone",
    "cabinet",
    "chest of drawers",
    "door",
    "mirror",
    "painting",
    "rug",
    "wardrobe",
    "windowpane",
)
_MIN_SCORE = 0.001
_DIGESTS = {
    "rfdetr-seg-nano": "a44613a4ecd6b5ba61a62002c600b0b6cb7a9da2936a45317ec4b62c635fb99b",
    "yolo26n-seg": "361fbfabab285c3237700b6bb91d7ecfa602cd945fffda8dbe1242829b71e73f",
    "yoloe-26s-seg": "48f24206bc8680d60cbbfa296b0140da849669b9515058b72f5a945142df0654",
    "omdet-turbo": "439d1575d7e237ad565ed6969ea2a2dfcedf2086155e9ca3ac96cd6180a48cfd",
}
_ENCODER = "35d7f213e4d75f38514e4656ad3cb91158bd33e3805d8ac349f23b186f66982f"


def _verify(path: Path, digest: str) -> None:
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError("unexpected_checkpoint")


def _normalize(image, predictions, *, boxes_only: bool) -> list[Detection]:
    rows = []
    for label, score, mask, box in predictions:
        name = str(label).strip().lower().replace("_", " ")
        if name not in OPEN_CLASSES:
            continue
        if not 0 <= score <= 1 or not np.isfinite(box).all():
            raise ValueError("invalid_prediction")
        left, top, right, bottom = map(float, box)
        if min(image.width, right) <= max(0, left) or min(image.height, bottom) <= max(
            0, top
        ):
            continue
        xyxy = (
            max(0, math.floor(left)),
            max(0, math.floor(top)),
            min(image.width, math.ceil(right)),
            min(image.height, math.ceil(bottom)),
        )
        if not boxes_only:
            if mask is None or mask.shape != (image.height, image.width):
                raise ValueError("invalid_instance_mask")
            mask = mask > 0.5
        rows.append((name, float(score), mask, xyxy))
    return rows


def _rf(path, device):
    from rfdetr import RFDETRSegNano
    from rfdetr.assets.coco_classes import COCO_CLASSES

    model = RFDETRSegNano(pretrain_weights=str(path), device=device)

    def predict(image):
        result = model.predict(image, threshold=_MIN_SCORE)
        if not len(result.xyxy):
            return
        if result.mask is None:
            raise ValueError("missing_instance_masks")
        for box, score, label, mask in zip(
            result.xyxy, result.confidence, result.class_id, result.mask, strict=True
        ):
            yield COCO_CLASSES[int(label)], score, mask, box

    return predict


def _yolo(path, device, open_vocab):
    # Ultralytics searches for the text encoder in the worker's cwd.
    if open_vocab:
        _verify(Path.cwd() / "mobileclip2_b.ts", _ENCODER)
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false")
    from ultralytics import YOLO, YOLOE

    model = (YOLOE if open_vocab else YOLO)(str(path))
    if open_vocab:
        model.set_classes(list(OPEN_CLASSES))

    def predict(image):
        result = model.predict(
            image,
            conf=_MIN_SCORE,
            imgsz=640,
            retina_masks=True,
            device=device,
            max_det=300,
            verbose=False,
            save=False,
        )[0]
        if result.boxes is None:
            return
        masks = result.masks.data.cpu().numpy() if result.masks is not None else []
        for box, score, label, mask in zip(
            result.boxes.xyxy.cpu().numpy(),
            result.boxes.conf.cpu().numpy(),
            result.boxes.cls.cpu().numpy(),
            masks,
            strict=True,
        ):
            yield result.names[int(label)], score, mask, box

    return predict


def _omdet(path, device):
    from safetensors.torch import load_model
    from transformers import (
        AutoProcessor,
        OmDetTurboConfig,
        OmDetTurboForObjectDetection,
    )

    config = OmDetTurboConfig.from_pretrained(path, local_files_only=True)
    model = OmDetTurboForObjectDetection(config)
    load_model(model, str(path / "model.safetensors"), strict=True)
    model.to(device).eval()
    processor = AutoProcessor.from_pretrained(path, local_files_only=True)

    def predict(image):
        names = list(OPEN_CLASSES)
        data = processor(images=image, text=names, return_tensors="pt").to(device)
        result = processor.post_process_grounded_object_detection(
            model(**data),
            text_labels=[names],
            target_sizes=[(image.height, image.width)],
            threshold=_MIN_SCORE,
        )[0]
        labels = result.get("text_labels", result.get("labels"))
        for box, score, label in zip(
            result["boxes"].cpu().tolist(),
            result["scores"].cpu().tolist(),
            labels,
            strict=True,
        ):
            yield (
                label if isinstance(label, str) else names[int(label)],
                score,
                None,
                box,
            )

    return predict


def load_profile(name: str, weights: Path, device: str) -> Predictor:
    """Load a pinned checkpoint. YOLOE requires mobileclip2_b.ts in cwd."""
    if name not in _DIGESTS or device not in {"cpu", "cuda", "cuda:0"}:
        raise ValueError("unsupported_profile_or_device")
    path = weights.resolve(strict=True)
    boxes_only = name == "omdet-turbo"
    _verify(path / "model.safetensors" if boxes_only else path, _DIGESTS[name])

    import torch

    if boxes_only:
        predict = _omdet(path, device)
    elif name == "rfdetr-seg-nano":
        predict = _rf(path, device)
    else:
        predict = _yolo(path, device, name == "yoloe-26s-seg")

    @torch.no_grad()
    def detect(rgb: np.ndarray) -> list[Detection]:
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or not rgb.size:
            raise ValueError("invalid_rgb")
        image = Image.fromarray(rgb)
        return _normalize(image, predict(image), boxes_only=boxes_only)

    return detect
