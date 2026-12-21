"""Local CPU or CUDA inference on RGB. No camera or network access."""

from functools import lru_cache
from importlib.util import find_spec
from os import environ
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from . import quality, robot_identity

_MODELS = {
    "segformer": (
        "nvidia--segformer-b0-finetuned-ade-512-512",
        "489d5cd81a0b59fab9b7ea758d3548ebe99677da",
    ),
    "depth": (
        "depth-anything--Depth-Anything-V2-Metric-Indoor-Small-hf",
        "8078d68a9c75a972131914f6afd0c1723be0da7f",
    ),
}
_PROFILES = {
    "demo": ("Demo RGB", ("objects", "segmentation"), ()),
    "hog": ("OpenCV HOG · person", ("objects",), ()),
    "segformer": ("SegFormer B0 · ADE20K", ("objects", "segmentation"), ("segformer",)),
    "depth": ("Depth Anything V2 · Indoor", ("depth",), ("depth",)),
    "scene": (
        "SegFormer + Depth Anything V2",
        ("objects", "segmentation", "depth"),
        ("segformer", "depth"),
    ),
}
_BACKGROUND = {
    "wall",
    "sky",
    "floor",
    "ceiling",
    "road",
    "grass",
    "sidewalk",
    "earth",
    "water",
    "sea",
    "sand",
}
_MAX_BOXES = 64


def _snapshot(key: str) -> Path:
    home = Path(environ.get("HF_HOME", Path.home() / ".cache/huggingface"))
    cache = Path(environ.get("HF_HUB_CACHE", home / "hub"))
    name, revision = _MODELS[key]
    return cache / f"models--{name}" / "snapshots" / revision


def _available(key: str) -> bool:
    path = _snapshot(key)
    return all(find_spec(p) for p in ("torch", "transformers", "safetensors")) and all(
        (path / f).is_file() for f in ("config.json", "model.safetensors")
    )


@lru_cache(maxsize=4)
def _load_model(key: str, path: Path, device: str):
    from transformers import (
        DepthAnythingForDepthEstimation,
        SegformerForSemanticSegmentation,
    )

    cls = (
        SegformerForSemanticSegmentation
        if key == "segformer"
        else DepthAnythingForDepthEstimation
    )
    return (
        cls.from_pretrained(str(path), local_files_only=True, use_safetensors=True)
        .to(device)
        .eval()
    )


def _box(label: str, score: float, rect, source_shape, output_shape) -> dict:
    x, y, w, h = map(int, rect)
    rows, cols = source_shape[:2]
    height, width = output_shape[:2]
    return {
        "label": label,
        "score": float(np.clip(score, 0, 1)),
        "bbox": [
            max(0, x * width // cols),
            max(0, y * height // rows),
            min(width, ((x + w) * width + cols - 1) // cols),
            min(height, ((y + h) * height + rows - 1) // rows),
        ],
    }


def _regions(mask, label: str, output_shape, confidence=None) -> list[dict]:
    _, components, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    threshold = max(4, mask.size // 1000)
    indexes = np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] >= threshold) + 1
    if not indexes.size:
        return []
    sums = (
        np.bincount(components.ravel(), weights=confidence.ravel())
        if confidence is not None
        else None
    )
    boxes = []
    for i in indexes:
        score = 1.0 if sums is None else float(sums[i] / stats[i, cv2.CC_STAT_AREA])
        if score >= 0.4:
            boxes.append(_box(label, score, stats[i, :4], mask.shape, output_shape))
    return boxes


def _demo(rgb):
    segmentation = np.zeros_like(rgb)
    objects = []
    for channel, label in enumerate(("red", "green", "blue")):
        target = rgb[:, :, channel].astype(np.int16)
        others = np.maximum(rgb[:, :, (channel + 1) % 3], rgb[:, :, (channel + 2) % 3])
        mask = (target >= 128) & (target - others >= 60)
        segmentation[mask, channel] = 255
        objects.extend(_regions(mask, label, rgb.shape))
    return objects[:_MAX_BOXES], segmentation


@lru_cache(maxsize=1)
def _hog():
    detector = cv2.HOGDescriptor()
    detector.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    return detector


def _people(rgb):
    h, w = rgb.shape[:2]
    scale = min(1.0, 960 / max(w, h))
    if w * scale < 64 or h * scale < 128:
        return []
    frame = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    rects, margins = _hog().detectMultiScale(gray, winStride=(8, 8), scale=1.05)
    return [
        _box(
            "person", 1.0 / (1.0 + np.exp(-float(margin))), rect, gray.shape, rgb.shape
        )
        for rect, margin in zip(rects[:_MAX_BOXES], margins, strict=False)
    ]


def _cuda_available():
    import torch

    return torch.cuda.is_available()


def _predict(rgb, key: str, size, device: str):
    import torch

    model = _load_model(key, _snapshot(key), device)
    resized = cv2.resize(rgb, size, interpolation=cv2.INTER_CUBIC)
    normalized = resized.astype(np.float32) / 255.0
    normalized -= (0.485, 0.456, 0.406)
    normalized /= (0.229, 0.224, 0.225)
    tensor = torch.from_numpy(normalized).permute(2, 0, 1).unsqueeze(0)
    with torch.inference_mode():
        with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
            output = model(pixel_values=tensor.to(device))
        if key == "depth":
            return output.predicted_depth[0].float().cpu().numpy()
        scores, classes = output.logits[0].float().softmax(dim=0).max(dim=0)
        confidence = scores.cpu().numpy()
        if not np.isfinite(confidence).all():
            raise ValueError("Non-finite segmentation")
        return classes.cpu().numpy(), confidence, model.config.id2label


def _segment(rgb, device):
    classes, scores, names = _predict(rgb, "segformer", (512, 512), device)
    objects = []
    # Connected semantic regions can join adjacent instances of the same class.
    for index in np.unique(classes):
        label = names[int(index)].strip()
        if label not in _BACKGROUND:
            objects.extend(_regions(classes == index, label, rgb.shape, scores))
    objects.sort(key=lambda box: box["score"], reverse=True)
    colors = ((classes[..., None] + 1) * np.array([53, 89, 139]) % 256).astype(np.uint8)
    height, width = rgb.shape[:2]
    return objects[:_MAX_BOXES], cv2.resize(
        colors, (width, height), interpolation=cv2.INTER_NEAREST
    )


def _depth(rgb, device):
    h, w = rgb.shape[:2]
    # Preserve aspect ratio up to patch rounding and bound inference on panoramas.
    size = tuple(14 * max(1, round(37 * length / max(h, w))) for length in (w, h))
    prediction = _predict(rgb, "depth", size, device)
    if not np.isfinite(prediction).all():
        raise ValueError("Non-finite depth estimate")
    return cv2.resize(prediction, (w, h), interpolation=cv2.INTER_LINEAR)


class Engine:
    """Lazy model cache. The calling pipeline serializes inference across frames."""

    def __init__(self, device: str | None = None):
        self.requested = (
            device if device is not None else environ.get("VISION_DEVICE", "auto")
        )
        if self.requested not in ("auto", "cpu", "cuda"):
            raise ValueError("VISION_DEVICE must be auto, cpu or cuda")
        self.device = "cpu"
        self._failure: str | None = None
        self._neural = False

    def diagnostics(self):
        return {
            "requested_device": self.requested,
            "device": self.device,
            "precision": "amp_fp16"
            if self.device == "cuda"
            else "fp32"
            if self._neural
            else "opencv",
            "fallback": self._failure if self._neural else None,
        }

    def _select_device(self):
        if self.requested == "cpu" or self._failure:
            return "cpu"
        try:
            if _cuda_available():
                return "cuda"
            self._failure = "cuda_unavailable"
        except (RuntimeError, OSError, ImportError):
            self._failure = "cuda_probe_failed"
        return "cpu"

    def catalog(self) -> list[dict]:
        available = {key: _available(key) for key in _MODELS}
        return [
            {
                "id": key,
                "name": name,
                "available": all(available[m] for m in models),
                "features": list(features),
            }
            for key, (name, features, models) in _PROFILES.items()
        ]

    def analyze(self, rgb: np.ndarray, profile: str = "demo") -> dict[str, Any]:
        if (
            not isinstance(rgb, np.ndarray)
            or rgb.dtype != np.uint8
            or rgb.ndim != 3
            or rgb.shape[2] != 3
            or not rgb.size
        ):
            raise ValueError("Expected non-empty HWC RGB uint8 frame")
        if profile not in _PROFILES or not all(
            _available(key) for key in _PROFILES[profile][2]
        ):
            raise ValueError("Unknown or unavailable local vision profile")
        self._neural = bool(_PROFILES[profile][2])
        self.device = self._select_device() if self._neural else "cpu"
        try:
            return self._run(rgb, profile)
        except (RuntimeError, OSError, ValueError) as exc:
            if self.device != "cuda":
                raise
            self._failure = f"cuda_inference_failed:{type(exc).__name__}"
            self.device = "cpu"
            _load_model.cache_clear()
        # Leave the exception scope before loading CPU weights to release GPU references.
        return self._run(rgb, profile)

    def _run(self, rgb, profile):
        objects, segmentation, depth = [], None, None
        metadata = {}
        if profile == "demo":
            objects, segmentation = _demo(rgb)
        elif profile in ("hog", "segformer", "scene"):
            prepared, exposure = quality.prepare(rgb)
            if profile == "hog":
                candidates = _people(prepared)
            else:
                candidates, segmentation = _segment(prepared, self.device)
            objects = quality.filter_objects(candidates, exposure, rgb)
            metadata["quality"] = exposure | {
                "rejected": len(candidates) - len(objects)
            }
            objects = robot_identity.detect_robots(rgb) + objects
        if profile in ("depth", "scene"):
            depth = _depth(rgb, self.device)
        return {
            "objects": objects,
            "segmentation": segmentation,
            "depth": depth,
            **metadata,
        }
