"""Offline DINOv2-small descriptors from the tight RGB rectangle of an instance."""

import hashlib
import math
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image

# facebook/dinov2-small revision ed25f3a31f01632728cabb09d1542f84ab7b0056
_FILES = {
    "config.json": "1809f83e3bdb1609a501a610ad4a742f4fd8ae44d72ca4aa0df52d1f2ac8628d",
    "preprocessor_config.json": "14e780d86fa1861f8751f868d7f45425b5feb55c38ca26f152ca5097ab30f828",
    "model.safetensors": "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1",
}
Embedder = Callable[[np.ndarray, np.ndarray | None], np.ndarray | None]


def _crop(rgb: np.ndarray, mask: np.ndarray) -> Image.Image:
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("invalid_rgb")
    if mask.shape != rgb.shape[:2] or mask.dtype not in (np.bool_, np.uint8):
        raise ValueError("invalid_instance_mask")
    y, x = np.nonzero(mask)
    if not y.size:
        raise ValueError("empty_instance_mask")
    # Keep background inside the rectangle, as in the paired reference probe.
    crop = rgb[y.min() : y.max() + 1, x.min() : x.max() + 1].copy()
    return Image.fromarray(crop)


def load_embedder(weights: Path, device: str) -> Embedder:
    """Load a pinned local snapshot. Missing masks yield no descriptor."""
    encode = load_crop_embedder(weights, device)

    def embed(rgb: np.ndarray, mask: np.ndarray | None) -> np.ndarray | None:
        if mask is None:
            return None
        return encode([_crop(rgb, mask)])[0]

    return embed


def load_crop_embedder(
    weights: Path, device: str
) -> Callable[[list[Image.Image]], list[np.ndarray]]:
    """Encode RGB crops in order with one inference and one host transfer."""
    if device not in {"cpu", "cuda", "cuda:0"}:
        raise ValueError("unsupported_device")
    path = weights.resolve(strict=True)
    for name, digest in _FILES.items():
        with (path / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError("unexpected_checkpoint")

    import torch
    from transformers import AutoImageProcessor, AutoModel

    model = (
        AutoModel.from_pretrained(path, local_files_only=True, use_safetensors=True)
        .to(device)
        .eval()
    )
    processor = AutoImageProcessor.from_pretrained(path, local_files_only=True)

    @torch.inference_mode()
    def encode(crops: list[Image.Image]) -> list[np.ndarray]:
        if not crops:
            return []
        if any(c.mode != "RGB" or min(c.size) < 1 for c in crops):
            raise ValueError("invalid_rgb")
        inputs = processor(images=crops, return_tensors="pt").to(device)
        feature = model(**inputs).last_hidden_state[:, 0]
        vectors = torch.nn.functional.normalize(feature, dim=-1).cpu().numpy()
        if vectors.shape != (len(crops), 384):
            raise ValueError("invalid_embedding_batch")
        for vector in vectors:
            _validate_vector(vector)
        return list(vectors)

    return encode


def _validate_vector(vector: np.ndarray) -> None:
    if (
        vector.shape != (384,)
        or vector.dtype.kind != "f"
        or not np.isclose(np.linalg.norm(vector), 1.0)
    ):
        raise ValueError("invalid_embedding")


class IdentityMatch(NamedTuple):
    candidate_id: str | None
    score: float
    ranked: tuple[tuple[str, float], ...]


def match_identity(
    vector: np.ndarray | None,
    views: Iterable[tuple[str, np.ndarray]],
    *,
    threshold: float,
    margin: float,
) -> IdentityMatch:
    """Rank by best cosine per ID. Score is rescaled similarity even on abstention.

    The explicit thresholds may exceed the cosine and gap maxima to disable
    acceptance. A sole candidate has no competitor and an infinite gap.
    """
    if (
        not math.isfinite(threshold)
        or threshold < -1
        or not math.isfinite(margin)
        or margin < 0
    ):
        raise ValueError("invalid_operating_point")
    if vector is None:
        return IdentityMatch(None, 0.0, ())
    _validate_vector(vector)
    best: dict[str, float] = {}
    for name, view in views:
        if not name.strip():
            raise ValueError("empty_candidate_id")
        _validate_vector(view)
        similarity = float(np.clip(vector @ view, -1, 1))
        best[name] = max(similarity, best.get(name, -1.0))
    ranked = tuple(sorted(best.items(), key=lambda item: (-item[1], item[0])))
    if not ranked:
        return IdentityMatch(None, 0.0, ())
    name, similarity = ranked[0]
    gap = similarity - ranked[1][1] if len(ranked) > 1 else math.inf
    chosen = name if similarity >= threshold and gap >= margin else None
    return IdentityMatch(chosen, (similarity + 1) / 2, ranked)
