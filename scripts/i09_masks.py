"""Generate automatic I09 mask sidecars from private, local DEV images on CPU."""

import argparse
import hashlib
import json
from base64 import b64encode
from pathlib import Path
from time import perf_counter
from typing import Annotated, Literal

import cv2
import numpy as np
from pydantic import Field

from venom_module_vision import inference
from venom_module_vision.adapters import records
from venom_module_vision.frames import decode
from venom_module_vision.prompted_masks import PromptedMaskEstimator
from venom_module_vision.sources import Contract

MAX_MASK_BYTES = 64 * 1024 * 1024


class Request(Contract):
    version: Annotated[int, Field(ge=1, le=1)]
    partition: Literal["dev"]
    privacy_review: bool
    episode_id: Annotated[str, Field(pattern=r"\S", max_length=256)]
    origin_id: Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
    file: Annotated[str, Field(min_length=1, max_length=512)]
    target: Annotated[str, Field(pattern=r"\S", max_length=128)]


def read_rgb(root: Path, request: Request):
    path = (root / request.file).resolve()
    if (
        request.privacy_review
        or Path(request.file).is_absolute()
        or not path.is_relative_to(root)
        or not path.is_file()
    ):
        raise ValueError("ineligible_input")
    with path.open("rb") as stream:
        raw = stream.read(4_718_593)
    if len(raw) > 4_718_592 or hashlib.sha256(raw).hexdigest() != request.origin_id:
        raise ValueError("invalid_origin")
    return decode(b64encode(raw).decode("ascii"), "rgb")


def _semantic(rgb, target):
    classes, scores, names = inference._predict(rgb, "segformer", (512, 512), "cpu")
    matches = [i for i, name in names.items() if name.strip() == target]
    if len(matches) != 1 or target in inference._BACKGROUND or target == "person":
        raise ValueError("unsupported_target")
    mask = (classes == int(matches[0])).astype(np.uint8)
    # Match the deployed region thresholds, retaining exact component pixels.
    _, components, stats, _ = cv2.connectedComponentsWithStats(mask)
    sums = np.bincount(components.ravel(), weights=scores.ravel())
    eligible = [
        i
        for i in range(1, len(stats))
        if (area := stats[i, cv2.CC_STAT_AREA]) >= max(4, mask.size // 1000)
        and sums[i] / area >= 0.4
    ]
    if len(eligible) != 1:
        return None, "ambiguous_target" if eligible else "missing_target"
    height, width = rgb.shape[:2]
    region = cv2.resize(
        (components == eligible[0]).astype(np.uint8),
        (width, height),
        interpolation=cv2.INTER_NEAREST,
    )
    if not region.any():
        return None, "empty_projection"
    return region, "unique_region"


def _pack(mask):
    return {
        "width": mask.shape[1],
        "height": mask.shape[0],
        "pixels": np.flatnonzero(mask).tolist(),
    }


def extract(rgb, request, estimator):
    start = perf_counter()
    region, reason = _semantic(rgb, request.target)
    timing = (perf_counter() - start) * 1000
    key = {
        "version": 1,
        "episode_id": request.episode_id,
        "origin_id": request.origin_id,
    }
    pair = {**key, "segformer_v21": None, "instance": None}
    audit = {
        **key,
        "target": request.target,
        "rgb_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
        "semantic_reason": reason,
        "segformer_ms": timing,
        "instance_reason": "no_prompt",
        "instance_ms": None,
        "model_calls": 0,
    }
    if region is not None:
        pair["segformer_v21"] = _pack(region)
        x, y, w, h = cv2.boundingRect(region)
        result = estimator.estimate(rgb, (x, y, x + w, y + h))
        if result.reason in ("model_backend_failed", "invalid_model_prediction"):
            raise RuntimeError(result.reason)
        audit.update(
            instance_reason=result.reason,
            instance_ms=result.elapsed_ms,
            model_calls=result.model_calls,
        )
        if result.mask is not None:
            full = np.zeros_like(region)
            full[y : y + h, x : x + w] = result.mask
            pair["instance"] = _pack(full)
    return pair, audit


def generate(root, stream, estimator):
    seen_episodes = set()
    seen_origins = set()
    total = 0
    for line in records(stream):
        request = Request.model_validate_json(line)
        if (
            request.episode_id in seen_episodes
            or request.origin_id in seen_origins
            or len(seen_origins) >= 10000
        ):
            raise ValueError("invalid_batch")
        seen_origins.add(request.origin_id)
        seen_episodes.add(request.episode_id)
        pair, audit = extract(read_rgb(root.resolve(), request), request, estimator)
        data = json.dumps(pair, separators=(",", ":")) + "\n"
        total += len(data)
        if total > MAX_MASK_BYTES:
            raise ValueError("mask_file_too_large")
        yield data, audit
    if not seen_origins:
        raise ValueError("empty_batch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "requests", "sam", "masks", "audit"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    estimator = PromptedMaskEstimator.from_snapshot(args.sam, device="cpu")
    cv2.setNumThreads(1)
    with (
        args.requests.open("rb") as stream,
        args.masks.open("x", encoding="utf-8") as masks,
        args.audit.open("x", encoding="utf-8") as audit,
    ):
        for data, record in generate(args.root, stream, estimator):
            masks.write(data)
            audit.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
