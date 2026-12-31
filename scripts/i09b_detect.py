"""Offline DEV detection. Use the model's isolated interpreter on a pipe of RGB arrays."""

import argparse
import hashlib
import json
import resource
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from venom_module_vision.instance_policy import (
    CONTROL,
    EXTRA,
    RF,
    YOLO,
    SEG,
    THRESHOLDS,
    default_profile,
)


def semantic(rgb, device):
    import cv2
    from venom_module_vision import inference

    aliases = {
        "plant": "potted plant",
        "armchair": "chair",
        "swivel chair": "chair",
        "sofa": "couch",
        "table": "dining table",
        "television receiver": "tv",
        "computer": "laptop",
    }
    classes, scores, names = inference._predict(rgb, "segformer", (512, 512), device)
    for i in np.unique(classes):
        name = names[int(i)].strip()
        label = aliases.get(name, name)
        if label not in CONTROL + EXTRA:
            continue
        _, components, stats, _ = cv2.connectedComponentsWithStats(
            (classes == i).astype(np.uint8)
        )
        sums = np.bincount(components.ravel(), weights=scores.ravel())
        for j in range(1, len(stats)):
            area = stats[j, cv2.CC_STAT_AREA]
            if (
                area >= max(4, classes.size // 1000)
                and sums[j] / area >= THRESHOLDS[SEG]
            ):
                mask = cv2.resize(
                    (components == j).astype(np.uint8),
                    rgb.shape[1::-1],
                    interpolation=cv2.INTER_NEAREST,
                )
                if mask.any():
                    a, b, c, d = cv2.boundingRect(mask)
                    yield label, float(sums[j] / area), mask, (a, b, a + c, b + d)


def select(profile, target, predictions, shape):
    target = "potted plant" if target == "plant" else target
    eligible = []
    counts = {}
    for label, score, mask, box in predictions:
        if label not in CONTROL + EXTRA or not THRESHOLDS[profile] <= score <= 1:
            continue
        counts[label] = counts.get(label, 0) + 1
        if label == target or (target is None and label in CONTROL):
            eligible.append((mask, box))
    unsupported = (profile in (RF, YOLO) and target in EXTRA) or (
        profile == SEG and target in ("cup", "remote", "cell phone")
    )
    row = dict(
        counts=counts,
        mask=None,
        box=None,
        reason="unsupported" if unsupported else "missing",
    )
    if unsupported or not eligible:
        return row
    if len(eligible) > 1:
        return {**row, "reason": "ambiguous"}
    mask, box = eligible[0]
    row["box"] = list(map(int, box))
    if mask is None:
        return {**row, "reason": "box_only"}
    if mask.shape != shape or not np.isin(mask, [0, 1]).all() or not mask.any():
        raise ValueError("invalid instance")
    return {**row, "mask": np.packbits(mask).tobytes().hex(), "reason": "unique"}


def frames(stream):
    while line := stream.readline():
        key, target, shape = json.loads(line)
        if (
            len(shape) != 3
            or shape[2] != 3
            or not all(type(n) is int and 0 < n <= 8192 for n in shape)
        ):
            raise ValueError("invalid shape")
        rgb = np.frombuffer(stream.read(int(np.prod(shape))), np.uint8).reshape(shape)
        yield key, target, rgb


def run(stream, out, profile, device, predict, torch):
    gpu = device == "cuda"
    for i, (key, target, rgb) in enumerate(frames(stream)):
        if not i:
            list(predict(rgb))
            if gpu:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        row = select(profile, target, predict(rgb), rgb.shape[:2])
        if gpu:
            torch.cuda.synchronize()
        row.update(
            ms=(perf_counter() - start) * 1000,
            profile=profile,
            device=device,
            threshold=THRESHOLDS[profile],
            episode_id=key,
            target=target,
            sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),
            shape=rgb.shape[:2],
            rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            gpu_bytes=torch.cuda.max_memory_allocated() if gpu else None,
        )
        print(json.dumps(row), file=out, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=(*THRESHOLDS, "auto"))
    parser.add_argument("device", choices=("cpu", "cuda"))
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    import torch

    profile = default_profile(args.device) if args.profile == "auto" else args.profile
    if profile == SEG:

        def predict(rgb):
            return semantic(rgb, args.device)
    else:
        from venom_module_vision.instance_profiles import load_profile

        predict = load_profile(profile, args.weights, args.device)
    with args.output.open("x") as out, torch.no_grad():
        run(sys.stdin.buffer, out, profile, args.device, predict, torch)


if __name__ == "__main__":
    main()
