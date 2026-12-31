"""Pair isolated offline detector receipts with DEV inputs and score identity."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from venom_module_vision.instance_policy import COMMON, THRESHOLDS
from scripts.i09b_identity import evaluate
from scripts.i09b_inputs import inputs


def decode(row, shape):
    value = row["mask"]
    if (value is not None) != (row["reason"] == "unique"):
        raise ValueError("mask status mismatch")
    if value is None:
        return None
    size = int(np.prod(shape))
    data = bytes.fromhex(value)
    if len(data) != (size + 7) // 8:
        raise ValueError("mask size mismatch")
    return np.unpackbits(np.frombuffer(data, np.uint8), count=size).reshape(shape)


def paired(source, rows):
    archive = {}
    controls = {}
    masks = {}
    version = None
    for (key, target, rgb), row in zip(source, rows, strict=True):
        profile = row["profile"]
        signature = profile, row["device"], "sam_ms" in row
        if version is None:
            version = signature
        if (
            key != row["episode_id"]
            or target != row["target"]
            or version != signature
            or THRESHOLDS[profile] != row["threshold"]
            or list(rgb.shape[:2]) != row["shape"]
            or hashlib.sha256(rgb.tobytes()).hexdigest() != row["sha256"]
        ):
            raise ValueError("mismatched receipt")
        mask = decode(row, rgb.shape[:2])
        if target is None:
            controls[key] = row
            masks[key] = mask
        else:
            archive[key] = row
    return archive, controls, masks


def timing(rows):
    times = [r["ms"] for r in rows]
    return dict(
        p50=float(np.median(times)),
        p95=float(np.percentile(times, 95)),
        reasons=dict(Counter(r["reason"] for r in rows)),
    )


def coverage(archive):
    groups = {}
    for key, row in archive.items():
        pair, source = key.rsplit("-", 1)
        groups.setdefault(pair, {})[source] = row
    target_pairs = shared_pairs = 0
    for cameras in groups.values():
        a, b = cameras["rider"], cameras["xiaomi"]
        if a["target"] != b["target"]:
            raise ValueError("inconsistent pair")
        target_pairs += a["reason"] == b["reason"] == "unique"
        shared_pairs += any(
            a["counts"].get(c) == b["counts"].get(c) == 1 for c in COMMON
        )
    return dict(
        **timing(archive.values()),
        pairs=len(groups),
        target_pairs=target_pairs,
        common_unique_pairs=shared_pairs,
    )


def score(root, archive, path):
    with path.open() as stream:
        images, controls, masks = paired(inputs(root, archive), map(json.loads, stream))
    results = evaluate(root / "controls", masks)
    for arm in ("v21", "rgb444"):
        combined = [
            controls[r["episode_id"]]["ms"] + r[arm]["latency_ms"]
            for r in results["rows"]
        ]
        results[arm]["combined_p50_ms"] = float(np.median(combined))
        results[arm]["combined_p95_ms"] = float(np.percentile(combined, 95))
    rows = list(images.values()) + list(controls.values())
    return dict(
        receipt_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        archive=coverage(images),
        controls=timing(controls.values()),
        identity=results,
        rss_mib=max(r["rss_kib"] for r in rows) / 1024,
        cuda_mib=max((r["gpu_bytes"] or 0) for r in rows) / 2**20,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("receipts", type=Path, nargs="+")
    args = parser.parse_args()
    for path in args.receipts:
        result = score(args.root, args.archive, path)
        with path.with_suffix(".score.json").open("x") as out:
            json.dump(result, out, indent=2, allow_nan=False)
