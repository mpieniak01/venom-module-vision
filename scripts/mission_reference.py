"""Validate archived RGB inputs and emit a private offline visibility report."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2
import numpy as np

from venom_module_vision.frames import check_size
from venom_module_vision.inference import _MODELS
from venom_module_vision.mission_floor import MIN_SCORE, assess_floor
from venom_module_vision.mission_pose import MAX_AGE_MS


def _read(directory: Path, relative: str, expected_hash: str) -> bytes:
    path = (directory / relative).resolve()
    if not path.is_relative_to(directory.resolve()):
        raise ValueError("invalid_input_path")
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected_hash:
        raise ValueError("checksum_mismatch")
    return data


def _frames(directory):
    reference = directory / "manifest.json"
    if reference.is_file():
        for item in json.loads(reference.read_bytes())["samples"]:
            if "rgb" in item["source"].split("/"):
                yield item["source"], item, True
        return
    index = json.loads((directory / "summary.json").read_bytes())
    for window in index["windows"]:
        manifest = json.loads(
            _read(directory, window["manifest"], window["manifest_sha256"])
        )
        pairs = manifest["pairs"]
        for source, frames in manifest["frames"].items():
            chosen = {pairs[len(pairs) * i // 4][source] for i in (1, 2, 3)}
            if len(chosen) != 3 or not chosen <= {item["file"] for item in frames}:
                raise ValueError("invalid_pair_index")
            for item in frames:
                yield source, item, item["file"] in chosen


def _rgb(directory, item):
    raw = _read(directory, item["file"], item["sha256"])
    metadata = item.get("frame_metadata", {})
    headers = item.get("source_headers", {})
    if (
        len(raw) != item["bytes"]
        or item.get("channels", 3) != 3
        or metadata.get("sha256", item["sha256"]) != item["sha256"]
        or item.get("previous_window_duplicate")
        or any(
            headers.get(k, "false") != "false"
            for k in ("x-rider-placeholder", "x-rider-stale")
        )
    ):
        raise ValueError("invalid_archive_metadata")
    check_size(item["width"], item["height"])
    bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
    if (
        bgr is None
        or bgr.shape != (item["height"], item["width"], 3)
        or bgr.dtype != np.uint8
    ):
        raise ValueError("invalid_archive_frame")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _measurement(rgb, item):
    meta = item.get("frame_metadata", {})
    age = meta.get("host_observed_frame_age_ms")
    if "frame_age_seconds_at_request" in meta:
        age = 1000 * meta["frame_age_seconds_at_request"]
    start = perf_counter()
    result = assess_floor(rgb)
    return {
        "file": item["file"],
        "received_utc": item["received_utc"],
        "reported_age_ms": age,
        "assessment_ms": round(1000 * (perf_counter() - start), 2),
        **result.model_dump(),
    }


def _summary(rows):
    ages = [r["reported_age_ms"] for r in rows if r["reported_age_ms"] is not None]
    return {
        "analyzed": len(rows),
        "quality": dict(Counter(r["quality"] for r in rows)),
        "age_available": len(ages),
        "reported_age_above_limit": sum(age > MAX_AGE_MS for age in ages),
        "max_reported_age_ms": max(ages, default=None),
        "frames_with_candidates": sum(r["candidate_fraction"] > 0 for r in rows),
        **{
            f"median_{key}": round(median(r[key] for r in rows), 6)
            for key in (
                "luma_median",
                "predicted_fraction",
                "candidate_fraction",
                "largest_candidate_fraction",
                "assessment_ms",
            )
        },
    }


def analyze(directory: Path):
    seen = defaultdict(set)
    last = {}
    rows = defaultdict(list)
    for source, item, selected in _frames(directory):
        timestamp = datetime.fromisoformat(item["received_utc"])
        if source in last and timestamp <= last[source]:
            raise ValueError("non_increasing_receipt_time")
        last[source] = timestamp
        if item["sha256"] in seen[source]:
            raise ValueError("duplicate_rgb")
        seen[source].add(item["sha256"])
        rgb = _rgb(directory, item)
        if selected:
            rows[source].append(_measurement(rgb, item))
    return {
        source: {"verified_rgb": len(seen[source]), **_summary(series), "rows": series}
        for source, series in rows.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path, nargs="+")
    args = parser.parse_args()
    counts = Counter(path.name for path in args.archives)
    for name, count in counts.items():
        if count > 1:
            parser.error(f"duplicate archive name: {name!r}")
    cv2.setNumThreads(2)
    report = {
        "model": "@".join(_MODELS["segformer"]),
        "device": "cpu",
        "selection": "All reference RGB streams. Three paired receipt positions per window and source in session archives.",
        "verification": "SHA-256, bytes, decoded RGB dimensions, unique image hashes and increasing host receipts within each stream. Stale and placeholder flags checked when present.",
        "timing": "Host receipts only. Reported ages are provider metadata when present. Includes older images for offline appearance analysis. Assessment time includes initial model loading.",
        "exposure_clock_verified": False,
        "ground_truth": False,
        "confirmed_free_pixels": 0,
        "age_limit_ms": MAX_AGE_MS,
        "score_cutoff": MIN_SCORE,
        "measure": "Image fractions only. Candidates require a 3x3 neighbourhood of high floor scores, usable exposure and unclipped original luma.",
        "archives": {path.name: analyze(path) for path in args.archives},
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
