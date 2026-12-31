"""Audit two static RGB streams by single-host receipt, never exposure time."""

import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
from statistics import median
from typing import Literal

from pydantic import Field

from scripts.mission_reference import _rgb
from venom_module_vision.mission_alignment import check_alignment
from venom_module_vision.mission_overlap import PairReview, Reference, assess_overlap
from venom_module_vision.mission_pairing import pair_receipts
from venom_module_vision.quality import prepare
from venom_module_vision.sources import Contract, Millis, NativeSourceFrame


class Transform(Contract):
    rotation: int
    flip_h: bool
    flip_v: bool


class RiderFrame(NativeSourceFrame):
    image_transform: Transform
    encoded_width: int
    encoded_height: int
    captured_monotonic_ns: int = Field(ge=0)
    contract_version: int = Field(ge=1)
    frame_age_ms: Millis
    host_observed_frame_age_ms: Millis


class Sample(Contract):
    source: Literal["rider/rgb", "xiaomi/rgb"]
    file: str = Field(min_length=1)
    received_utc: str
    host_monotonic_ns: int = Field(ge=0)
    bytes: int = Field(gt=0)
    width: int
    height: int
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    frame_metadata: dict
    source_headers: dict[str, str]


class Archive(Contract):
    samples: list[Sample] = Field(min_length=2, max_length=600)
    created_utc: str
    exposure_clock_verified: bool


def _check_rider(samples):
    previous = None
    first = None
    for sample in samples:
        frame = RiderFrame.model_validate(sample.frame_metadata)
        if any(
            sample.source_headers.get(flag) != "false"
            for flag in ("x-rider-stale", "x-rider-placeholder")
        ):
            raise ValueError("invalid_rider_flags")
        if (frame.encoded_width, frame.encoded_height) != (sample.width, sample.height):
            raise ValueError("rider_size_mismatch")
        identity = (
            frame.camera_session,
            frame.transport_epoch,
            frame.pipeline_revision,
            frame.image_transform,
            frame.contract_version,
        )
        if first is None:
            first = identity
        if first != identity:
            raise ValueError("rider_stream_changed")
        if previous and (
            frame.sequence <= previous.sequence
            or frame.captured_monotonic_ns <= previous.captured_monotonic_ns
        ):
            raise ValueError("rider_order")
        previous = frame


def _stream(directory: Path, samples: list[Sample], spec: Reference):
    if not 1 <= len(samples) <= 300:
        raise ValueError("invalid_stream_size")
    if samples[0].sha256 != spec.reference_sha256:
        raise ValueError("wrong_reference")
    if samples[0].source == "rider/rgb":
        _check_rider(samples)
    size = samples[0].width, samples[0].height
    quality = Counter()
    usable, rejected, shifts, luma = [], [], [], []
    reference = None
    last = None
    for item in samples:
        received = datetime.fromisoformat(item.received_utc)
        if received.tzinfo is None or (
            last and (received <= last[0] or item.host_monotonic_ns <= last[1])
        ):
            raise ValueError("invalid_receipt_order")
        last = received, item.host_monotonic_ns
        if (item.width, item.height) != size:
            raise ValueError("stream_size_changed")
        rgb = _rgb(directory, item.model_dump())
        if reference is None:
            reference = rgb
        _, diagnostics = prepare(rgb)
        quality[diagnostics["state"]] += 1
        luma.append(diagnostics["luma_median"])
        alignment = check_alignment(reference, rgb, spec.anchors)
        if (
            not alignment["aligned"]
            or diagnostics["limited_view"]
            or diagnostics["state"] == "low_contrast"
        ):
            if item is samples[0]:
                raise ValueError("unusable_reference")
            rejected.append(
                {
                    "file": item.file,
                    "reason": alignment["reason"]
                    if not alignment["aligned"]
                    else "limited_view",
                }
            )
            continue
        shifts.append(alignment["max_shift_px"])
        usable.append(item)
    return (
        usable,
        size,
        {
            "reference_sha256": spec.reference_sha256,
            "frames": len(samples),
            "eligible": len(usable),
            "rejected": rejected,
            "quality": dict(quality),
            "median_luma": median(luma),
            "max_accepted_shift_px": max(shifts),
        },
    )


def analyze(directory: Path, spec: PairReview, max_gap_ms: int = 100) -> dict:
    samples = Archive.model_validate_json(
        (directory / "manifest.json").read_bytes()
    ).samples
    if len({s.sha256 for s in samples}) != len(samples) or len(
        {s.file for s in samples}
    ) != len(samples):
        raise ValueError("duplicate_frame")
    rider, rider_size, rider_stats = _stream(
        directory, [s for s in samples if s.source == "rider/rgb"], spec.rider
    )
    xiaomi, xiaomi_size, xiaomi_stats = _stream(
        directory, [s for s in samples if s.source == "xiaomi/rgb"], spec.xiaomi
    )
    a, b = [s.host_monotonic_ns for s in rider], [s.host_monotonic_ns for s in xiaomi]
    indexes = pair_receipts(a, b, max_gap_ms)
    pairs = [
        {
            "rider": rider[i].file,
            "xiaomi": xiaomi[j].file,
            "gap_ms": abs(a[i] - b[j]) / 1_000_000,
        }
        for i, j in indexes
    ]
    gaps = [p["gap_ms"] for p in pairs]
    return {
        "mode": "offline",
        "exposure_clock_verified": False,
        "confirmed_free_pixels": 0,
        "pairing_clock": "host_monotonic_ns",
        "max_gap_ms": max_gap_ms,
        "pair_count": len(pairs),
        "median_receipt_gap_ms": median(gaps) if gaps else None,
        "max_receipt_gap_ms": max(gaps, default=None),
        "rider": rider_stats,
        "xiaomi": xiaomi_stats,
        "pairs": pairs,
        "overlap": assess_overlap(spec, rider_size, xiaomi_size),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("review", type=Path)
    parser.add_argument("--max-gap-ms", type=int, default=100)
    args = parser.parse_args()
    try:
        spec = PairReview.model_validate_json(args.review.read_bytes())
        report = analyze(args.archive, spec, args.max_gap_ms)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
