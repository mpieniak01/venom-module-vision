"""Review a Xiaomi burst from a private archive without opening a stream."""

import argparse
from datetime import datetime
import json
from pathlib import Path

import cv2

from scripts.mission_reference import _rgb
from venom_module_vision.inference import _MODELS
from venom_module_vision.mission_survey import Survey, survey


def analyze(directory: Path, spec: Survey):
    items = json.loads((directory / "manifest.json").read_bytes())["samples"]
    if not 3 <= len(items) <= 60 or items[0]["sha256"] != spec.reference_sha256:
        raise ValueError("invalid_reference_or_count")
    previous = None
    seen = set()
    for item in items:
        stamp = datetime.fromisoformat(item["received_utc"])
        if (
            item["source"] != "xiaomi/rgb"
            or stamp.tzinfo is None
            or (previous is not None and stamp <= previous)
            or item["sha256"] in seen
        ):
            raise ValueError("invalid_burst")
        previous = stamp
        seen.add(item["sha256"])
    result, masks = survey(spec, (_rgb(directory, item) for item in items))
    result.update(
        model="@".join(_MODELS["segformer"]),
        exposure_clock_verified=False,
        hashes=[i["sha256"] for i in items],
        review=spec.model_dump(),
    )
    return result, masks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("review", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    result, _ = analyze(
        args.archive, Survey.model_validate_json(args.review.read_bytes())
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
