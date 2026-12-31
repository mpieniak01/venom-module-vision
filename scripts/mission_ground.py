"""Evaluate the static joint archive using reviewed straight edges and heights."""

import argparse
import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from statistics import median

import numpy as np
from scripts.mission_joint import StaticReview, _with_posture
from venom_module_vision.mission_ground import ground_review
from venom_module_vision.mission_range import RangeReference


def _imu_median(frames):
    # Stable yaw samples lie on a short arc, possibly across the ±180° seam.
    origin = frames[0]["yaw_deg"]
    delta = median((f["yaw_deg"] - origin + 180) % 360 - 180 for f in frames)
    return {
        "pitch": median(f["pitch_deg"] for f in frames),
        "roll": median(f["roll_deg"] for f in frames),
        "yaw": (origin + delta + 180) % 360 - 180,
    }


def analyze(manifest, report, layers, posture, lines):
    joint = json.loads(report)
    digest = sha256(manifest).hexdigest()
    if any(
        sha256(data).hexdigest() != joint.get(key + "_sha256")
        for key, data in (
            ("manifest", manifest),
            ("layers", layers),
            ("posture", posture),
        )
    ):
        raise ValueError("archive_mismatch")
    samples = {s["file"]: s for s in json.loads(manifest)["samples"]}
    pairs = joint["pairs"]
    selected, check = _with_posture(posture, digest, pairs, samples)
    if pairs != selected or joint["posture"] != check["posture"]:
        raise ValueError("posture_mismatch")
    traced = json.loads(lines)
    reference = RangeReference(**joint["reference"])
    for k, size in (
        ("rider", reference.values.frame_size),
        ("xiaomi", traced["xiaomi"]["frame_size"]),
    ):
        frames = [samples[p[k]] for p in pairs]
        if traced[k + "_sha256"] not in {f["sha256"] for f in frames} or any(
            f["source"] != k + "/rgb" or [f["width"], f["height"]] != size
            for f in frames
        ):
            raise ValueError("wrong_reference_frame")
    with np.load(BytesIO(layers), allow_pickle=False) as archive:
        result, arrays = ground_review(
            StaticReview(**joint["review"]), reference, archive["labels"], traced
        )
    result.update(
        manifest_sha256=digest,
        joint_sha256=sha256(report).hexdigest(),
        lines_sha256=sha256(lines).hexdigest(),
        pair_count=len(pairs),
        posture_verified=False,
        imu_median_deg=_imu_median(check["posture"]["frames"]),
    )
    return result, arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in (
        "manifest",
        "joint",
        "joint_layers",
        "posture",
        "lines",
        "output_layers",
    ):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    report, arrays = analyze(
        *(
            p.read_bytes()
            for p in [
                args.manifest,
                args.joint,
                args.joint_layers,
                args.posture,
                args.lines,
            ]
        )
    )
    with args.output_layers.open("xb") as out:
        np.savez_compressed(out, **arrays)
    report["layers_sha256"] = sha256(args.output_layers.read_bytes()).hexdigest()
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
