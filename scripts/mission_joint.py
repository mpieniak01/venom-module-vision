"""Rebuild a static two-view diagnostic, with no connection to a robot."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from statistics import median

import cv2
import numpy as np
from pydantic import Field
from scripts.mission_pairs import analyze as pair_archive
from scripts.mission_reference import _rgb
from venom_module_vision import inference
from venom_module_vision.inference import _MODELS
from venom_module_vision.mission_heading import estimate_heading
from venom_module_vision.mission_joint_map import joint_map
from venom_module_vision.mission_overlap import PairReview
from venom_module_vision.mission_posture import associate_posture
from venom_module_vision.mission_range import RangeReference, distance_layers
from venom_module_vision.mission_surface import surface_masks
from venom_module_vision.mission_survey import Polygon, _polygon
from venom_module_vision.mission_visibility import improve_visibility
from venom_module_vision.sources import Contract


class StaticReview(PairReview):
    rider_exclude: list[Polygon] = Field(max_length=64)
    xiaomi_exclude: list[Polygon] = Field(max_length=64)


class PostureArchive(Contract):
    manifest_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    observations: list[dict] = Field(min_length=1, max_length=600)


def _with_posture(records, digest, pairs, samples):
    sidecar = PostureArchive.model_validate_json(records)
    if sidecar.manifest_sha256 != digest:
        raise ValueError("posture_manifest_mismatch")
    rider = [samples[p["rider"]] for p in pairs]
    coverage = associate_posture(rider, sidecar.observations)
    # Drop a whole pair if even one axis lacks temporal support. Recheck
    # the retained frames against ALL observations, including intervening ones.
    keep = [
        p
        for p, frame in zip(pairs, coverage["frames"], strict=True)
        if frame["matched"]
    ]
    if len(keep) < 3:
        raise ValueError("insufficient_posture_pairs")
    selected = associate_posture(
        [samples[p["rider"]] for p in keep], sidecar.observations
    )
    if not selected["stable"]:
        raise ValueError("unstable_posture: " + ",".join(selected["rejection_reasons"]))
    return keep, {
        "posture": selected,
        "posture_sha256": sha256(records).hexdigest(),
        "rejected_posture": [f for f in coverage["frames"] if not f["matched"]],
    }


def _improved(rgb, sample, diagnostics):
    enhanced, info = improve_visibility(rgb)
    diagnostics.append({"file": sample["file"], **info})
    if not info["applied"]:
        return surface_masks(rgb)
    if not inference._available("segformer"):
        raise ValueError("local_segformer_unavailable")
    segmentation = inference._predict(enhanced, "segformer", (512, 512), "cpu")
    return surface_masks(rgb, segmentation)


def _stable(directory, selected, polygons, diagnostics=None):
    stable = None
    for sample in selected:
        rgb = _rgb(directory, sample)
        masks = (
            surface_masks(rgb)
            if diagnostics is None
            else _improved(rgb, sample, diagnostics)
        )
        if stable is None:
            stable = masks
        else:
            for key, mask in masks.items():
                stable[key] &= mask
    excluded = np.zeros_like(stable["rug"])
    for polygon in polygons:
        excluded |= _polygon(polygon, excluded.shape)
    return stable, excluded


def analyze(
    directory: Path,
    review: StaticReview,
    reference: RangeReference,
    *,
    compare_visibility: bool = False,
    posture: bytes | None = None,
):
    manifest = directory / "manifest.json"
    original = manifest.read_bytes()
    paired = pair_archive(directory, review)
    if original != manifest.read_bytes():
        raise ValueError("archive_changed")
    if len(paired["pairs"]) < 3:
        raise ValueError("insufficient_pairs")
    samples = {s["file"]: s for s in json.loads(original)["samples"]}
    pairs = paired["pairs"]
    extra = {}
    if posture is not None:
        pairs, extra = _with_posture(
            posture, sha256(original).hexdigest(), pairs, samples
        )
    r, x = ([samples[p[k]] for p in pairs] for k in ("rider", "xiaomi"))
    if any(
        [s["width"], s["height"]] != reference.values.frame_size
        or s["frame_metadata"]["image_transform"]
        != {"rotation": 0, "flip_h": False, "flip_v": False}
        for s in r
    ):
        raise ValueError("reference_frame_mismatch")
    diagnostics = [] if compare_visibility else None
    rider, re = _stable(directory, r, review.rider_exclude, diagnostics)
    xiaomi, xe = _stable(directory, x, review.xiaomi_exclude)
    summary, labels = joint_map(review, rider, xiaomi, re, xe)
    heading = estimate_heading(review, re.shape[::-1], xe.shape[::-1])
    ranges, layers = distance_layers(review, reference, labels)
    if compare_visibility:
        previous, _ = _stable(directory, r, review.rider_exclude)
        baseline, old_labels = joint_map(review, previous, xiaomi, re, xe)
        old_range, old_layers = distance_layers(review, reference, old_labels)
        layers["baseline_labels"] = old_labels
        layers.update({"baseline_" + k: v for k, v in old_layers.items()})
        extra["baseline"] = {"surface": baseline, "range": old_range}
        extra["visibility"] = {
            "frames": diagnostics,
            "applied_count": sum(i["applied"] for i in diagnostics),
            "input_median": median(i["luma_median"] for i in diagnostics),
            "output_median": median(i["output_luma_median"] for i in diagnostics),
        }
    return {
        **extra,
        "mode": "static_review",
        "exposure_clock_verified": False,
        "posture_verified": False,
        "confirmed_free_pixels": 0,
        "manifest_sha256": sha256(original).hexdigest(),
        "review": review.model_dump(),
        "reference": reference.model_dump(),
        "model": "@".join(_MODELS["segformer"]),
        "pair_count": len(pairs),
        "pairs": pairs,
        "max_receipt_gap_ms": max(p["gap_ms"] for p in pairs),
        "overlap": paired["overlap"],
        "heading": heading,
        "surface": summary,
        "range": ranges,
    }, {"labels": labels, **layers}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("review", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("layers", type=Path)
    parser.add_argument(
        "--compare-visibility",
        action="store_true",
        help="Compare the standard and low-light Rider inputs on identical pairs",
    )
    parser.add_argument(
        "--posture", type=Path, help="Require stationary IMU support for retained pairs"
    )
    args = parser.parse_args()
    cv2.setNumThreads(2)
    review = StaticReview.model_validate_json(args.review.read_bytes())
    ref = RangeReference.model_validate_json(args.reference.read_bytes())
    report, layers = analyze(
        args.archive,
        review,
        ref,
        compare_visibility=args.compare_visibility,
        posture=args.posture.read_bytes() if args.posture else None,
    )
    with args.layers.open("xb") as out:
        np.savez_compressed(out, **layers)
    report["layers_sha256"] = sha256(args.layers.read_bytes()).hexdigest()
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
