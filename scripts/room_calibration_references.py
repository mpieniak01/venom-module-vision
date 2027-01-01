"""Import reviewed, local camera references for the room calibration wizard.

The source manifest is private. Images are verified against the original archive
manifest before installation. No reference is evidence of metric calibration.
"""

import argparse
import hashlib
import json
import re
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile

from PIL import Image, ImageDraw, ImageFont

from venom_module_vision.cross_view_calibration import fit_planar_calibration


PLANES = {
    "floor": (("A", "B", "C", "D"), ("E", "F", "G", "H")),
    "cabinet": (("CA", "CB", "CC", "CD"), ("CE", "CF", "CG", "CH")),
}
IDENTIFIER = re.compile(r"[a-zA-Z0-9_-]{1,64}")
MAX_IMAGE_BYTES = 4 * 1024 * 1024


def _safe_path(root, relative):
    if Path(relative).is_absolute():
        raise ValueError("archive_path_invalid")
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("archive_path_invalid")
    return path


def _atomic_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
        temporary.write(data)
    try:
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _metadata(reference, root):
    image_path = _safe_path(root, reference["archive_file"])
    source_manifest_path = _safe_path(root, reference["source_manifest"])
    archive = json.loads(source_manifest_path.read_bytes())
    # Both files must come from the same capture series.
    if image_path.parent != source_manifest_path.parent:
        raise ValueError("archive_series_mismatch")
    sample = next(
        (row for row in archive["samples"] if row["file"] == image_path.name), None
    )
    if sample is None:
        raise ValueError("image_not_in_archive")
    expected_source = (reference["source_id"], reference.get("stream", "rgb"))
    if tuple(str(sample.get("source", "")).split("/")[:2]) != expected_source:
        raise ValueError("archive_source_mismatch")
    if image_path.stat().st_size > MAX_IMAGE_BYTES:
        raise ValueError("reference_image_too_large")
    content = image_path.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    if digest != sample["sha256"]:
        raise ValueError("archive_hash_mismatch")
    with Image.open(BytesIO(content)) as image:
        if image.size != (reference["width"], reference["height"]):
            raise ValueError("reference_size_mismatch")
        if image.size != (sample["width"], sample["height"]):
            raise ValueError("archive_size_mismatch")
        image.verify()
    return content, {
        "sha256": digest,
        "received_utc": sample.get("received_utc"),
        "archive_source": sample.get("source"),
        "archive_manifest_sha256": hashlib.sha256(
            source_manifest_path.read_bytes()
        ).hexdigest(),
        "frame_metadata": sample.get("frame_metadata", {}),
    }


def _validate_reference(reference):
    if not IDENTIFIER.fullmatch(reference["id"]):
        raise ValueError("reference_id_invalid")
    image_file = Path(reference["image_file"])
    if (
        image_file.name != str(image_file)
        or image_file.stem != reference["id"]
        or image_file.suffix not in (".jpg", ".jpeg", ".png")
    ):
        raise ValueError("reference_filename_invalid")
    if not all(
        isinstance(reference.get(side), int) and 64 <= reference[side] <= 3840
        for side in ("width", "height")
    ):
        raise ValueError("reference_size_invalid")
    fit, check = PLANES[reference["plane_id"]]
    points = reference["points"]
    if not set(points).issubset(fit + check):
        raise ValueError("reference_landmark_invalid")
    for x, y in points.values():
        if not (0 <= x < reference["width"] and 0 <= y < reference["height"]):
            raise ValueError("reference_point_outside_image")
    if not set(reference.get("point_quality", {})).issubset(points):
        raise ValueError("reference_quality_without_point")


def load_references(manifest_path, archive_root):
    root = archive_root.resolve()
    manifest = json.loads(manifest_path.read_bytes())
    if manifest.get("schema_version") != 1 or not IDENTIFIER.fullmatch(
        manifest["template_id"]
    ):
        raise ValueError("reference_manifest_invalid")
    records = manifest.get("references")
    if not isinstance(records, list):
        raise ValueError("reference_manifest_invalid")
    if len(records) > 60:
        raise ValueError("reference_capacity")
    installed = []
    images = {}
    seen = set()
    for reference in records:
        _validate_reference(reference)
        if reference["id"] in seen:
            raise ValueError("duplicate_reference_id")
        seen.add(reference["id"])
        content, metadata = _metadata(reference, root)
        item = {
            key: value
            for key, value in reference.items()
            if key not in ("archive_file", "source_manifest")
        }
        fit, check = PLANES[item["plane_id"]]
        item["coverage"] = {
            "fit": sum(point in item["points"] for point in fit),
            "check": sum(point in item["points"] for point in check),
        }
        item.update(metadata)
        installed.append(item)
        images[item["image_file"]] = content
    return {**manifest, "references": installed}, images


def _normalized(point, reference):
    x, y = reference["points"][point]
    return (x / (reference["width"] - 1), y / (reference["height"] - 1))


def review_references(manifest):
    """Compare complete archive proposals by existing normalized homography code.

    These are pixel-relative diagnostics on manual proposals, not metric training
    or independent acceptance. Incomplete views remain explicit.
    """
    diagnostics = []
    for plane, (fit, check) in PLANES.items():
        candidates = [
            ref
            for ref in manifest["references"]
            if ref["plane_id"] == plane and ref["source_id"] == "xiaomi"
        ]
        if not candidates:
            continue
        base = candidates[0]
        for target in manifest["references"]:
            if target["plane_id"] != plane or target["id"] == base["id"]:
                continue
            common = base["points"].keys() & target["points"].keys()
            row = {
                "reference": base["id"],
                "target": target["id"],
                "common_fit": sum(point in common for point in fit),
                "common_check": sum(point in common for point in check),
                "metric_verified": False,
            }
            if set(fit + check).issubset(common):
                result = fit_planar_calibration(
                    [(_normalized(p, base), _normalized(p, target)) for p in fit],
                    [(_normalized(p, base), _normalized(p, target)) for p in check],
                )
                row.update(
                    diagnostic_reason=result.reason,
                    heldout_median_fraction=result.heldout_median_error,
                    heldout_max_fraction=result.heldout_max_error,
                )
            else:
                row["diagnostic_reason"] = "incomplete_archive_view"
            diagnostics.append(row)
    return {
        "reference_count": len(manifest["references"]),
        "status": "archive_proposals_only",
        "metric_verified": False,
        "diagnostics": diagnostics,
    }


def _annotate(reference, content):
    with Image.open(BytesIO(content)) as original:
        image = original.convert("RGB")
    scale = max(1.0, 960 / image.width)
    image = image.resize((round(image.width * scale), round(image.height * scale)))
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=max(18, round(image.width / 60)))
    fit, _ = PLANES[reference["plane_id"]]
    for landmark, (raw_x, raw_y) in reference["points"].items():
        x, y = raw_x * scale, raw_y * scale
        color = "#36d9ff" if landmark in fit else "#ffc04a"
        radius = max(5, round(image.width / 180))
        draw.ellipse(
            (x - radius, y - radius, x + radius, y + radius),
            outline=color,
            width=3,
        )
        tag = landmark
        if reference.get("point_quality", {}).get(landmark):
            tag += "?"
        left, top, right, bottom = draw.textbbox((0, 0), tag, font=font)
        tag_x = min(x + radius + 3, image.width - (right - left) - 6)
        tag_y = max(0, y - radius - (bottom - top) - 4)
        draw.rectangle(
            (tag_x - 2, tag_y, tag_x + (right - left) + 2, tag_y + bottom + 3),
            fill="black",
        )
        draw.text((tag_x, tag_y), tag, fill=color, font=font)
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def install(manifest_path, archive_root, output, annotated_output=None):
    if (
        output is not None
        and annotated_output is not None
        and output.resolve() == annotated_output.resolve()
    ):
        raise ValueError("reference_output_overlap")
    manifest, images = load_references(manifest_path, archive_root)
    report = review_references(manifest)
    if output is not None:
        for name, content in images.items():
            _atomic_write(output / name, content)
        _atomic_write(
            output / "manifest.json",
            json.dumps(manifest, indent=2, ensure_ascii=False).encode("utf-8"),
        )
    if annotated_output is not None:
        for reference in manifest["references"]:
            _atomic_write(
                annotated_output / (reference["id"] + ".png"),
                _annotate(reference, images[reference["image_file"]]),
            )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--annotated-output", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    output = args.output
    if args.verify_only and (output or args.annotated_output):
        parser.error("--verify-only cannot write output")
    if not args.verify_only and output is None:
        from venom_core.core.module_data_policy import (
            ensure_module_mutation_allowed,
            resolve_module_state_path,
        )

        ensure_module_mutation_allowed(
            module_id="vision", operation_name="room_calibration_reference_import"
        )
        output = resolve_module_state_path(
            module_id="vision", file_name="room-calibration/references"
        )
    report = install(args.manifest, args.archive_root, output, args.annotated_output)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
