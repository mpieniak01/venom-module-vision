import hashlib
import json

import pytest
from PIL import Image

from scripts.room_calibration_references import install, load_references


def _reference(tmp_path):
    archive = tmp_path / "archive"
    archive.mkdir()
    original = archive / "frame.png"
    Image.new("RGB", (64, 64), "white").save(original)
    (archive / "manifest.json").write_text(
        json.dumps(
            {
                "samples": [
                    {
                        "file": "frame.png",
                        "source": "xiaomi/rgb",
                        "width": 64,
                        "height": 64,
                        "sha256": hashlib.sha256(original.read_bytes()).hexdigest(),
                    }
                ]
            }
        )
    )
    manifest = tmp_path / "source.json"
    reference = {
        "id": "xiaomi-floor",
        "source_id": "xiaomi",
        "plane_id": "floor",
        "width": 64,
        "height": 64,
        "archive_file": "frame.png",
        "source_manifest": "manifest.json",
        "image_file": "xiaomi-floor.png",
        "points": {"A": [1, 2]},
    }
    source = {
        "schema_version": 1,
        "template_id": "salon-natural-v1",
        "references": [reference],
    }
    manifest.write_text(json.dumps(source))
    return archive, manifest, original, source


def test_import_verifies_source_and_preserves_original_image(tmp_path):
    archive, manifest, original, _ = _reference(tmp_path)
    output = tmp_path / "output"
    report = install(manifest, archive, output)
    installed = json.loads((output / "manifest.json").read_text())
    reference = installed["references"][0]
    assert (output / "xiaomi-floor.png").read_bytes() == original.read_bytes()
    assert reference["coverage"] == {"fit": 1, "check": 0}
    assert "archive_file" not in reference
    assert "source_manifest" not in reference
    assert not report["metric_verified"]


def test_import_rejects_modified_archive(tmp_path):
    archive, manifest, original, _ = _reference(tmp_path)
    original.write_bytes(original.read_bytes() + b"modified")
    with pytest.raises(ValueError, match="archive_hash_mismatch"):
        load_references(manifest, archive)


def test_import_rejects_path_outside_archive(tmp_path):
    archive, manifest, original, source = _reference(tmp_path)
    (tmp_path / "outside.png").write_bytes(original.read_bytes())
    source["references"][0]["archive_file"] = "../outside.png"
    manifest.write_text(json.dumps(source))
    with pytest.raises(ValueError, match="archive_path_invalid"):
        load_references(manifest, archive)


def test_import_rejects_mislabeled_source(tmp_path):
    archive, manifest, _, source = _reference(tmp_path)
    source["references"][0]["source_id"] = "rider"
    manifest.write_text(json.dumps(source))
    with pytest.raises(ValueError, match="archive_source_mismatch"):
        load_references(manifest, archive)


def test_import_rejects_excess_references_before_replacing_manifest(tmp_path):
    archive, manifest, _, source = _reference(tmp_path)
    output = tmp_path / "output"
    install(manifest, archive, output)
    before = {path.name: path.read_bytes() for path in output.iterdir()}
    source["references"] *= 61
    manifest.write_text(json.dumps(source))
    with pytest.raises(ValueError, match="reference_capacity"):
        install(manifest, archive, output)
    assert {path.name: path.read_bytes() for path in output.iterdir()} == before


def test_import_rejects_overlapping_output_directories(tmp_path):
    archive, manifest, _, _ = _reference(tmp_path)
    output = tmp_path / "output"
    with pytest.raises(ValueError, match="reference_output_overlap"):
        install(manifest, archive, output, output / ".." / "output")
    assert not output.exists()


def test_import_rejects_invalid_reference_collection(tmp_path):
    archive, manifest, _, source = _reference(tmp_path)
    source["references"] = {}
    manifest.write_text(json.dumps(source))
    with pytest.raises(ValueError, match="reference_manifest_invalid"):
        load_references(manifest, archive)
