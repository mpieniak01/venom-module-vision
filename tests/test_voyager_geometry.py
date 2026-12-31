import json
from hashlib import sha256
from math import sqrt
from pathlib import Path

import pytest
from test_spatial_observation import fixture, map_data

from venom_module_vision.map_catalog import MapCatalog
from venom_module_vision.sources import Pose
from venom_module_vision.spatial_map import MapDocument
from venom_module_vision.spatial_observation import observe
from venom_module_vision.voyager_geometry import (
    ExportRequest,
    Sample,
    export,
    main,
    z_up_map,
)


def setup_export(tmp_path, tracking="tracked", position=True):
    data = map_data()
    data["frame"]["axes"] = ["right", "up", "back"]
    document = MapDocument.model_validate(data)
    pose = Pose(
        frame="room",
        orientation=[0, 0, 0, 1],
        position_m=[1, 2, 3] if position else None,
    )
    packet, mask, binding, doc, projection = fixture(document=document, pose=pose)
    obs = observe(packet, mask, binding, doc, projection).observation
    catalog = MapCatalog(tmp_path / "catalog")
    ref = catalog.import_map(doc).reference()
    sample = Sample(
        case_id="sample",
        observation=obs,
        projection=projection,
        calibration=packet.calibration,
        tracking=tracking,
        capture_clock_id="device",
        pose_clock_id="device",
        elapsed_ms=1,
    )
    return ExportRequest(map=ref, sample=sample), catalog


def test_study_bundle(tmp_path):
    request, catalog = setup_export(tmp_path)
    output = tmp_path / "bundle"
    path = tmp_path / "request.json"
    path.write_text(request.model_dump_json())
    args = [str(path), "--catalog", str(tmp_path / "catalog"), "--output", str(output)]
    assert main(args) == 0
    assert main(args) == 2
    raw = (output / "map.json").read_bytes()
    target = MapDocument.model_validate_json(raw)
    assert raw == target.encoded()
    assert target.frame.axes == ["right", "forward", "up"]
    assert target.layers[0].vertices[0] == [-0.5, -0.5, -0.5]
    assert target.layers[0].triangles[0] == [0, 1, 2]
    assert target.layers[1].vertices[0] == [-0.5, -1, -0.5]
    assert target.layers[2].vertices[0] == [0, -1, 0]
    assert z_up_map(target) == target
    meta = json.loads((output / "provenance.json").read_bytes())
    assert meta["pose"]["position_m"] == [1, -3, 2]
    assert meta["pose"]["orientation"] == pytest.approx([sqrt(0.5), 0, 0, sqrt(0.5)])
    row = json.loads((output / "prediction.jsonl").read_bytes())
    assert row["map_sha256"] == sha256(raw).hexdigest() != request.map.sha256
    assert (
        row["calibration_sha256"]
        == sha256((output / "calibration.json").read_bytes()).hexdigest()
    )
    assert row["status"] == "qualified"
    region = request.sample.observation.region
    x, y, z = region.median_m
    assert row["position_m"] == [x, -z, y]
    assert row["position_error_bound_m"] == region.position_error_bound_m
    assert catalog.active() is None


@pytest.mark.parametrize(
    "tracking,position,clock",
    [
        ("lost", True, "device"),
        ("tracked", False, "device"),
        ("tracked", True, "other"),
    ],
)
def test_unavailable(tmp_path, tracking, position, clock):
    req, catalog = setup_export(tmp_path, tracking, position)
    req = req.model_copy(
        update={"sample": req.sample.model_copy(update={"pose_clock_id": clock})}
    )
    export(req, catalog, tmp_path / "out")
    row = json.loads((tmp_path / "out/prediction.jsonl").read_bytes())
    assert row["position_error_bound_m"] is row["position_m"] is None
    assert row["status"] == "unavailable"


def test_stale_and_reflected(tmp_path):
    req, catalog = setup_export(tmp_path)
    output = tmp_path / "export"
    with pytest.raises(ValueError, match="digest_mismatch"):
        export(
            req.model_copy(
                update={"map": req.map.model_copy(update={"sha256": "0" * 64})}
            ),
            catalog,
            output,
        )
    obs = req.sample.observation.model_copy(update={"map_revision": "older"})
    with pytest.raises(ValueError, match="binding_mismatch"):
        export(
            req.model_copy(
                update={"sample": req.sample.model_copy(update={"observation": obs})}
            ),
            catalog,
            output,
        )
    data = map_data()
    data["frame"]["axes"] = ["right", "up", "forward"]
    with pytest.raises(ValueError, match="metric_spatial"):
        z_up_map(MapDocument.model_validate(data))
    assert not output.exists()


def test_pending_geometry_only_keeps_status(tmp_path):
    data = map_data()
    data["status"] = "pending"
    data["frame"]["axes"] = ["right", "up", "back"]
    catalog = MapCatalog(tmp_path / "catalog")
    record = catalog.import_map(MapDocument.model_validate(data))
    output = tmp_path / "bundle"
    export(ExportRequest(map=record.reference()), catalog, output)
    view = MapDocument.model_validate_json((output / "map.json").read_bytes())
    assert view.status == "pending"
    assert not (output / "prediction.jsonl").exists()
    assert catalog.get(record.document.map_id, record.document.revision) == record
    assert catalog.active() is None


def test_failed_export_rolls_back_and_allows_retry(tmp_path, monkeypatch):
    request, catalog = setup_export(tmp_path)
    output = tmp_path / "bundle"
    original_open = Path.open

    def fail_provenance(path, mode="r", *args, **kwargs):
        if path == output / "provenance.json" and mode == "xb":
            assert (output / "map.json").exists()
            raise OSError("disk full")
        return original_open(path, mode, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", fail_provenance)
        with pytest.raises(OSError, match="disk full"):
            export(request, catalog, output)
    assert not output.exists()
    export(request, catalog, output)
    assert (output / "provenance.json").is_file()
