"""Offline capture replay keeps diagnostics distinct from qualification."""

import json
import struct
from hashlib import sha256

import cv2
import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient

from venom_module_vision.api import reconstruction as api
from venom_module_vision.capture_reconstruction import (
    Archive,
    BuildSettings,
    SceneColor,
    _export,
    build,
    build_group,
)
from venom_module_vision.map_catalog import MapCatalog
from venom_module_vision.scan_bundle import CaptureManifest
from venom_module_vision.scan_sessions import CreateScan, ScanStore
from venom_module_vision.spatial_map import MapDocument, canonical_json, decode_map

CAPTURE = "capture-" + "a" * 32


def dataset(modes, *, depth=None):
    bodies, items, records = {}, [], []

    def artifact(ident, modality, kind, data):
        bodies[ident] = data
        items.append(
            {
                "artifact_id": ident,
                "modality": modality,
                "path": ident + ".bin",
                "media_type": kind,
                "size_bytes": len(data),
                "sha256": sha256(data).hexdigest(),
            }
        )
        return ident

    for i, mode in enumerate(modes, 1):
        stamp = {
            "ns": str(i * 1000000000),
            "kind": "sample",
            "clock_domain": "clock",
            "uncertainty_ns": "1000",
        }
        rgb = np.full((64, 64, 3), (10, 80, 200), dtype=np.uint8)
        grid = np.ones((64, 64), dtype="<f4") if depth is None else depth
        depth_id = artifact(
            f"depth-{i}", "depth", "application/octet-stream", grid.tobytes()
        )
        rgb_id = artifact(
            f"rgb-{i}", "rgb", "image/jpeg", cv2.imencode(".jpg", rgb)[1].tobytes()
        )

        def image(frame, ident, timestamp):
            return {
                "timestamp": timestamp.copy(),
                "valid": True,
                "width": 64,
                "height": 64,
                "frame_id": frame,
                "artifact_id": ident,
                "calibration": {
                    "frame_id": frame,
                    "fx": 40.0,
                    "fy": 40.0,
                    "cx": 31.5,
                    "cy": 31.5,
                },
            }

        record = {
            "schema_version": 1,
            "sequence": i,
            "tracking_epoch": "other" if mode == "epoch" else "epoch",
            "tracking_frame_id": "tracking",
            "rgb": image("rgb", rgb_id, stamp),
            "depth": image("depth", depth_id, stamp),
        }
        record["depth"].update(
            encoding="float32-le-meters",
            geometry={
                "depth_kind": "axial_z_m",
                "projection_source": "meta_depth_view_projection",
                "tracking_frame_id": "tracking",
                "position_m": [0.0, 0.0, 0.0],
                "orientation_xyzw": [0.0, 0.0, 0.0, 1.0],
                "view_projection_row_major": np.eye(4).ravel().tolist(),
            },
        )
        if mode.startswith("native-tracked"):
            position = [float(i), 0.0, 0.0]
            vp = np.array(
                [[1.25, 0, 0, -1.25 * i], [0, 1.25, 0, 0], [0, 0, -1, 0], [0, 0, -1, 0]]
            )
            if mode == "native-tracked-bad-matrix":
                vp[0, 3] += 1
            if mode == "native-tracked-duplicate":
                position[0] = 1.0
                vp[0, 3] = -1.25
            record["depth"]["timestamp"] = {
                "kind": "unknown",
                "clock_domain": "quest_environment_depth",
            }
            record["depth"]["geometry"].update(
                position_m=position,
                orientation_xyzw=[1, 0, 0, 0],
                sample_association="sdk_texture_view_projection",
                sample_timestamp={
                    "kind": "sample",
                    "ns": str(i * 1000000000),
                    "clock_domain": "unity_realtime",
                },
                view_projection_row_major=vp.ravel().tolist(),
                source_width=64,
                source_height=64,
                sampling_step=1,
            )
            if mode == "native-tracked-epoch":
                record["tracking_epoch"] = "other"
            if mode in ("native-tracked-pca", "native-tracked-pca-mismatch"):
                rgb_stamp = {
                    "kind": "sample",
                    "ns": str(i * 1000000000 + 100000),
                    "clock_domain": "meta_pca_timestamp_utc",
                }
                record["rgb"]["timestamp"] = rgb_stamp
                record["rgb"]["geometry"] = {
                    "projection_source": "meta_passthrough_camera_access",
                    "tracking_frame_id": "tracking",
                    "position_m": position,
                    "orientation_xyzw": [1, 0, 0, 0],
                    "pose_timestamp": rgb_stamp.copy(),
                    "sensor_focal_length": [40, 40],
                    "sensor_principal_point": [32, 32],
                    "sensor_resolution": [64, 64],
                    "lens_position_m": [0, 0, 0],
                    "lens_orientation_xyzw": [0, 0, 0, 1],
                }
                if mode.endswith("mismatch"):
                    record["rgb"]["geometry"]["pose_timestamp"]["ns"] = "1"
        elif mode not in ("native", "invalid"):
            record["geometry"] = {
                "camera_model": "undistorted_pinhole_axial_z",
                "convention": "optical_to_optical_xyzw",
                "rgb_frame_id": "rgb",
                "depth_frame_id": "depth",
                "clock_domain": "clock",
                "depth_to_rgb": {
                    "translation_m": [0.0, 0.0, 0.0],
                    "orientation_xyzw": [0.0, 0.0, 0.0, 1.0],
                },
            }
            record["pose"] = {
                "timestamp": stamp.copy(),
                "valid": True,
                "frame_id": "tracking",
                "optical_frame_id": "rgb",
                "position_m": [float(i), 0.0, 0.0],
                "orientation_xyzw": [0.0, 0.0, 0.0, 1.0],
            }
            if mode == "unaligned-pose":
                record["pose"]["timestamp"]["clock_domain"] = "different"
        else:
            record["depth"]["timestamp"] = {"kind": "unknown", "clock_domain": "clock"}
            if mode == "invalid":
                record["depth"]["geometry"] = None
        records.append(record)
    scene = {
        "schema_version": 1,
        "map_id": "quest-scene",
        "revision": "r1",
        "created_ms": 1000,
        "frame": {
            "id": "tracking",
            "unit": "m",
            "handedness": "right",
            "axes": ["right", "up", "back"],
        },
        "sources": [{"source_id": "quest", "revision": "r1"}],
        "layers": [
            {
                "layer_id": "floor",
                "kind": "polygon",
                "source_id": "quest",
                "source_revision": "r1",
                "frame_id": "tracking",
                "vertices": [[0, 0, 0], [1, 0, 0], [0, 0, 1]],
            }
        ],
    }
    artifact("scene", "scene", "application/json", canonical_json(scene))
    artifact(
        "observations",
        "observations",
        "application/x-ndjson",
        b"\n".join(map(canonical_json, records)),
    )
    manifest = CaptureManifest.model_validate(
        {
            "schema_version": 2,
            "capture_id": CAPTURE,
            "source": "quest-native",
            "started_at": "2027-01-01T10:00:00+00:00",
            "finished_at": "2027-01-01T10:00:05+00:00",
            "statuses": {"trajectory": "unavailable"},
            **(
                {
                    "tracking_epoch": "epoch",
                    "metadata": {"tracking_frame_id": "tracking"},
                }
                if any(mode.startswith("native-tracked") for mode in modes)
                else {}
            ),
            "artifacts": items,
        }
    )
    return manifest, bodies


def replay(modes, **kwargs):
    manifest, bodies = dataset(modes, **kwargs)
    return build(Archive(manifest, bodies.__getitem__), BuildSettings(voxel_m=0.01))


def test_native_geometry_only_cannot_merge_unknown_timestamps():
    summary, artifacts = replay(["native", "native"])
    assert summary["status"] == "pending", summary
    assert summary["observations"] == {"accepted": 1, "rejected": 1}
    assert summary["qualification"]["color"] == "unavailable"
    assert summary["frame"]["basis"] == "optical"
    assert summary["counts"]["triangles"] > 0
    assert summary["counts"]["colored_vertices"] == 0
    assert "color_observed" in artifacts["ply"].split(b"end_header")[0].decode()


def test_tracked_replay_exports_and_held_epochs_are_separate():
    summary, artifacts = replay(["native", "tracked", "tracked", "epoch"])
    assert summary["status"] == "pending", summary
    assert summary["observations"] == {"accepted": 2, "rejected": 2}
    assert summary["qualification"]["navigation"] is False
    assert summary["qualification"]["shared_space"] == "unqualified"
    assert summary["counts"]["colored_vertices"] > 0
    assert summary["counts"]["triangles"] > 0
    assert [row["sequence"] for row in summary["accepted_observations"]] == [2, 3]
    document = decode_map(artifacts["map"])
    assert document.status == "pending"
    assert document.digest() == summary["map_ref"]["sha256"]
    glb = artifacts["glb"]
    assert struct.unpack_from("<4sII", glb) == (b"glTF", 2, len(glb))
    size, chunk = struct.unpack_from("<I4s", glb, 12)
    assert chunk == b"JSON"
    assert json.loads(glb[20 : 20 + size])["meshes"][0]["primitives"][0]["mode"] == 4
    assert replay(["native", "tracked", "tracked", "epoch"]) == (summary, artifacts)


def test_native_tracked_fusion_requires_exact_projection_frame_and_distinct_samples():
    result, artifacts = replay(
        [
            "native-tracked",
            "native-tracked-duplicate",
            "native-tracked",
            "native-tracked-bad-matrix",
            "native-tracked-epoch",
        ]
    )
    assert result["frame"]["basis"] == "tracked", result
    assert result["observations"] == {"accepted": 2, "rejected": 3}
    assert [row["sequence"] for row in result["accepted_observations"]] == [1, 3]
    assert result["counts"]["colored_vertices"] == 0
    assert result["qualification"]["navigation"] is False
    assert "depth_exposure_timestamp_unavailable" in result["qualification"]["reasons"]
    assert {row["reason"] for row in result["rejected_observations"]} == {
        "duplicate_depth_sample",
        "independent_frame_not_fused",
        "capture_tracking_epoch_mismatch",
    }
    doc = decode_map(artifacts["map"])
    assert doc.frame.axes == ["right", "up", "back"]
    points = np.asarray(doc.layers[0].vertices)
    assert np.allclose(points[:, 2], -1)
    assert points[:, 0].max() > 3


def test_independent_pca_geometry_has_color_without_claiming_synchronization():
    result, _ = replay(["native-tracked-pca", "native-tracked-pca"])
    assert result["observations"]["accepted"] == 2, result
    assert result["counts"]["colored_vertices"] > 0
    assert result["color_method"] == "independent_pose_visible_rgb_vertex_average"
    assert result["qualification"]["color"] == "pending"
    assert (
        "independent_rgb_pose_static_scene_required"
        in result["qualification"]["reasons"]
    )
    assert "static_scene_unverified" in result["qualification"]["reasons"]
    rejected, _ = replay(["native-tracked-pca-mismatch"])
    assert rejected["counts"]["colored_vertices"] == 0
    assert "rgb_tracking_pose_unavailable" in rejected["qualification"]["reasons"]


def test_pose_clock_mismatch_and_unavailable_calibration():
    result, _ = replay(["unaligned-pose", "unaligned-pose"])
    assert result["frame"]["basis"] == "optical"
    assert result["qualification"]["color"] == "pending"
    assert result["observations"]["accepted"] == 1
    assert "clock_unverified" in result["qualification"]["reasons"]
    result, artifacts = replay(["invalid"])
    assert result["status"] == "unavailable"
    assert set(artifacts) == {"report"}


def test_mesh_does_not_bridge_discontinuity():
    depth = np.ones((64, 64), dtype="<f4")
    depth[:, 32:] = 3
    depth[:, 20:24] = np.nan
    result, artifacts = replay(["native"], depth=depth)
    assert result["counts"]["triangles"] > 0
    layer = decode_map(artifacts["map"]).layers[0]
    triangles = np.asarray(layer.vertices)[np.asarray(layer.triangles)]
    assert (np.ptp(triangles[:, :, 2], axis=1) < 0.1).all()


def test_capture_artifact_digest_mismatch():
    manifest, bodies = dataset(["native"])
    bodies["depth-1"] = b"x" * len(bodies["depth-1"])
    result, _ = build(Archive(manifest, bodies.__getitem__), BuildSettings())
    assert result["status"] == "unavailable"
    assert "capture_artifact_digest_mismatch" in result["qualification"]["reasons"]


def test_api_build_preview_download_and_corruption(tmp_path, monkeypatch):
    manifest, bodies = dataset(["tracked"])
    store = ScanStore(tmp_path / "scans.sqlite3")
    scan_id = "scan"
    store.create(
        CreateScan(
            session_id=scan_id,
            label="Room",
            sources=["quest"],
            scan_profile="quest_comprehensive",
            building_id="home",
            level_id="first",
            room_id="salon",
        )
    )
    token = store.issue_token(scan_id, "quest").token
    raw_manifest = manifest.model_dump_json().encode()
    store.begin_bundle(scan_id, raw_manifest, token)
    for ident, data in bodies.items():
        store.upload_bundle_chunk(
            scan_id, CAPTURE, ident, 0, sha256(data).hexdigest(), data, token
        )
    store.commit_bundle(scan_id, CAPTURE, token)
    result_path = tmp_path / "reconstruction"
    monkeypatch.setattr(api, "_root", lambda: result_path)
    monkeypatch.setattr(api, "_store", lambda: store)
    monkeypatch.setattr(api, "_allow_mutation", lambda action: None)
    monkeypatch.setattr(api, "_operator_only", lambda request, response: None)
    app = FastAPI()
    app.include_router(api.router)
    client = TestClient(app)
    path = "/reconstruction/captures/" + CAPTURE
    assert client.get(path).json()["status"] == "not_built"
    response = client.post(path + "/build", json={"voxel_m": 0.01})
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["capture_sha256"] == sha256(raw_manifest).hexdigest()
    assert client.get(path).json() == result
    assert client.post(path + "/build", json={"voxel_m": 0.01}).json() == result
    output = path + "/results/" + result["result_id"]
    preview = client.get(output + "/preview").json()
    assert preview["sha256"] == result["map_ref"]["sha256"]
    target_data = json.loads(bodies["scene"])
    target_data["status"] = "validated"
    target_data["layers"][0]["status"] = "validated"
    catalog = MapCatalog(tmp_path / "maps")
    target = catalog.import_map(
        MapDocument.model_validate_json(canonical_json(target_data))
    )
    monkeypatch.setattr(api, "_catalog", lambda: catalog)

    def controls(points, prefix):
        return [
            {
                "point_id": prefix + str(i),
                "source_xyz": p,
                "target_xyz": p,
                "measurement_sha256": "a" * 64,
            }
            for i, p in enumerate(points)
        ]

    registration = {
        "version": 1,
        "source": result["map_ref"]
        | {
            "frame_id": preview["document"]["frame"]["id"],
            "unit": "m",
            "metric_verified": False,
        },
        "target": {
            "map_id": target.document.map_id,
            "revision": target.document.revision,
            "sha256": target.sha256,
            "frame_id": target.document.frame.id,
            "unit": "m",
            "metric_verified": True,
        },
        "fit": controls([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], "f"),
        "check": controls([[1, 1, 1], [2, 1, 1], [1, 2, 1], [1, 1, 2]], "c"),
        "max_fit_error_m": 0.05,
        "max_check_error_m": 0.05,
    }
    registration_path = output + "/registration/preview"
    fitted = client.post(registration_path, json=registration)
    assert fitted.status_code == 200 and fitted.json()["status"] == "pending", (
        fitted.text
    )
    registration["source"]["metric_verified"] = True
    assert client.post(registration_path, json=registration).status_code == 422
    registration["source"]["metric_verified"] = False
    registration["source"]["sha256"] = "b" * 64
    assert client.post(registration_path, json=registration).status_code == 422
    assert len(catalog.summaries()) == 1
    assert client.get(output + "/artifacts/ply").content.startswith(b"ply\n")
    assert client.get(output + "/artifacts/scene").status_code == 404
    (result_path / CAPTURE / result["result_id"] / "ply").write_bytes(b"corrupt")
    assert client.get(output + "/artifacts/ply").status_code == 503
    assert client.post(path + "/build", json={"voxel_m": 0.01}).status_code == 503


def test_group_fuses_separate_native_frames_via_verified_scene_alignment():
    source_manifest, source_bodies = dataset(["native-tracked-pca"] * 2)
    target_manifest, target_bodies = dataset(["native-tracked-pca"] * 2)
    target_id = "capture-" + "b" * 32
    target_manifest = target_manifest.model_copy(update={"capture_id": target_id})
    archives = {
        CAPTURE: Archive(source_manifest, source_bodies.__getitem__),
        target_id: Archive(target_manifest, target_bodies.__getitem__),
    }
    source, target = archives[CAPTURE], archives[target_id]
    alignment = {
        "source_capture_id": CAPTURE,
        "source_manifest_sha256": source.digest,
        "target_capture_id": target_id,
        "target_manifest_sha256": target.digest,
        # Native reference→new frame; reconstruction must invert this transform.
        "yaw_deg": 0.0,
        "translation_m": [4.0, 0.0, 0.0],
    }
    group = {
        "group_id": "c" * 64,
        "alignment": "scene_relocalized",
        "anchor_capture_id": CAPTURE,
        "captures": [
            {
                "capture_id": CAPTURE,
                "manifest_sha256": source.digest,
                "scene_alignment": None,
            },
            {
                "capture_id": target_id,
                "manifest_sha256": target.digest,
                "scene_alignment": alignment,
            },
        ],
    }
    summary, artifacts = build_group(
        "operation", group, archives.__getitem__, BuildSettings(max_frames=2)
    )
    assert summary["captures"] == {"accepted": 2, "rejected": 0}
    assert summary["observations"]["accepted"] == 2
    assert [
        row["observations"]["accepted"] for row in summary["accepted_captures"]
    ] == [1, 1]
    assert summary["qualification"]["navigation"] is False
    assert summary["counts"]["colored_vertices"] > 0
    assert summary["accepted_captures"][1]["translation_m"] == [-4.0, 0.0, 0.0]
    points = np.asarray(decode_map(artifacts["map"]).layers[0].vertices)
    assert points[:, 0].min() < -3 and points[:, 0].max() > 1

    alignment["source_manifest_sha256"] = "0" * 64
    archives = {
        CAPTURE: Archive(source_manifest, source_bodies.__getitem__),
        target_id: Archive(target_manifest, target_bodies.__getitem__),
    }
    summary, _ = build_group("operation", group, archives.__getitem__, BuildSettings())
    assert summary["captures"] == {"accepted": 1, "rejected": 1}
    assert (
        summary["rejected_captures"][0]["reason"]
        == "scene_alignment_reference_unverified"
    )


def test_group_api_build_preview_stale_and_historical_artifacts(tmp_path, monkeypatch):
    manifest, bodies = dataset(["native-tracked-pca"])
    archive = Archive(manifest, bodies.__getitem__)
    group = {
        "group_id": "d" * 64,
        "alignment": "local_only",
        "anchor_capture_id": CAPTURE,
        "captures": [
            {
                "capture_id": CAPTURE,
                "manifest_sha256": archive.digest,
                "scene_alignment": None,
            }
        ],
    }
    store = ScanStore(tmp_path / "scans.sqlite3")
    store.create(
        CreateScan(
            session_id="operation",
            label="Room",
            sources=["quest"],
            scan_profile="quest_comprehensive",
            building_id="home",
            level_id="first",
            room_id="salon",
        )
    )
    monkeypatch.setattr(api, "_group", lambda *_: group)
    monkeypatch.setattr(
        api, "_bundle", lambda *_: Archive(manifest, bodies.__getitem__)
    )
    monkeypatch.setattr(api, "_root", lambda: tmp_path / "reconstructions")
    monkeypatch.setattr(api, "_store", lambda: store)
    monkeypatch.setattr(api, "_allow_mutation", lambda action: None)
    monkeypatch.setattr(api, "_operator_only", lambda request, response: None)
    app = FastAPI()
    app.include_router(api.router)
    client = TestClient(app)
    path = "/reconstruction/operations/operation/groups/" + group["group_id"]
    assert client.get(path).json()["status"] == "not_built"
    response = client.post(path + "/build", json={})
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["status"] == "pending"
    assert client.get(path).json()["stale"] is False
    output = path + "/results/" + result["result_id"]
    assert (
        client.get(output + "/preview").json()["sha256"] == result["map_ref"]["sha256"]
    )
    assert client.get(output + "/artifacts/glb").content[:4] == b"glTF"
    group["coverage"] = {"samples": 2}
    assert client.get(path).json()["stale"] is True
    assert client.get(output + "/artifacts/glb").content[:4] == b"glTF"


def test_scene_export_preserves_unique_long_layer_identifiers():
    _, bodies = dataset(["native"])
    scene_data = json.loads(bodies["scene"])
    template = scene_data["layers"][0]
    first = "a" * 127 + "b"
    second = "a" * 127 + "c"
    collision = "hash-" + sha256(first.encode()).hexdigest()
    scene_data["layers"] = [
        dict(template, layer_id=ident) for ident in (first, second, collision, "floor")
    ]
    scene = SceneColor(decode_map(canonical_json(scene_data)))
    arrays = (np.empty((0, 3)), np.empty((0, 3)), [], np.empty((0, 3)))
    report = {"room": {}, "algorithm": "test", "frame": {}}
    _, artifacts = _export(report, arrays, ["right", "up", "back"], "d" * 64, {}, scene)
    layers = decode_map(artifacts["map"]).layers
    assert len(layers) == 4
    assert len({layer.layer_id for layer in layers}) == 4
    assert all(len(layer.layer_id) <= 128 for layer in layers)
    assert layers[-1].layer_id == "scene-floor"


def test_scene_texture_retains_rgb_optical_depth_for_both_support_paths():
    manifest, bodies = dataset(["native-tracked-pca"])
    archive = Archive(manifest, bodies.__getitem__)
    item = archive.observation(next(iter(archive.records())))
    scene_data = json.loads(bodies["scene"])
    layer = scene_data["layers"][0]
    layer.update(
        kind="mesh",
        vertices=[
            [0.8, 0.2, -1.0],
            [1.2, 0.2, -1.03],
            [1.0, -0.2, -1.04],
            [-0.5, 1, -1.05],
            [2.5, 1, -1.05],
            [1, -1.5, -1.05],
        ],
        triangles=[[0, 1, 2], [3, 4, 5]],
    )
    doc = decode_map(canonical_json(scene_data))
    for support in (1, 2):
        scene = SceneColor(doc)
        if support == 2:
            scene.observe(item, np.eye(3), np.zeros(3))
        else:
            scene.observe_visibility(item, "tracking", np.eye(3), np.zeros(3))
        assert scene.face_support[0] == support
        np.testing.assert_allclose(scene.face_depth_m[0], [1, 1.03, 1.04], atol=1e-6)
        assert scene.face_frame_ids[0] >= 0
