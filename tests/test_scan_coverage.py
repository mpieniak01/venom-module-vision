"""Operation coverage uses committed observations and verified scene transforms."""

from concurrent.futures import ThreadPoolExecutor, TimeoutError
from hashlib import sha256
from math import cos, radians, sin
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from venom_module_vision.api import reconstruction, scan_coverage, spaces
from venom_module_vision.map_catalog import MapCatalog, MapRef
from venom_module_vision.scan_bundle import BundleView, CaptureManifest
from venom_module_vision.scan_coverage import operation_coverage
from venom_module_vision.scan_relocalization import ScenePolygon, unique_fit
from venom_module_vision.scan_sessions import CreateScan, ScanError, ScanStore
from venom_module_vision.shared_space import RegistrationSubmission, SharedSpaceCatalog
from venom_module_vision.spatial_map import canonical_json


def identifier(index):
    return f"capture-{index:032x}"


def polygons(square=False):
    points = [[-2, 0, -1], [1, 0, -1], [1.5, 0, 1.5], [-2, 0, 2]]
    if square:
        points = [[-1, 0, -1], [1, 0, -1], [1, 0, 1], [-1, 0, 1]]
    floor = np.array(points, dtype=float)
    walls = [
        np.array([a, b, b + [0, 2, 0], a + [0, 2, 0]])
        for a, b in zip(floor, np.roll(floor, -1, axis=0), strict=True)
    ]
    return [
        ScenePolygon("floor", "", floor),
        *(ScenePolygon("wallface", "", wall) for wall in walls),
    ]


class Store:
    def __init__(self):
        self.views = {}
        self.data = {}

    def attempts(self, operation):
        assert operation == "operation"
        return [
            SimpleNamespace(
                session_id=view.session_id,
                capture_id=view.capture_id,
                transfer_status="committed",
                started_at=view.manifest.started_at,
                manifest_sha256=view.manifest_sha256,
            )
            for view in self.views.values()
        ]

    def read_bundle(self, capture):
        return self.views[capture]

    def read_bundle_artifact(self, capture, artifact):
        return self.data[capture][artifact]

    def add(
        self,
        index,
        *,
        scene=None,
        yaw=0,
        position=(0, 1.5, 0),
        continuation=None,
        frame_id="quest_tracking_head",
        trajectories=False,
    ):
        capture = identifier(index)
        frame = "local-" + capture[8:]
        items = []
        bodies = {}

        def artifact(ident, modality, type_, data):
            items.append(
                {
                    "artifact_id": ident,
                    "modality": modality,
                    "path": ident + ".bin",
                    "media_type": type_,
                    "size_bytes": len(data),
                    "sha256": sha256(data).hexdigest(),
                }
            )
            bodies[ident] = data

        stamp = {"ns": "1000000000", "kind": "sample", "clock_domain": "clock"}
        pose = {
            "timestamp": stamp,
            "valid": True,
            "frame_id": frame_id,
            "position_m": list(position),
            "orientation_xyzw": [0, -sin(radians(yaw / 2)), 0, cos(radians(yaw / 2))],
        }
        sample = {
            "schema_version": 1,
            "sequence": 1,
            "tracking_epoch": str(index),
            "tracking_frame_id": frame,
            "pose": pose,
            "rgb": {"valid": True, "artifact_id": "rgb-1"},
            "depth": {"valid": True, "artifact_id": "depth-1"},
        }
        artifact("rgb-1", "rgb", "image/jpeg", b"verified-rgb")
        artifact("depth-1", "depth", "application/octet-stream", b"verified-depth")
        artifact(
            "observations",
            "observations",
            "application/x-ndjson",
            b"\n".join(
                map(
                    canonical_json,
                    [
                        sample,
                        {**sample, "sequence": 2},
                        {**sample, "sequence": 3, "tracking_epoch": "other"},
                    ],
                )
            ),
        )
        if trajectories:
            artifact(
                "trajectory",
                "trajectory",
                "application/x-ndjson",
                b"\n".join(canonical_json({**sample, "sequence": n}) for n in range(5)),
            )
        scene = scene or polygons()
        artifact(
            "scene",
            "scene",
            "application/json",
            canonical_json(
                {
                    "schema_version": 1,
                    "map_id": "quest-scene",
                    "revision": "r1",
                    "created_ms": 1000,
                    "frame": {
                        "id": frame,
                        "unit": "m",
                        "handedness": "right",
                        "axes": ["right", "up", "back"],
                    },
                    "sources": [{"source_id": "quest", "revision": "r1"}],
                    "layers": [
                        {
                            "layer_id": f"geometry-{n}",
                            "kind": "polygon",
                            "semantic": polygon.semantic,
                            "source_id": "quest",
                            "source_revision": "r1",
                            "frame_id": frame,
                            "vertices": polygon.points.tolist(),
                        }
                        for n, polygon in enumerate(scene)
                    ],
                }
            ),
        )
        manifest = CaptureManifest.model_validate(
            {
                "schema_version": 2,
                "capture_id": capture,
                "source": "quest-native",
                "started_at": f"2027-01-02T10:{index:02d}:00+00:00",
                "finished_at": f"2027-01-02T10:{index:02d}:05+00:00",
                "artifacts": items,
                "tracking_epoch": str(index),
                "metadata": dict(
                    tracking_frame_id=frame,
                    axes="right_up_back",
                    unit="m",
                    coverage={"pose_frame_id": frame_id},
                    **({"continuation": continuation} if continuation else {}),
                ),
            }
        )
        view = BundleView(
            session_id=f"session-{index}",
            attempt_id=f"attempt-{index}",
            capture_id=capture,
            status="committed",
            manifest_sha256=sha256(
                canonical_json(manifest.model_dump(mode="json"))
            ).hexdigest(),
            manifest=manifest,
            artifacts=[
                dict(**item, verified=True, received_bytes=item["size_bytes"])
                for item in items
            ],
        )
        self.views[capture] = view
        self.data[capture] = bodies


def continuation(index, *, previous=1, reference=1, yaw=90, native=True):
    return {
        "schema_version": 1,
        "root_capture_id": identifier(1),
        "previous_capture_id": identifier(previous),
        "reference_capture_id": identifier(reference),
        "segment_index": index - 1,
        "alignment_status": "qualified",
        "alignment": {
            "method": "unique_semantic_polygon_fit",
            "source_capture_id": identifier(reference),
            "target_capture_id": identifier(index),
            "source_tracking_frame_id": "local-" + identifier(reference)[8:],
            "target_tracking_frame_id": "local-" + identifier(index)[8:],
            "axes": "right_up_back",
            "yaw_deg": yaw,
            "translation_m": [2, 0, 3],
            "matched_polygons": 5,
            "max_error_m": 0,
            "rms_error_m": 0,
            "legacy_native_unity_agreement": native,
        },
    }


def rotated():
    rotation = np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]])
    return [
        ScenePolygon(item.semantic, "", item.points @ rotation.T + [2, 0, 3])
        for item in polygons()
    ]


def test_distinct_epochs_never_merge_without_verified_alignment():
    store = Store()
    store.add(1)
    store.add(2, yaw=120, scene=rotated(), position=(2, 1.5, 3))
    report = operation_coverage(store, "operation", [])
    assert len(report["groups"]) == 2
    assert all(group["coverage"]["samples"] == 1 for group in report["groups"])


@pytest.mark.parametrize("legacy", [False, True])
def test_exact_native_scene_relocalization_combines_directions(legacy):
    store = Store()
    store.add(
        1,
        frame_id="quest_tracking_eye_center" if legacy else "quest_tracking_head",
        trajectories=legacy,
    )
    store.add(
        2, scene=rotated(), yaw=120, position=(2, 1.5, 3), continuation=continuation(2)
    )
    report = operation_coverage(store, "operation", [])
    assert len(report["groups"]) == 1
    group = report["groups"][0]
    assert group["alignment"] == "scene_relocalized"
    assert group["geometry_qualification"] == "unverified"
    assert group["coverage"]["samples"] == 2
    assert group["coverage"]["paired_bins"] == 2
    assert [
        sector["yaw_index"]
        for band in group["coverage"]["bands"]
        for sector in band["sectors"]
        if sector["paired_count"]
    ] == [0, 1]
    evidence = group["captures"][1]["scene_alignment"]
    assert evidence["max_error_m"] < 1e-8
    assert (
        evidence["source_manifest_sha256"] == store.views[identifier(1)].manifest_sha256
    )


def test_claimed_alignment_without_native_check_or_consistent_fit_is_rejected():
    store = Store()
    store.add(1, frame_id="quest_tracking_eye_center", trajectories=True)
    store.add(
        2,
        scene=rotated(),
        yaw=120,
        position=(2, 1.5, 3),
        continuation=continuation(2, native=False),
    )
    store.add(
        3,
        scene=rotated(),
        yaw=120,
        position=(2, 1.5, 3),
        continuation=continuation(3, previous=2, yaw=45),
    )
    report = operation_coverage(store, "operation", [])
    assert len(report["groups"]) == 3
    assert all(
        group["captures"][0]["reason"] == "scene_relocalization_unverified"
        for group in report["groups"][1:]
    )


def test_symmetric_geometry_cannot_disambiguate_relocalization():
    assert unique_fit(polygons(square=True), polygons(square=True)) is None


def test_measured_horizontal_registration_can_include_exact_reference_capture():
    store = Store()
    store.add(1)
    store.add(2, yaw=30)
    reference = MapRef(map_id="reference", revision="r1", sha256="a" * 64)
    source = MapRef(map_id="source", revision="r1", sha256="b" * 64)
    for index, ref in ((1, reference), (2, source)):
        store.views[identifier(index)] = store.views[identifier(index)].model_copy(
            update={"map": ref}
        )

    def basis(ref, index):
        return SimpleNamespace(
            **ref.model_dump(), frame_id="local-" + identifier(index)[8:]
        )

    registration = SimpleNamespace(
        sha256="c" * 64,
        record=SimpleNamespace(
            status="registered",
            source_basis="right_up_back",
            submission=SimpleNamespace(
                origin="measured",
                qualification=SimpleNamespace(
                    minimum_xy_m=(-1, -1), maximum_xy_m=(1, 1)
                ),
            ),
            result=SimpleNamespace(
                status="validated",
                method="se2",
                scale=1,
                rotation=((1, 0), (0, 1)),
                translation_m=(0, 0),
                source=basis(source, 2),
                target=basis(reference, 1),
            ),
        ),
    )
    report = operation_coverage(store, "operation", [registration])
    assert len(report["groups"]) == 1
    group = report["groups"][0]
    assert group["alignment"] == "registered"
    assert group["coverage"]["paired_bins"] == 2
    assert group["target_map"] == reference.model_dump()
    assert group["captures"][1]["registration_sha256"] == registration.sha256


def test_receipt_digest_mismatch_fails():
    store = Store()
    store.add(1)
    attempt = store.attempts("operation")[0]
    attempt.manifest_sha256 = "f" * 64
    store.attempts = lambda _: [attempt]
    with pytest.raises(ScanError, match="scan_conflict"):
        operation_coverage(store, "operation", [])


def test_real_coverage_endpoint_identifies_reconstruction_group(tmp_path, monkeypatch):
    store = Store()
    store.add(1)
    store.add(
        2, scene=rotated(), yaw=120, position=(2, 1.5, 3), continuation=continuation(2)
    )
    app = FastAPI()
    for api in (scan_coverage, reconstruction):
        monkeypatch.setattr(api, "_store", lambda: store)
        monkeypatch.setattr(api, "_catalog", lambda: MapCatalog(tmp_path / "maps"))
        monkeypatch.setattr(api, "_operator_only", lambda *_: None)
        app.include_router(api.router)
    monkeypatch.setattr(spaces, "_store", lambda: SimpleNamespace(registrations=list))
    # Coverage imports the catalogue factory directly, while reconstruction resolves it on demand.
    monkeypatch.setattr(scan_coverage, "_spaces", spaces._store)
    monkeypatch.setattr(reconstruction, "_root", lambda: tmp_path)
    client = TestClient(app)
    response = client.get("/scans/operation/coverage")
    assert response.status_code == 200, response.text
    group = response.json()["groups"][0]
    assert group["alignment"] == "scene_relocalized"
    path = "/reconstruction/operations/operation/groups/" + group["group_id"]
    response = client.get(path)
    assert response.status_code == 200, response.text
    assert response.json() == {
        "operation_id": "operation",
        "group_id": group["group_id"],
        "status": "not_built",
    }


def test_concurrent_coverage_reads_wait_for_available_slot(monkeypatch, tmp_path):
    first_entered, second_requested, release_first = Event(), Event(), Event()

    def authorize(request, _response):
        if request.url.path.endswith("/second/coverage"):
            second_requested.set()

    def read(_store, operation_id, _registrations, _catalog):
        if operation_id == "first":
            first_entered.set()
            assert release_first.wait(3)
        return {"operation_id": operation_id}

    app = FastAPI()
    app.include_router(scan_coverage.router)
    monkeypatch.setattr(scan_coverage, "_operator_only", authorize)
    monkeypatch.setattr(
        scan_coverage, "_spaces", lambda: SimpleNamespace(registrations=list)
    )
    monkeypatch.setattr(scan_coverage, "_store", lambda: object())
    monkeypatch.setattr(
        scan_coverage, "_catalog", lambda: MapCatalog(tmp_path / "maps")
    )
    monkeypatch.setattr(scan_coverage, "operation_coverage", read)
    with ThreadPoolExecutor(max_workers=2) as pool, TestClient(app) as client:
        first = pool.submit(client.get, "/scans/first/coverage")
        try:
            assert first_entered.wait(2)
            second = pool.submit(client.get, "/scans/second/coverage")
            assert second_requested.wait(2)
            with pytest.raises(TimeoutError):
                second.result(timeout=0.1)
        finally:
            release_first.set()
        assert first.result(timeout=3).status_code == 200
        assert second.result(timeout=3).status_code == 200


def test_overflowed_alignment_is_reported_as_unverified():
    store = Store()
    store.add(1)
    store.add(
        2,
        scene=rotated(),
        yaw=120,
        position=(2, 1.5, 3),
        continuation=continuation(2, yaw=10**400),
    )
    report = operation_coverage(store, "operation", [])
    assert len(report["groups"]) == 2
    assert (
        report["groups"][1]["captures"][0]["reason"]
        == "scene_relocalization_unverified"
    )


def test_qualified_capture_successor_registration_retains_exact_provenance(tmp_path):
    # Use real immutable bundles, pending catalogue maps and measured registrations.
    raw = Store()
    raw.add(1, trajectories=True)
    raw.add(2, yaw=30, trajectories=True)
    store = ScanStore(tmp_path / "scans.sqlite3")
    catalog = MapCatalog(tmp_path / "maps")
    store.create(
        CreateScan(
            session_id="operation",
            label="Room",
            sources=["quest"],
            building_id="home",
            level_id="floor",
            room_id="salon",
            scan_profile="quest_comprehensive",
        )
    )
    views = []
    for key, view in raw.views.items():
        attempt = store.begin_attempt(
            "operation", canonical_json(view.manifest.model_dump(mode="json"))
        )
        for artifact, data in raw.data[key].items():
            store.upload_bundle_chunk(
                attempt.session_id,
                key,
                artifact,
                0,
                sha256(data).hexdigest(),
                data,
                None,
            )
        views.append(store.commit_bundle(attempt.session_id, key, None))
    for view in views:
        store.finish(view.session_id, catalog)

    def qualify(view, *, revision="r2", changed=False):
        pending = catalog.get(view.map.map_id, view.map.revision).document
        assert pending.status == "pending"
        layers = [
            layer.model_copy(update={"status": "validated"}) for layer in pending.layers
        ]
        if changed:
            layers[0] = layers[0].model_copy(
                update={"vertices": [[x + 0.1, y, z] for x, y, z in layers[0].vertices]}
            )
        document = pending.model_copy(
            update={
                "revision": revision,
                "previous_revision": pending.revision,
                "status": "validated",
                "layers": layers,
            }
        )
        return catalog.import_map(document)

    target, source = map(qualify, views)
    other = qualify(views[1], revision="r3", changed=True)

    def register(source):
        def basis(record):
            return {
                **record.reference().model_dump(),
                "frame_id": record.document.frame.id,
                "unit": "m",
                "metric_verified": True,
            }

        def controls(points, prefix):
            return [
                {"point_id": f"{prefix}-{i}", "source_xy": point, "target_xy": point}
                for i, point in enumerate(points)
            ]

        request = RegistrationSubmission.model_validate_json(
            canonical_json(
                {
                    "schema_version": 1,
                    "building_id": "home",
                    "level_id": "floor",
                    "origin": "measured",
                    "evidence_sha256": "a" * 64,
                    "registration": {
                        "version": 1,
                        "source": basis(source),
                        "target": basis(target),
                        "fit": controls([[-4, -4], [4, -4], [-4, 4], [4, 4]], "fit"),
                        "check": controls([[-1, 0], [1, 0], [0, 1]], "check"),
                        "max_fit_error_m": 0.1,
                        "max_check_error_m": 0.1,
                    },
                    "qualification": {
                        "minimum_xy_m": [-2, -2],
                        "maximum_xy_m": [2, 2],
                        "error_bound_m": 0.05,
                    },
                }
            )
        )
        registration = SharedSpaceCatalog(catalog).store_registration(request)
        assert registration.record.status == "registered"
        return registration

    changed_registration = register(other)
    assert (
        len(
            operation_coverage(store, "operation", [changed_registration], catalog)[
                "groups"
            ]
        )
        == 2
    )
    registration = register(source)
    report = operation_coverage(
        store, "operation", [registration, changed_registration], catalog
    )
    assert len(report["groups"]) == 1
    group = report["groups"][0]
    assert group["alignment"] == "registered"
    assert group["target_map"] == target.reference().model_dump()
    assert group["coverage"]["paired_bins"] == 2
    assert group["captures"][1]["registration_sha256"] == registration.sha256
