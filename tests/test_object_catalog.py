"""Synthetic catalogue revision, provenance, geometry and operator contract tests."""

import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from venom_module_vision.api import routes
from venom_module_vision.map_catalog import MapCatalog
from venom_module_vision.object_catalog import ObjectCatalog, ObjectError
from venom_module_vision.object_contracts import (
    CreateObject,
    DecideProposal,
    ImportProposals,
    MergeObject,
    PatchObject,
    PlacementInput,
    PolygonGeometry,
    RevertObject,
    SetPlacement,
    SplitObject,
)
from venom_module_vision.object_taxonomy import (
    ADE20K_RAW_LABELS,
    CATEGORIES,
    LABEL_MAPPINGS,
    ade20k_classes,
    annotate_detection,
    resolve_label,
)
from venom_module_vision.room_map_bindings import (
    BindingSnapshot,
    RoomMapBinding,
    RoomRef,
)
from venom_module_vision.spatial_map import MapDocument


def put(maps, *, unit="m", source="quest", revision="r1", room="living"):
    axes = ["right", "up", "back"] if unit == "m" else ["column", "row", "plane_normal"]
    common = {"source_id": source, "source_revision": revision, "frame_id": "local"}
    layers = [
        {
            "layer_id": "chair",
            "kind": "polygon",
            "semantic": "chair",
            "vertices": [[0, 0, 0], [1, 0, 0], [1, 1, 0]],
            **common,
        },
        {
            "layer_id": "other",
            "kind": "points",
            "semantic": "vendor-special",
            "vertices": [[0, 0, 0]],
            **common,
        },
        {
            "layer_id": "mesh",
            "kind": "mesh",
            "semantic": "table",
            "vertices": [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
            "triangles": [[0, 1, 2]],
            **common,
        },
    ]
    if unit == "cell":
        layers = [
            {
                "layer_id": "grid",
                "kind": "grid",
                "width": 4,
                "height": 4,
                "origin": [0, 0],
                "step": 1,
                "cells": [-1] * 16,
                **common,
            }
        ]
    doc = MapDocument.model_validate(
        {
            "schema_version": 1,
            "map_id": source,
            "revision": revision,
            "created_ms": 1,
            "building": "house",
            "level": "ground",
            "room": room,
            "frame": {
                "id": "local",
                "unit": unit,
                "handedness": "right" if unit == "m" else "unknown",
                "axes": axes,
            },
            "sources": [
                {
                    "source_id": source,
                    "revision": revision,
                    "metadata": {"producer": "webxr-scene"}
                    if source == "quest"
                    else {},
                }
            ],
            "layers": layers,
        }
    )
    return maps.import_map(doc)


@pytest.fixture
def catalog(tmp_path):
    maps = MapCatalog(tmp_path / "maps")
    return ObjectCatalog(tmp_path / "private" / "objects.sqlite3", maps)


def create(catalog, key="c1", **fields):
    return catalog.create(
        CreateObject(
            category_id="chair", display_name="Chair", idempotency_key=key, **fields
        )
    )


def point(record, **changes):
    frame = record.document.frame
    return {
        "map": record.reference().model_dump(),
        "frame_id": frame.id,
        "unit": frame.unit,
        "axes": frame.axes,
        "geometry": {"kind": "point", "point": [1, 1, 0]},
        "method": "manual_point",
        **changes,
    }


def test_taxonomy():
    keys = {category.category_id for category in CATEGORIES}
    assert len(keys) == len(CATEGORIES)
    assert all(
        category.parent_id is None or category.parent_id in keys
        for category in CATEGORIES
    )
    assert all(set(category.labels) == {"pl", "en", "de"} for category in CATEGORIES)
    assert all(item.category_id in keys for item in LABEL_MAPPINGS)
    assert resolve_label("vision", "hog", "person").category_id == "person"
    assert (
        resolve_label("vision", "scene", "chair").category_id
        == resolve_label("quest", "webxr-scene", "chair").category_id
    )
    assert resolve_label("vision", "segformer", "screen").relation == "ambiguous"
    assert resolve_label("vision", "demo", "chair") is None
    assert resolve_label("vision", "unverified", "chair") is None
    assert resolve_label("quest", "webxr-scene", "vendor-special") is None


def test_complete_model_taxonomy_keeps_legacy_labels():
    assert len(ADE20K_RAW_LABELS) == len(set(ADE20K_RAW_LABELS)) == 150
    assert {
        mapping.raw_label
        for mapping in LABEL_MAPPINGS
        if mapping.provider == "vision"
        and mapping.profile == "segformer"
        and mapping.runtime.startswith("nvidia/")
    } == set(ADE20K_RAW_LABELS)
    classes = ade20k_classes()
    assert classes[3] == {"class_id": 3, "raw_label": "floor", "category_id": "floor"}
    assert classes[28]["category_id"] == "rug"
    assert classes[89]["category_id"] == "television"
    for profile in ("scene", "segformer"):
        assert all(
            resolve_label("vision", profile, label) for label in ADE20K_RAW_LABELS
        )
        assert resolve_label("vision", profile, "armchair").category_id == "chair"
        assert resolve_label("vision", profile, "windowpane").relation == "broader"
        assert (
            resolve_label("vision", profile, "television").category_id == "television"
        )
    original = {"label": "refrigerator", "track_id": 1}
    item = annotate_detection("scene", original)
    assert item["label"] == original["label"] and item["category_id"] == "refrigerator"
    assert item["category_labels"]["pl"] == "Lodówka"
    assert "category_id" not in original
    assert annotate_detection("scene", {"label": "future-class"}) == {
        "label": "future-class",
        "category_id": "unknown",
    }
    assert annotate_detection("hog", {"label": "rider-pi"})["category_id"] == "rider_pi"


def test_revisions_idempotency_history_and_filters(catalog):
    assert catalog.list() == {"objects": [], "next_cursor": None}
    assert not catalog.path.exists()
    first = create(catalog, room_id="living")
    assert create(catalog, room_id="living") == first
    with pytest.raises(ObjectError, match="object_idempotency_conflict"):
        create(catalog, room_id="kitchen")
    second = create(catalog, "c2", room_id="living")
    assert first.object_id != second.object_id
    patch = PatchObject(
        expected_revision=1,
        idempotency_key="rename",
        display_name="Dining chair",
        aliases=["chair"],
        mobility="movable",
    )
    renamed = catalog.patch(first.object_id, patch)
    assert renamed.revision == 2 and renamed.display_name == "Dining chair"
    assert catalog.patch(first.object_id, patch) == renamed
    with pytest.raises(ObjectError, match="object_revision_conflict"):
        catalog.patch(
            first.object_id,
            PatchObject(expected_revision=1, idempotency_key="stale", state="archived"),
        )
    page = catalog.list(room_id="living", category_id="chair", limit=1)
    assert len(page["objects"]) == 1 and page["next_cursor"]
    following = catalog.list(room_id="living", cursor=page["next_cursor"], limit=1)
    assert {page["objects"][0].object_id, following["objects"][0].object_id} == {
        first.object_id,
        second.object_id,
    }
    assert following["next_cursor"] is None
    history = catalog.history(first.object_id, limit=1)
    assert history["events"][0].object == first
    assert (
        catalog.history(first.object_id, cursor=history["next_cursor"])["events"][
            0
        ].object
        == renamed
    )
    assert catalog.get_revision(first.object_id, 1) == first
    assert catalog.get_many([first.object_id, second.object_id]) == [renamed, second]
    reopened = ObjectCatalog(catalog.path, catalog.maps)
    assert reopened.get(first.object_id) == renamed
    assert catalog.path.stat().st_mode & 0o777 == 0o600


def test_atomic_conflict_and_backup(catalog, tmp_path):
    first = create(catalog)

    def update(index):
        try:
            return catalog.patch(
                first.object_id,
                PatchObject(
                    expected_revision=1,
                    idempotency_key=f"m{index}",
                    display_name=f"chair-{index}",
                ),
            )
        except ObjectError as exc:
            return str(exc)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(update, [1, 2]))
    assert results.count("object_revision_conflict") == 1
    assert catalog.get(first.object_id).revision == 2
    backup = tmp_path / "backup.sqlite3"
    with (
        closing(sqlite3.connect(catalog.path)) as source,
        closing(sqlite3.connect(backup)) as target,
    ):
        source.backup(target)
    restored = ObjectCatalog(backup, catalog.maps)
    assert restored.get(first.object_id) == catalog.get(first.object_id)
    assert restored.history(first.object_id) == catalog.history(first.object_id)
    assert create(restored) == first
    with closing(sqlite3.connect(backup)) as connection, connection:
        connection.execute("PRAGMA user_version=9")
    with pytest.raises(ObjectError, match="object_storage_version_unsupported"):
        restored.list()


def test_placement_validation_and_revert(catalog):
    map_record = put(catalog.maps)
    first = create(
        catalog,
        building_id="house",
        level_id="ground",
        initial_placement=PlacementInput.model_validate(point(map_record)),
    )
    assert first.current_placement.status == "pending"
    assert first.current_placement.error_bound_m is None
    assert catalog.list(map_id="quest")["objects"] == [first]
    invalid = point(map_record, frame_id="wrong")
    with pytest.raises(ObjectError, match="object_frame_mismatch"):
        catalog.place(
            first.object_id,
            SetPlacement(**invalid, expected_revision=1, idempotency_key="place"),
        )
    invalid = point(
        map_record, map={**map_record.reference().model_dump(), "sha256": "0" * 64}
    )
    with pytest.raises(ObjectError, match="object_map_reference_mismatch"):
        catalog.place(
            first.object_id,
            SetPlacement(**invalid, expected_revision=1, idempotency_key="place"),
        )
    with pytest.raises(ObjectError, match="object_scope_mismatch"):
        catalog.patch(
            first.object_id,
            PatchObject(expected_revision=1, idempotency_key="bad", room_id="kitchen"),
        )
    assert catalog.get(first.object_id) == first
    next_map = put(catalog.maps, revision="r2")
    moved = catalog.place(
        first.object_id,
        SetPlacement(**point(next_map), expected_revision=1, idempotency_key="place"),
    )
    assert moved.current_placement.map == next_map.reference()
    assert moved.current_placement.object_revision == 2
    reverted = catalog.revert(
        first.object_id,
        RevertObject(expected_revision=2, target_revision=1, idempotency_key="undo"),
    )
    assert (
        reverted.revision == 3
        and reverted.current_placement.map == map_record.reference()
    )
    assert (
        reverted.current_placement.placement_id != first.current_placement.placement_id
    )
    assert len(catalog.placements(first.object_id)["placements"]) == 3
    assert catalog.maps.active() is None


def test_atomic_room_and_placement(catalog):
    living = put(catalog.maps)
    kitchen = put(catalog.maps, revision="r2", room="kitchen")
    first = create(
        catalog,
        room_id="living",
        initial_placement=PlacementInput.model_validate(point(living)),
    )
    change = PatchObject(
        expected_revision=1,
        idempotency_key="move",
        room_id="kitchen",
        placement=PlacementInput.model_validate(point(kitchen)),
    )
    updated = catalog.patch(first.object_id, change)
    assert updated.revision == 2
    assert updated.room_id == "kitchen"
    assert updated.current_placement.map == kitchen.reference()
    assert updated.current_placement.object_revision == 2
    assert catalog.patch(first.object_id, change) == updated
    assert len(catalog.placements(first.object_id)["placements"]) == 2
    with pytest.raises(ObjectError, match="object_scope_mismatch"):
        catalog.patch(
            first.object_id,
            PatchObject(
                expected_revision=2,
                idempotency_key="bad-move",
                room_id="living",
                placement=PlacementInput.model_validate(point(kitchen)),
            ),
        )
    assert catalog.get(first.object_id) == updated


def test_exact_room_binding_overrides_map_metadata(catalog, tmp_path):
    from venom_module_vision.object_snapshot import export_snapshot, restore_snapshot

    map_record = put(catalog.maps)
    newer_revision = put(catalog.maps, revision="r2")
    living = dict(building_id="house", level_id="ground", room_id="living")
    kitchen = {**living, "room_id": "kitchen"}
    old = create(catalog, initial_placement=point(map_record), **living)
    bindings_path = tmp_path / "room-map-bindings.json"
    binding = RoomMapBinding(map=map_record.reference(), room=RoomRef(**kitchen))
    bindings_path.write_text(BindingSnapshot(bindings=[binding]).model_dump_json())
    current = ObjectCatalog(catalog.path, catalog.maps, bindings_path)
    moved = create(current, "new", initial_placement=point(map_record), **kitchen)
    assert moved.current_placement.map == map_record.reference()
    with pytest.raises(ObjectError, match="object_scope_mismatch"):
        create(current, "wrong", initial_placement=point(map_record), **living)
    assert create(
        current, "other-revision", initial_placement=point(newer_revision), **living
    )
    renamed = current.patch(
        old.object_id,
        PatchObject(
            expected_revision=1, idempotency_key="rename", display_name="Old chair"
        ),
    )
    assert renamed.current_placement == old.current_placement
    # An existing record may retain a historical placement, but a new placement
    # into the same map must follow the currently assigned room.
    with pytest.raises(ObjectError, match="object_scope_mismatch"):
        current.place(
            old.object_id,
            SetPlacement(
                **point(map_record), expected_revision=2, idempotency_key="stale-place"
            ),
        )
    assert (
        current.revert(
            old.object_id,
            RevertObject(
                expected_revision=2, target_revision=1, idempotency_key="restore-old"
            ),
        ).current_placement.map
        == map_record.reference()
    )
    restored = ObjectCatalog(tmp_path / "copy.sqlite", catalog.maps, bindings_path)
    restore_snapshot(restored, export_snapshot(current))
    assert restored.get(moved.object_id) == moved
    assert restored.history(old.object_id) == current.history(old.object_id)
    stale = binding.model_copy(
        update={"map": binding.map.model_copy(update={"sha256": "0" * 64})}
    )
    bindings_path.write_text(BindingSnapshot(bindings=[stale]).model_dump_json())
    with pytest.raises(ObjectError, match="object_scope_mismatch"):
        create(current, "wrong-digest", initial_placement=point(map_record), **living)


def test_bound_proposal_uses_the_assigned_room(catalog, tmp_path):
    map_record = put(catalog.maps)
    bindings_path = tmp_path / "room-map-bindings.json"
    room = RoomRef(building_id="house", level_id="ground", room_id="kitchen")
    bindings_path.write_text(
        BindingSnapshot(
            bindings=[RoomMapBinding(map=map_record.reference(), room=room)]
        ).model_dump_json()
    )
    current = ObjectCatalog(catalog.path, catalog.maps, bindings_path)
    proposals = current.import_proposals(
        ImportProposals(map=map_record.reference(), idempotency_key="proposals")
    ).proposals
    accepted = current.decide_proposal(
        proposals[0].proposal_id,
        DecideProposal(decision="accept", idempotency_key="accept"),
    )
    assert current.get(accepted.object_id).room_id == "kitchen"


def test_triangle_tolerance_uses_map_units():
    import numpy as np

    from venom_module_vision.object_annotations import _on_triangles

    for size in (0.1, 1000):
        vertices = np.array([[0, 0, 0], [size, 0, 0], [0, size, 0]])
        faces = np.array([[0, 1, 2]])
        assert _on_triangles(np.array([-0.0005, size / 2, 0]), vertices, faces)
        assert not _on_triangles(np.array([-0.002, size / 2, 0]), vertices, faces)
        assert not _on_triangles(np.array([-0.0008, size / 2, 0.0008]), vertices, faces)


def test_cell_and_unknown_geometry(catalog):
    record = put(catalog.maps, source="h40", unit="cell")
    item = PlacementInput.model_validate(point(record))
    first = create(catalog, initial_placement=item)
    assert first.current_placement.status == "local"
    with pytest.raises(ValidationError):
        PlacementInput.model_validate(
            point(record, geometry={"kind": "point", "point": [1, 1, 2]})
        )
    with pytest.raises(ObjectError, match="object_geometry_outside_grid"):
        create(
            catalog,
            "bad",
            initial_placement=PlacementInput.model_validate(
                point(record, geometry={"kind": "point", "point": [4, 4, 0]})
            ),
        )
    with pytest.raises(ValidationError):
        PlacementInput.model_validate(point(record, unit="unknown"))
    with pytest.raises(ValidationError):
        PlacementInput.model_validate({**point(record), "status": "qualified"})
    with pytest.raises(ValidationError):
        PolygonGeometry(kind="polygon", vertices=[[0, 0, 0], [1, 0, 0], [2, 0, 0]])
    with pytest.raises(ValidationError):
        PolygonGeometry(
            kind="polygon", vertices=[[0, 0, 0], [1, 0, 0], [1, 1, 1], [0, 1, 0]]
        )


def test_merge_split(catalog):
    first, second = create(catalog), create(catalog, "c2")
    request = MergeObject(
        expected_revision=1,
        source_expected_revision=1,
        source_object_id=second.object_id,
        idempotency_key="merge",
    )
    merged = catalog.merge(first.object_id, request)
    assert merged.revision == 2
    assert catalog.merge(first.object_id, request) == merged
    source = catalog.get(second.object_id)
    assert source.state == "merged" and source.merged_into == first.object_id
    assert catalog.get_revision(second.object_id, 1).state == "active"
    with pytest.raises(ObjectError, match="object_state_conflict"):
        catalog.revert(
            second.object_id,
            RevertObject(
                expected_revision=2, idempotency_key="undo", target_revision=1
            ),
        )
    new = catalog.split(
        first.object_id,
        SplitObject(
            expected_revision=2, idempotency_key="split", display_name="Other chair"
        ),
    )
    assert new.object_id != first.object_id and new.current_placement is None
    assert catalog.get(first.object_id).revision == 3
    assert catalog.history(first.object_id)["events"][-1].action == "split_from"


def test_map_proposals_never_auto_create(catalog):
    record = put(catalog.maps)
    request = ImportProposals(map=record.reference(), idempotency_key="import")
    result = catalog.import_proposals(request)
    assert len(result.proposals) == 3
    assert catalog.import_proposals(request) == result
    assert catalog.list()["objects"] == []
    by_layer = {item.layer_id: item for item in result.proposals}
    assert by_layer["chair"].category_id == "chair"
    assert by_layer["other"].category_id == "unknown"
    assert by_layer["mesh"].geometry.kind == "mesh_reference"
    decision = DecideProposal(
        decision="accept", idempotency_key="accept", display_name="Dining chair"
    )
    accepted = catalog.decide_proposal(by_layer["chair"].proposal_id, decision)
    assert catalog.decide_proposal(by_layer["chair"].proposal_id, decision) == accepted
    assert catalog.get(accepted.object_id).current_placement.status == "pending"
    with pytest.raises(ObjectError, match="object_proposal_conflict"):
        catalog.decide_proposal(
            accepted.proposal_id,
            DecideProposal(decision="reject", idempotency_key="no"),
        )
    rejected = catalog.decide_proposal(
        by_layer["other"].proposal_id,
        DecideProposal(decision="reject", idempotency_key="reject"),
    )
    assert rejected.status == "rejected" and rejected.object_id is None
    replay = catalog.import_proposals(
        ImportProposals(map=record.reference(), idempotency_key="again")
    )
    assert len(replay.proposals) == 3 and len(catalog.list()["objects"]) == 1
    assert catalog.proposals(map_id="quest")["proposals"] == replay.proposals
    assert catalog.maps.active() is None


def test_operator_api(catalog, monkeypatch):
    operations = []

    def is_same_origin(request):
        return request.headers.get("origin") == "http://localhost"

    def resolve_state_path(**kwargs):
        paths = {
            "spatial-objects.sqlite3": catalog.path,
            "object-observations.sqlite3": catalog.path.parent / "observations.sqlite3",
            "room-map-bindings.json": catalog.path.parent / "room-map-bindings.json",
        }
        return paths.get(kwargs["file_name"], catalog.maps.root)

    transport = SimpleNamespace(
        is_localhost_request=lambda request: request.client.host == "127.0.0.1",
        is_same_origin_request=is_same_origin,
        require_operator_request=lambda request: None,
    )
    policy = SimpleNamespace(
        resolve_module_state_path=resolve_state_path,
        ensure_module_mutation_allowed=lambda **kwargs: operations.append(kwargs),
    )
    monkeypatch.setitem(sys.modules, "venom_core.api.transport_access", transport)
    monkeypatch.setitem(sys.modules, "venom_core.core.module_data_policy", policy)
    app = FastAPI()
    app.include_router(routes.router)
    with TestClient(
        app, base_url="http://localhost", client=("127.0.0.1", 5001)
    ) as client:
        base = "/api/vision/v1/objects"
        assert client.get(base).json() == {"objects": [], "next_cursor": None}
        assert client.get(base + "/categories").json()["mapping_version"] == "v1"
        assert client.get(base + "/label-mappings").json()["mappings"]
        body = {
            "category_id": "chair",
            "display_name": "Chair",
            "idempotency_key": "new",
        }
        assert (
            client.post(base, json=body, headers={"origin": "http://evil"}).status_code
            == 403
        )
        assert client.post(base, content="{}").status_code == 415
        assert client.post(base, json={**body, "extra": "private"}).json() == {
            "detail": "invalid_object_request"
        }
        assert client.post(base, json={"payload": "x" * 65536}).status_code == 413
        created = client.post(base, json=body)
        assert (
            created.status_code == 200
            and created.headers["cache-control"] == "no-store"
        )
        object_id = created.json()["object_id"]
        url = f"{base}/{object_id}"
        assert client.get(url).json() == created.json()
        assert (
            client.patch(
                url,
                json={
                    "idempotency_key": "stale",
                    "expected_revision": 9,
                    "display_name": "Other",
                },
            ).status_code
            == 409
        )
        assert client.get(base + "?limit=0").status_code == 422
        assert client.get(base + "?room_id=a&room_id=b").status_code == 422
        assert client.get(base + "/" + "f" * 32).status_code == 404
        assert (
            client.get(url + "/history").json()["events"][0]["object"] == created.json()
        )
        assert client.get(url + "/placements").json()["placements"] == []
        assert (
            client.get(base, headers={"sec-fetch-site": "cross-site"}).status_code
            == 403
        )
        archive = client.get(base + "/export")
        assert (
            archive.status_code == 200
            and archive.headers["cache-control"] == "no-store"
        )
        assert archive.json()["catalog"]["objects"] == [created.json()]
        assert (
            client.get(
                base + "/export", headers={"sec-fetch-site": "cross-site"}
            ).status_code
            == 403
        )
        assert (
            client.post(
                base + "/import", json=archive.json(), headers={"origin": "http://evil"}
            ).status_code
            == 403
        )
        assert client.post(base + "/import", json=archive.json()).json() == {
            "objects": 1,
            "events": 1,
            "proposals": 0,
        }
        assert (
            client.post(
                base + "/import", json={**archive.json(), "sha256": "0" * 64}
            ).status_code
            == 422
        )
        assert client.get(base + "/suggestions").status_code == 422
        assert (
            client.get(base + "/suggestions?observation_id=" + "0" * 64).status_code
            == 404
        )
        map_record = put(catalog.maps)
        assigned_room = RoomRef(
            building_id="house", level_id="ground", room_id="kitchen"
        )
        bindings_path = resolve_state_path(file_name="room-map-bindings.json")
        bindings_path.write_text(
            BindingSnapshot(
                bindings=[
                    RoomMapBinding(map=map_record.reference(), room=assigned_room)
                ]
            ).model_dump_json()
        )
        body.update(
            assigned_room.model_dump(),
            initial_placement=point(map_record),
            idempotency_key="bound-object",
        )
        bound = client.post(base, json=body)
        assert bound.status_code == 200 and bound.json()["room_id"] == "kitchen"
        rejected = client.post(
            base, json={**body, "room_id": "living", "idempotency_key": "wrong-room"}
        )
        assert rejected.status_code == 409
        assert rejected.json() == {"detail": "object_scope_mismatch"}
    assert operations


def test_webxr_annotations_and_native_scene(catalog):
    record = put(catalog.maps)
    annotations = {
        "schema_version": 1,
        "status": "pending",
        "source_id": "quest",
        "map_id": record.document.map_id,
        "map_revision": record.document.revision,
        "frame": record.document.frame.model_dump(),
        "clock_id": "webxr-frame-monotonic",
        "annotations": [
            {"layer_id": "chair", "position": [0.8, 0.4, 0], "monotonic_ms": 100.25},
            {"layer_id": "mesh", "position": [0.25, 0.25, 0], "monotonic_ms": 101.5},
        ],
    }
    invalid = {**annotations, "map_revision": "wrong"}
    with pytest.raises(ObjectError, match="object_annotation_reference_mismatch"):
        catalog.import_proposals(
            ImportProposals.model_validate(
                {
                    "map": record.reference().model_dump(),
                    "idempotency_key": "ann",
                    "annotations": invalid,
                }
            )
        )
    assert catalog.proposals()["proposals"] == []
    invalid = {
        **annotations,
        "annotations": [
            {"layer_id": "chair", "position": [0, 0, 5], "monotonic_ms": 1}
        ],
    }
    with pytest.raises(ObjectError, match="object_annotation_outside_layer"):
        catalog.import_proposals(
            ImportProposals.model_validate(
                {
                    "map": record.reference().model_dump(),
                    "idempotency_key": "ann",
                    "annotations": invalid,
                }
            )
        )
    assert catalog.proposals()["proposals"] == []
    result = catalog.import_proposals(
        ImportProposals.model_validate(
            {
                "map": record.reference().model_dump(),
                "idempotency_key": "ann",
                "annotations": annotations,
            }
        )
    )
    points = [item for item in result.proposals if item.annotation]
    assert len(result.proposals) == 5 and len(points) == 2
    assert points[0].method == "manual_point"
    accepted = catalog.decide_proposal(
        points[0].proposal_id,
        DecideProposal(decision="accept", idempotency_key="point"),
    )
    obj = catalog.get(accepted.object_id)
    assert obj.current_placement.proposal_id == points[0].proposal_id
    assert obj.current_placement.source_layer_id == points[0].layer_id
    assert obj.current_placement.object_id == obj.object_id
    assert obj.current_placement.geometry == points[0].geometry
    serialized = record.document.model_dump()
    serialized["revision"] = "native"
    serialized["sources"][0]["metadata"]["producer"] = "native-scene-poc"
    native = catalog.maps.import_map(MapDocument.model_validate(serialized))
    proposals = catalog.import_proposals(
        ImportProposals(map=native.reference(), idempotency_key="native")
    ).proposals
    assert len(proposals) == 3
    assert all(item.profile == "native-scene-poc" for item in proposals)
    assert (
        next(item for item in proposals if item.raw_label == "chair").mapping.runtime
        == "meta-xr-sdk-core-205.0.0"
    )


def test_catalog_snapshot_exact_restore(catalog, tmp_path):
    from venom_module_vision.object_snapshot import (
        SnapshotEnvelope,
        export_snapshot,
        restore_snapshot,
    )

    empty = export_snapshot(catalog)
    assert empty.catalog.objects == []
    record = put(catalog.maps)
    proposal = catalog.import_proposals(
        ImportProposals(map=record.reference(), idempotency_key="import"),
    ).proposals[0]
    accepted = catalog.decide_proposal(
        proposal.proposal_id,
        DecideProposal(
            decision="accept",
            idempotency_key="accept",
        ),
    )
    first = catalog.get(accepted.object_id)
    updated = catalog.patch(
        first.object_id,
        PatchObject(
            expected_revision=first.revision,
            idempotency_key="rename",
            display_name="Renamed",
        ),
    )
    other = create(catalog, "other")
    catalog.merge(
        updated.object_id,
        MergeObject(
            expected_revision=2,
            source_object_id=other.object_id,
            source_expected_revision=1,
            idempotency_key="merge",
        ),
    )
    snapshot = export_snapshot(catalog)
    restored = ObjectCatalog(tmp_path / "restore.sqlite", catalog.maps)
    assert restore_snapshot(restored, snapshot) == {
        "objects": 2,
        "events": 5,
        "proposals": 3,
    }
    assert restore_snapshot(restored, snapshot) == {
        "objects": 2,
        "events": 5,
        "proposals": 3,
    }
    assert export_snapshot(restored) == snapshot
    assert restored.placements(first.object_id) == catalog.placements(first.object_id)
    missing = ObjectCatalog(
        tmp_path / "missing.sqlite", MapCatalog(tmp_path / "absent")
    )
    with pytest.raises(ValueError, match="map_not_found"):
        restore_snapshot(missing, snapshot)
    assert missing.list()["objects"] == []
    bad = SnapshotEnvelope(schema_version=1, catalog=snapshot.catalog, sha256="0" * 64)
    with pytest.raises(ObjectError, match="invalid_object_snapshot"):
        restore_snapshot(restored, bad)
    tampered = snapshot.catalog.model_copy(
        update={"events": snapshot.catalog.events[:-1]}
    )
    with pytest.raises(ObjectError, match="invalid_object_snapshot"):
        restore_snapshot(
            restored,
            SnapshotEnvelope(
                schema_version=1, catalog=tampered, sha256=tampered.digest()
            ),
        )
    records = {item.object_id: item for item in snapshot.catalog.objects}
    last = records[first.object_id].model_copy(
        update={"state": "merged", "merged_into": other.object_id}
    )
    cycle = snapshot.catalog.model_copy(
        update={
            "objects": [
                last if item.object_id == first.object_id else item
                for item in snapshot.catalog.objects
            ],
            "events": [
                event.model_copy(update={"object": last})
                if event.object.object_id == first.object_id
                and event.revision == last.revision
                else event
                for event in snapshot.catalog.events
            ],
        }
    )
    with pytest.raises(ObjectError, match="invalid_object_snapshot"):
        restore_snapshot(
            restored,
            SnapshotEnvelope(schema_version=1, catalog=cycle, sha256=cycle.digest()),
        )
    restored.patch(
        first.object_id,
        PatchObject(
            expected_revision=3,
            idempotency_key="new",
            display_name="Local edit",
        ),
    )
    with pytest.raises(ObjectError, match="object_snapshot_conflict"):
        restore_snapshot(restored, snapshot)
    assert restored.get(first.object_id).display_name == "Local edit"
    assert catalog.maps.active() is None


def test_catalog_snapshot_valid_actions_and_exact_map_recovery(catalog, tmp_path):
    from venom_module_vision.object_snapshot import export_snapshot, restore_snapshot

    map_record = put(catalog.maps)
    obj = create(
        catalog, initial_placement=PlacementInput.model_validate(point(map_record))
    )
    child = catalog.split(
        obj.object_id,
        SplitObject(expected_revision=1, display_name="Child", idempotency_key="split"),
    )
    moved = catalog.place(
        obj.object_id,
        SetPlacement(
            **point(map_record, geometry={"kind": "point", "point": [2, 1, 0]}),
            idempotency_key="move",
            expected_revision=2,
        ),
    )
    archived = catalog.patch(
        obj.object_id,
        PatchObject(
            expected_revision=moved.revision,
            state="archived",
            idempotency_key="archive",
        ),
    )
    reverted = catalog.revert(
        obj.object_id,
        RevertObject(
            expected_revision=archived.revision,
            target_revision=1,
            idempotency_key="undo",
        ),
    )
    catalog.merge(
        obj.object_id,
        MergeObject(
            expected_revision=reverted.revision,
            source_object_id=child.object_id,
            source_expected_revision=1,
            idempotency_key="merge",
        ),
    )
    snapshot = export_snapshot(catalog)
    wrong_maps = MapCatalog(tmp_path / "wrong-maps")
    put(wrong_maps, room="another-room")
    wrong = ObjectCatalog(tmp_path / "wrong.sqlite", wrong_maps)
    with pytest.raises(ObjectError, match="object_map_reference_mismatch"):
        restore_snapshot(wrong, snapshot)
    assert not wrong.path.exists()
    assert export_snapshot(wrong).catalog.objects == []
    assert not wrong.path.exists()
    restored = ObjectCatalog(tmp_path / "copy.sqlite", catalog.maps)
    assert restore_snapshot(restored, snapshot) == {
        "objects": 2,
        "events": 8,
        "proposals": 0,
    }
    reopened = ObjectCatalog(restored.path, catalog.maps)
    assert export_snapshot(reopened) == snapshot
    assert reopened.history(obj.object_id) == catalog.history(obj.object_id)
    assert reopened.placements(obj.object_id) == catalog.placements(obj.object_id)
    assert reopened.get(child.object_id).merged_into == obj.object_id
    assert catalog.maps.active() is None


@pytest.mark.parametrize(
    "corruption",
    [
        "unpaired_split",
        "missing_merge_link",
        "wrong_action",
        "initial_archive",
        "reused_placement",
        "invented_revert",
        "changed_merge_fields",
    ],
)
def test_catalog_snapshot_rejects_impossible_history(catalog, tmp_path, corruption):
    from venom_module_vision.object_snapshot import (
        SnapshotEnvelope,
        export_snapshot,
        restore_snapshot,
    )

    map_record = put(catalog.maps)
    first = create(
        catalog, initial_placement=PlacementInput.model_validate(point(map_record))
    )
    child = catalog.split(
        first.object_id,
        SplitObject(expected_revision=1, idempotency_key="split", display_name="Child"),
    )
    moved = catalog.place(
        first.object_id,
        SetPlacement(
            **point(map_record, geometry={"kind": "point", "point": [2, 1, 0]}),
            expected_revision=2,
            idempotency_key="move",
        ),
    )
    catalog.merge(
        first.object_id,
        MergeObject(
            expected_revision=3,
            source_object_id=child.object_id,
            source_expected_revision=1,
            idempotency_key="merge",
        ),
    )
    snapshot = export_snapshot(catalog).catalog
    objects = list(snapshot.objects)
    events = list(snapshot.events)
    if corruption == "unpaired_split":
        index = next(
            i for i, event in enumerate(events) if event.action == "split_from"
        )
        events[index] = events[index].model_copy(
            update={"action": "patch", "related_object_id": None}
        )
    elif corruption == "missing_merge_link":
        index = next(i for i, event in enumerate(events) if event.action == "merged")
        events[index] = events[index].model_copy(update={"related_object_id": None})
    elif corruption == "wrong_action":
        index = next(i for i, event in enumerate(events) if event.action == "placement")
        events[index] = events[index].model_copy(
            update={"action": "revert", "related_object_id": child.object_id}
        )
    elif corruption == "initial_archive":
        index = next(i for i, event in enumerate(events) if event.object == first)
        bad = first.model_copy(update={"state": "archived"})
        events[index] = events[index].model_copy(update={"object": bad})
    elif corruption == "reused_placement":
        index = next(i for i, event in enumerate(events) if event.object == moved)
        bad = moved.model_copy(update={"current_placement": first.current_placement})
        events[index] = events[index].model_copy(update={"object": bad})
    elif corruption == "invented_revert":
        index = next(i for i, event in enumerate(events) if event.action == "placement")
        events[index] = events[index].model_copy(update={"action": "revert"})
    else:
        index = next(i for i, event in enumerate(events) if event.action == "merge")
        bad = events[index].object.model_copy(
            update={"display_name": "Forged merge edit"}
        )
        events[index] = events[index].model_copy(update={"object": bad})
        objects = [bad if obj.object_id == bad.object_id else obj for obj in objects]
    altered = snapshot.model_copy(update={"events": events, "objects": objects})
    envelope = SnapshotEnvelope(
        schema_version=1, sha256=altered.digest(), catalog=altered
    )
    target = ObjectCatalog(tmp_path / "copy.sqlite", catalog.maps)
    with pytest.raises(ObjectError, match="invalid_object_snapshot"):
        restore_snapshot(target, envelope)
    assert not target.path.exists()


def test_catalog_snapshot_late_conflict_rolls_back_and_retry(catalog, tmp_path):
    from venom_module_vision.object_snapshot import (
        SnapshotEnvelope,
        export_snapshot,
        restore_snapshot,
    )

    existing = create(catalog)
    restored = ObjectCatalog(tmp_path / "copy.sqlite", catalog.maps)
    restore_snapshot(restored, export_snapshot(catalog))
    local = restored.patch(
        existing.object_id,
        PatchObject(
            expected_revision=1, display_name="Local edit", idempotency_key="local-edit"
        ),
    )
    before = export_snapshot(restored)
    new = create(catalog, "new")
    source = export_snapshot(catalog).catalog
    # Put the novel identity first so the subsequent conflicting one exercises rollback.
    ordered = source.model_copy(update={"objects": [new, existing]})
    envelope = SnapshotEnvelope(
        schema_version=1, sha256=ordered.digest(), catalog=ordered
    )
    with pytest.raises(ObjectError, match="object_snapshot_conflict"):
        restore_snapshot(restored, envelope)
    assert export_snapshot(restored) == before
    assert restored.get(existing.object_id) == local
    assert (
        restored.patch(
            existing.object_id,
            PatchObject(
                expected_revision=1,
                display_name="Local edit",
                idempotency_key="local-edit",
            ),
        )
        == local
    )
    additive = source.model_copy(
        update={
            "objects": [new],
            "events": [event for event in source.events if event.object == new],
        }
    )
    retry = SnapshotEnvelope(
        schema_version=1, sha256=additive.digest(), catalog=additive
    )
    assert (
        restore_snapshot(restored, retry)
        == restore_snapshot(restored, retry)
        == {"objects": 1, "events": 1, "proposals": 0}
    )
    assert restored.get(new.object_id) == new
    assert restored.get(existing.object_id) == local


def test_suggestions_unknown_without_qualified_geometry(catalog, tmp_path):
    from venom_module_vision.object_observations import ObservationStore
    from venom_module_vision.object_suggestions import suggestions

    store = ObservationStore(tmp_path / "observations.sqlite")
    first = create(catalog)
    table = catalog.create(
        CreateObject(category_id="table", display_name="Table", idempotency_key="table")
    )
    unknown = catalog.create(
        CreateObject(
            category_id="unknown", display_name="Other", idempotency_key="other"
        )
    )
    with pytest.raises(ObjectError, match="object_observation_not_found"):
        suggestions(catalog, store, observation_id="0" * 64)
    assert not store.path.exists()
    mapping = resolve_label("vision", "segformer", "chair")
    ref = store.associate(
        {
            "profile": "segformer",
            "raw_label": "chair",
            "category_id": "chair",
            "mapping_version": mapping.mapping_version,
            "model_runtime": mapping.runtime,
        },
        first.object_id,
        first.revision,
    )["observation_id"]
    result = suggestions(catalog, store, observation_id=ref)
    items = {item["object_id"]: item for item in result["candidates"]}
    assert items[first.object_id]["category"] == "compatible"
    assert items[table.object_id]["category"] == "conflict"
    assert items[unknown.object_id]["category"] == "unknown"
    assert all(
        item["appearance"] == item["spatial"] == "unknown" for item in items.values()
    )
    unknown_ref = store.associate(
        {"profile": "segformer", "raw_label": "chair"}, first.object_id, first.revision
    )["observation_id"]
    assert all(
        item["category"] == "unknown"
        for item in suggestions(catalog, store, observation_id=unknown_ref)[
            "candidates"
        ]
    )
    assert catalog.get(first.object_id) == first


def test_suggestion_review_binds_latest_operator_decision(
    catalog, tmp_path, monkeypatch
):
    from venom_module_vision.api import maps, objects, observations
    from venom_module_vision.object_observations import ObservationStore

    store = ObservationStore(tmp_path / "observations.sqlite")
    first = create(catalog)
    second = create(catalog, key="second")
    evidence = {"profile": "segformer", "raw_label": "chair"}
    decision = store.associate(evidence, first.object_id, first.revision)
    monkeypatch.setattr(maps, "_require_access", lambda request: None)
    monkeypatch.setattr(objects, "_object_catalog", lambda: catalog)
    monkeypatch.setattr(observations, "_store", lambda: store)
    app = FastAPI()
    app.include_router(routes.router)
    path = "/api/vision/v1/objects/suggestions"
    params = {
        "observation_id": decision["observation_id"],
        "decision_id": decision["decision_id"],
    }
    with TestClient(app, base_url="http://localhost") as client:
        before = store.path.read_bytes(), catalog.path.read_bytes()
        review = client.get(path, params=params)
        assert (
            review.status_code == 200 and review.headers["cache-control"] == "no-store"
        )
        data = review.json()
        assert data["decision_id"] == decision["decision_id"]
        assert data["catalog_revision"] == first.revision
        assert data["effects"] == "none"
        assert data["evidence_basis"] == "stored_category_mapping"
        assert (store.path.read_bytes(), catalog.path.read_bytes()) == before
        assert (
            client.get(path, params={**params, "decision_id": "invalid"}).status_code
            == 422
        )
        assert (
            client.get(
                path,
                params=params,
                headers={"Authorization": "Bearer smx2_" + "a" * 43},
            ).status_code
            == 403
        )
        store.revoke(decision["observation_id"], decision["decision_id"])
        assert client.get(path, params=params).status_code == 409
        assert (
            client.get(
                path, params={"observation_id": decision["observation_id"]}
            ).status_code
            == 409
        )
        current = store.associate(evidence, second.object_id, second.revision)
        assert client.get(path, params=params).status_code == 409
        new_params = {**params, "decision_id": current["decision_id"]}
        assert (
            client.get(path, params=new_params).json()["decision_id"]
            == current["decision_id"]
        )
        catalog.patch(
            second.object_id,
            PatchObject(
                expected_revision=second.revision,
                idempotency_key="archive",
                state="archived",
            ),
        )
        assert client.get(path, params=new_params).status_code == 409
