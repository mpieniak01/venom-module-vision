import json
import sys
import weakref
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from copy import deepcopy
from functools import partial
from subprocess import run
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from pydantic import ValidationError

from venom_module_vision.api import maps, routes
from venom_module_vision.locations import Locations, initial_locations, save_locations
from venom_module_vision.map_catalog import CatalogError, MapCatalog
from venom_module_vision.spatial_map import MapDocument, decode_map


@pytest.fixture
def grid():
    return {
        "schema_version": 1,
        "map_id": "home",
        "revision": "r1",
        "created_ms": 1000,
        "frame": {
            "id": "h40",
            "unit": "cell",
            "handedness": "unknown",
            "axes": ["image_right", "image_down", "normal"],
        },
        "sources": [{"source_id": "h40", "revision": "s1"}],
        "layers": [
            {
                "kind": "grid",
                "layer_id": "g",
                "source_id": "h40",
                "source_revision": "s1",
                "frame_id": "h40",
                "width": 2,
                "height": 2,
                "origin": [-3, 5],
                "step": 1,
                "cells": [-1, 0, 1, -1],
                "raw_cells_base64": "AAECAw==",
                "legend": {"0": "unknown"},
            }
        ],
    }


def qualified(grid):
    document = deepcopy(grid)
    document.update(status="validated")
    document["frame"].update(unit="m", handedness="right", axes=["x", "y", "z"])
    document["layers"][0].update(status="validated", step=0.05)
    return document


def test_grid_and_geometry_round_trip(grid):
    document = MapDocument.model_validate(grid)
    assert decode_map(document.encoded()) == document
    assert len(document.digest()) == 64
    layer = document.layers[0]
    grid["layers"][0]["data_sha256"] = layer.digest()
    assert MapDocument.model_validate(grid).layers[0].digest() == layer.digest()

    extension = {
        "source_id": "h40",
        "source_revision": "s1",
        "frame_id": "h40",
        "vertices": [[0, 0, 0], [1, 0, 0], [1, 1, 0]],
    }
    grid["layers"] += [
        {**extension, "layer_id": "surface", "kind": "polygon", "semantic": "floor"},
        {**extension, "layer_id": "mesh", "kind": "mesh", "triangles": [[0, 1, 2]]},
        {**extension, "layer_id": "points", "kind": "points"},
        {**extension, "layer_id": "cloud", "kind": "pointcloud"},
    ]
    assert len(MapDocument.model_validate(grid).layers) == 5


@pytest.mark.parametrize(
    "section,update,reason",
    [
        ("map", {"schema_version": 2}, "less_than_equal"),
        ("map", {"schema_version": True}, "int_type"),
        ("map", {"map_id": "../secret"}, "string_pattern_mismatch"),
        ("map", {"previous_revision": "r1"}, "self_referencing_revision"),
        ("map", {"status": "validated"}, "validated_map_requires_validated_layers"),
        ("map", {"metadata": {"secret": "a" * 65536}}, "metadata_too_large"),
        ("map", {"path": "/tmp/x"}, "extra_forbidden"),
        ("frame", {"axes": ["x", "-x", "z"]}, "invalid_frame_axes"),
        ("frame", {"unit": "cm"}, "literal_error"),
        ("frame", {"handedness": "other"}, "literal_error"),
        ("layer", {"frame_id": "unknown"}, "unknown_layer_frame"),
        ("layer", {"source_id": "unknown"}, "unknown_layer_source"),
        ("layer", {"width": 0}, "greater_than_equal"),
        ("layer", {"width": 2049}, "less_than_equal"),
        ("layer", {"width": 3}, "grid_cell_count_mismatch"),
        ("layer", {"cells": [-1, 2, 0, 0]}, "less_than_equal"),
        ("layer", {"step": -1}, "greater_than"),
        ("layer", {"origin": [1, 2, 3]}, "too_long"),
        ("layer", {"raw_cells_base64": "?!"}, "invalid_raw_grid"),
        ("layer", {"raw_cells_base64": "AA=="}, "raw_grid_cell_count_mismatch"),
        (
            "layer",
            {"status": "validated", "origin": None},
            "grid_origin_and_step_required",
        ),
        ("layer", {"status": "validated"}, "metric_frame_required"),
        ("layer", {"data_sha256": "0" * 64}, "layer_digest_mismatch"),
    ],
)
def test_invalid_document(grid, section, update, reason):
    target = {"map": grid, "frame": grid["frame"], "layer": grid["layers"][0]}
    target[section].update(update)
    with pytest.raises(ValidationError, match=reason):
        MapDocument.model_validate(grid)


def test_duplicate_ids_and_invalid_geometry(grid):
    grid["sources"].append(grid["sources"][0])
    with pytest.raises(ValidationError, match="duplicate_source_revision"):
        MapDocument.model_validate(grid)
    grid["sources"].pop()
    grid["layers"].append(grid["layers"][0])
    with pytest.raises(ValidationError, match="duplicate_layer_id"):
        MapDocument.model_validate(grid)
    grid["layers"].pop()
    extension = {
        "layer_id": "shape",
        "source_id": "h40",
        "source_revision": "s1",
        "frame_id": "h40",
        "vertices": [[0, 0, 0], [1, 0, 0], [1, 0, 0]],
    }
    grid["layers"].append({**extension, "kind": "polygon"})
    with pytest.raises(
        ValidationError, match="polygon_requires_three_distinct_vertices"
    ):
        MapDocument.model_validate(grid)
    for face in [[0, 1, 1], [0, 1, 3]]:
        grid["layers"][-1] = {
            **extension,
            "kind": "mesh",
            "triangles": [face],
        }
        with pytest.raises(ValidationError, match="invalid_triangle"):
            MapDocument.model_validate(grid)


def test_oversize(grid, monkeypatch):
    from venom_module_vision import spatial_map

    monkeypatch.setattr(spatial_map, "MAX_MAP_BYTES", 10)
    with pytest.raises(ValueError, match="map_too_large"):
        decode_map(json.dumps(grid).encode())
    with pytest.raises(ValueError, match="map_too_large"):
        MapDocument.model_validate(grid).encoded()


def test_catalogue_revisions_activation_and_reopen(grid, tmp_path):
    catalog = MapCatalog(tmp_path)
    assert catalog.active() is None
    assert catalog.summaries() == []
    first = catalog.import_map(MapDocument.model_validate(grid))
    assert catalog.get("home", "r1") == first
    assert catalog.summaries() == [first.summary()]
    assert first.summary()["layer_summaries"] == [
        {
            "layer_id": "g",
            "kind": "grid",
            "semantic": None,
            "source_id": "h40",
            "source_revision": "s1",
            "status": "pending",
        }
    ]
    assert first.summary()["sources"][0]["captured_ms"] is None

    grid["created_ms"] = 2000
    assert catalog.import_map(MapDocument.model_validate(grid)) == first
    with pytest.raises(CatalogError, match="map_not_validated"):
        catalog.activate("home", "r1")
    assert catalog.active() is None
    with pytest.raises(CatalogError, match="map_revision_conflict"):
        catalog.import_map(MapDocument.model_validate(qualified(grid)))

    document = qualified(grid)
    document.update(revision="r2", previous_revision="r1")
    second = catalog.import_map(MapDocument.model_validate(document))
    assert catalog.active() is None
    assert catalog.activate("home", "r2") == second
    reopened = MapCatalog(tmp_path)
    assert reopened.active() == second
    assert reopened.get("home", "r1") == first
    assert [item["revision"] for item in reopened.summaries()] == ["r1", "r2"]

    document.update(revision="r3", previous_revision="missing")
    with pytest.raises(CatalogError, match="previous_revision_not_found"):
        catalog.import_map(MapDocument.model_validate(document))
    assert catalog.active() == second
    with pytest.raises(CatalogError, match="map_not_found"):
        catalog.get("home", "r3")
    with pytest.raises(CatalogError, match="invalid_map_reference"):
        catalog.get("../secret", "r1")


def test_catalogue_corruption_and_escape(grid, tmp_path):
    catalog = MapCatalog(tmp_path / "catalog")
    catalog.import_map(MapDocument.model_validate(grid))
    stored_path = catalog._version("home", "r1")
    stored = json.loads(stored_path.read_text())
    stored["document"]["created_ms"] += 1
    stored_path.write_text(json.dumps(stored))
    with pytest.raises(CatalogError, match="map_storage_corrupt"):
        catalog.get("home", "r1")
    outside = tmp_path / "outside"
    outside.mkdir()
    (catalog.root / "versions" / "escape").symlink_to(outside, target_is_directory=True)
    with pytest.raises(CatalogError, match="invalid_map_reference"):
        catalog.get("escape", "r1")
    active = catalog.root / "active.json"
    active.write_text("{}")
    with pytest.raises(CatalogError, match="map_storage_corrupt"):
        catalog.active()

    second = deepcopy(grid)
    second["revision"] = "r2"
    pending = catalog.import_map(MapDocument.model_validate(second))
    active.write_text(pending.reference().model_dump_json())
    with pytest.raises(CatalogError, match="map_storage_corrupt"):
        catalog.active()


def test_catalogue_concurrent_import_and_interrupted_activation(
    grid, tmp_path, monkeypatch
):
    catalog = MapCatalog(tmp_path)
    first = MapDocument.model_validate(qualified(grid))
    other_data = qualified(grid)
    other_data["layers"][0]["cells"] = [0, 0, 0, 0]
    second = MapDocument.model_validate(other_data)

    def write(doc):
        try:
            return catalog.import_map(doc)
        except CatalogError as exc:
            assert str(exc) == "map_revision_conflict"
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(write, (first, second)))
    accepted = [item for item in results if item is not None]
    assert len(accepted) == 1
    assert catalog.get("home", "r1") == accepted[0]
    catalog.activate("home", "r1")
    next_grid = qualified(grid)
    next_grid.update(revision="r2", previous_revision="r1")
    catalog.import_map(MapDocument.model_validate(next_grid))

    def fail(_self, _target):
        raise OSError("interrupted")

    monkeypatch.setattr(type(tmp_path), "replace", fail)
    with pytest.raises(OSError):
        catalog.activate("home", "r2")
    assert catalog.active() == accepted[0]
    assert sorted(p.name for p in catalog.root.iterdir()) == ["active.json", "versions"]


@pytest.fixture
def map_client(monkeypatch, tmp_path):
    operations = []

    def same_origin(request):
        return request.headers.get("origin") == "http://localhost"

    transport = SimpleNamespace(
        is_localhost_request=lambda request: request.client.host == "127.0.0.1",
        is_same_origin_request=same_origin,
        require_operator_request=lambda request: None,
    )
    policy = SimpleNamespace(
        resolve_module_state_path=lambda **kwargs: tmp_path,
        ensure_module_mutation_allowed=lambda **kwargs: operations.append(kwargs),
    )
    monkeypatch.setitem(sys.modules, "venom_core.api.transport_access", transport)
    monkeypatch.setitem(sys.modules, "venom_core.core.module_data_policy", policy)
    app = FastAPI()
    app.include_router(routes.router)
    with TestClient(
        app, base_url="http://localhost", client=("127.0.0.1", 5001)
    ) as session:
        yield session, policy, operations


BASE = "/api/vision/v1/maps"


def test_map_api(grid, map_client):
    client, _policy, operations = map_client
    assert (
        client.get(BASE + "/schema").json()["properties"]["schema_version"]["maximum"]
        == 1
    )
    assert client.get(BASE).json() == {"maps": []}
    assert client.get(BASE + "/active").json() is None
    response = client.post(BASE + "/import", json=grid)
    assert (
        response.status_code == 200 and response.headers["cache-control"] == "no-store"
    )
    assert operations == [{"module_id": "vision", "operation_name": "import_map"}]
    ref = {"map_id": "home", "revision": "r1"}
    assert client.put(BASE + "/active", json=ref).status_code == 409
    assert client.get(BASE + "/home/r1").json()["document"]["map_id"] == "home"
    assert client.get(BASE + "/home/missing").status_code == 404
    assert client.get(BASE).json()["maps"][0]["revision"] == "r1"
    document = qualified(grid)
    document.update(revision="r2", previous_revision="r1")
    assert client.post(BASE + "/import", json=document).status_code == 200
    assert (
        client.put(BASE + "/active", json={**ref, "revision": "r2"}).status_code == 200
    )
    assert client.get(BASE + "/active").json()["document"]["revision"] == "r2"


def test_map_api_redaction_permissions_and_errors(grid, map_client, monkeypatch):
    client, policy, _ = map_client
    url = BASE + "/import"
    assert client.get(BASE, headers={"origin": "http://external"}).status_code == 403
    assert client.get(BASE, headers={"sec-fetch-site": "cross-site"}).status_code == 403
    assert client.get(BASE, headers={"host": "malicious.example"}).status_code == 403

    def refuse(_request):
        raise HTTPException(403, "secret_policy")

    transport = sys.modules["venom_core.api.transport_access"]
    with monkeypatch.context() as context:
        context.setattr(transport, "require_operator_request", refuse)
        response = client.get(BASE)
        assert response.status_code == 403 and "secret_policy" not in response.text
        assert response.headers["cache-control"] == "no-store"
    assert client.post(url, content="{}").status_code == 415
    response = client.post(url, json={**grid, "path": "hidden_path"})
    assert response.status_code == 422 and "hidden_path" not in response.text

    def deny(**kwargs):
        raise PermissionError("secret_policy")

    monkeypatch.setattr(policy, "ensure_module_mutation_allowed", deny)
    response = client.post(url, json=grid)
    assert response.status_code == 403 and "secret_policy" not in response.text
    monkeypatch.setattr(maps, "MAX_MAP_BYTES", 32)
    assert client.post(url, json=grid).status_code == 413

    def fail(**kwargs):
        raise OSError("secret_directory")

    monkeypatch.setattr(policy, "resolve_module_state_path", fail)
    response = client.get(BASE)
    assert response.status_code == 503 and "secret_directory" not in response.text


def test_operator_policy_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "venom_core.api.transport_access", None)
    with pytest.raises(HTTPException) as error:
        maps._require_access(SimpleNamespace())
    assert error.value.status_code == 503


def test_activation_auth_precedes_body_parsing_and_redacts(map_client):
    client, _policy, operations = map_client
    url = BASE + "/active"
    invalid = {"map_id": "home", "revision": {"private": "do_not_echo"}}
    response = client.put(url, headers={"origin": "http://external"}, json=invalid)
    assert response.status_code == 403
    assert response.headers["cache-control"] == "no-store"
    assert "do_not_echo" not in response.text

    response = client.put(url, json=invalid)
    assert response.status_code == 422
    assert response.headers["cache-control"] == "no-store"
    assert "do_not_echo" not in response.text

    response = client.put(
        url, content="malformed", headers={"content-type": "application/json"}
    )
    assert response.status_code == 422
    assert response.headers["cache-control"] == "no-store"
    assert client.put(url, content="{}").status_code == 415
    response = client.put(url, json={"map_id": "a" * 4096, "revision": "r1"})
    assert response.status_code == 413
    assert response.headers["cache-control"] == "no-store"
    assert operations == []
    assert client.get(url).json() is None

    schema = client.get("/openapi.json").json()["paths"][url]["put"]["requestBody"]
    assert schema["required"]
    assert set(schema["content"]["application/json"]["schema"]["required"]) == {
        "map_id",
        "revision",
    }


def test_normalized_map_size_is_bounded(grid, map_client, monkeypatch):
    from venom_module_vision import spatial_map

    client, _policy, _operations = map_client
    raw = json.dumps(grid, separators=(",", ":")).encode()
    assert len(MapDocument.model_validate(grid).encoded()) > len(raw)
    monkeypatch.setattr(spatial_map, "MAX_MAP_BYTES", len(raw))
    response = client.post(
        BASE + "/import", content=raw, headers={"content-type": "application/json"}
    )
    assert response.status_code == 413
    assert response.json()["detail"] == "map_too_large"
    assert response.headers["cache-control"] == "no-store"
    assert client.get(BASE).json() == {"maps": []}


def test_catalogue_distinguishes_metadata_json_types(grid, tmp_path):
    catalog = MapCatalog(tmp_path)
    grid["metadata"] = {"enabled": True}
    first = catalog.import_map(MapDocument.model_validate(grid))
    grid["created_ms"] += 1
    assert catalog.import_map(MapDocument.model_validate(grid)) == first

    grid["metadata"]["enabled"] = 1
    with pytest.raises(CatalogError, match="map_revision_conflict"):
        catalog.import_map(MapDocument.model_validate(grid))
    assert catalog.get("home", "r1") == first


def test_catalogue_cleanup_failure_does_not_change_publication_result(
    grid, tmp_path, monkeypatch, caplog
):
    catalog = MapCatalog(tmp_path)
    document = MapDocument.model_validate(qualified(grid))

    cleanup_attempts = []

    def fail_cleanup(path, **_kwargs):
        cleanup_attempts.append(path)
        raise PermissionError("private path")

    with monkeypatch.context() as context:
        context.setattr(type(tmp_path), "unlink", fail_cleanup)
        first = catalog.import_map(document)
        assert catalog.get("home", "r1") == first
        assert catalog.import_map(document) == first
        assert len(cleanup_attempts) == 2
        assert catalog.activate("home", "r1") == first
        assert len(cleanup_attempts) == 2
        assert catalog.active() == first

        conflicting = qualified(grid)
        conflicting["layers"][0]["cells"] = [0, 0, 0, 0]
        with pytest.raises(CatalogError, match="map_revision_conflict"):
            catalog.import_map(MapDocument.model_validate(conflicting))
    assert "cleanup failed" in caplog.text
    assert "private path" not in caplog.text


def test_registration_endpoint_uses_catalogue_and_operator_policy(grid, map_client):
    client, _, operations = map_client
    source = qualified(grid)
    target = qualified(grid)
    target["map_id"] = "target"

    def basis(document):
        result = client.post(BASE + "/import", json=document)
        assert result.status_code == 200
        return {
            "map_id": document["map_id"],
            "revision": document["revision"],
            "frame_id": document["frame"]["id"],
            "sha256": result.json()["sha256"],
            "unit": "m",
            "metric_verified": True,
        }

    def controls(prefix, points):
        return [
            {
                "point_id": f"{prefix}{i}",
                "source_xy": [x, y],
                "target_xy": [x + 2, y + 3],
            }
            for i, (x, y) in enumerate(points)
        ]

    payload = {
        "version": 1,
        "source": basis(source),
        "target": basis(target),
        "fit": controls("f", [(0, 0), (3, 0), (0, 3), (3, 3)]),
        "check": controls("c", [(1, 1), (2, 1), (1, 2)]),
        "max_fit_error_m": 0.05,
        "max_check_error_m": 0.05,
    }
    url = BASE + "/registration"
    assert (
        client.post(
            url, json=payload, headers={"origin": "http://external"}
        ).status_code
        == 403
    )
    response = client.post(url, json=payload)
    assert response.status_code == 200
    assert response.json()["status"] == "validated"
    assert response.json()["translation_m"] == pytest.approx([2, 3])
    assert [operation["operation_name"] for operation in operations] == [
        "import_map",
        "import_map",
    ]
    payload["target"]["sha256"] = "0" * 64
    assert client.post(url, json=payload).status_code == 422


def test_location_dictionary_from_saved_h40_map(grid, map_client, tmp_path):
    client, policy, operations = map_client
    policy.resolve_module_state_path = lambda **kwargs: tmp_path / kwargs["file_name"]
    grid["layers"][0]["metadata"] = {
        "adapter": "xiaomi.h40",
        "rooms": [
            {"id": "bedroom", "name": "Sypialnia"},
            {"id": "bathroom", "name": "Łazienka"},
        ],
    }
    catalog = MapCatalog(tmp_path / "spatial-maps")
    original = catalog.import_map(MapDocument.model_validate(grid))
    url = "/api/vision/v1/locations"
    initial = client.get(url).json()
    level = initial["buildings"][0]["levels"][0]
    assert [room["name"] for room in level["rooms"]] == ["Sypialnia", "Łazienka"]
    assert not (tmp_path / "locations.json").exists()
    updated = deepcopy(initial)
    updated["buildings"][0]["levels"][0]["name"] = "Parter"
    updated["buildings"][0]["levels"][0]["rooms"][0]["name"] = "Sypialnia główna"
    assert (
        client.put(url, json={"expected": initial, "updated": updated}).json()
        == updated
    )
    assert client.get(url).json() == updated
    assert (
        client.put(url, json={"expected": initial, "updated": initial}).status_code
        == 409
    )
    assert catalog.get(original.document.map_id, original.document.revision) == original
    assert operations[-1]["operation_name"] == "save_locations"
    invalid = deepcopy(updated)
    invalid["buildings"].append({**invalid["buildings"][0], "is_default": False})
    assert (
        client.put(url, json={"expected": updated, "updated": invalid}).status_code
        == 422
    )
    (tmp_path / "locations.json").write_bytes(b" " * (256 * 1024 + 1))
    assert client.get(url).status_code == 503


def test_location_defaults_require_one_unambiguous_salon(grid, tmp_path):
    catalog = MapCatalog(tmp_path / "maps")
    grid["layers"][0]["metadata"] = {
        "adapter": "xiaomi.h40",
        "rooms": [
            {"id": "a", "name": "Salon"},
            {"id": "b", "name": "salon"},
            {"id": "incomplete"},
            4,
        ],
    }
    catalog.import_map(MapDocument.model_validate(grid))
    first = initial_locations(catalog).buildings[0]
    assert first.is_default and first.levels[0].is_default
    assert [room.is_default for room in first.levels[0].rooms] == [False, False]
    grid.update(revision="r2", created_ms=2000)
    grid["layers"][0]["metadata"]["rooms"] = [{"id": "a", "name": "Salon"}]
    catalog.import_map(MapDocument.model_validate(grid))
    grid.update(
        map_id="second", revision="r1", building="annex", level="top", room="loft"
    )
    grid["layers"][0]["metadata"] = {}
    catalog.import_map(MapDocument.model_validate(grid))
    primary, secondary = initial_locations(catalog).buildings
    assert primary.levels[0].rooms[0].is_default
    assert secondary.levels[0].rooms[0].id == "loft"


@pytest.mark.parametrize(
    "content",
    [b"{", b'{"buildings":[{}]}', b" " * (256 * 1024 + 1)],
    ids=["corrupt", "invalid-schema", "oversized"],
)
def test_location_update_rejects_unreadable_store(map_client, tmp_path, content):
    client, policy, _ = map_client
    policy.resolve_module_state_path = lambda **kwargs: tmp_path / kwargs["file_name"]
    path = tmp_path / "locations.json"
    path.write_bytes(content)
    url = "/api/vision/v1/locations"
    result = client.put(url, json={"expected": {}, "updated": {}})
    assert result.status_code == client.get(url).status_code == 503
    assert result.json()["detail"] == "location_catalog_unavailable"
    assert path.read_bytes() == content


def test_location_update_distinguishes_invalid_request_and_access(map_client, tmp_path):
    client, policy, _ = map_client
    policy.resolve_module_state_path = lambda **kwargs: tmp_path / kwargs["file_name"]
    url = "/api/vision/v1/locations"
    expected = client.get(url).json()
    updated = deepcopy(expected)
    levels = updated["buildings"][0]["levels"]
    levels.append({"id": "second", "name": "II", "is_default": True})
    change = {"expected": expected, "updated": updated}
    assert client.put(url, json=change).status_code == 422
    levels.clear()
    rooms = [{"id": f"room{i}", "name": "x" * 128} for i in range(128)]
    for i in range(14):
        levels.append({"id": f"floor{i}", "name": "Floor", "rooms": rooms})
    assert client.put(url, json=change).status_code == 422

    def deny(**kwargs):
        raise PermissionError

    policy.ensure_module_mutation_allowed = deny
    assert (
        client.put(url, json={"expected": expected, "updated": {}}).status_code == 403
    )
    assert not (tmp_path / "locations.json").exists()


def _legacy_seed(grid, scopes, h40_rooms=None):
    documents = [
        MapDocument.model_validate(
            {**grid, "building": building, "level": level, "room": room}
        )
        for building, level, room in scopes
    ]
    if h40_rooms is not None:
        grid = deepcopy(grid)
        grid["layers"][0]["metadata"] = {"adapter": "xiaomi.h40", "rooms": h40_rooms}
        documents.append(MapDocument.model_validate(grid))
    records = [SimpleNamespace(document=doc) for doc in documents]
    return SimpleNamespace(records=lambda: iter(records))


def test_location_seed_caps_each_hierarchy_and_preserves_order(grid, caplog):
    scopes = (
        [(f"annex{i:02}", "ground", None) for i in range(65)]
        + [("home", f"floor{i:02}", None) for i in range(65)]
        + [("home", "level-unassigned", f"room{i:03}") for i in range(130)]
    )
    expected = initial_locations(_legacy_seed(grid, scopes))
    assert expected == initial_locations(_legacy_seed(grid, reversed(scopes)))
    assert len(expected.buildings) == 64
    assert expected.buildings[-1].id == "annex62"
    levels = expected.buildings[0].levels
    assert len(levels) == 64
    assert levels[-1].id == "floor62"
    assert len(levels[0].rooms) == 128
    assert levels[0].rooms[-1].id == "room127"
    assert "skipped 6 entries" in caplog.text
    assert "annex64" not in caplog.text
    assert Locations.model_validate_json(expected.model_dump_json()) == expected


def test_location_seed_caps_h40_before_legacy_scopes(grid, caplog):
    rooms = [{"id": f"h{i}", "name": f"Room {i}"} for i in range(129)]
    rooms[0]["name"] = rooms[-1]["name"] = "Salon"
    catalog = _legacy_seed(grid, [("home", "level-unassigned", "legacy")], rooms)
    level = initial_locations(catalog).buildings[0].levels[0]
    assert [room.id for room in level.rooms] == [f"h{i}" for i in range(128)]
    assert not any(room.is_default for room in level.rooms)
    assert "skipped 2 entries" in caplog.text


def test_location_seed_breaks_h40_timestamp_ties_deterministically(grid):
    records = []
    for revision in ["r1", "r2"]:
        doc = {**grid, "revision": revision}
        rooms = [{"id": revision, "name": "Salon"}]
        records.extend(_legacy_seed(doc, [], rooms).records())
    catalog = SimpleNamespace(records=lambda: iter(records))
    initial = initial_locations(catalog)
    records.reverse()
    assert initial_locations(catalog) == initial
    assert initial.buildings[0].levels[0].rooms[0].id == "r2"


def test_location_seed_always_fits_utf8_storage_budget(grid, tmp_path, caplog):
    scopes = [
        ("home", f"floor{level}", f"room{i:03}" + "x" * 121)
        for level in range(9)
        for i in range(128)
    ]
    rooms = [{"id": f"h{i}", "name": "Ł" * 128} for i in range(100)]
    catalog = _legacy_seed(grid, scopes, rooms)
    seed = initial_locations(catalog)
    assert seed == initial_locations(_legacy_seed(grid, reversed(scopes), rooms))
    assert "size limits" in caplog.text
    path = tmp_path / "locations.json"
    assert save_locations(path, catalog, seed, seed) == seed
    assert 255 * 1024 < path.stat().st_size <= 256 * 1024
    assert Locations.model_validate_json(path.read_bytes()) == seed


def test_room_map_bindings_two_zones_and_revisions(grid, map_client, tmp_path):
    client, policy, operations = map_client
    policy.resolve_module_state_path = lambda **kwargs: tmp_path / kwargs["file_name"]
    grid["layers"][0]["metadata"] = {
        "adapter": "xiaomi.h40",
        "rooms": [{"id": "living", "name": "Salon"}, {"id": "bed", "name": "Pokój"}],
    }
    catalog = MapCatalog(tmp_path / "spatial-maps")
    first = catalog.import_map(MapDocument.model_validate(grid))
    grid["revision"] = "r2"
    grid["previous_revision"] = "r1"
    second = catalog.import_map(MapDocument.model_validate(grid))
    url = "/api/vision/v1/room-map-bindings"
    empty = client.get(url)
    assert empty.json() == {"revision": 0, "bindings": []}
    assert empty.headers["cache-control"] == "no-store"
    path = tmp_path / "room-map-bindings.json"
    assert not path.exists()
    directory = client.get("/api/vision/v1/locations").json()
    building = directory["buildings"][0]
    level = building["levels"][0]

    def binding(ref, room_id, zone_id=None):
        return {
            "map": ref.model_dump(),
            "room": {
                "building_id": building["id"],
                "level_id": level["id"],
                "room_id": room_id,
            },
            "zone_layer_id": "g" if zone_id else None,
            "zone_id": zone_id,
        }

    rows = [
        binding(first.reference(), "living", "living"),
        binding(first.reference(), "bed", "bed"),
        binding(second.reference(), "living"),
    ]
    change = {"expected_revision": 0, "bindings": rows}
    response = client.put(url, json=change)
    assert response.status_code == 200 and client.get(url).json() == response.json()
    assert response.json() == {"revision": 1, "bindings": rows}
    assert operations[-1]["operation_name"] == "save_room_map_bindings"
    assert (
        Locations.model_validate_json(
            (tmp_path / "locations.json").read_bytes()
        ).model_dump()
        == directory
    )
    # A newer H40 import must not invalidate previously bound room IDs.
    newer = deepcopy(grid)
    newer.update(revision="r3", previous_revision="r2", created_ms=2000)
    newer["layers"][0]["metadata"]["rooms"] = []
    catalog.import_map(MapDocument.model_validate(newer))
    assert client.get("/api/vision/v1/locations").json() == directory
    assert client.put(url, json=change).status_code == 409
    assert (
        client.put(url, json={**change, "expected_revision": 1}).json()
        == response.json()
    )
    assert catalog.active() is None
    assert catalog.get("home", "r1") == first
    assert catalog.get("home", "r2") == second
    assert catalog.import_map(MapDocument.model_validate(grid)) == second

    renamed = deepcopy(directory)
    renamed["buildings"][0]["levels"][0]["rooms"][0]["name"] = "Nowy salon"
    assert (
        client.put(
            "/api/vision/v1/locations", json={"expected": directory, "updated": renamed}
        ).status_code
        == 200
    )
    assert client.get(url).json() == response.json()
    assert client.put(
        url, json={"expected_revision": 1, "bindings": rows[:1]}
    ).json() == {"revision": 2, "bindings": rows[:1]}

    for invalid in (
        rows + [rows[0]],
        rows + [binding(first.reference(), "living")],
        [binding(first.reference(), "living", "unknown")],
        [binding(first.reference(), "unknown")],
        [{**rows[0], "zone_layer_id": None}],
        [{**rows[0], "map": {**rows[0]["map"], "sha256": "0" * 64}}],
        [{**rows[0], "map": {**rows[0]["map"], "revision": "missing"}}],
    ):
        assert (
            client.put(
                url, json={"expected_revision": 2, "bindings": invalid}
            ).status_code
            == 422
        )
    assert client.get(url).json() == {"revision": 2, "bindings": rows[:1]}
    assert client.put(url, json={"expected_revision": 2, "bindings": []}).json() == {
        "revision": 3,
        "bindings": [],
    }
    assert client.get(url, headers={"origin": "http://external"}).status_code == 403
    assert (
        client.put(url, headers={"origin": "http://external"}, json=change).status_code
        == 403
    )
    path.write_text("{}broken")
    assert client.get(url).status_code == 503
    assert client.put(url, json=change).status_code == 503


def _write_binding_in_worker(path, locations, maps, change, _):
    from venom_module_vision.room_map_bindings import BindingConflict, save_bindings

    try:
        return save_bindings(path, locations, maps, change)
    except BindingConflict:
        return None


@pytest.mark.parametrize("executor", [ThreadPoolExecutor, ProcessPoolExecutor])
def test_room_binding_polygon_and_concurrent_write(grid, tmp_path, executor):
    from venom_module_vision.room_map_bindings import (
        BindingUpdate,
        RoomMapBinding,
        read_bindings,
    )

    polygon = {
        "kind": "polygon",
        "layer_id": "zone",
        "source_id": "h40",
        "source_revision": "s1",
        "frame_id": "h40",
        "vertices": [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
    }
    grid.update(building="house", level="ground", room="living")
    grid["layers"].append(polygon)
    maps = MapCatalog(tmp_path / "maps")
    record = maps.import_map(MapDocument.model_validate(grid))
    path = tmp_path / "bindings.json"
    locations = tmp_path / "locations.json"
    binding = RoomMapBinding(
        map=record.reference(),
        room={"building_id": "house", "level_id": "ground", "room_id": "living"},
        zone_layer_id="zone",
    )
    change = BindingUpdate(expected_revision=0, bindings=[binding])

    write = partial(_write_binding_in_worker, path, locations, maps, change)
    with executor(max_workers=2) as pool:
        results = list(pool.map(write, (0, 1)))
    assert results.count(None) == 1
    assert read_bindings(path).bindings == [binding]


def test_location_lock_is_shared_by_processes(tmp_path):
    from venom_module_vision.locations import location_lock

    path = tmp_path / "locations.json"
    code = """
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path
import sys
with Path(sys.argv[1]).open("a+b") as stream:
    try:
        flock(stream.fileno(), LOCK_EX | LOCK_NB)
    except BlockingIOError:
        sys.exit(7)
"""
    with location_lock(path):
        assert (
            run(
                [sys.executable, "-c", code, str(path.with_suffix(".lock"))],
                check=False,
            ).returncode
            == 7
        )
    assert (
        run(
            [sys.executable, "-c", code, str(path.with_suffix(".lock"))], check=False
        ).returncode
        == 0
    )


def test_binding_validation_keeps_only_needed_map_metadata(grid, tmp_path, monkeypatch):
    from venom_module_vision.room_map_bindings import RoomMapBinding, _validate_bindings

    maps = MapCatalog(tmp_path / "maps")
    grid.update(building="home", level="ground", room="living")
    original = maps.import_map(MapDocument.model_validate(grid)).reference()
    grid.update(revision="r2", previous_revision="r1")
    later = maps.import_map(MapDocument.model_validate(grid)).reference()
    directory = initial_locations(maps)
    room = {"building_id": "home", "level_id": "ground", "room_id": "living"}
    bindings = [RoomMapBinding(map=ref, room=room) for ref in (original, later)]
    get = maps.get
    records = []

    def checked_get(*key):
        assert all(record() is None for record in records)
        record = get(*key)
        records.append(weakref.ref(record))
        return record

    monkeypatch.setattr(maps, "get", checked_get)
    _validate_bindings(bindings, directory, maps)
    assert len(records) == 2
    assert all(record() is None for record in records)

    # The first invalid entry determines the result, regardless of a later
    # corrupted map or a repeated reference near the end of the request.
    def corrupt_get(*key):
        if key == (later.map_id, later.revision):
            raise CatalogError("map_storage_corrupt")
        return checked_get(*key)

    monkeypatch.setattr(maps, "get", corrupt_get)
    bad = bindings[0].model_copy(update={"zone_layer_id": "missing"})
    with pytest.raises(ValueError, match="unknown_map_zone"):
        _validate_bindings([bad, bindings[1], bindings[0]], directory, maps)
    with pytest.raises(CatalogError, match="map_storage_corrupt"):
        _validate_bindings([bindings[0], bindings[1], bad], directory, maps)
