"""PC editing and two synthetic camera streams against the same real catalogue."""

import sqlite3
from contextlib import closing

from test_object_catalog import point, put
from test_object_observations import frame, packet

from venom_module_vision.map_catalog import MapCatalog
from venom_module_vision.object_catalog import ObjectCatalog
from venom_module_vision.object_contracts import (
    CreateObject,
    PatchObject,
    RevertObject,
    SetPlacement,
)
from venom_module_vision.object_observations import (
    ManualLink,
    ObservationBuffer,
    ObservationStore,
)

ITEMS = (
    ("chair", "Krzesło przy oknie"),
    ("chair", "Krzesło przy drzwiach"),
    ("table", "Stół"),
    ("computer", "Laptop"),
    ("lamp", "Lampa"),
)


def _edit_room(tmp_path, record, points):
    maps = MapCatalog(tmp_path / "maps")
    catalog = ObjectCatalog(tmp_path / "objects.sqlite3", maps)
    room = record.document.room or "simulation"
    saved = []
    for (category, name), position in zip(ITEMS, points[:5], strict=True):
        create = CreateObject(
            category_id=category,
            display_name=name,
            room_id=room,
            idempotency_key=f"create-{len(saved)}",
            initial_placement=point(
                record, geometry={"kind": "point", "point": position}
            ),
        )
        item = catalog.create(create)
        assert catalog.create(create) == item
        assert item.current_placement.map == record.reference()
        saved.append(item)
    ids = [item.object_id for item in saved]
    assert len(set(ids)) == 5
    reopened = ObjectCatalog(catalog.path, MapCatalog(tmp_path / "maps"))
    assert {item.object_id for item in reopened.list(room_id=room)["objects"]} == set(
        ids
    )
    assert reopened.get_many(ids) == saved
    moved = reopened.place(
        ids[0],
        SetPlacement(
            **point(record, geometry={"kind": "point", "point": points[5]}),
            expected_revision=1,
            idempotency_key="move",
        ),
    )
    assert moved.current_placement.geometry.point == points[5]
    reverted = reopened.revert(
        ids[0],
        RevertObject(expected_revision=2, target_revision=1, idempotency_key="undo"),
    )
    assert reverted.current_placement.geometry == saved[0].current_placement.geometry
    assert reopened.get_many(ids[1:]) == saved[1:]
    return reopened, [reverted, *saved[1:]]


def _check_previews(tmp_path, catalog, items):
    buffer = ObservationBuffer()
    store = ObservationStore(tmp_path / "observations.sqlite3")

    def receive(source, sequence):
        sample = packet(sequence).model_copy(
            update={"source_id": source, "device_id": f"{source}-test"}
        )
        result = frame(sample, "new_track" if sequence == 1 else "tracker_match")
        # A second instance of the same class in each frame.
        other = {"track_id": 2, "bbox": [160, 20, 220, 90]}
        result["objects"].append({**result["objects"][0], **other})
        states = result["diagnostics"]["object_states"]
        states.append({**states[0], **other, "instance_id": "w1:2"})
        buffer.receive(sample, result, "epoch", lambda: catalog)
        return result

    for source in ("usb", "quest"):
        first = receive(source, 1)
        for track, item in enumerate(items[:2], start=1):
            assert first["objects"][track - 1]["association_status"] == "unknown"
            link = ManualLink(
                frame_ref=first["frame_ref"],
                object_id=item.object_id,
                catalog_revision=item.revision,
                track_id=track,
            )
            buffer.link(link, store, catalog)
        assert [row["catalog_object_id"] for row in receive(source, 2)["objects"]] == [
            item.object_id for item in items[:2]
        ]
    renamed = catalog.patch(
        items[0].object_id,
        PatchObject(
            expected_revision=items[0].revision,
            idempotency_key="rename",
            display_name="Krzesło niebieskie",
        ),
    )
    for source in ("usb", "quest"):
        current = receive(source, 3)["objects"]
        for row, item in zip(current, (renamed, items[1]), strict=True):
            assert row["catalog_object_id"] == item.object_id
            assert row["object_display_name"] == item.display_name
            assert row["label"] == "chair"
    for item in items[:2]:
        history = store.history(item.object_id, 50)
        assert len(history) == 2
        assert {event["evidence"]["frame_ref"]["source_id"] for event in history} == {
            "usb",
            "quest",
        }
    return [renamed, *items[1:]]


def _check_backup(tmp_path, catalog, items):
    backup = tmp_path / "backup.sqlite3"
    with (
        closing(sqlite3.connect(catalog.path)) as source,
        closing(sqlite3.connect(backup)) as target,
    ):
        source.backup(target)
    restored = ObjectCatalog(backup, MapCatalog(tmp_path / "maps"))
    assert len(restored.list()["objects"]) == 5
    for item in items:
        key = item.object_id
        assert restored.get(key) == item
        assert restored.history(key) == catalog.history(key)
        assert restored.placements(key) == catalog.placements(key)
    assert restored.maps.active() is None


def test_room_editor_and_two_camera_previews(tmp_path):
    record = put(MapCatalog(tmp_path / "maps"))
    points = [[index / 10, 0, 0] for index in range(6)]
    catalog, items = _edit_room(tmp_path, record, points)
    renamed = _check_previews(tmp_path, catalog, items)
    _check_backup(tmp_path, catalog, renamed)
