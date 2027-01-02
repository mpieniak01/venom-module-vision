"""Derived room models preserve display orientation and immutable references."""

from hashlib import sha256

import numpy as np
import pytest

from venom_module_vision import robot_room_model as models
from venom_module_vision.room_reference_layout import QuestGroupModel


def test_cabinet_orientation_is_independent_of_horizontal_endpoint_order():
    floor = [[0, 0], [1, 0], [1, 1], [0, 1]]
    layout = {
        "cabinet_front": [[0, 0], [1, 0]],
        "floor": floor,
        "rug_visible_area": floor,
        "furniture": [],
        "h40_contours": [],
        "rug_edges": [],
        "rug_pattern": [],
        "rider": {"position": [0, 0], "heading_point": [0, 1]},
        "room": {},
        "quest": {},
        "h40": {},
    }
    supplement = {
        "floor": floor,
        "furniture": [],
        "transform": {"rotation": np.eye(3).tolist(), "translation_m": [0, 0, 0]},
        "group_model": {},
        "fit": {},
    }
    document = {"layers": []}
    forward = models.derive_robot_model(layout, supplement, document, document)
    layout["cabinet_front"].reverse()
    reverse = models.derive_robot_model(layout, supplement, document, document)
    assert np.allclose(forward["target_to_grid_rotation"], [[0, -1], [1, 0]])
    assert forward["target_to_grid_rotation"] == reverse["target_to_grid_rotation"]
    assert forward["planning_grid"] == reverse["planning_grid"]
    assert forward["fixed_start"] == reverse["fixed_start"]


@pytest.fixture
def model(tmp_path):
    hashes = {}
    for key, name in (
        ("layout", "room-reference-layout.json"),
        ("supplement", "room-quest-supplement.json"),
    ):
        data = b"{}"
        (tmp_path / name).write_bytes(data)
        hashes[key + "_sha256"] = sha256(data).hexdigest()
    group = {
        "group_id": "a" * 64,
        "result_id": "b" * 64,
        "group_sha256": "c" * 64,
        "map_ref": {"map_id": "room", "revision": "r1", "sha256": "d" * 64},
        "glb_sha256": "e" * 64,
        "colored_vertices": 100,
    }
    return {
        **hashes,
        "group_model": group,
        "navigation_qualified": False,
        "architectural_surfaces": [
            {
                "source": "group_scene",
                "layer_id": "floor",
                "vertices_right_up_back_m": [[0.123456789, 0.123456789, 0.123456789]]
                * 15000,
            },
        ],
    }


@pytest.mark.parametrize(
    "texture",
    [None, {"area_fraction": 0.5, "textured_area_m2": 1.0, "total_area_m2": 2.0}],
)
def test_large_model_and_optional_reference_fields_round_trip(tmp_path, model, texture):
    if texture is not None:
        model["group_model"]["texture"] = texture
    expected = QuestGroupModel.model_validate(model["group_model"]).model_dump(
        mode="json"
    )
    target = models.store_robot_model(tmp_path, model)
    assert target.stat().st_size > 512 * 1024
    assert target.with_suffix(".obj").exists()
    assert models.read_robot_model(tmp_path, expected) == model
    wrong_reference = {**expected, "glb_sha256": "f" * 64}
    assert models.read_robot_model(tmp_path, wrong_reference) is None


def test_oversized_model_is_rejected_before_publication(tmp_path, model, monkeypatch):
    monkeypatch.setattr(models, "MAX_ROBOT_MODEL_BYTES", 512 * 1024)
    with pytest.raises(ValueError, match="robot_room_model_too_large"):
        models.store_robot_model(tmp_path, model)
    assert not (tmp_path / "robot-room-models").exists()
