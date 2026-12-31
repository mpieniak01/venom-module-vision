from types import SimpleNamespace
import pytest
import numpy as np
from venom_module_vision import mission_quest_obstacles as mod
from venom_module_vision.spatial_map import MeshLayer, PolygonLayer


def source(vertices, **changes):
    attrs = dict(source_id="quest", source_revision="r1", frame_id="space")
    floor = PolygonLayer(
        **attrs,
        layer_id="floor",
        kind="polygon",
        vertices=[[0, 0, 0], [1, 0, 0], [0, 0, 1]],
    )
    mesh = MeshLayer(
        **{**attrs, **changes},
        layer_id="surface",
        kind="mesh",
        vertices=vertices,
        triangles=[[0, 1, 2]],
    )
    return mod.quest_mesh(SimpleNamespace(layers=[floor, mesh]), floor)


def mask(data):
    return mod.quest_obstacles(data, (0.05, 0.05), 0.1, 10, 10)


def test_clip_vertical_faces_floor_and_overhangs():
    wall = [[0.21, -0.5, -1], [0.21, 0.2, 0.4], [0.21, 0.1, 2]]
    result = mask(source(wall))
    assert np.all(result[:, 2]) and result.sum() == 10
    for y in (0, 0.41):
        assert not mask(source([[0, y, 0], [1, y, 0], [1, y, 1]])).any()
    assert not mask(source([[2, 0, 0], [2, 0.2, 0], [2, 0.2, 1]])).any()
    slope = mask(source([[0, 0, 0], [1, 1, 0], [0, 0, 1]]))
    assert slope[0, 2] and not slope[0, 6] and not slope[9, 3]


def test_mesh_ownership_and_bounds(monkeypatch):
    wall = [[0.1, 0, 0], [0.1, 1, 0], [0.1, 1, 1]]
    for changes in [
        dict(frame_id="other"),
        dict(source_id="other"),
        dict(source_revision="r2"),
    ]:
        assert mask(source(wall, **changes)) is None
    with pytest.raises(ValueError, match="invalid_mesh"):
        source(wall, status="invalid")
    monkeypatch.setattr(mod, "_MAX_PAIRS", 10)
    with pytest.raises(ValueError, match="mesh_too_dense"):
        mask(source(wall))
