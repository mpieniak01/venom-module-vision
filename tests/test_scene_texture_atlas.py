import json
import struct

import cv2
import numpy as np
import pytest

from venom_module_vision.scene_texture_atlas import (
    build_texture_glb,
    texture_statistics,
)


def test_observed_texture_and_unobserved_geometry_are_preserved():
    points = np.float32([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]])
    faces = np.uint32([[0, 1, 2], [1, 3, 2]])
    colors = np.full((4, 3), 128, dtype=np.uint8)
    frames = np.int32([7, -1])
    uv = np.float32([[[3, 3], [24, 3], [3, 24]], [[0, 0], [0, 0], [0, 0]]])
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    image[:] = (20, 70, 220)
    valid, encoded = cv2.imencode(".png", image)
    assert valid
    glb = build_texture_glb(points, faces, colors, frames, uv, {7: encoded.tobytes()})
    magic, version, length = struct.unpack_from("<4sII", glb)
    assert (magic, version, length) == (b"glTF", 2, len(glb))
    json_size = struct.unpack_from("<I", glb, 12)[0]
    document = json.loads(glb[20 : 20 + json_size])
    binary = glb[28 + json_size :]
    fallback, textured = document["meshes"][0]["primitives"]
    assert "COLOR_0" in fallback["attributes"]
    assert document["accessors"][fallback["indices"]]["count"] == 3
    assert "TEXCOORD_0" in textured["attributes"]
    assert document["accessors"][textured["attributes"]["POSITION"]]["count"] == 3
    assert (
        document["materials"][textured["material"]]["pbrMetallicRoughness"][
            "baseColorTexture"
        ]["index"]
        == 0
    )
    view = document["bufferViews"][document["images"][0]["bufferView"]]
    pixels = cv2.imdecode(
        np.frombuffer(
            binary[view["byteOffset"] : view["byteOffset"] + view["byteLength"]],
            dtype=np.uint8,
        ),
        cv2.IMREAD_COLOR,
    )
    assert np.array_equal(pixels[3, 3], image[3, 3])
    stats = texture_statistics(points, faces, frames)
    assert stats["textured_triangles"] == 1
    assert stats["area_fraction"] == pytest.approx(0.5)
    assert stats["atlas_count"] == 1


def test_rejects_missing_image_for_observed_triangle():
    points = np.float32([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
    with pytest.raises(ValueError, match="invalid_texture_atlas_input"):
        build_texture_glb(
            points,
            np.uint32([[0, 1, 2]]),
            np.zeros((3, 3), np.uint8),
            np.int32([1]),
            np.zeros((1, 3, 2)),
            {},
        )
