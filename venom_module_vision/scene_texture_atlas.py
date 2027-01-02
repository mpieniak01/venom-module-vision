"""Package observed RGB triangle projections into an embedded glTF texture atlas."""

import math
import struct

import cv2
import numpy as np

from .spatial_map import canonical_json

# Each tile has a two-pixel margin filled from the nearest barycentric edge.
# This avoids sampling adjacent triangles when the image is linearly filtered.
_TILE = 24
_MARGIN = 2
_GRID = 4096 // _TILE
_CAPACITY = _GRID**2


def texture_statistics(points, faces, face_frame_ids):
    face_frame_ids = np.asarray(face_frame_ids)
    textured = face_frame_ids >= 0
    triangles = np.asarray(points, dtype=np.float64)[faces]
    areas = (
        np.linalg.norm(
            np.cross(
                triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
            ),
            axis=1,
        )
        * 0.5
    )
    total = float(areas.sum())
    measured = float(areas[textured].sum())
    count = int(textured.sum())
    return {
        "textured_triangles": count,
        "total_triangles": len(faces),
        "textured_area_m2": measured,
        "total_area_m2": total,
        "area_fraction": measured / total if total else 0.0,
        "atlas_count": math.ceil(count / _CAPACITY),
        "tile_size_px": _TILE,
        "source_frames": len(np.unique(face_frame_ids[textured])),
    }


def _barycentric_tile():
    y, x = np.indices((_TILE, _TILE), dtype=np.float32)
    side = _TILE - 1 - 2 * _MARGIN
    b = (x - _MARGIN) / side
    c = (y - _MARGIN) / side
    weights = np.maximum(np.stack((1 - b - c, b, c), axis=-1), 0)
    return weights / weights.sum(axis=-1, keepdims=True)


class _Glb:
    def __init__(self):
        self.chunks, self.views, self.accessors = [], [], []
        self.images, self.textures, self.materials, self.primitives = [], [], [], []
        self.offset = 0

    def view(self, raw):
        self.views.append(
            {"buffer": 0, "byteOffset": self.offset, "byteLength": len(raw)}
        )
        padded = raw + b"\x00" * (-len(raw) % 4)
        self.chunks.append(padded)
        self.offset += len(padded)
        return len(self.views) - 1

    def accessor(self, data, component, kind, **metadata):
        self.accessors.append(
            {
                "bufferView": self.view(data.tobytes()),
                "componentType": component,
                "count": len(data),
                "type": kind,
                **metadata,
            }
        )
        return len(self.accessors) - 1

    def positions(self, data):
        return self.accessor(
            data.astype("<f4"),
            5126,
            "VEC3",
            min=data.min(axis=0).tolist(),
            max=data.max(axis=0).tolist(),
        )

    def material(self, name, texture=None):
        pbr = {"metallicFactor": 0.0, "roughnessFactor": 1.0}
        if texture is not None:
            pbr["baseColorTexture"] = {"index": texture}
        self.materials.append(
            {
                "name": name,
                "doubleSided": True,
                "pbrMetallicRoughness": pbr,
                "extensions": {"KHR_materials_unlit": {}},
            }
        )
        return len(self.materials) - 1

    def texture(self, image):
        valid, encoded = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        if not valid:
            raise ValueError("texture_atlas_encoding_failed")
        self.images.append(
            {"bufferView": self.view(encoded.tobytes()), "mimeType": "image/png"}
        )
        self.textures.append({"source": len(self.images) - 1, "sampler": 0})
        return len(self.textures) - 1

    def encode(self):
        document = {
            "asset": {"version": "2.0"},
            "scene": 0,
            "scenes": [{"nodes": [0]}],
            "nodes": [{"mesh": 0}],
            "meshes": [{"primitives": self.primitives}],
            "materials": self.materials,
            "extensionsUsed": ["KHR_materials_unlit"],
            "buffers": [{"byteLength": self.offset}],
            "bufferViews": self.views,
            "accessors": self.accessors,
        }
        if self.images:
            document.update(
                images=self.images,
                textures=self.textures,
                samplers=[
                    {
                        "magFilter": 9729,
                        "minFilter": 9729,
                        "wrapS": 33071,
                        "wrapT": 33071,
                    }
                ],
            )
        encoded = canonical_json(document)
        encoded += b" " * (-len(encoded) % 4)
        binary = b"".join(self.chunks)
        return (
            b"glTF"
            + struct.pack("<II", 2, 28 + len(encoded) + len(binary))
            + struct.pack("<I4s", len(encoded), b"JSON")
            + encoded
            + struct.pack("<I4s", len(binary), b"BIN\x00")
            + binary
        )


def _untextured(glb, points, faces, colors):
    if not len(faces):
        return
    vertices, remapped = np.unique(faces.ravel(), return_inverse=True)
    srgb = colors[vertices] / 255.0
    linear = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    rgba = np.column_stack(
        (
            np.rint(linear * 255).astype(np.uint8),
            np.full(len(vertices), 255, dtype=np.uint8),
        )
    )
    glb.primitives.append(
        {
            "attributes": {
                "POSITION": glb.positions(points[vertices]),
                "COLOR_0": glb.accessor(rgba, 5121, "VEC4", normalized=True),
            },
            "indices": glb.accessor(remapped.astype("<u4"), 5125, "SCALAR"),
            "mode": 4,
            "material": glb.material("Vertex color or unobserved surface"),
        }
    )


def _textured(glb, points, faces, frame_ids, uv_pixels, depths_m, images):
    count = len(faces)
    columns = min(_GRID, math.ceil(math.sqrt(count)))
    rows = math.ceil(count / columns)
    width, height = columns * _TILE, rows * _TILE
    image = np.full((height, width, 3), 128, dtype=np.uint8)
    weights = _barycentric_tile().reshape(-1, 3)
    positions = points[faces].reshape(-1, 3)
    offsets = (
        np.column_stack((np.arange(count) % columns, np.arange(count) // columns))
        * _TILE
    )
    tile_end = _TILE - 1 - _MARGIN
    corners = np.array([[_MARGIN, _MARGIN], [tile_end, _MARGIN], [_MARGIN, tile_end]])
    uv = ((offsets[:, None, :] + corners + 0.5) / [width, height]).astype("<f4")

    # Decode each original image once per atlas, then sample the actual source
    # triangle. Tile barycentrics represent 3D surface points. Interpolate
    # homogeneous camera coordinates, then divide by the interpolated optical depth.
    for frame_id in np.unique(frame_ids):
        raw = images[int(frame_id)]
        source = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        if source is None:
            raise ValueError("texture_source_decode_failed")
        for index in np.flatnonzero(frame_ids == frame_id):
            triangle = uv_pixels[index]
            if (
                not np.isfinite(triangle).all()
                or np.any(triangle < 0)
                or np.any(triangle >= [source.shape[1], source.shape[0]])
            ):
                raise ValueError("texture_source_uv_out_of_bounds")
            weighted_depth = weights * depths_m[index]
            sample = (weighted_depth @ triangle) / weighted_depth.sum(
                axis=1, keepdims=True
            )
            sample = sample.reshape(_TILE, _TILE, 2).astype(np.float32)
            tile = cv2.remap(
                source, sample, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )
            x, y = offsets[index]
            image[y : y + _TILE, x : x + _TILE] = tile

    glb.primitives.append(
        {
            "attributes": {
                "POSITION": glb.positions(positions),
                "TEXCOORD_0": glb.accessor(uv.reshape(-1, 2), 5126, "VEC2"),
            },
            "mode": 4,
            "material": glb.material("Observed RGB atlas", glb.texture(image)),
        }
    )


def build_texture_glb(
    points, faces, colors, face_frame_ids, face_uv_px, face_depth_m, images
) -> bytes:
    """Use only captured pixels for observed triangles and preserve unknown faces."""
    points = np.asarray(points)
    faces = np.asarray(faces)
    colors = np.asarray(colors)
    frame_ids = np.asarray(face_frame_ids)
    uv = np.asarray(face_uv_px)
    depths = np.asarray(face_depth_m)
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or not np.isfinite(points).all()
        or colors.shape != points.shape
        or colors.dtype != np.uint8
        or faces.ndim != 2
        or faces.shape[1] != 3
        or not len(faces)
        or not np.issubdtype(faces.dtype, np.integer)
        or faces.min() < 0
        or faces.max() >= len(points)
        or frame_ids.shape != (len(faces),)
        or not np.issubdtype(frame_ids.dtype, np.integer)
        or uv.shape != (len(faces), 3, 2)
        or depths.shape != (len(faces), 3)
        or not np.isfinite(depths[frame_ids >= 0]).all()
        or np.any(depths[frame_ids >= 0] <= 0)
        or not set(np.unique(frame_ids[frame_ids >= 0])).issubset(images)
    ):
        raise ValueError("invalid_texture_atlas_input")
    glb = _Glb()
    _untextured(glb, points, faces[frame_ids < 0], colors)
    textured = np.flatnonzero(frame_ids >= 0)
    for start in range(0, len(textured), _CAPACITY):
        batch = textured[start : start + _CAPACITY]
        _textured(
            glb,
            points,
            faces[batch],
            frame_ids[batch],
            uv[batch],
            depths[batch],
            images,
        )
    return glb.encode()
