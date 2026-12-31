"""Conservative intersection of Quest triangles with vertical grid prisms."""

import numpy as np

from .spatial_map import MapDocument, MeshLayer, PolygonLayer

# Provisional obstacle band above the scan floor, not a certified chassis envelope.
_BAND = (0.02, 0.40)
_MAX_PAIRS = 750_000


def quest_mesh(doc: MapDocument, layer: PolygonLayer) -> dict:
    surfaces = []
    total = 0
    for mesh in doc.layers:
        if not isinstance(mesh, MeshLayer) or (
            mesh.source_id,
            mesh.source_revision,
            mesh.frame_id,
        ) != (layer.source_id, layer.source_revision, layer.frame_id):
            continue
        total += len(mesh.triangles)
        if mesh.status == "invalid" or total > 120_000:
            raise ValueError("invalid_mesh")
        surfaces.append((mesh.vertices, mesh.triangles))
    if not surfaces:
        return {}
    return {
        "mesh_band_m": list(_BAND),
        "_mesh": {"floor_y": min(p[1] for p in layer.vertices), "surfaces": surfaces},
    }


def _intersects(tri, half):
    # The broad phase already tested the three box axes. Check the plane
    # normal and all nine edge cross products, including vertical faces.
    edges = np.roll(tri, -1, axis=1) - tri
    hits = np.ones(len(tri), dtype=bool)

    def test(axis):
        projected = np.einsum("ijk,ik->ij", tri, axis)
        bound = (np.abs(axis) * half).sum(axis=1) + 1e-10
        hits[:] &= (projected.min(axis=1) <= bound) & (projected.max(axis=1) >= -bound)

    test(np.cross(edges[:, 0], edges[:, 1]))
    for edge in range(3):
        for unit in np.eye(3):
            test(np.cross(edges[:, edge], unit))
    return hits


def quest_obstacles(source, origin, step, width, height):
    mesh = source.get("_mesh")
    if mesh is None:
        return None
    mask = np.zeros((height, width), dtype=bool)
    half = np.array([step / 2, (_BAND[1] - _BAND[0]) / 2, step / 2])
    offset = [origin[0], mesh["floor_y"] + sum(_BAND) / 2, origin[1]]
    remaining = _MAX_PAIRS
    for vertices, faces in mesh["surfaces"]:
        tri = np.asarray(vertices, float)[np.asarray(faces, int)] - offset
        low, high = tri.min(axis=1), tri.max(axis=1)
        valid = (low[:, 1] <= half[1] + 1e-9) & (high[:, 1] >= -half[1] - 1e-9)
        limits = np.array([width, height])
        lo = np.clip(np.ceil(low[:, [0, 2]] / step - 0.5 - 1e-8), 0, limits).astype(int)
        hi = np.clip(
            np.floor(high[:, [0, 2]] / step + 0.5 + 1e-8), -1, limits - 1
        ).astype(int)
        size = np.maximum(0, hi - lo + 1)
        counts = size.prod(axis=1) * valid
        remaining -= int(counts.sum())
        if remaining < 0:
            raise ValueError("mesh_too_dense")
        index = np.repeat(np.arange(len(tri)), counts)
        flat = np.arange(len(index)) - np.repeat(np.cumsum(counts) - counts, counts)
        cols = lo[index, 0] + flat % size[index, 0]
        rows = lo[index, 1] + flat // size[index, 0]
        for start in range(0, len(index), 32768):
            chunk = slice(start, start + 32768)
            t = tri[index[chunk]]
            t[:, :, 0] -= cols[chunk, None] * step
            t[:, :, 2] -= rows[chunk, None] * step
            hits = _intersects(t, half)
            mask[rows[chunk][hits], cols[chunk][hits]] = True
    return mask
