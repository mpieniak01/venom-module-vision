"""Read the WebXR operator annotation sidecar against exact catalogue geometry."""

import numpy as np

from .spatial_map import MeshLayer, PolygonLayer

# A comparison tolerance for exported coordinates, not a physical error bound.
_TOLERANCE = 0.001


def _on_triangles(point, vertices, faces):
    triangles = vertices[faces]
    low = triangles.min(axis=1) - _TOLERANCE
    high = triangles.max(axis=1) + _TOLERANCE
    triangles = triangles[np.all((point >= low) & (point <= high), axis=1)]
    if not len(triangles):
        return False
    a = triangles[:, 0]
    u, v = triangles[:, 1] - a, triangles[:, 2] - a
    normal = np.cross(u, v)
    normal2 = np.sum(normal * normal, axis=1)
    valid = normal2 > 1e-20
    a, u, v, normal, normal2 = (
        a[valid],
        u[valid],
        v[valid],
        normal[valid],
        normal2[valid],
    )
    if not len(a):
        return False
    delta = point - a
    distance = np.sum(delta * normal, axis=1) / np.sqrt(normal2)
    beta = np.sum(np.cross(delta, v) * normal, axis=1) / normal2
    gamma = np.sum(np.cross(u, delta) * normal, axis=1) / normal2
    inside = (beta >= 0) & (gamma >= 0) & (beta + gamma <= 1)
    if np.any(inside & (np.abs(distance) <= _TOLERANCE)):
        return True
    # Outside the triangle, the closest point lies on one of its finite edges.
    for start, edge in ((a, u), (a, v), (a + u, v - u)):
        factor = np.clip(
            np.sum((point - start) * edge, axis=1) / np.sum(edge * edge, axis=1),
            0,
            1,
        )
        nearest = start + factor[:, None] * edge
        if np.any(np.linalg.norm(point - nearest, axis=1) <= _TOLERANCE):
            return True
    return False


def _on_polygon(point, vertices):
    import cv2

    centered = vertices - vertices[0]
    normal = np.cross(centered[:-1], centered[1:]).sum(axis=0)
    norm = np.linalg.norm(normal)
    if norm <= 1e-10:
        return False
    normal /= norm
    if np.max(np.abs(centered @ normal)) > _TOLERANCE:
        return False
    relative = point - vertices[0]
    if abs(relative @ normal) > _TOLERANCE:
        return False
    axis = int(np.argmax(np.abs(normal)))
    contour = np.delete(centered, axis, axis=1).astype(np.float32)
    target = np.delete(relative, axis)
    return cv2.pointPolygonTest(contour, tuple(target), True) >= -_TOLERANCE


def annotation_on_layer(position, layer):
    point = np.asarray(position, dtype=np.float64)
    if isinstance(layer, PolygonLayer):
        return _on_polygon(point, np.asarray(layer.vertices, dtype=np.float64))
    if isinstance(layer, MeshLayer):
        return _on_triangles(
            point,
            np.asarray(layer.vertices, dtype=np.float64),
            np.asarray(layer.triangles, dtype=np.int64),
        )
    return False
