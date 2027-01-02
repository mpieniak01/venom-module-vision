"""Native mesh visibility uses perspective-correct depth and rejects occlusion."""

from types import SimpleNamespace

import numpy as np

from venom_module_vision.scene_projection import scene_zbuffer


def test_foreground_occludes_background_and_unknown_remains_unknown():
    triangle = np.array([[-0.4, -0.4, 1], [0.4, -0.4, 1], [0, 0.4, 1]])
    points = np.vstack((triangle * 2, triangle))
    lens = SimpleNamespace(fx=40, fy=40, cx=32, cy=32)
    result, scale = scene_zbuffer(points, [[0, 1, 2], [3, 4, 5]], lens, 64, 64, size=64)
    assert scale == 1
    assert np.isclose(result[32, 32], 1)
    assert np.isinf(result[0, 0])


def test_depth_interpolation_and_near_plane_clipping():
    # Projected screen coordinates are (20, 20), (44, 20), (32, 44),
    # with optical depths 1, 2, 4 respectively.
    points = np.array([[-0.3, -0.3, 1], [0.6, -0.6, 2], [0, 1.2, 4]])
    lens = SimpleNamespace(fx=40, fy=40, cx=32, cy=32)
    result, _ = scene_zbuffer(points, [[0, 1, 2]], lens, 64, 64, size=64)
    assert np.isclose(result[28, 32], 1 / ((1 + 0.5 + 0.25) / 3))

    points[2] = [0, 0.0, -0.1]
    clipped, _ = scene_zbuffer(points, [[0, 1, 2]], lens, 64, 64, size=64)
    assert np.isfinite(clipped).any()
    assert clipped[np.isfinite(clipped)].min() >= 0.05 - 1e-6
