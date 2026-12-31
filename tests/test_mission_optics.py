"""Synthetic edge traces, held views and metric diagnostics."""

import numpy as np
import pytest
from test_mission_rider_tilt import scene
from test_mission_vanishing import _scene
from venom_module_vision.mission_optics import (
    trace_edge,
    review_lens,
    corrected_segments,
    scene_models,
    floor_spans,
    pan_transfer,
)


def edges(shift=0):
    y, x = np.indices((200, 300))
    levels = [30 + shift, 70 + shift, 110 + shift, 155 + shift]
    image = np.zeros_like(y, dtype=np.uint8)
    for h in levels:
        image += (
            np.clip(100 + 70 * (y - h - 0.00018 * (x - 150) ** 2), 0, 200).astype(
                "uint8"
            )
            // 4
        )
    return image, [[25, h + 2, 275, h + 2] for h in levels]


def test_tracing_reversed_and_transposed():
    image, lines = edges()
    x, y = trace_edge(image, lines[0]).T
    assert np.max(abs(y - 30 - 0.00018 * (x - 150) ** 2)) < 0.1
    assert np.allclose(trace_edge(image.T, [32, 275, 32, 25]), np.c_[y, x])
    report = review_lens([(image, lines + [[12, 14, 25, 14]])], [edges(2)])
    assert report["training_edges"] == 4 and report["validation_edges"] == 4
    assert not report["accepted"] and report["selected_k"] == 0


def test_invalid_views():
    image, lines = edges()
    for test in (
        [(image.copy(), lines)],
        [(image[:-1], lines)],
        [(image.astype(float), lines)],
        [],
        [(image, [[1, 2, 3, 4]])],
        [(image, [[1, 2, 300, 4]])],
    ):
        with pytest.raises(ValueError):
            review_lens([(image, lines)], test)
    for frame, seg in [
        (image[:, :, None], lines[0]),
        (image, [0, 0, 40, 0]),
        (np.zeros_like(image), lines[0]),
        (image, [-1, 0, 10, 20]),
    ]:
        with pytest.raises(ValueError):
            trace_edge(frame, seg)


def test_recover_tilts():
    v, e = scene(0, 0)
    r, x = scene_models(
        dict(xiaomi=_scene(), rider=dict(verticals=v, parallel_edges=e)), 180, 0, 0
    )
    assert r["pitch_deg"] == pytest.approx(0, abs=1e-6)
    assert x["pitch_deg"] == pytest.approx(15)
    assert x["diagnostic_only"] and not r["posture_verified"]


def test_clipping_preserves_slope():
    p = corrected_segments([[0, 0, 99, 99]], (100, 100), -0.4)
    assert np.allclose(p, [[0, 0, 99, 99]])
    for seg in ([[0, 0, 1, 1]], [[0, 0, 0, 99]], [[1, 2]]):
        with pytest.raises(ValueError):
            corrected_segments(seg, (100, 100), -0.4)


def test_no_fitted_scale():
    a = np.array([[0, 0], [4, 0], [0, 3]])
    assert floor_spans(a, a[:, ::-1] + 20)["max_abs_cm"] == 0
    assert floor_spans(a, 2 * a)["median_abs_cm"] == 4
    with pytest.raises(ValueError):
        floor_spans(a, a[:1])


def test_rotated_camera():
    p = np.array([[30, 20], [90, 30], [10, 70], [80, 60]])
    cam = dict(principal_px=[50, 50], focal_px=99)
    q = np.c_[100 - p[:, 1], p[:, 0]]
    out, report = pan_transfer(p, q, [[75, 80]], cam, (100, 100), 0)
    assert np.allclose(out, [[80, 25]]) and report["max_px"] < 1e-9
    for points, f in [(p[:3], 99), (p, 0), (p * 0, 99)]:
        with pytest.raises(ValueError):
            pan_transfer(points, q, p, dict(cam, focal_px=f), (100, 100), 0)


def distorted_view(shift):
    y, x = np.indices((240, 320))
    k = -0.14
    r2 = ((x - 159.5) ** 2 + (y - 119.5) ** 2) / 40000
    corrected_y = 119.5 + (y - 119.5) / (1 + k * r2)
    image = np.zeros_like(y, dtype=np.uint8)
    lines = []
    for h in (30, 60, 90, 150, 180, 210):
        image += np.clip(16 + 20 * (corrected_y - h - shift), 0, 32).astype("uint8")
        row = int(np.argmin(abs(corrected_y[:, 80] - h - shift)))
        lines.append([40, row, 279, row])
    return image, lines


def test_independent_lens_check():
    a, b = distorted_view(0), distorted_view(2)
    report = review_lens([a], [b])
    assert report["accepted"]
    assert report["selected_k"] == pytest.approx(-0.14, abs=0.01)
    assert not report["metric_verified"]
    assert review_lens([a], [edges_same_shape()])["selected_k"] == 0


def edges_same_shape():
    image = np.zeros((240, 320), np.uint8)
    for i in [35, 70, 105, 140]:
        image[i:] += 40
    return image, [[20, i, 290, i] for i in (35, 70, 105, 140)]
