"""Appearance-only checks on generated BGR data, with no camera or model."""

import json

import cv2
import numpy as np
import pytest

from venom_module_vision import mission_recognition
from venom_module_vision.mission_recognition import recognize

BOX = (30, 25, 126, 97)


def texture(size=(96, 72), seed=12):
    w, h = size
    rng = np.random.default_rng(seed)
    patch = rng.integers(30, 145, (h, w, 3), dtype=np.uint8)
    for _ in range(32):
        position = tuple(map(int, rng.integers((0, 0), (w, h))))
        color = tuple(map(int, rng.integers(0, 255, 3)))
        cv2.circle(patch, position, int(rng.integers(2, h // 6)), color, -1)
    return patch


@pytest.fixture
def reference():
    image = np.full((240, 320, 3), 20, np.uint8)
    image[25:97, 30:126] = texture()
    return image


def place(image, patch, center, angle=0, scale=1):
    h, w = patch.shape[:2]
    matrix = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), angle, scale)
    matrix[:, 2] += np.asarray(center) - (w / 2, h / 2)
    cv2.warpAffine(
        patch, matrix, image.shape[1::-1], dst=image, borderMode=cv2.BORDER_TRANSPARENT
    )
    corners = cv2.boxPoints((center, (w * scale, h * scale), -angle))
    return np.concatenate((corners.min(axis=0), corners.max(axis=0)))


@pytest.mark.parametrize("size", [(640, 480), (1280, 720)])
@pytest.mark.parametrize("angle,scale", [(0, 1.0), (-22, 0.78), (17, 1.33), (29, 1.1)])
def test_rotation_scale_exposure_and_displacement(reference, size, angle, scale):
    w, h = size
    current = np.full((h, w, 3), 27, np.uint8)
    expected = place(current, texture(), (w - 140, h - 115), angle, scale)
    current = cv2.convertScaleAbs(current, alpha=0.71, beta=35)
    before = reference.copy(), current.copy()
    result = recognize(reference, current, BOX)
    assert result["status"] == "matched" and result["reason"] == "appearance_only"
    assert 0 < result["score"] <= 1 and json.loads(json.dumps(result)) == result
    assert np.max(np.abs(expected - result["bbox"])) <= 3
    assert np.array_equal(before[0], reference) and np.array_equal(before[1], current)


@pytest.mark.parametrize("distinct", [False, True])
def test_two_visual_copies_require_review(reference, distinct):
    current = np.full((480, 640, 3), 20, np.uint8)
    place(current, texture(), (100, 120))
    other = texture()
    if distinct:
        other[20:32, 22:42] = 0
        other = cv2.convertScaleAbs(other, alpha=0.84, beta=15)
    place(current, other, (420, 310), 15 if distinct else 0, 1.26 if distinct else 1)
    result = recognize(reference, current, BOX)
    assert result["status"] == "ambiguous" and result["bbox"] is None
    assert 0 < result["score"] <= 1


@pytest.mark.parametrize("size", [(128, 128), (40, 32), (240, 168)])
def test_native_noise_pattern_exact_translation(size):
    w, h = size
    patch = np.random.default_rng(16).integers(0, 255, (h, w, 3), dtype=np.uint8)
    current = np.full((480, 640, 3), 127, np.uint8)
    current[40 : 40 + h, 75 : 75 + w] = patch
    result = recognize(patch, current, (0, 0, w, h))
    assert result["status"] == "matched"
    assert result["bbox"] == [75, 40, 75 + w, 40 + h]


@pytest.mark.parametrize("case", ["empty", "different", "partial", "hidden"])
def test_missing_or_unobservable(reference, case):
    current = np.full((480, 640, 3), 20, np.uint8)
    if case == "different":
        place(current, texture(seed=57), (122, 167))
    if case == "partial":
        place(current, texture(), (620, 140))
    if case == "hidden":
        place(current, texture(), (200, 190))
        current[168:212, 168:232] = 20
    result = recognize(reference, current, BOX)
    assert result["status"] == "lost" and result["bbox"] is None
    assert 0 <= result["score"] <= 1


@pytest.mark.parametrize("kind", ["small", "flat", "ramp", "edge"])
def test_weak_reference(kind, reference):
    bbox = BOX
    if kind == "small":
        bbox = (45, 45, 56, 56)
    else:
        reference[:] = 64
        if kind == "ramp":
            reference[:] = np.arange(320, dtype=np.uint8)[None, :, None]
        if kind == "edge":
            reference[:, 70:] = 180
    result = recognize(reference, reference, bbox)
    assert result["status"] == "weak_reference" and result["bbox"] is None


@pytest.mark.parametrize(
    "box",
    [(-1, 0, 97, 96), (20, 21, 20, 45), (1, 1, 400, 320), (1, 2.1, 3, 4), (1, 2, 3)],
)
def test_invalid_box(reference, box):
    with pytest.raises(ValueError, match="recognition_bbox_invalid"):
        recognize(reference, reference, box)


@pytest.mark.parametrize(
    "image",
    [
        np.zeros((20, 20), np.uint8),
        np.zeros((0, 0, 3), np.uint8),
        np.zeros((20, 20, 3), float),
    ],
)
def test_invalid_input(reference, image):
    with pytest.raises(ValueError, match="recognition_bgr_required"):
        recognize(reference, image, BOX)


def test_thin_selection_is_unsupported():
    reference = np.tile(texture(), (1, 8, 1))
    result = recognize(reference, reference, (0, 0, 768, 38))
    assert result["status"] == "weak_reference"
    assert result["reason"] == "unsupported_aspect_ratio"


def test_tiny_current_image(reference):
    result = recognize(reference, reference[:8, :8], BOX)
    assert result["status"] == "lost" and result["bbox"] is None


def test_affine_fallback_preserves_reduced_seed_for_perspective(monkeypatch):
    patch = texture((256, 192))
    scene = np.zeros((320, 384, 3), np.uint8)
    pose = np.float64([[1, 0, 24], [0, 1, 16]])
    seen = []

    def fail_ecc(*args):
        raise cv2.error("no convergence")

    def perspective(target, reduced, seed):
        assert target.shape == (96, 128)
        assert reduced.shape == (160, 192)
        seen.append(seed.copy())

    monkeypatch.setattr(mission_recognition, "_proposals", lambda *_: [pose.copy()])
    monkeypatch.setattr(cv2, "findTransformECC", fail_ecc)
    monkeypatch.setattr(mission_recognition, "_perspective", perspective)
    recognize(patch, scene, (0, 0, 256, 192))
    np.testing.assert_array_equal(seen, [pose])


def test_native_noise_duplicates_on_different_grid_phases():
    patch = np.random.default_rng(16).integers(0, 255, (40, 40, 3), dtype=np.uint8)
    current = np.full((720, 1280, 3), 127, np.uint8)
    current[40:80, 75:115] = patch
    current[241:281, 398:438] = patch
    result = recognize(patch, current, (0, 0, 40, 40))
    assert result["status"] == "ambiguous" and result["bbox"] is None


def project(size, k, seed=12, scene=None, offset=(350, 170)):
    w, h = size
    ref = texture(size, seed)
    src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    quad = np.float32(
        [
            [[0.14, 0.08], [0.93, -0.18], [1.04, 1], [0.08, 0.82]],
            [[0.02, 0.08], [0.82, 0.20], [1.1, 0.85], [0.12, 1.10]],
            [[0.08, 0.12], [0.99, 0.18], [0.78, 1.09], [-0.18, 0.86]],
            [[0.28, -0.02], [1.01, 0.26], [0.84, 0.93], [-0.16, 1.04]],
        ][k]
    ) * np.float32([w, h]) + np.float32(offset)
    matrix = cv2.getPerspectiveTransform(src, quad)
    if scene is None:
        scene = np.full((480, 640, 3), 34, np.uint8)
    cv2.warpPerspective(
        ref, matrix, (640, 480), dst=scene, borderMode=cv2.BORDER_TRANSPARENT
    )
    expected = np.r_[quad.min(axis=0), quad.max(axis=0) + 1]
    return ref, scene, expected


@pytest.mark.parametrize(
    "size,k",
    [((160, 112), 0), ((96, 72), 1), ((48, 36), 2), ((32, 24), 3), ((24, 20), 0)],
)
def test_perspective_and_exposure(size, k):
    patch, scene, expected = project(size, k)
    scene = cv2.convertScaleAbs(scene, alpha=0.83, beta=25)
    result = recognize(patch, scene, (0, 0, *size))
    assert result["status"] == "matched"
    assert result["reason"] == "appearance_only"
    assert np.abs(expected - result["bbox"]).max() <= 3


@pytest.mark.parametrize("size", [(96, 72), (48, 36), (24, 20)])
@pytest.mark.parametrize("native", [True, False])
def test_two_different_perspectives_compete(size, native):
    patch, scene, _ = project(size, 0)
    if native:
        scene[200 : 200 + size[1], 100 : 100 + size[0]] = patch
    else:
        project(size, 2, scene=scene, offset=(100, 135))
    result = recognize(patch, scene, (0, 0, *size))
    assert result["status"] == "ambiguous" and result["bbox"] is None


@pytest.mark.parametrize("case", ["occlusion", "unrelated", "mirrored", "cropped"])
def test_warped_wrong_or_incomplete_patch_is_rejected(case):
    size = (48, 36)
    patch, scene, _ = project(size, 0)
    if case == "occlusion":
        scene[178:201, 364:394] = 34
    elif case == "unrelated":
        patch = texture(size, 777)
    elif case == "mirrored":
        scene = cv2.flip(scene, 1)
    else:
        scene = scene[:, :380]
    result = recognize(patch, scene, (0, 0, *size))
    assert result["status"] == "lost" and result["bbox"] is None
