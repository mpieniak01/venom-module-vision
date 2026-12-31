"""A thin outline across a shared table edge under severe foreshortening."""

import cv2
import numpy as np
import pytest

from venom_module_vision.mission_recognition import recognize

BOX = (0, 0, 32, 48)


def thin_edges():
    y, x = np.mgrid[:48, :32]
    base = (
        np.where(y < 26, 62, 165)
        + 15 * np.cos(x * 0.22)
        + np.random.default_rng(16).integers(-14, 15, y.shape)
    )
    image = cv2.cvtColor(base.astype(np.uint8), cv2.COLOR_GRAY2BGR)
    cv2.ellipse(image, (16, 6), (12, 4), 0, 0, 360, (160, 155, 148), 1)
    cv2.ellipse(image, (16, 41), (10, 4), 0, 0, 360, (85, 85, 98), 1)
    cv2.line(image, (4, 6), (6, 41), (146, 148, 150))
    cv2.line(image, (28, 6), (26, 41), (195, 190, 185))
    cv2.line(image, (21, 12), (21, 34), (205, 215, 220))
    return image


def trapezoid(patch, scale, narrowing):
    _, _, w, h = BOX
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    target = corners.copy() - [w / 2, h / 2]
    target[:2, 0] *= 1 - max(narrowing, 0)
    target[2:, 0] *= 1 + min(narrowing, 0)
    target = np.float32(target * scale + [92, 93])
    matrix = cv2.getPerspectiveTransform(corners, target)
    scene = cv2.warpPerspective(
        patch, matrix, (184, 180), borderMode=cv2.BORDER_REPLICATE
    )
    return scene, np.r_[target.min(axis=0), target.max(axis=0)]


@pytest.mark.parametrize(
    "scale,narrowing",
    [(0.83, -0.53), (0.94, -0.61), (1.08, 0.53), (1.18, 0.61), (1.18, -0.61)],
)
def test_full_outline_instead_of_a_matching_strip(scale, narrowing):
    patch = thin_edges()
    scene, expected = trapezoid(patch, scale, narrowing)
    result = recognize(patch, scene, BOX)
    assert result["status"] == "matched"
    assert result["reason"] == "appearance_only"
    assert np.abs(expected - result["bbox"]).max() <= 5


def test_two_foreshortened_copies_have_no_unique_location():
    patch = thin_edges()
    left, _ = trapezoid(patch, 0.94, -0.61)
    right, _ = trapezoid(patch, 1.18, 0.61)
    result = recognize(patch, np.hstack([left, right]), BOX)
    assert result["status"] == "ambiguous"
    assert result["bbox"] is None


@pytest.mark.parametrize("narrowing", [-0.61, 0.61])
def test_hidden_details_do_not_confirm_a_projective_fit(narrowing):
    patch = thin_edges()
    scene, _ = trapezoid(patch, 1.18, narrowing)
    scene[74:94, 65:118] = 48
    result = recognize(patch, scene, BOX)
    assert result["status"] == "lost"
    assert result["bbox"] is None
