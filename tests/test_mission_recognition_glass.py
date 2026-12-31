"""Generated image tests for thin structures on shared high-contrast backgrounds."""

import cv2
import numpy as np
import pytest

from venom_module_vision.mission_recognition import recognize

BOX = (0, 0, 30, 48)


def glass(seed=12):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:48, :30]
    background = np.where(y < 26, 62, 165)
    vertical = 15 * np.cos(x * 0.22)
    noise = rng.integers(-12, 13, background.shape)
    base = np.clip(background + vertical + noise, 0, 255).astype(np.uint8)
    image = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)
    cv2.ellipse(image, (15, 6), (12, 4), 0, 0, 360, (160, 155, 148), 1)
    cv2.ellipse(image, (15, 41), (10, 4), 0, 0, 360, (85, 85, 98), 1)
    cv2.line(image, (3, 6), (5, 41), (146, 148, 150))
    cv2.line(image, (27, 6), (25, 41), (195, 190, 185))
    cv2.line(image, (21, 12), (21, 34), (205, 215, 220))
    return image


def decoy(seed=1):
    y = np.indices((48, 30))[0]
    v = np.where(y < 26, 62, 165)
    noise = np.random.default_rng(seed).integers(-14, 15, v.shape)
    image = np.clip(v + noise, 0, 255).astype(np.uint8)
    return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_shared_background_without_local_detail_is_inconclusive(seed):
    reference = glass()
    scene = np.full((220, 320, 3), 32, np.uint8)
    background = decoy(seed)
    # The table edge alone produces a high global normalized correlation.
    assert cv2.matchTemplate(background, reference, cv2.TM_CCOEFF_NORMED)[0, 0] > 0.75
    scene[33:81, 50:80] = background
    missing = recognize(reference, scene, BOX)
    assert missing["status"] == "lost" and missing["bbox"] is None
    scene[100:148, 200:230] = glass(seed)
    present = recognize(reference, scene, BOX)
    assert present["status"] == "matched"
    assert present["bbox"] == [200, 100, 230, 148]
    assert present["reason"] == "appearance_only"


@pytest.mark.parametrize("scale", [0.7, 1.0, 1.3])
def test_shared_background_and_a_second_glass_remain_ambiguous(scale):
    scene = np.full((220, 320, 3), 32, np.uint8)
    scene[33:81, 50:80] = decoy()
    scene[100:148, 200:230] = glass(1)
    second = cv2.resize(
        glass(6), None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
    )
    second = cv2.convertScaleAbs(second, alpha=0.72, beta=31)
    scene[70 : 70 + second.shape[0], 110 : 110 + second.shape[1]] = second
    result = recognize(glass(), scene, BOX)
    assert result["status"] == "ambiguous" and result["bbox"] is None


def remote(buttons):
    base = np.full((32, 76, 3), 110, np.uint8)
    cv2.rectangle(base, (0, 0), (73, 28), (34, 35, 36), -1)
    cv2.rectangle(base, (0, 0), (72, 27), (44, 46, 48), -1)
    for x in range(10, 68, 9):
        for y in (10, 16, 22):
            if buttons and x < 38 and y < 16:
                cv2.circle(base, (x, y), 3, (118, 123, 128), -1)
            else:
                cv2.circle(base, (x, y), 2, (60, 61, 62), -1)
    return base


@pytest.mark.parametrize("buttons", [False, True])
def test_similar_remote_with_different_button_contrast_is_not_a_clear_match(buttons):
    reference = remote(buttons)
    other = remote(not buttons)
    box = (0, 0, 76, 32)
    scene = np.full((120, 320, 3), 103, np.uint8)
    scene[60:92, 190:266] = other
    missing = recognize(reference, scene, box)
    assert missing["status"] == "lost" and missing["bbox"] is None
    # Similar geometry can still veto a unique match in the presence of both.
    scene[50:82, 50:126] = reference
    both = recognize(reference, scene, box)
    assert both["status"] == "ambiguous" and both["bbox"] is None
    scene[60:92, 190:266] = 103
    present = recognize(reference, scene, box)
    assert present["status"] == "matched"
    assert present["bbox"] == [50, 50, 126, 82]
