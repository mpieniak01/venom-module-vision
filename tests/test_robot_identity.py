import cv2
import numpy as np
import pytest

from venom_module_vision.robot_identity import detect_robots, save_reference


@pytest.fixture
def scene(tmp_path, monkeypatch):
    monkeypatch.setenv("VISION_ROBOT_DIR", str(tmp_path))
    img = np.zeros((128, 180, 3), np.uint8)
    img[:40, :80] = np.random.default_rng(42).integers(
        0, 200, (40, 80, 3), dtype=np.uint8
    )
    return img


def test_recognize_translation_scale_and_brightness(scene):
    assert detect_robots(scene) == []
    path = save_reference("loona", scene, [0, 0, 40, 40])
    assert path.stat().st_mode & 0o077 == 0
    assert cv2.imread(str(path)).shape == (40, 40, 3)
    save_reference("rider-pi", scene, [40, 0, 80, 40])
    image = np.zeros_like(scene)
    image[30:80, 12:62] = cv2.resize(scene[:40, :40], (50, 50)) + 15
    image[76:116, 105:145] = scene[:40, 40:80]
    loona, rider = detect_robots(image)
    assert loona["label"] == "loona" and loona["score"] > 0.99
    assert loona["bbox"] == [12, 30, 62, 80]
    assert rider == {"label": "rider-pi", "score": 1, "bbox": [105, 76, 145, 116]}


def test_ambiguous_dark_and_corrupt(scene):
    path = save_reference("loona", scene, [0, 0, 40, 40])
    assert detect_robots(scene // 16) == []
    assert detect_robots(np.zeros_like(scene)) == []
    assert detect_robots(scene[:20]) == []
    scene[80:120, :40] = scene[:40, :40]
    assert detect_robots(scene) == []
    scene[80:120, :40] = 0
    path.write_bytes(b"corrupted")
    assert detect_robots(scene) == []
    for label in ("loona", "rider-pi"):
        save_reference(label, scene, [0, 0, 40, 40])
    assert detect_robots(scene) == []


def test_bad_input(scene):
    with pytest.raises(ValueError):
        save_reference("../loona", scene, [0, 0, 40, 40])
    for bbox in ([-1, 0, 40, 40], [0, 0, 10, 10], [0, 60, 40, 120]):
        with pytest.raises(ValueError):
            save_reference("loona", scene, bbox)
