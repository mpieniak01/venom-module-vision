import cv2
import numpy as np
import pytest
from PIL import Image

from scripts import calibrate
from venom_module_vision.adapters import Capture
from venom_module_vision.calibration import Camera, Rig, fit
from venom_module_vision.depth import stereo
from venom_module_vision.frames import unpack
from venom_module_vision.sources import SOURCES, Packet


def rig(kind="stereo", **kwargs):
    cam = Camera(width=320, height=180, fx=200, fy=200, cx=160, cy=90)
    values = {
        "kind": kind,
        "first": cam,
        "second": cam,
        "rotation": tuple(map(tuple, np.eye(3))),
        "translation_m": (-0.08, 0.0, 0.0),
    }
    return Rig(**(values | kwargs))


def test_stereo():
    a = np.random.default_rng(42).integers(0, 256, (180, 320, 3), np.uint8)
    packet = rig().packet(
        Capture("stereo", 1, 100), a, np.roll(a, -8, axis=1), second_ms=101
    )
    frame = unpack(packet, SOURCES["quest"])
    np.testing.assert_array_equal(frame.rgb, a)
    assert frame.calibration.rectified
    assert np.median(stereo(frame)[:, 100:-20]) == pytest.approx(2, abs=0.02)


def test_rgbd_projection_occlusion():
    depth = np.zeros((180, 320), np.uint16)
    depth[90, 140] = 1000
    depth[90, 148] = 2000
    depth[90, 319] = 2000
    rgb = np.zeros((180, 320, 3), np.uint8)
    packet = rig("rgbd").packet(Capture("test", 1, 0), rgb, depth, second_ms=0)
    frame = unpack(packet, SOURCES["rgbd"])
    assert np.count_nonzero(frame.depth) == 1
    assert frame.depth[90, 156] == 1000
    assert frame.calibration.depth_aligned
    with pytest.raises(ValueError, match="expected_uint16"):
        rig("rgbd").packet(
            Capture("test", 1, 0), rgb, depth.astype(np.uint8), second_ms=0
        )
    with pytest.raises(ValueError, match="unsynchronized_streams"):
        rig("rgbd").packet(Capture("test", 1, 0), rgb, depth, second_ms=36)


def test_profile_rejection():
    with pytest.raises(ValueError, match="horizontal"):
        rig(translation_m=(0.05, 0.0, 0.0))
    with pytest.raises(ValueError, match="invalid_rotation"):
        rig(rotation=tuple(map(tuple, -np.eye(3))))
    with pytest.raises(ValueError, match="need_six_pairs"):
        fit("stereo", [], grid=(7, 6), square_m=0.03)


def board_views():
    board = np.kron(
        (np.indices((7, 8)).sum(axis=0) % 2) * 255, np.ones((60, 60))
    ).astype(np.uint8)
    pixels = np.float32([[0, 0], [479, 0], [479, 419], [0, 419]])
    plane = np.float32([[-4, -3.5, 0], [4, -3.5, 0], [4, 3.5, 0], [-4, 3.5, 0]]) * 0.03
    K = np.array([[520.0, 0, 320], [0, 520.0, 240], [0, 0, 1.0]])
    rng = np.random.default_rng(42)
    for i in range(9):
        rotation = rng.uniform(-0.35, 0.35, 3)
        shift = rng.uniform([-0.05, -0.05, 0.55], [0.07, 0.05, 0.80])
        views = []
        for offset in (0, -0.06):
            points = cv2.projectPoints(
                plane, rotation, shift + [offset, 0, 0], K, None
            )[0]
            warp = cv2.getPerspectiveTransform(pixels, points)
            views.append(cv2.warpPerspective(board, warp, (640, 480), borderValue=150))
        yield views


def test_fit_real_solver_and_apply_cli(tmp_path):
    profile = tmp_path / "rig.json"
    args = [
        "fit",
        "stereo",
        "--grid",
        "7",
        "6",
        "--square-m",
        "0.03",
        "--out",
        str(profile),
    ]
    for i, pair in enumerate(board_views()):
        args.append("--pair")
        for j, array in enumerate(pair):
            path = tmp_path / f"{i}-{j}.png"
            Image.fromarray(array).save(path)
            args.append(str(path))
    calibrate.main(args)
    calculated = Rig.model_validate_json(profile.read_bytes())
    assert calculated.rms_px < 1
    assert calculated.translation_m[0] == pytest.approx(-0.06, abs=0.004)
    out = tmp_path / "packet.json"
    calibrate.main(
        [
            "apply",
            str(profile),
            *args[-2:],
            "--session",
            "test",
            "--sequence",
            "1",
            "--first-ms",
            "50",
            "--second-ms",
            "52",
            "--out",
            str(out),
        ]
    )
    packet = Packet.model_validate_json(out.read_bytes())
    assert packet.source_id == "quest"
    assert packet.calibration.rectified
    assert packet.calibration.baseline_m == pytest.approx(0.06, abs=0.005)
