"""Exercise the RGB/IR pipeline without physical cameras or recorded imagery."""

import io
from contextlib import contextmanager
import cv2
import numpy as np
import pytest

from scripts import usb_ir as cli
from venom_module_vision.frames import unpack
from venom_module_vision.sources import SOURCES
from venom_module_vision.usb_ir import FRAME, Alignment, Pair, BoardSession


def raw(ts=35):
    yuv = np.full((720, 640), 128, np.uint8)
    ir = np.full((360, 640), 80, np.uint8)
    return (
        FRAME.pack(640, 480, 0, yuv.size)
        + yuv.tobytes()
        + FRAME.pack(640, 360, ts, ir.size)
        + ir.tobytes()
    )


def test_wire_decode_and_reject_mismatch():
    pair = Pair.read(io.BytesIO(raw()), "key")
    assert pair.rgb.shape == (480, 640, 3)
    assert pair.ir[60, 0] == 80 and pair.ir[59, 0] == 0
    packet = pair.packet("usb_test", 1, "auto")
    assert packet.source_id == "rgbd" and packet.timestamps == {"ir": 35}
    assert packet.depth is None and packet.calibration is None
    with pytest.raises(RuntimeError, match="closed"):
        Pair.read(io.BytesIO(raw()[:-1]), "key")
    with pytest.raises(ValueError, match="unsynchronized_streams"):
        Pair.read(io.BytesIO(raw(36)), "key")
    for frame in [
        FRAME.pack(20000, 640, 0, 1),
        FRAME.pack(640, 480, 0, 5),
        FRAME.pack(640, 480, float("nan"), 460800),
    ]:
        with pytest.raises(ValueError, match="invalid_usb"):
            Pair.read(io.BytesIO(frame), "key")


def views():
    board = np.kron(
        (np.indices((7, 8)).sum(axis=0) % 2) * 255, np.ones((60, 60))
    ).astype(np.uint8)
    pixels = np.float32([[0, 0], [479, 0], [479, 419], [0, 419]])
    plane = np.float32([[-4, -3.5, 0], [4, -3.5, 0], [4, 3.5, 0], [-4, 3.5, 0]]) * 0.022
    lens = np.array([[520.0, 0, 320], [0, 520.0, 240], [0, 0, 1]])
    rand = np.random.default_rng(42)
    for i in range(30):
        rotation = rand.uniform(-0.35, 0.35, 3)
        shift = rand.uniform([-0.07, -0.04, 0.42], [0.07, 0.04, 0.57])
        pair = []
        for offset in (0, -0.03):
            points = cv2.projectPoints(
                plane, rotation, shift + [offset, 0, 0], lens, None
            )[0]
            m = cv2.getPerspectiveTransform(pixels, points)
            pair.append(cv2.warpPerspective(board, m, (640, 480), borderValue=150))
        yield Pair(
            cv2.cvtColor(pair[0], cv2.COLOR_GRAY2RGB),
            pair[1],
            i * 100,
            i * 100 + 10,
            "usb_fixture",
        )


def test_guided_calibration_live_and_device_binding(tmp_path, monkeypatch):
    iterator = views()
    first = next(iterator)
    session = BoardSession()
    assert "Przyjęto" in session.add(first)
    assert "Zmień" in session.add(first)
    assert len(session.samples) == 1
    with pytest.raises(ValueError, match="not_enough"):
        session.solve(22)

    @contextmanager
    def fixture():
        yield lambda: next(iterator)

    monkeypatch.setattr(cli, "camera", fixture)
    monkeypatch.setattr(cli.time, "sleep", lambda _s: None)
    rig = tmp_path / "rig.json"
    cli.main(["calibrate", "--out", str(rig)])
    profile = Alignment.model_validate_json(rig.read_bytes())
    assert profile.rig.rms_px < 1
    assert profile.rig.translation_m[0] == pytest.approx(-0.03, abs=0.003)
    with pytest.raises(ValueError, match="resolution"):
        first.packet("usb", 1, "auto", profile.model_copy(update={"device": "another"}))
    calls = []

    def post(packet, headers):
        calls.append(packet)
        return True

    monkeypatch.setattr(cli, "_post", post)
    cli.main(["live", "--rig", str(rig), "--frames", "2", "--fps", "10"])
    assert [p.sequence for p in calls] == [1, 2]
    frame = unpack(calls[0], SOURCES["rgbd"])
    assert frame.ir is not None and frame.calibration.intrinsics
    assert frame.depth is None and not frame.calibration.depth_aligned
    assert not frame.calibration.rectified and frame.calibration.baseline_m is None
    _, a = cv2.findChessboardCornersSB(
        cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2GRAY), (7, 6)
    )
    _, b = cv2.findChessboardCornersSB(frame.ir, (7, 6))
    assert np.abs(a[:, :, 1] - b[:, :, 1]).mean() < 1


def test_print_target(tmp_path):
    out = tmp_path / "target.pdf"
    cli.main(["board", "--out", str(out)])
    assert out.read_bytes().startswith(b"%PDF")
    with pytest.raises(SystemExit):
        cli.main(["board", "--out", str(out)])


def test_winrt_lifecycle(monkeypatch):
    class Stub:
        def __init__(self):
            self.stdin = io.BytesIO()
            self.stdout = io.BytesIO(bytes(32) + raw(10))
            self.waited = False

        def __enter__(self):
            return self

        def __exit__(self, *args):
            assert self.stdin.closed and self.stdout.closed and self.waited

        def wait(self, timeout):
            self.waited = True

    camera = Stub()

    def spawn(command, **kwargs):
        assert command[0] == "powershell.exe"
        return camera

    monkeypatch.setattr(cli.subprocess, "Popen", spawn)
    with cli.camera() as sample:
        assert sample().ir_ms == 10
        assert camera.stdin.getvalue() == b"\x01"
    camera = Stub()
    camera.stdout = io.BytesIO(b"")
    with pytest.raises(RuntimeError, match="Cannot open"):
        with cli.camera():
            pytest.fail("unavailable camera exposed")


def test_no_profile_on_missing_board(monkeypatch, tmp_path, capsys):
    @contextmanager
    def blank():
        yield lambda: Pair.read(io.BytesIO(raw()), "key")

    times = iter([10, 10, 12])
    monkeypatch.setattr(cli, "camera", blank)
    monkeypatch.setattr(cli.time, "sleep", lambda _s: None)
    monkeypatch.setattr(cli.time, "monotonic", lambda: next(times))
    out = tmp_path / "rig.json"
    with pytest.raises(SystemExit):
        cli.main(["calibrate", "--seconds", "1", "--out", str(out)])
    assert not out.exists()
    assert "Profil nie został zapisany" in capsys.readouterr().err


def test_overloaded_api_never_counts_skipped_pairs(monkeypatch, capsys):
    @contextmanager
    def pair():
        yield lambda: Pair.read(io.BytesIO(raw()), "key")

    monkeypatch.setattr(cli, "camera", pair)
    monkeypatch.setattr(cli, "_post", lambda *args: False)
    with pytest.raises(SystemExit):
        cli.main(["live", "--frames", "1"])
    assert "0/1" in capsys.readouterr().out


@pytest.mark.parametrize(
    "args",
    [
        ["live", "--fps", "0"],
        ["live", "--frames", "-2"],
        ["calibrate", "--seconds", "0", "--out", "never.json"],
    ],
)
def test_bad_options(args):
    with pytest.raises(SystemExit):
        cli.main(args)
