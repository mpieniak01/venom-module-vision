from io import BytesIO
from types import SimpleNamespace
import re

import numpy as np
import pytest

from scripts import provider
from venom_module_vision.adapters import Capture
from venom_module_vision.frames import decode
from venom_module_vision.sources import Calibration, Packet


@pytest.fixture
def local(monkeypatch):
    state = SimpleNamespace(
        status=200, requests=[], opens=[], released=0, terminal=False
    )

    class Connection:
        def __init__(self, host, port, timeout):
            assert host == "127.0.0.1" and port == 8800 and timeout == 30

        def request(self, method, path, *, body, headers):
            assert method == "POST" and path == "/api/vision/v1/live"
            state.requests.append((Packet.model_validate_json(body), headers))

        def getresponse(self):
            return state

        def close(self):
            pass

    class Camera:
        def __init__(self, *args):
            state.opens.append(args)
            self.ready = True

        def isOpened(self):
            return True

        def read(self):
            if not self.ready:
                return False, None
            self.ready = False
            return True, np.full((64, 80, 3), [0, 0, 255], np.uint8)

        def release(self):
            state.released += 1

    monkeypatch.setattr(provider, "HTTPConnection", Connection)
    monkeypatch.setattr(provider.cv2, "VideoCapture", Camera)
    monkeypatch.setattr(provider.sys.stderr, "isatty", lambda: state.terminal)
    monkeypatch.delenv("VISION_RTSP_URL", raising=False)
    monkeypatch.delenv("VISION_AUTOMATION_TOKEN", raising=False)
    return state


def test_usb(local):
    for _ in range(2):
        provider.main(["usb", "--index", "2", "--frames", "1"])
    assert local.opens == [(2,), (2,)] and local.released == 2
    packet, headers = local.requests[0]
    assert packet.source_id == "usb" and packet.profile == "auto"
    assert packet.session_id != local.requests[1][0].session_id
    assert decode(packet.rgb, "rgb")[20, 20, 0] > 250
    assert headers == {"Content-Type": "application/json"}


def test_rtsp_automation_and_private_view(local, monkeypatch, capsys):
    url = "rtsp://operator:password@camera.invalid/stream"
    token = "trusted-" * 5
    monkeypatch.setenv("VISION_RTSP_URL", url)
    monkeypatch.setenv("VISION_AUTOMATION_TOKEN", token)
    monkeypatch.setattr(provider.sys.stderr, "isatty", lambda: True)
    provider.main(
        ["rtsp", "--remote", "--automation", "--profile", "hog", "--frames", "1"]
    )
    assert local.opens[0][0] == url
    packet, headers = local.requests[0]
    assert packet.source_id == "rtsp" and packet.profile == "hog"
    assert "password" not in packet.model_dump_json()
    assert headers["X-Vision-Automation"] == token
    key = headers["X-Vision-View"]
    assert re.fullmatch("[a-f0-9]{32}", key)
    captured = capsys.readouterr()
    assert key in captured.err
    assert (
        token not in captured.err + captured.out
        and "password" not in captured.err + captured.out
    )


@pytest.mark.parametrize(
    "args",
    [
        ["rtsp"],
        ["usb", "--remote"],
        ["usb", "--automation"],
        ["packets", "--automation"],
        ["usb", "--fps", "0"],
    ],
)
def test_bad_configuration(local, args):
    with pytest.raises(SystemExit):
        provider.main(args)
    assert not local.opens and not local.requests


def test_no_redirect(local):
    local.status = 307
    with pytest.raises(SystemExit):
        provider.main(["usb", "--frames", "1"])
    assert len(local.requests) == 1 and local.released == 1


def test_overload(local, capsys):
    local.status = 429
    provider.main(["usb", "--frames", "1"])
    assert "accepted 0" in capsys.readouterr().out
    assert len(local.requests) == 1


def test_calibrated_packets(local, monkeypatch):
    source = Capture("saved", 1, 100).usb(
        np.zeros((64, 64, 3), np.uint8),
        depth_mm=np.ones((64, 64), np.uint16),
        calibration=Calibration(depth_aligned=True),
        timestamps={"depth": 100},
    )
    data = (source.model_dump_json() + "\n").encode()
    monkeypatch.setattr(
        provider.sys, "stdin", SimpleNamespace(buffer=BytesIO(data + data))
    )
    with pytest.raises(SystemExit):
        provider.main(["packets", "--fps", "30"])
    assert not local.opens and len(local.requests) == 1
    packet, _ = local.requests[0]
    assert (
        packet.depth == source.depth
        and packet.session_id != "saved"
        and packet.profile == "auto"
    )


def test_smart_life_feed(local, monkeypatch):
    ok, raw = provider.cv2.imencode(".jpg", np.zeros((64, 80, 3), np.uint8))
    assert ok
    body = (
        b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
        + str(len(raw)).encode()
        + b"\r\n\r\n"
        + raw.tobytes()
        + b"\r\n"
    )
    stream = BytesIO(body)
    stream.status = 200
    stream.getheader = lambda *_: "multipart/x-mixed-replace; boundary=frame"
    original = provider.HTTPConnection

    class CameraApi:
        def request(self, method, path):
            assert method == "GET"
            assert path == "/api/v1/smart-home/devices/switch.cam/camera-analysis/live"

        def getresponse(self):
            return stream

        def close(self):
            assert stream.closed

    def connect(host, port, timeout):
        assert host == "127.0.0.1" and port == 8800
        return CameraApi() if timeout == 5 else original(host, port, timeout)

    monkeypatch.setattr(provider, "HTTPConnection", connect)
    monkeypatch.setenv("VISION_AUTOMATION_TOKEN", "a" * 32)
    provider.main(["xiaomi", "--entity", "switch.cam", "--frames", "1", "--automation"])
    assert stream.closed
    packet, headers = local.requests[0]
    assert packet.source_id == "xiaomi"
    assert headers["X-Vision-Automation"] == "a" * 32
    assert "switch.cam" not in packet.model_dump_json()
    with pytest.raises(SystemExit):
        provider.main(["xiaomi", "--entity", "switch.cam/../other"])


@pytest.mark.parametrize(
    "data", [b"", b"Content-Length: 0\r\n\r\n", b"Content-Length: 100\r\n\r\nabc"]
)
def test_bad_stream(data):
    camera = provider.SmartLifeCamera.__new__(provider.SmartLifeCamera)
    camera.stream = BytesIO(b"--frame\r\nContent-Type: image/jpeg\r\n" + data)
    assert camera.read() == (False, None)
