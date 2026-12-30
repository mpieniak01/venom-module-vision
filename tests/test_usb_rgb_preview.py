"""Test the independent shared RGB preview without opening a physical camera."""

import io
import time
from contextlib import contextmanager
from threading import Event

import cv2
import numpy as np
import pytest
from test_usb_ir import raw
from test_usb_provider import INFO, fixture_process, until, wire

from venom_module_vision import usb_provider as usb
from venom_module_vision.usb_ir import FRAME, Sample


def color_frame(width=640, height=480, stamp=0):
    yuv = np.full((height * 3 // 2, width), 128, np.uint8)
    return FRAME.pack(width, height, stamp, yuv.size) + yuv.tobytes()


def sample_from(report, data=b""):
    return Sample.read(io.BytesIO(wire(report, data)), INFO["fingerprint"])


@pytest.mark.parametrize("status,skew", [("rgb_only", None), ("pair_skew", 55)])
def test_native_rgb_preview_without_valid_pair(status, skew):
    item = sample_from(
        {"status": status, "skew_ms": skew, "rgb_preview": True},
        color_frame(2592, 1944),
    )
    assert item.pair is None and item.rgb.size == (2592, 1944)
    jpeg, size = item.rgb.preview_jpeg()
    decoded = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    assert size == (1600, 1200)
    assert decoded.shape == (1200, 1600, 3)


def test_native_valid_pair_keeps_its_calibration_geometry():
    infrared = np.full((360, 640), 80, np.uint8)
    item = sample_from(
        {"status": "pair_valid", "skew_ms": 10},
        color_frame(2592, 1944)
        + FRAME.pack(640, 360, 10, infrared.size)
        + infrared.tobytes(),
    )
    assert item.rgb.size == item.pair.rgb_size == (2592, 1944)
    assert item.pair.rgb.shape == (480, 640, 3)
    assert item.pair.ir.shape == (480, 640)
    assert item.pair.ir[59, 0] == 0 and item.pair.ir[60, 0] == 80
    assert item.rgb.preview_jpeg()[1] == (1600, 1200)


def test_preview_never_invents_rgb_for_absent_sensor():
    item = sample_from({"status": "ir_only"})
    assert item.pair is None and item.rgb is None
    with pytest.raises(ValueError, match="invalid_usb_preview"):
        sample_from({"status": "ir_only", "rgb_preview": True})
    with pytest.raises(RuntimeError, match="closed"):
        sample_from({"status": "rgb_only", "rgb_preview": True})


def test_partial_rgb_size_is_checked_by_bridge(tmp_path, monkeypatch):
    fixture_process(
        tmp_path,
        monkeypatch,
        INFO,
        wire({"status": "rgb_only", "rgb_preview": True}, color_frame(1280, 720)),
    )
    with (
        usb.open_bridge(usb.StartUsb(), Event()) as (_, sample),
        pytest.raises(usb.BridgeError, match="profile_mismatch"),
    ):
        sample()


def test_color_timestamp_checked_across_partial_and_paired_frames(
    tmp_path, monkeypatch
):
    fixture_process(
        tmp_path,
        monkeypatch,
        INFO,
        wire({"status": "rgb_only", "rgb_preview": True}, color_frame(stamp=1))
        + wire({"status": "pair_valid", "skew_ms": 10}, raw(10)),
    )
    with usb.open_bridge(usb.StartUsb(), Event()) as (_, sample):
        assert sample().rgb.timestamp_ms == 1
        with pytest.raises(usb.BridgeError, match="disconnected"):
            sample()


def test_provider_publishes_cached_rgb_from_partial_capture(monkeypatch):
    manager = usb.UsbProvider()
    monkeypatch.setattr(usb, "bridge_available", lambda: True)
    item = sample_from({"status": "rgb_only", "rgb_preview": True}, color_frame())
    posts = []
    encode_calls = []
    original = type(item.rgb).preview_jpeg

    def counted(frame):
        encode_calls.append(1)
        return original(frame)

    @contextmanager
    def opened(config, stop):
        yield usb.BridgeInfo.model_validate(INFO), lambda: item

    monkeypatch.setattr(type(item.rgb), "preview_jpeg", counted)
    monkeypatch.setattr(usb, "open_bridge", opened)
    monkeypatch.setattr(usb, "_post", lambda *_args, **_kwargs: posts.append(1))
    first = manager.start(usb.StartUsb(fps=0.1))
    try:
        deadline = time.monotonic() + 2
        while manager.preview_sample() is None and time.monotonic() < deadline:
            time.sleep(0.01)
        jpeg, frame_id, received = manager.preview_sample()
        assert jpeg.startswith(bytes((255, 216)))
        assert frame_id[0] == first["session_id"]
        assert manager.preview_sample() == (jpeg, frame_id, received)
        snapshot = manager.status()
        assert snapshot["preview_rgb"]["fresh"]
        assert snapshot["preview_rgb"]["width"] == 640
        assert snapshot["preview_rgb"]["height"] == 480
        assert snapshot["statistics"]["valid_pairs"] == 0
        assert not posts
        assert len(encode_calls) == 1
        with pytest.raises(usb.BridgeError, match="fresh_usb_pair_required"):
            manager.latest_pair(first["session_id"])
    finally:
        manager.stop_session(first["session_id"])
        manager.thread.join(3)
    assert manager.preview_sample() is None
    assert manager.status()["preview_rgb"] is None


def test_rgb_watchdog_releases_non_streaming_provider(monkeypatch):
    manager = usb.UsbProvider()
    item = sample_from({"status": "ir_only"})
    monkeypatch.setattr(usb, "bridge_available", lambda: True)
    monkeypatch.setattr(usb, "_RGB_CAPTURE_TIMEOUT", 0.01)

    @contextmanager
    def opened(config, stop):
        yield usb.BridgeInfo.model_validate(INFO), lambda: item

    monkeypatch.setattr(usb, "open_bridge", opened)
    run = manager.start(usb.StartUsb())
    try:
        assert until(manager, "failed")["capture_status"] == "rgb_timeout"
        assert manager.preview_sample() is None
    finally:
        manager.stop_session(run["session_id"])
        manager.thread.join(3)
