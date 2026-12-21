"""Adapter tests without cameras or network access."""

from base64 import b64decode
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest

from venom_module_vision.adapters import Capture, replay, rider
from venom_module_vision.frames import encoded, unpack
from venom_module_vision.sources import MAX_BODY, SOURCES, Calibration, Packet, Pose

RGB = np.zeros((80, 120, 3), np.uint8)
RGB[:, :, 0] = 220
JPEG = b64decode(encoded(RGB, jpeg=True))
sample = Capture("a", 1, 1000)


@pytest.mark.parametrize("source", ["loona", "xiaomi"])
def test_snapshot(source):
    pose = Pose(frame="base", pan_deg=0, tilt_deg=10)
    pkt = sample.snapshot(source, JPEG, pose=pose, pose_ms=990)
    assert b64decode(pkt.rgb) == JPEG
    assert unpack(pkt, SOURCES[source]).pose["tilt_deg"] == 10
    with pytest.raises(ValueError, match="timestamp"):
        sample.snapshot(source, JPEG, pose=pose)


def test_wrong_media_or_source():
    with pytest.raises(ValueError, match="invalid_jpeg"):
        sample.snapshot("loona", b"not an image")
    with pytest.raises(ValueError, match="unsupported"):
        sample.snapshot("rider", JPEG)


def test_usb_and_decoder_color_order():
    for pkt in [sample.usb(RGB), sample.rtsp(RGB[:, :, ::-1])]:
        np.testing.assert_array_equal(unpack(pkt, SOURCES[pkt.source_id]).rgb, RGB)
    with pytest.raises(ValueError, match="invalid_bgr"):
        sample.rtsp(RGB[:, :, 0])


def test_depth_and_ir_preserve_sensor_units():
    mm = np.full(RGB.shape[:2], 1850, np.uint16)
    timestamps = {"depth": 998, "ir": 1005}
    aligned = Calibration(depth_aligned=True)
    pkt = sample.usb(
        RGB, depth_mm=mm, ir=mm + 500, calibration=aligned, timestamps=timestamps
    )
    f = unpack(pkt, SOURCES["rgbd"])
    np.testing.assert_array_equal(f.depth, mm)
    np.testing.assert_array_equal(f.ir, mm + 500)
    with pytest.raises(ValueError, match="stream_size_mismatch"):
        sample.usb(RGB, depth_mm=mm[:70])
    with pytest.raises(ValueError, match="invalid_depth"):
        sample.usb(RGB, depth_mm=mm.astype(float))
    with pytest.raises(ValueError, match="registered"):
        sample.usb(RGB, depth_mm=mm, timestamps={"depth": 990})


def test_quest_pose_and_stereo_timing():
    pose = Pose(frame="local", orientation=[0, 0, 0, 1])
    pkt = sample.quest(
        RGB, right=RGB, pose=pose, timestamps={"right": 1009, "pose": 985}
    )
    f = unpack(pkt, SOURCES["quest"])
    np.testing.assert_array_equal(f.right, RGB)
    assert f.pose["orientation"] == [0, 0, 0, 1]
    with pytest.raises(ValueError, match="unsynchronized"):
        sample.quest(RGB, right=RGB, timestamps={"right": 1040})
    with pytest.raises(ValueError, match="stream_size_mismatch"):
        sample.quest(RGB, right=RGB[:75])


def test_rider_contract(monkeypatch):
    # The independent Vision package also runs without an installed Rider plugin.
    sibling = Path(__file__).resolve().parents[2] / "venom-module-rider"
    if sibling.is_dir():
        monkeypatch.syspath_prepend(str(sibling))
    native = pytest.importorskip("venom_module_rider.stream_contract")

    def headers(epoch=2, revision=1):
        source = native.SourceDescription(
            camera_session="streamA",
            sequence=3,
            transport_epoch=epoch,
            pipeline_revision=revision,
            frame_id="streamA-3",
            sha256=sha256(JPEG).hexdigest(),
            contract_version=1,
            frame_age_ms=4,
            captured_monotonic_ns=1_000_000_000,
            encoded_width=120,
            encoded_height=80,
            image_transform={"rotation": 90, "flip_h": False, "flip_v": False},
        )
        return native.source_headers(native.NativeFrame(source, JPEG, 1.0), 1.01)

    packet = rider(JPEG, headers())
    assert (packet.source_id, packet.sequence, packet.captured_ms) == ("rider", 3, 1000)
    assert unpack(packet, SOURCES["rider"]).rgb.shape == (120, 80, 3)
    assert packet.session_id != rider(JPEG, headers(epoch=3)).session_id
    assert packet.session_id != rider(JPEG, headers(revision=2)).session_id
    with pytest.raises(ValueError, match="stream_hash_mismatch"):
        rider(JPEG + b"x", headers())
    with pytest.raises(ValueError, match="inconsistent_rider_headers"):
        rider(JPEG, {**headers(), "x-rider-sequence": "2"})
    with pytest.raises(ValueError, match="invalid_rider_frame"):
        rider(JPEG, {**headers(), "x-rider-stale": "true"})


def test_recording_reader():
    first = sample.usb(RGB)
    second = Capture("a", 2, 1020).usb(RGB)

    def lines(*packets):
        return BytesIO("\n".join(pkt.model_dump_json() for pkt in packets).encode())

    data = list(replay(lines(first, second), session_id="replay1"))
    assert [pkt.sequence for pkt in data] == [1, 2]
    assert all(
        pkt.session_id == "replay1"
        and pkt.source_id == "recording"
        and pkt.rgb == first.rgb
        for pkt in data
    )
    with pytest.raises(ValueError, match="record_discontinuity"):
        list(replay(lines(second, first), session_id="r"))
    with pytest.raises(ValueError, match="record_missing_image"):
        list(
            replay(
                lines(
                    Packet(source_id="usb", session_id="a", sequence=1, captured_ms=2)
                ),
                session_id="r",
            )
        )
    with pytest.raises(ValueError, match="record_too_large"):
        list(replay(BytesIO(b"x" * (MAX_BODY + 1)), session_id="r"))
