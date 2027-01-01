from contextlib import asynccontextmanager
from datetime import datetime
from io import BytesIO
from types import SimpleNamespace

import asyncio
import pytest
from fastapi import HTTPException
from PIL import Image

from venom_module_vision import room_calibration_xiaomi as xiaomi
from venom_module_vision.room_calibration import (
    Begin,
    CalibrationError,
    CaptureRequest,
    Correspondences,
    Measurements,
    RoomCalibrationStore,
    TEMPLATE_ID,
)


@pytest.fixture
def fake_provider(monkeypatch):
    settings = SimpleNamespace(
        active_preset="number.position",
        patrol="switch.patrol",
        patrol_mode="select.patrol",
        human_tracking="switch.tracking",
    )
    device = SimpleNamespace(
        device_type="camera", entity_id="switch.example", camera_control=settings
    )
    calls = []

    @asynccontextmanager
    async def client(token):
        assert token == "fake-token"
        yield object()

    async def snapshot(_client, entity_id):
        calls.append(entity_id)
        return SimpleNamespace(
            state="off",
            attributes={},
            last_changed="2026-12-31T12:00:00Z",
            last_updated="2026-12-31T12:00:01Z",
            last_reported=None,
        )

    async def controls(ha_client, entity_id, config, read):
        for item in (
            entity_id,
            config.active_preset,
            config.patrol,
            config.patrol_mode,
            config.human_tracking,
        ):
            await read(ha_client, item)
        return SimpleNamespace(
            camera_on=True,
            active_preset=2,
            preset_available=True,
            patrol=False,
            patrol_mode="Fixed Point Cruise",
            human_tracking=False,
        )

    provider = SimpleNamespace(
        load_device_config=lambda: SimpleNamespace(devices=[device]),
        load_token=lambda: "fake-token",
        home_assistant_client=client,
        read_snapshot=snapshot,
        read_camera_controls=controls,
    )
    monkeypatch.setattr(xiaomi, "_provider", lambda: provider)
    return provider, calls


def _capture(device_id=None):
    return {
        "source_id": "xiaomi",
        "device_id": device_id or xiaomi.private_camera_id("switch.example"),
        "capture_metadata": {"geometry": "packet_pixels"},
    }


def test_attaches_reported_controls_and_read_window(fake_provider):
    _, calls = fake_provider
    capture = _capture()
    asyncio.run(xiaomi.attach_xiaomi_capture_state(capture))
    report = capture["capture_metadata"]["xiaomi_control"]
    assert report["status"] == "reported"
    assert report["active_preset"] == 2
    assert report["patrol"] is False and report["human_tracking"] is False
    assert report["capture_state_relation"] == "read_after_frame_selected"
    assert report["hardware_pose_measured"] is False
    assert report["entity_state_timestamps"]["active_preset"]["last_updated"].endswith(
        "01Z"
    )
    assert datetime.fromisoformat(
        report["read_started_at_utc"]
    ) <= datetime.fromisoformat(report["read_completed_at_utc"])
    assert len(calls) == 5
    assert "switch.example" not in str(report)
    assert "fake-token" not in str(report)
    assert capture["capture_metadata"]["geometry"] == "packet_pixels"


def test_unrecognized_device_never_reads_provider_state(fake_provider):
    _, calls = fake_provider
    capture = _capture("unknown-device")
    asyncio.run(xiaomi.attach_xiaomi_capture_state(capture))
    report = capture["capture_metadata"]["xiaomi_control"]
    assert report["status"] == "unavailable"
    assert report["reason"] == "camera_control_not_configured_or_identity_unknown"
    assert calls == []


def test_optional_provider_and_other_cameras(monkeypatch):
    def missing():
        raise ModuleNotFoundError("optional_provider")

    monkeypatch.setattr(xiaomi, "_provider", missing)
    capture = _capture()
    asyncio.run(xiaomi.attach_xiaomi_capture_state(capture))
    assert (
        capture["capture_metadata"]["xiaomi_control"]["reason"]
        == "smart_life_unavailable"
    )
    unrelated = {"source_id": "rider", "capture_metadata": {}}
    asyncio.run(xiaomi.attach_xiaomi_capture_state(unrelated))
    assert unrelated["capture_metadata"] == {}


def test_failed_state_read_is_recorded_without_blocking_capture(fake_provider):
    provider, _ = fake_provider

    async def fail(*_args):
        raise HTTPException(502, "private upstream details")

    provider.read_camera_controls = fail
    capture = _capture()
    asyncio.run(xiaomi.attach_xiaomi_capture_state(capture))
    report = capture["capture_metadata"]["xiaomi_control"]
    assert report["status"] == "unavailable"
    assert report["reason"] == "camera_state_unavailable"
    assert "private upstream details" not in str(report)


def test_state_read_timeout(fake_provider, monkeypatch):
    provider, _ = fake_provider

    async def slow(*_args):
        await asyncio.sleep(10)

    provider.read_camera_controls = slow
    monkeypatch.setattr(xiaomi, "_STATE_TIMEOUT_SECONDS", 0.01)
    capture = _capture()
    asyncio.run(xiaomi.attach_xiaomi_capture_state(capture))
    report = capture["capture_metadata"]["xiaomi_control"]
    assert report["status"] == "unavailable"
    assert report["reason"] == "camera_state_timeout"


@pytest.mark.parametrize("fallback", [False, True])
def test_native_snapshot_preserves_size_identity_and_proposed_points(
    fake_provider, tmp_path, fallback
):
    provider, _ = fake_provider
    device = provider.load_device_config().devices[0]
    device.camera_analysis = SimpleNamespace(
        snapshot_executable="/configured/adapter",
        snapshot_config="/configured/profile",
        ffmpeg_executable="ffmpeg",
    )

    async def powered(*_args):
        return "on", {}

    provider.read_entity = powered

    size = (1920, 1080) if fallback else (2880, 1620)
    stream = BytesIO()
    Image.new("RGB", size, (10, 20, 30)).save(stream, format="JPEG")
    commands = []

    async def process(*args, **kwargs):
        commands.append(args)
        if args[0] == "ffmpeg":
            assert "-vf" not in args and "-q:v" in args
            assert args[args.index("-q:v") + 1] == "3"
            assert kwargs["data"] == b"hevc-frame"
            return stream.getvalue()
        if fallback and "--high-resolution" in args:
            raise ValueError("adapter version")
        return b"hevc-frame"

    provider.capture_process = process
    request = CaptureRequest(
        source_id="xiaomi", plane_id="floor", role="fit", native_resolution=True
    )
    if not fallback:
        other = SimpleNamespace(
            device_type="camera",
            entity_id="switch.other",
            camera_analysis=device.camera_analysis,
        )
        provider.load_device_config = lambda: SimpleNamespace(devices=[device, other])
        with pytest.raises(CalibrationError, match="native_xiaomi_device_ambiguous"):
            asyncio.run(xiaomi.capture_xiaomi_native(request))
        request = CaptureRequest(
            source_id="xiaomi",
            plane_id="floor",
            role="fit",
            native_resolution=True,
            frame_ref={
                "source_id": "xiaomi",
                "device_id": xiaomi.private_camera_id(device.entity_id),
                "session_id": "preview",
                "epoch": "preview",
                "sequence": 1,
                "captured_ms": 100.0,
                "sha256": "a" * 64,
                "width": 640,
                "height": 480,
                "modality": "rgb",
            },
        )
    info, image = asyncio.run(xiaomi.capture_xiaomi_native(request))
    assert commands[0] == (
        "/configured/adapter",
        "--high-resolution",
        "/configured/profile",
    )
    if fallback:
        assert commands[1] == ("/configured/adapter", "/configured/profile")
    assert (info["width"], info["height"]) == size
    assert info["frame_ref"] is None
    assert info["device_id"] == xiaomi.private_camera_id(device.entity_id)
    assert info["capture_metadata"]["adapter_fallback"] is fallback
    assert info["capture_metadata"]["adapter_high_resolution"] is not fallback
    assert info["capture_metadata"]["geometry"] == "xiaomi_native_snapshot"
    store = RoomCalibrationStore(tmp_path)
    session = store.begin(
        Begin(room_id="salon", template_id=TEMPLATE_ID, rectangle_mode=True)
    )
    sid = session["id"]
    store.measure(sid, Measurements(values={"AB": 100.0, "AD": 80.0}))
    saved = store.add_capture(sid, request, info, image)["captures"][0]
    cid = saved["id"]
    assert store.image(sid, cid) == image
    marks = {
        "A": (100.0, 100.0),
        "B": (1000.0, 100.0),
        "C": (1000.0, 800.0),
        "D": (100.0, 800.0),
    }
    proposed = store.correspond(
        sid, Correspondences(capture_id=cid, points=marks, confirmed=False)
    )
    assert proposed["captures"][0]["confirmed"] is False
    result = store.solve(sid, validate=True)["results"][0]
    assert result["reason"] == "unconfirmed_points"
    assert result["homography"] is None
    store.correspond(sid, Correspondences(capture_id=cid, points=marks))
    result = store.solve(sid, validate=True)["results"][0]
    assert result["status"] == "calibrated"
    assert result["frame_ref"] is None
    assert result["capture_metadata"]["profile"] == "native_resolution"


def test_native_snapshot_does_not_open_powered_off_camera(fake_provider):
    provider, _ = fake_provider
    device = provider.load_device_config().devices[0]
    device.camera_analysis = SimpleNamespace(
        snapshot_executable="/configured/adapter",
        snapshot_config="/configured/profile",
        ffmpeg_executable="ffmpeg",
    )

    async def powered_off(*_args):
        return "off", {}

    async def never(*_args, **_kwargs):
        pytest.fail("powered-off camera was opened")

    provider.read_entity = powered_off
    provider.capture_process = never
    with pytest.raises(CalibrationError, match="native_xiaomi_camera_off"):
        asyncio.run(
            xiaomi.capture_xiaomi_native(
                CaptureRequest(
                    source_id="xiaomi",
                    plane_id="floor",
                    role="fit",
                    native_resolution=True,
                )
            )
        )
    with pytest.raises(ValueError, match="native_resolution_unsupported"):
        CaptureRequest(
            source_id="rider", plane_id="floor", role="fit", native_resolution=True
        )


@pytest.mark.parametrize(
    ("high_size", "standard_size", "selected"),
    [
        ((1280, 720), (1920, 1080), "standard"),
        ((1280, 720), (960, 540), "high"),
        ((1280, 720), None, "high"),
        (None, None, None),
    ],
)
def test_native_adapter_fallback_selects_largest_available_frame(
    fake_provider, high_size, standard_size, selected
):
    provider, _ = fake_provider
    device = provider.load_device_config().devices[0]
    device.camera_analysis = SimpleNamespace(
        snapshot_executable="adapter",
        snapshot_config="profile",
        ffmpeg_executable="ffmpeg",
    )

    async def powered(*_args):
        return "on", {}

    attempts = []

    async def process(*args, **kwargs):
        if args[0] == "adapter":
            mode = "high" if "--high-resolution" in args else "standard"
            attempts.append(mode)
            return mode.encode()
        size = high_size if kwargs["data"] == b"high" else standard_size
        if size is None:
            raise HTTPException(502, "private upstream details")
        stream = BytesIO()
        Image.new("RGB", size).save(stream, format="JPEG")
        return stream.getvalue()

    provider.read_entity = powered
    provider.capture_process = process
    request = CaptureRequest(
        source_id="xiaomi", plane_id="floor", role="fit", native_resolution=True
    )
    if selected is None:
        with pytest.raises(CalibrationError, match="native_xiaomi_capture_unavailable"):
            asyncio.run(xiaomi.capture_xiaomi_native(request))
    else:
        info, _ = asyncio.run(xiaomi.capture_xiaomi_native(request))
        assert (info["width"], info["height"]) == (
            high_size if selected == "high" else standard_size
        )
        metadata = info["capture_metadata"]
        assert metadata["adapter_fallback_attempted"] is True
        assert metadata["adapter_fallback"] is (selected == "standard")
        assert metadata["adapter_high_resolution"] is (selected == "high")
    assert attempts == ["high", "standard"]
