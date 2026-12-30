"""Mock WinRT process frames and exercise the operator lifecycle without hardware."""

import asyncio
import io
import json
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, HTTPException, WebSocketDisconnect
from fastapi.testclient import TestClient
from httpx import Headers
from test_usb_ir import raw

from venom_module_vision import live_transport
from venom_module_vision import usb_provider as usb
from venom_module_vision.api import usb as api
from venom_module_vision.usb_ir import MESSAGE, Sample

INFO = {
    "status": "waiting",
    "fingerprint": "a" * 64,
    "streams": [
        {"kind": "Color", "subtype": "NV12", "width": 640, "height": 480},
        {"kind": "Infrared", "subtype": "L8", "width": 640, "height": 360},
    ],
}


def wire(report, data=b""):
    body = json.dumps(report).encode()
    return MESSAGE.pack(len(body)) + body + data


def test_connected_camera_is_enumerated_without_capture(monkeypatch):
    monkeypatch.setattr(usb, "bridge_available", lambda: True)
    results = iter([b"present\r\n", b"absent\r\n", b"unexpected"])

    def run(command, **kwargs):
        assert "Get-PnpDevice -PresentOnly" in command[-1]
        assert "-like 'USB\\VID_0C45&PID_6375&*'" in command[-1]
        return subprocess.CompletedProcess(command, 0, stdout=next(results))

    monkeypatch.setattr(usb.subprocess, "run", run)
    assert usb.connected_rgb_ir() is True
    assert usb.connected_rgb_ir() is False
    assert usb.connected_rgb_ir() is None


def fixture_process(tmp_path, monkeypatch, header, response=b""):
    fixture = tmp_path / "bridge.bin"
    fixture.write_bytes(wire(header) + response)
    # A real pipe and child process with deterministic mock WinRT framing.
    program = """
import sys
import struct
with open(sys.argv[1], 'rb') as f:
    prefix = f.read(4)
    header = f.read(struct.unpack('<I', prefix)[0])
    sys.stdout.buffer.write(prefix + header)
    sys.stdout.buffer.flush()
    if sys.stdin.buffer.read(1) == b'\x01':
        sys.stdout.buffer.write(f.read())
        sys.stdout.buffer.flush()
    sys.stdin.buffer.read()
"""
    monkeypatch.setattr(usb, "bridge_available", lambda: True)
    monkeypatch.setattr(
        usb, "_command", lambda cfg: [sys.executable, "-c", program, str(fixture)]
    )


def test_process_decodes_and_closes(tmp_path, monkeypatch):
    fixture_process(
        tmp_path,
        monkeypatch,
        INFO,
        wire({"status": "pair_valid", "skew_ms": 10}, raw(10)),
    )
    with usb.open_bridge(usb.StartUsb(), Event()) as (info, sample):
        assert info.streams[1].preview()["padding"] == [0, 60, 0, 60]
        pair = sample().pair
        assert pair.ir_ms == 10 and pair.rgb_size == (640, 480)
        assert not pair.packet("fixture", 1, "auto").depth
    # Native qualification rejects the negotiated preview-sized source.
    with (
        pytest.raises(usb.BridgeError, match="profile_mismatch"),
        usb.open_bridge(usb.StartUsb(profile="native"), Event()),
    ):
        pytest.fail("unexpected native profile")


@pytest.mark.parametrize(
    "status", ["camera_busy", "disconnected", "profile_mismatch", "timeout"]
)
def test_failed_open(tmp_path, monkeypatch, status):
    fixture_process(tmp_path, monkeypatch, {"status": status})
    with (
        pytest.raises(usb.BridgeError, match=status),
        usb.open_bridge(usb.StartUsb(), Event()),
    ):
        pytest.fail("unexpected bridge")


@pytest.mark.parametrize(
    "status,skew",
    [("pair_skew", 55), ("rgb_only", None), ("ir_only", None), ("waiting", None)],
)
def test_partial_does_not_fabricate_pair(status, skew):
    item = Sample.read(io.BytesIO(wire({"status": status, "skew_ms": skew})), "a" * 64)
    assert item.report.status == status and item.pair is None


def test_reject_inconsistent_reports():
    with pytest.raises(ValueError, match="invalid_usb_skew"):
        Sample.read(
            io.BytesIO(wire({"status": "pair_valid", "skew_ms": 8}, raw(12))), "a" * 64
        )
    with pytest.raises(ValueError, match="invalid_usb_report"):
        Sample.read(io.BytesIO(MESSAGE.pack(100000)), "a" * 64)


@pytest.mark.parametrize("report", [None, [], 1, "waiting"])
def test_reject_non_object_report(report):
    with pytest.raises(ValueError, match="^invalid_usb_report$"):
        Sample.read(io.BytesIO(wire(report)), "a" * 64)


def test_reader_timeout_cancellation_and_disconnection():
    fd, write = os.pipe()
    with os.fdopen(fd, "rb") as stream, os.fdopen(write, "wb") as writer:
        stop = Event()
        reader = usb.TimedReader(stream, stop)
        reader.limit(0)
        with pytest.raises(usb.BridgeError, match="timeout"):
            reader.read(1)
        reader.limit(1)
        stop.set()
        with pytest.raises(usb.BridgeError, match="stopped"):
            reader.read(1)
        stop.clear()
        writer.close()
        with pytest.raises(usb.BridgeError, match="disconnected"):
            reader.read(1)


def until(provider, state):
    end = time.monotonic() + 3
    while time.monotonic() < end:
        found = provider.status()
        if found["state"] == state:
            return found
        time.sleep(0.01)
    pytest.fail(f"expected {state}, got {provider.status()}")


def test_manager_status_stop_retry_and_api(monkeypatch):
    manager = usb.UsbProvider()
    monkeypatch.setattr(api, "provider", manager)
    monkeypatch.setattr(api, "_operator_only", lambda *_: None)
    monkeypatch.setattr(api, "_allow_mutation", lambda *_: None)
    monkeypatch.setattr(usb, "bridge_available", lambda: True)
    posts = []
    timeouts = []
    first_post = Event()
    complete_cold_post = Event()
    item = Sample.read(
        io.BytesIO(wire({"status": "pair_valid", "skew_ms": 10}, raw(10))), "a" * 64
    )

    @contextmanager
    def opened(config, stop):
        yield usb.BridgeInfo.model_validate(INFO), lambda: item

    monkeypatch.setattr(usb, "open_bridge", opened)

    class Connection:
        def __init__(self, host, port, timeout):
            assert (host, port) == ("127.0.0.1", 8800)
            timeouts.append(timeout)

        def request(self, method, path, *, body, headers):
            assert (method, path) == ("POST", "/api/vision/v1/live")
            packet = json.loads(body)
            assert packet["source_id"] == "rgbd"
            assert "depth" not in packet
            posts.append((packet, headers["X-Vision-View"]))
            if len(posts) == 1:
                first_post.set()
                assert complete_cold_post.wait(5)

        def getresponse(self):
            return self

        def close(self):
            pass

        status = 200

    monkeypatch.setattr(live_transport, "HTTPConnection", Connection)
    app = FastAPI()
    app.include_router(api.router)
    with TestClient(app) as client:
        assert client.get("/usb-rgb-ir/status").json()["state"] == "idle"
        assert (
            client.post("/usb-rgb-ir/start", json={"command": "evil"}).status_code
            == 422
        )
        assert (
            client.post("/usb-rgb-ir/start", json={"ttl_seconds": 301}).status_code
            == 422
        )
        run = client.post("/usb-rgb-ir/start", json={}).json()
        until(manager, "running")
        assert client.post("/usb-rgb-ir/start", json={}).status_code == 409
        assert (
            client.post("/usb-rgb-ir/stop", json={"session_id": "0" * 32}).status_code
            == 404
        )
        assert "view_key" not in client.get("/usb-rgb-ir/status").json()
        try:
            assert first_post.wait(2)
            assert manager.status()["statistics"]["sent_pairs"] == 0
            assert timeouts == [10]
            initial = manager.preview_info()["sequence"]
            end = time.monotonic() + 2
            while (
                manager.preview_info()["sequence"] <= initial and time.monotonic() < end
            ):
                time.sleep(0.01)
            assert manager.preview_info()["sequence"] > initial
            assert manager.preview_info()["fresh"]
            assert manager.status()["statistics"]["sent_pairs"] == 0
        finally:
            complete_cold_post.set()
        end = time.monotonic() + 2
        while len(posts) < 2 and time.monotonic() < end:
            time.sleep(0.01)
        assert len(posts) >= 2
        assert posts[0][1] == run["view_key"] == posts[1][1]
        assert timeouts[:2] == [10, 3]
        assert posts[0][0]["sequence"] < posts[1][0]["sequence"]
        assert (
            client.post(
                "/usb-rgb-ir/stop", json={"session_id": run["session_id"]}
            ).status_code
            == 200
        )
        final = until(manager, "stopped")
        manager.thread.join()
        assert final["statistics"]["valid_pairs"] > 0
        assert final["statistics"]["sent_pairs"] >= 2
        assert final["statistics"]["skew_p95_ms"] == 10
        assert final["streams"][1]["conversion"] == "L8->Gray8"
        assert (
            client.post(
                "/usb-rgb-ir/stop", json={"session_id": run["session_id"]}
            ).status_code
            == 200
        )
        monkeypatch.setattr(usb, "bridge_available", lambda: False)
        assert (
            client.post("/usb-rgb-ir/start", json={}).json()["state"] == "unavailable"
        )

        def deny(*args):
            raise HTTPException(403)

        monkeypatch.setattr(api, "_operator_only", deny)
        assert client.get("/usb-rgb-ir/status").status_code == 403
        assert client.post("/usb-rgb-ir/start", json={}).status_code == 403


def test_transport_with_core_scripts_package(tmp_path):
    # Core owns a top-level scripts package. It must not be used by the provider,
    # even with the core working directory first on sys.path.
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (scripts / "__init__.py").write_text("")
    module_root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import scripts
from pathlib import Path
from unittest.mock import Mock, patch
from venom_module_vision import usb_provider

assert Path(scripts.__file__).parent == Path.cwd() / "scripts"
packet = Mock()
packet.model_dump_json.return_value = "{}"
with patch("venom_module_vision.live_transport.HTTPConnection") as connection:
    conn = connection.return_value
    conn.getresponse.return_value.status = 200
    assert usb_provider._post(packet, "test-key")
    connection.assert_called_once_with("127.0.0.1", 8800, timeout=3)
    conn.request.assert_called_once_with(
        "POST", "/api/vision/v1/live", body=b"{}",
        headers={"Content-Type": "application/json", "X-Vision-View": "test-key"}
    )
    conn.close.assert_called_once()
""",
        ],
        cwd=tmp_path,
        check=False,
        env={**os.environ, "PYTHONPATH": str(module_root)},
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stderr


def test_stop_during_first_delivery_and_ttl_budget(monkeypatch):
    manager = usb.UsbProvider()
    monkeypatch.setattr(usb, "bridge_available", lambda: True)
    item = Sample.read(
        io.BytesIO(wire({"status": "pair_valid", "skew_ms": 10}, raw(10))), "a" * 64
    )
    released = Event()
    posting = Event()
    finish = Event()
    timeouts = []

    @contextmanager
    def opened(config, stop):
        try:
            yield usb.BridgeInfo.model_validate(INFO), lambda: item
        finally:
            released.set()

    def post(packet, key, *, timeout):
        timeouts.append(timeout)
        posting.set()
        assert finish.wait(2)
        return True

    monkeypatch.setattr(usb, "open_bridge", opened)
    monkeypatch.setattr(usb, "_post", post)
    run = manager.start(usb.StartUsb(ttl_seconds=2))
    try:
        assert posting.wait(2)
        assert 0 < timeouts[0] <= 2
        assert manager.stop_session(run["session_id"])["state"] == "stopping"
    finally:
        finish.set()
    assert until(manager, "stopped")["statistics"]["sent_pairs"] == 1
    manager.thread.join()
    assert released.is_set()
    assert len(timeouts) == 1


def test_expired_delivery_budget_stops_session(monkeypatch, caplog):
    manager = usb.UsbProvider()
    monkeypatch.setattr(usb, "bridge_available", lambda: True)
    item = Sample.read(
        io.BytesIO(wire({"status": "pair_valid", "skew_ms": 10}, raw(10))), "a" * 64
    )
    timeouts = []

    @contextmanager
    def opened(config, stop):
        yield usb.BridgeInfo.model_validate(INFO), lambda: item

    def post(packet, key, *, timeout):
        timeouts.append(timeout)
        time.sleep(timeout + 0.01)
        raise TimeoutError

    monkeypatch.setattr(usb, "open_bridge", opened)
    monkeypatch.setattr(usb, "_post", post)
    manager.start(usb.StartUsb(ttl_seconds=1))
    final = until(manager, "stopped")
    manager.thread.join()
    assert len(timeouts) == 1 and 0 < timeouts[0] <= 1
    assert final["statistics"]["sent_pairs"] == 0
    assert "delivery timed out" not in caplog.text


@pytest.mark.parametrize(
    "error,status,log",
    [
        (TimeoutError, "transport_timeout", "delivery timed out"),
        (OSError, "disconnected", "session failed (OSError)"),
    ],
)
def test_transport_failure_is_reported_without_payload(
    monkeypatch, caplog, error, status, log
):
    manager = usb.UsbProvider()
    monkeypatch.setattr(usb, "bridge_available", lambda: True)
    item = Sample.read(
        io.BytesIO(wire({"status": "pair_valid", "skew_ms": 10}, raw(10))), "a" * 64
    )
    released = Event()

    @contextmanager
    def opened(config, stop):
        try:
            yield usb.BridgeInfo.model_validate(INFO), lambda: item
        finally:
            released.set()

    def post(*args, **kwargs):
        raise error("private-frame-or-key")

    monkeypatch.setattr(usb, "open_bridge", opened)
    monkeypatch.setattr(usb, "_post", post)
    manager.start(usb.StartUsb())
    final = until(manager, "failed")
    manager.thread.join()
    assert released.is_set()
    assert final["capture_status"] == status
    assert final["statistics"]["sent_pairs"] == 0
    assert log in caplog.text
    assert "private-frame-or-key" not in caplog.text


def test_manager_failed_capture_retry_and_ttl(monkeypatch):
    manager = usb.UsbProvider()
    monkeypatch.setattr(usb, "bridge_available", lambda: True)

    @contextmanager
    def opened(config, stop):
        raise usb.BridgeError("camera_busy")
        yield

    monkeypatch.setattr(usb, "open_bridge", opened)
    manager.start(usb.StartUsb())
    assert until(manager, "failed")["capture_status"] == "camera_busy"
    manager.thread.join()
    item = Sample.read(io.BytesIO(wire({"status": "rgb_only"})), "a" * 64)

    @contextmanager
    def partial(config, stop):
        yield usb.BridgeInfo.model_validate(INFO), lambda: item

    monkeypatch.setattr(usb, "open_bridge", partial)
    manager.start(usb.StartUsb(ttl_seconds=1))
    result = until(manager, "stopped")
    manager.thread.join()
    assert result["statistics"]["rejected_pairs"] > 0
    assert result["statistics"]["valid_pairs"] == 0


def test_managed_usb_preview_is_independent_of_web_viewers(monkeypatch):
    source = usb.UsbProvider()
    started = Event()
    monkeypatch.setattr(usb, "connected_rgb_ir", lambda: True)
    monkeypatch.setattr(usb, "bridge_available", lambda: True)

    def run(config, session, key):
        assert config.mode == "shared" and config.profile == "native"
        assert config.ttl_seconds > 300
        with source.lock:
            source.state["state"] = "running"
        started.set()
        source.stop.wait(2)

    monkeypatch.setattr(source, "_run", run)
    supervisor = usb.UsbPreviewSupervisor(source)
    monkeypatch.setattr(supervisor, "watch_presence", lambda: None)
    supervisor.watcher = usb.Thread(target=supervisor.watch_presence)
    supervisor.start()
    try:
        assert started.wait(1)
        assert source.status()["managed"] is True
        assert source.preview_key() == source.preview_key() is not None
        with pytest.raises(usb.BridgeError, match="camera_busy"):
            source.start(usb.StartUsb())
    finally:
        supervisor.close()
        supervisor.thread.join(1)
        source.thread.join(1)
    assert not source.thread.is_alive()


def test_preview_stop_reports_transition_until_capture_thread_exits(monkeypatch):
    manager = usb.UsbProvider()
    supervisor = usb.UsbPreviewSupervisor(manager)
    supervisor.available = True
    entered = Event()
    release = Event()

    def run(config, session, key):
        with manager.lock:
            manager.state["state"] = "running"
        entered.set()
        manager.stop.wait(2)
        release.wait(2)
        with manager.lock:
            manager.state["state"] = "stopped"

    monkeypatch.setattr(usb, "bridge_available", lambda: True)
    monkeypatch.setattr(manager, "_run", run)
    manager.start(usb.ManagedUsb())
    try:
        assert entered.wait(1)
        assert supervisor.snapshot()["capture_active"] is True
        supervisor.set_enabled(False)
        stopping = supervisor.snapshot()
        assert stopping["requested_enabled"] is False
        assert stopping["capture_active"] is None
        assert stopping["reason"] == "stopping"
    finally:
        release.set()
        manager.thread.join(1)
    assert supervisor.snapshot()["capture_active"] is False
    assert supervisor.snapshot()["reason"] == "powered_off"


def test_preview_inventory_is_cached_and_reads_use_single_provider(monkeypatch):
    manager = usb.UsbProvider()
    supervisor = usb.UsbPreviewSupervisor(manager, enabled=False)
    scans = []
    present = True

    def discover():
        scans.append(present)
        return present

    monkeypatch.setattr(usb, "connected_rgb_ir", discover)
    monkeypatch.setattr(api, "provider", manager)
    monkeypatch.setattr(api, "_operator_only", lambda *_: None)
    monkeypatch.setattr(api, "_allow_mutation", lambda *_: None)
    app = FastAPI()
    app.state.vision_usb_preview = supervisor
    app.include_router(api.router)
    with TestClient(app) as client:
        route = "/usb-rgb-ir"
        assert client.get(route + "/devices").json() == {
            "connected": None,
            "available": None,
            "enabled": None,
            "requested_enabled": False,
            "capture_active": None,
            "streaming": False,
            "frame_age_seconds": None,
            "reason": "unknown",
            "preview_rgb": None,
        }
        assert not scans
        assert (
            client.post(route + "/preview", json={"enabled": True}).status_code == 409
        )
        data = client.get(route + "/devices?refresh=true").json()
        assert (
            data["available"] is True
            and data["enabled"] is False
            and data["streaming"] is False
            and data["reason"] == "powered_off"
        )
        assert scans == [True]
        assert (
            client.post(route + "/preview", json={"enabled": "true"}).status_code == 422
        )
        assert (
            client.post(route + "/preview", json={"enabled": True}).json()["enabled"]
            is True
        )
        assert client.get(route + "/devices").json()["reason"] == "starting"
        assert client.get(route + "/preview.jpg").status_code == 404
        with manager.lock:
            manager.state["state"] = "running"
            manager._rgb_preview = (
                b"shared-jpeg",
                ("test", 1),
                time.monotonic(),
                (1600, 1200),
            )
        result = client.get(route + "/devices").json()
        assert result["streaming"] is True and result["preview_rgb"]["width"] == 1600
        assert result["reason"] == "live"
        assert client.get(route + "/preview.jpg").content == b"shared-jpeg"
        assert client.get(route + "/preview.jpg").headers["cache-control"] == "no-store"
        with manager.lock:
            manager._rgb_preview = (
                b"stale",
                ("test", 1),
                time.monotonic() - 3,
                (1600, 1200),
            )
        stale = client.get(route + "/devices").json()
        assert stale["streaming"] is False and stale["reason"] == "frame_expired"
        assert client.get(route + "/preview.jpg").status_code == 404
        assert client.get(route + "/preview.mjpg").status_code == 404
        assert scans == [True]
        with manager.lock:
            manager.state["state"] = "idle"
        assert (
            client.post(route + "/preview", json={"enabled": False}).json()["enabled"]
            is False
        )
        present = False
        assert client.get(route + "/devices").json()["available"] is True
        disconnected = client.get(route + "/devices?refresh=true").json()
        assert disconnected["available"] is False
        assert disconnected["enabled"] is None
        assert disconnected["reason"] == "unavailable"
        assert scans == [True, False]


def test_preview_intent_survives_unknown_and_unavailable_hardware():
    manager = usb.UsbProvider()
    supervisor = usb.UsbPreviewSupervisor(manager, enabled=True)
    assert supervisor.snapshot()["enabled"] is None
    supervisor.available = False
    assert supervisor.snapshot()["enabled"] is None
    assert supervisor.snapshot()["reason"] == "unavailable"
    supervisor.available = True
    assert supervisor.snapshot()["enabled"] is True
    assert supervisor.snapshot()["reason"] == "starting"
    with manager.lock:
        manager.state["state"] = "failed"
    assert supervisor.snapshot()["reason"] == "capture_failed"


def test_device_sse_reports_transitions_only(monkeypatch):
    event = {
        "available": True,
        "enabled": True,
        "streaming": False,
        "frame_age_seconds": 1,
        "reason": "starting",
    }

    class Supervisor:
        def snapshot(self):
            return event.copy()

    sleeps = []

    async def sleep(_):
        sleeps.append(1)
        event["frame_age_seconds"] += 1
        if len(sleeps) == 3:
            event["reason"] = "capture_failed"
        if len(sleeps) == 6:
            event.update(streaming=True, reason="live")

    monkeypatch.setattr(api.asyncio, "sleep", sleep)

    async def read():
        generator = api._device_events(Supervisor())
        assert (
            json.loads((await anext(generator)).removeprefix("data: "))["streaming"]
            is False
        )
        failed = json.loads((await anext(generator)).removeprefix("data: "))
        assert failed["reason"] == "capture_failed" and not failed["streaming"]
        changed = json.loads((await anext(generator)).removeprefix("data: "))
        assert changed["streaming"] is True and changed["frame_age_seconds"] == 7
        assert len(sleeps) == 6
        await generator.aclose()

    asyncio.run(read())


def test_device_websocket_operator_and_transitions(monkeypatch):
    value = {
        "available": True,
        "enabled": False,
        "streaming": False,
        "frame_age_seconds": None,
    }

    def require_operator(request):
        if request.client.host != "127.0.0.1":
            raise HTTPException(403)

    transport = SimpleNamespace(
        is_localhost_request=lambda request: request.client.host == "127.0.0.1",
        is_same_origin_request=lambda request: (
            request.headers.get("origin") == "http://localhost"
        ),
        require_operator_request=require_operator,
    )
    monkeypatch.setitem(sys.modules, "venom_core.api.transport_access", transport)
    app = FastAPI()
    app.state.vision_usb_preview = SimpleNamespace(snapshot=lambda: value.copy())
    app.include_router(api.router)
    route = "ws://localhost/usb-rgb-ir/ws"
    origin = {"origin": "http://localhost"}
    with TestClient(
        app, base_url="http://localhost", client=("127.0.0.1", 5001)
    ) as client:
        for headers in (
            {},
            {"origin": "http://malicious.test"},
            {**origin, "sec-fetch-site": "cross-site"},
            {**origin, "host": "malicious.test"},
            {**origin, "authorization": "Bearer smx2_" + "a" * 43},
            Headers(
                [("origin", "http://localhost"), ("origin", "http://malicious.test")]
            ),
        ):
            with (
                pytest.raises(WebSocketDisconnect) as error,
                client.websocket_connect(route, headers=headers),
            ):
                pytest.fail("Unauthorized websocket accepted")
            assert error.value.code == 1008
        with client.websocket_connect(route, headers=origin) as ws:
            assert ws.receive_json() == value
            value.update(enabled=True, streaming=True, frame_age_seconds=0.1)
            assert ws.receive_json() == value
            ws.send_text("stop")
            with pytest.raises(WebSocketDisconnect) as error:
                ws.receive_json()
            assert error.value.code == 1008
            assert value["enabled"] is True
    with TestClient(
        app, base_url="http://localhost", client=("192.0.2.1", 5001)
    ) as client:
        with (
            pytest.raises(WebSocketDisconnect) as error,
            client.websocket_connect(route, headers=origin),
        ):
            pytest.fail("Unauthorized network peer accepted")
        assert error.value.code == 1008
