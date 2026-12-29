"""Survey manifests use the same validated packet and reconstruction boundaries."""

import sys
from base64 import b64decode
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from venom_module_vision.adapters import Capture
from venom_module_vision.depth_qualification import DepthCalibration
from venom_module_vision.frames import decode, encoded
from venom_module_vision.map_catalog import MapCatalog
from venom_module_vision.reconstruction import Reconstruction, Sample, Setup
from venom_module_vision.scan_acquisition import (
    Manifest,
    Station,
    capture_realsense,
    main,
    prepare,
    prepare_observations,
    prepare_sample,
    raw_depth_to_mm,
)
from venom_module_vision.scan_sessions import CreateScan, ScanStore
from venom_module_vision.scan_transport import EvidenceManifest
from venom_module_vision.sources import Calibration, Intrinsics, Pose


def example():
    calibration = Calibration(
        intrinsics=Intrinsics(fx=100, fy=100, cx=32, cy=32), depth_aligned=True
    )
    pixels = np.full((64, 64), 1000, dtype=np.uint16)
    pixels[0, 0] = 1234
    packet = Capture("survey", 1, 1000).usb(
        np.zeros((64, 64, 3), dtype=np.uint8),
        depth_mm=pixels,
        calibration=calibration,
        timestamps={"depth": 1001},
    )
    mask = b64decode(encoded(np.full((64, 64), 255, dtype=np.uint8)))
    station = Station(
        pose=Pose(
            frame="room", position_m=[0.0, 0.0, 0.0], orientation=[0.0, 0.0, 0.0, 1.0]
        ),
        frame_revision="r1",
        calibration=DepthCalibration(
            calibration_id="cal",
            source_id="rgbd",
            width=64,
            height=64,
            calibration=calibration,
            invalid_depth_mm=(1234,),
        ),
        pose_report="survey",
        calibration_report="reference",
        static_mask_reviewed=True,
        pose_verified=True,
        calibration_verified=True,
        packet="packet.json",
        static_mask="mask.png",
    )
    return packet, station, mask, Setup(frame_id="room", frame_revision="r1")


def test_prepare_reviewed_real_format_sample(tmp_path: Path):
    packet, station, mask, setup = example()
    (tmp_path / station.packet).write_text(packet.model_dump_json())
    (tmp_path / station.static_mask).write_bytes(mask)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(Manifest(setup=setup, stations=(station,)).model_dump_json())
    output = tmp_path / "capture.ndjson"
    assert prepare(manifest, output) == 1
    setup_line, sample_line = output.read_bytes().splitlines()
    sample = Sample.model_validate_json(sample_line)
    assert decode(sample.static_mask, "ir")[0, 0] == 0
    assert sample.packet == packet
    reconstruction = Reconstruction(Setup.model_validate_json(setup_line))
    reconstruction.add(sample)
    assert reconstruction.result()["status"] == "pending"
    store = ScanStore(tmp_path / "scans.db")
    catalog = MapCatalog(tmp_path / "catalog")
    store.create(CreateScan(session_id="room-scan", label="Room", sources=["usb"]))
    with output.open("rb") as stream:
        staged = store.upload_reconstruction("room-scan", stream)
    assert staged.sources[0].status == "ready"
    finished = store.finish("room-scan", catalog)
    ref = finished.sources[0].map
    assert catalog.get(ref.map_id, ref.revision).document.status == "pending"
    assert catalog.active() is None
    with pytest.raises(FileExistsError):
        prepare(manifest, output)


def test_refuse_unreviewed_station_and_cleanup(tmp_path: Path):
    packet, station, mask, setup = example()
    station = station.model_copy(update={"pose_verified": False})
    (tmp_path / station.packet).write_text(packet.model_dump_json())
    (tmp_path / station.static_mask).write_bytes(mask)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(Manifest(setup=setup, stations=(station,)).model_dump_json())
    output = tmp_path / "capture.ndjson"
    with pytest.raises(ValueError, match="independent_station_review"):
        prepare(manifest, output)
    assert not output.exists()


def test_refuse_intensity_only_and_preserve_range():
    packet, station, mask, setup = example()
    with pytest.raises(ValueError, match="recorded_sensor_depth"):
        prepare_sample(packet.model_copy(update={"depth": None}), station, mask, setup)
    raw = np.array([[0, 1, 3000, 65000]], dtype=np.uint16)
    assert raw_depth_to_mm(raw, 0.002).tolist() == [[0, 2, 6000, 0]]


def test_realsense_capture_preserves_depth_grid_and_releases_device(
    monkeypatch, tmp_path
):
    lens = SimpleNamespace(
        model="none", coeffs=[], fx=100.0, fy=100.0, ppx=32.0, ppy=32.0
    )
    depth = SimpleNamespace(
        get_frame_timestamp_domain=lambda: "hardware",
        get_timestamp=lambda: 100.0,
        get_data=lambda: np.full((64, 64), 1000, dtype=np.uint16),
        profile=SimpleNamespace(
            as_video_stream_profile=lambda: SimpleNamespace(get_intrinsics=lambda: lens)
        ),
    )
    color = SimpleNamespace(
        get_timestamp=lambda: 101.0,
        get_frame_timestamp_domain=lambda: "hardware",
        get_data=lambda: np.zeros((64, 64, 3), dtype=np.uint8),
    )
    pair = SimpleNamespace(get_depth_frame=lambda: depth, get_color_frame=lambda: color)
    config_calls, stopped = [], []
    config = SimpleNamespace(
        enable_device=lambda serial: config_calls.append(serial),
        enable_stream=lambda *args: config_calls.append(args),
    )
    sensor = SimpleNamespace(get_depth_scale=lambda: 0.002)
    profile = SimpleNamespace(
        get_device=lambda: SimpleNamespace(first_depth_sensor=lambda: sensor)
    )
    pipeline = SimpleNamespace(
        start=lambda item: profile,
        wait_for_frames=lambda duration: pair,
        stop=lambda: stopped.append(True),
    )
    sdk = SimpleNamespace(
        config=lambda: config,
        pipeline=lambda: pipeline,
        stream=SimpleNamespace(depth="depth", color="color"),
        format=SimpleNamespace(z16="z16", rgb8="rgb8"),
        align=lambda target: SimpleNamespace(process=lambda group: group),
        distortion=SimpleNamespace(none="none"),
    )
    monkeypatch.setitem(sys.modules, "pyrealsense2", sdk)
    packet = capture_realsense("survey", 1, "serial")
    assert packet.source_id == "rgbd"
    assert packet.timestamps["depth"] == 100
    assert decode(packet.depth, "depth")[0, 0] == 2000
    assert config_calls[0] == "serial" and stopped == [True]
    destination = tmp_path / "packet.json"
    assert (
        main(
            [
                "capture-realsense",
                str(destination),
                "--session",
                "survey",
                "--sequence",
                "2",
            ]
        )
        == 0
    )
    assert destination.exists()
    color.get_frame_timestamp_domain = lambda: "system"
    with pytest.raises(ValueError, match="timestamp_domains_mismatch"):
        capture_realsense("survey", 2, None)
    assert len(stopped) == 3


def test_manifest_cli_rejects_duplicate_wrong_source_and_depth_only(tmp_path):
    packet, station, mask, setup = example()
    with pytest.raises(ValueError, match="usb_rgbd_source"):
        prepare_sample(
            packet.model_copy(update={"source_id": "usb"}), station, mask, setup
        )
    with pytest.raises(ValueError, match="calibration_metadata"):
        prepare_sample(
            packet.model_copy(update={"calibration": None}), station, mask, setup
        )
    with pytest.raises(ValueError, match="static_mask_png"):
        prepare_sample(packet, station, b"not-png", setup)
    with pytest.raises(ValueError, match="no_static_sensor"):
        prepare_sample(
            packet,
            station,
            b64decode(encoded(np.zeros((64, 64), dtype=np.uint8))),
            setup,
        )
    (tmp_path / station.packet).write_text(packet.model_dump_json())
    (tmp_path / station.static_mask).write_bytes(mask)
    manifest = tmp_path / "manifest.json"
    output = tmp_path / "scan.ndjson"
    manifest.write_text(
        Manifest(setup=setup, stations=(station, station)).model_dump_json()
    )
    assert main(["prepare", str(manifest), str(output)]) == 2
    assert not output.exists()
    manifest.write_text(Manifest(setup=setup, stations=(station,)).model_dump_json())
    assert main(["prepare", str(manifest), str(output)]) == 0
    assert output.exists()
    with pytest.raises(ValueError, match="invalid_sensor_depth_scale"):
        raw_depth_to_mm(np.zeros((64, 64), dtype=np.uint8), 0.001)


@pytest.mark.parametrize(
    ("updates", "reason"),
    [
        ({"min_depth_m": 2.0}, "no_reconstruction_points"),
        ({"max_voxels": 1}, "voxel_capacity_exceeded"),
    ],
)
def test_prepare_rejects_unusable_reconstruction_without_partial_output(
    tmp_path, updates, reason
):
    packet, station, mask, setup = example()
    (tmp_path / station.packet).write_text(packet.model_dump_json())
    (tmp_path / station.static_mask).write_bytes(mask)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        Manifest(
            setup=setup.model_copy(update=updates), stations=(station,)
        ).model_dump_json()
    )
    output = tmp_path / "capture.ndjson"
    original_files = set(tmp_path.iterdir())
    with pytest.raises(ValueError, match=reason):
        prepare(manifest, output)
    assert set(tmp_path.iterdir()) == original_files


def test_prepare_validates_final_map_contract(tmp_path):
    packet, station, mask, setup = example()
    setup = setup.model_copy(update={"frame_id": "_room"})
    station = station.model_copy(
        update={"pose": station.pose.model_copy(update={"frame": "_room"})}
    )
    (tmp_path / station.packet).write_text(packet.model_dump_json())
    (tmp_path / station.static_mask).write_bytes(mask)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(Manifest(setup=setup, stations=(station,)).model_dump_json())
    output = tmp_path / "capture.ndjson"
    originals = set(tmp_path.iterdir())
    with pytest.raises(ValueError, match="string_pattern_mismatch"):
        prepare(manifest, output)
    assert set(tmp_path.iterdir()) == originals


def test_capture_atomic_output_on_io_failure(tmp_path, monkeypatch):
    from venom_module_vision import scan_acquisition

    packet, _, _, _ = example()
    monkeypatch.setattr(scan_acquisition, "capture_realsense", lambda *args: packet)
    destination = tmp_path / "packet.json"
    args = [
        "capture-realsense",
        str(destination),
        "--session",
        "survey",
        "--sequence",
        "1",
    ]

    def fail_sync(_):
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(scan_acquisition.os, "fsync", fail_sync)
        assert main(args) == 2
    assert not list(tmp_path.iterdir())
    assert main(args) == 0
    original = destination.read_bytes()
    assert main(args) == 2
    assert destination.read_bytes() == original
    assert list(tmp_path.iterdir()) == [destination]


@pytest.mark.parametrize("session_id", ["survey", "_survey", "-survey"])
def test_prepare_observation_manifest_references_actual_images(tmp_path, session_id):
    packet, _, _, _ = example()
    packet = packet.model_copy(
        update={
            "session_id": session_id,
            "ir": encoded(np.zeros((64, 96), dtype=np.uint8)),
            "timestamps": {**packet.timestamps, "ir": 1002},
        }
    )
    path = tmp_path / "recording.json"
    path.write_text(packet.model_dump_json())
    output = tmp_path / "observations.json"
    assert (
        main(
            [
                "prepare-observations",
                str(output),
                str(path),
                "--clock-domain",
                "monotonic",
            ]
        )
        == 0
    )
    observations = EvidenceManifest.model_validate_json(
        output.read_bytes()
    ).observations
    assert [item.kind for item in observations] == ["rgb", "ir"]
    assert [item.monotonic_ms for item in observations] == [1000, 1002]
    assert all(item.captured_ms is None for item in observations)
    assert all(
        item.artifact_sha256 == sha256(path.read_bytes()).hexdigest()
        for item in observations
    )
    assert all(item.capture_sequence == packet.sequence for item in observations)
    assert all(
        item.capture_session_id == session_id and item.clock_id == session_id
        for item in observations
    )
    with pytest.raises(FileExistsError):
        prepare_observations([path], output, clock_domain="unix")
    with pytest.raises(ValueError, match="evidence_sequence_not_increasing"):
        prepare_observations([path, path], tmp_path / "bad.json", clock_domain="unix")
    assert not (tmp_path / "bad.json").exists()


def test_prepare_observations_refuses_missing_or_demo_images(tmp_path):
    packet, _, _, _ = example()
    path = tmp_path / "empty.json"
    path.write_text(
        packet.model_copy(
            update={
                "rgb": None,
                "depth": None,
                "calibration": None,
                "timestamps": {},
            }
        ).model_dump_json()
    )
    with pytest.raises(ValueError, match="recorded_image_required"):
        prepare_observations(
            [path], tmp_path / "empty-observations.json", clock_domain="unix"
        )
    with pytest.raises(ValueError, match="invalid_observation_recording"):
        prepare_observations(
            [], tmp_path / "empty-observations.json", clock_domain="unix"
        )
