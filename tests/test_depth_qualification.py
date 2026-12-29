import json
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from scripts.qualify_depth import main
from venom_module_vision.depth_qualification import (
    DepthCalibration,
    DepthReference,
    measure_frame,
    qualify_packet,
)
from venom_module_vision.frames import encoded, unpack
from venom_module_vision.sources import SOURCES, Calibration, Packet

FIXTURES = Path(__file__).parent / "fixtures"
PACKET_PATH = FIXTURES / "depth_qualification_packet.json"
CALIBRATION_PATH = FIXTURES / "depth_qualification_calibration.json"


@pytest.fixture
def packet():
    return Packet.model_validate_json(PACKET_PATH.read_bytes())


@pytest.fixture
def calibration():
    return DepthCalibration.model_validate_json(CALIBRATION_PATH.read_bytes())


@pytest.fixture
def reference():
    return DepthReference(reference_m=1.0, roi=(20, 20, 24, 24))


def test_measure_recorded_packet(packet, calibration, reference):
    result = qualify_packet(packet, calibration, reference)
    assert result["status"] == "measured"
    assert result["source_id"] == "rgbd"
    assert result["session_id"] == "synthetic"
    assert result["sequence"] == 1
    assert result["captured_ms"] == 1000
    assert result["depth_captured_ms"] == 1003
    assert result["expected_calibration_id"] == "synthetic_fixture"
    assert result["calibration_metadata_match"]
    assert result["depth_kind"] == "sensor"
    assert result["physical_qualification"] == "unverified"
    assert result["valid_pixels"] == 14
    assert result["zero_pixels"] == 1
    assert result["device_invalid_pixels"] == 1
    assert result["roi_pixels"] == 16
    assert result["coverage"] == 14 / 16
    assert result["mae_m"] == pytest.approx(0.2 / 14)
    assert result["p95_abs_error_m"] == pytest.approx(0.1)


def test_no_valid_depth(packet, calibration, reference):
    depth = np.zeros((64, 64), dtype=np.uint16)
    depth[20, 20] = 65535
    result = qualify_packet(
        packet.model_copy(update={"depth": encoded(depth)}), calibration, reference
    )
    assert result["status"] == "no_valid_depth"
    assert result["coverage"] == 0
    assert result["zero_pixels"] == 15
    assert result["device_invalid_pixels"] == 1
    assert result["mae_m"] is None
    assert result["p95_abs_error_m"] is None


def test_unspecified_device_sentinel_is_counted(packet, calibration, reference):
    result = qualify_packet(
        packet, calibration.model_copy(update={"invalid_depth_mm": ()}), reference
    )
    assert result["valid_pixels"] == 15
    assert result["device_invalid_pixels"] == 0


@pytest.mark.parametrize(
    "stream,source_id",
    [("right", "quest"), ("ir", "rgbd"), ("right", "recording"), (None, "recording")],
)
def test_non_depth_packets_fail(packet, calibration, reference, stream, source_id):
    values = {
        "source_id": source_id,
        "session_id": packet.session_id,
        "sequence": 1,
        "captured_ms": 1000,
        "rgb": packet.rgb,
    }
    if stream:
        values.update({stream: packet.rgb, "timestamps": {stream: 1000}})
    sample = Packet(**values)
    expected = calibration.model_copy(update={"source_id": source_id})
    with pytest.raises(ValueError, match="recorded_sensor_depth_packet_required"):
        qualify_packet(sample, expected, reference)


def test_demo_fallback_is_refused(calibration, reference):
    demo = Packet(source_id="rgbd", session_id="demo", sequence=1, captured_ms=1)
    with pytest.raises(ValueError, match="recorded_sensor_depth_packet_required"):
        qualify_packet(demo, calibration, reference)


def test_source_and_calibration_mismatch(packet, calibration, reference):
    with pytest.raises(ValueError, match="depth_source_mismatch"):
        qualify_packet(
            packet, calibration.model_copy(update={"source_id": "recording"}), reference
        )
    different_lens = calibration.calibration.intrinsics.model_copy(update={"fx": 59.0})
    different = calibration.calibration.model_copy(
        update={"intrinsics": different_lens}
    )
    with pytest.raises(ValueError, match="calibration_metadata_mismatch"):
        qualify_packet(
            packet, calibration.model_copy(update={"calibration": different}), reference
        )


@pytest.mark.parametrize(
    "values,error",
    [
        ({"width": 1}, "unsupported_image_size"),
        ({"calibration": Calibration()}, "registered_depth_with_intrinsics_required"),
        ({"invalid_depth_mm": (65535, 65535)}, "duplicate_invalid_depth_value"),
        ({"invalid_depth_mm": (0,)}, "greater than or equal to 1"),
    ],
)
def test_invalid_expected_calibration(calibration, values, error):
    with pytest.raises(ValidationError, match=error):
        DepthCalibration.model_validate({**calibration.model_dump(), **values})
    lens = calibration.calibration.intrinsics.model_copy(update={"cx": 64.0})
    with pytest.raises(ValidationError, match="intrinsics_outside_expected_frame"):
        DepthCalibration.model_validate(
            {
                **calibration.model_dump(),
                "calibration": calibration.calibration.model_copy(
                    update={"intrinsics": lens}
                ),
            }
        )


@pytest.mark.parametrize(
    "distance,roi",
    [
        (0.0, (20, 20, 24, 24)),
        (66.0, (20, 20, 24, 24)),
        (float("nan"), (20, 20, 24, 24)),
        (1.0, (20, 20, 20, 24)),
        (1.0, (-1, 0, 4, 4)),
    ],
)
def test_invalid_reference(distance, roi):
    with pytest.raises(ValidationError):
        DepthReference(reference_m=distance, roi=roi)


def test_measure_frame_rejects_bad_formats(packet, calibration, reference):
    frame = unpack(packet, SOURCES["rgbd"])
    with pytest.raises(ValueError, match="sensor_depth_required"):
        frame.depth = None
        measure_frame(frame, calibration, reference)
    with pytest.raises(ValueError, match="sensor_depth_must_be_uint16_mm"):
        frame.depth = np.ones((64, 64), dtype=np.float32)
        measure_frame(frame, calibration, reference)
    with pytest.raises(ValueError, match="sensor_depth_must_be_uint16_mm"):
        frame.depth = np.zeros((64, 64), dtype=np.uint8)
        measure_frame(frame, calibration, reference)
    with pytest.raises(ValueError, match="registered_depth_resolution_mismatch"):
        frame.depth = np.zeros((64, 65), dtype=np.uint16)
        measure_frame(frame, calibration, reference)
    with pytest.raises(ValueError, match="calibration_metadata_mismatch"):
        frame.calibration = Calibration()
        measure_frame(frame, calibration, reference)


def test_real_decoder_rejects_ir_and_shape_mismatch(packet, calibration, reference):
    with pytest.raises(ValueError, match="invalid_depth"):
        qualify_packet(
            packet.model_copy(
                update={"depth": encoded(np.zeros((64, 64), dtype=np.uint8))}
            ),
            calibration,
            reference,
        )
    with pytest.raises(ValueError, match="stream_size_mismatch"):
        qualify_packet(
            packet.model_copy(
                update={"depth": encoded(np.zeros((64, 65), dtype=np.uint16))}
            ),
            calibration,
            reference,
        )
    with pytest.raises(ValueError, match="registered_depth_resolution_mismatch"):
        qualify_packet(packet, calibration.model_copy(update={"width": 65}), reference)
    with pytest.raises(ValueError, match="roi_outside_frame"):
        qualify_packet(
            packet, calibration, DepthReference(reference_m=1.0, roi=(1, 1, 65, 65))
        )


def test_packet_contract_unregistered_or_unsynchronized(packet):
    values = packet.model_dump()
    with pytest.raises(ValidationError, match="depth_must_be_registered_to_rgb"):
        Packet.model_validate({**values, "calibration": Calibration()})
    with pytest.raises(ValidationError, match="unsynchronized_streams"):
        Packet.model_validate({**values, "timestamps": {"depth": 1100}})


def cli_args(packet_path=PACKET_PATH, calibration_path=CALIBRATION_PATH):
    return [
        str(packet_path),
        "--calibration",
        str(calibration_path),
        "--reference-m",
        "1.0",
        "--roi",
        "20",
        "20",
        "24",
        "24",
    ]


def test_cli_valid_and_empty(tmp_path, capsys, packet):
    assert main(cli_args()) == 0
    assert json.loads(capsys.readouterr().out)["coverage"] == 0.875
    path = tmp_path / "packet.json"
    path.write_text(
        packet.model_copy(
            update={"depth": encoded(np.zeros((64, 64), dtype=np.uint16))}
        ).model_dump_json()
    )
    assert main(cli_args(path)) == 1
    assert json.loads(capsys.readouterr().out)["status"] == "no_valid_depth"


def test_cli_invalid_input(tmp_path, capsys, monkeypatch):
    path = tmp_path / "bad.json"
    path.write_text('{"rgb":"private-image-value"}')
    with pytest.raises(SystemExit) as error:
        main(cli_args(path))
    assert error.value.code == 2
    assert "private-image-value" not in capsys.readouterr().err
    with pytest.raises(SystemExit) as error:
        main(cli_args(path.with_name("absent.json")))
    assert error.value.code == 2
    assert "Could not read" in capsys.readouterr().err
    monkeypatch.setattr("scripts.qualify_depth.MAX_BODY", 2)
    with pytest.raises(SystemExit) as error:
        main(cli_args())
    assert error.value.code == 2
    assert "input_too_large" in capsys.readouterr().err


def test_packet_api_enforces_body_bound(packet, calibration, reference, monkeypatch):
    monkeypatch.setattr("venom_module_vision.depth_qualification.MAX_BODY", 2)
    with pytest.raises(ValueError, match="packet_body_too_large"):
        qualify_packet(packet, calibration, reference)


def test_cli_redacts_extra_field_name(tmp_path, capsys):
    data = json.loads(CALIBRATION_PATH.read_bytes())
    data["calibration"]["private-room-name\nterminal-control"] = "private value"
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(data))
    with pytest.raises(SystemExit) as result:
        main(cli_args(calibration_path=path))
    assert result.value.code == 2
    output = capsys.readouterr()
    assert not output.out
    assert "calibration.<unexpected>" in output.err
    assert "private" not in output.err
    assert "terminal-control" not in output.err


def test_cli_redacts_unknown_timestamp_key(tmp_path, capsys):
    data = json.loads(PACKET_PATH.read_bytes())
    data["timestamps"]["private-camera-name"] = "private value"
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(data))
    with pytest.raises(SystemExit) as result:
        main(cli_args(packet_path=path))
    assert result.value.code == 2
    output = capsys.readouterr()
    assert not output.out
    assert "timestamps.<unexpected>" in output.err
    assert "private" not in output.err
