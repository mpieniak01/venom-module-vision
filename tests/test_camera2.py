import numpy as np
import pytest
from pydantic import ValidationError

from venom_module_vision.camera2 import rig
from venom_module_vision.frames import encoded
from venom_module_vision.pipeline import Pipeline
from venom_module_vision.sources import Camera2Pair, Packet


def pair():
    lens = {
        "width": 1280,
        "height": 1280,
        "intrinsics": (866.0, 866.0, 639.5, 639.5, 0.0),
        "rotation": (-1.0, 0.0, 0.0, 0.0),
    }
    return {
        "left": lens | {"translation": (-0.032, 0.0, 0.0)},
        "right": lens | {"translation": (0.032, 0.0, 0.0)},
    }


def packet(dy=0, skew=0):
    image = np.random.default_rng(42).integers(0, 255, (320, 320, 3), dtype=np.uint8)
    return {
        "source_id": "quest",
        "session_id": "quest",
        "sequence": 1,
        "captured_ms": 100,
        "timestamps": {"right": 100 + skew},
        "rgb": encoded(image),
        "right": encoded(np.roll(image, (dy, -14), axis=(0, 1))),
        "camera2": pair(),
    }


def test_range():
    p = Packet.model_validate_json(Packet(**packet()).model_dump_json())
    r = Pipeline(device="cpu").analyze(p)
    d = r["diagnostics"]
    assert d["stereo_matches"] >= 12 and d["stereo_vertical_px"] < 1
    assert d["center_distance_m"] == pytest.approx(0.064 * 216.5 / 14, abs=0.03)
    assert r["depth_kind"] == "stereo"


@pytest.mark.parametrize("dy,skew", [(10, 0), (0, 9)])
def test_bad_pair_without_metric(dy, skew):
    r = Pipeline(device="cpu").analyze(Packet(**packet(dy, skew)))
    assert not r["diagnostics"]["stereo_valid"]
    assert r["diagnostics"]["center_distance_m"] is None
    assert r["depth_kind"] == "none"


def test_reject_invalid_geometry():
    p = pair()
    with pytest.raises(ValueError, match="cropped"):
        rig(Camera2Pair(**p), 640, 480)
    with pytest.raises(ValueError, match="inconsistent_pose"):
        rig(Camera2Pair(left=p["right"], right=p["left"]), 640, 640)
    with pytest.raises(ValidationError):
        Packet(**(packet() | {"source_id": "usb"}))
    with pytest.raises(ValidationError):
        Camera2Pair(
            left=p["left"] | {"rotation": (0.0, 0.0, 0.0, 0.0)}, right=p["right"]
        )


@pytest.mark.parametrize("size", [640, 1280])
def test_negotiated_stereo(size):
    image = np.random.default_rng(42).integers(0, 255, (size, size, 3), dtype=np.uint8)
    disparity = int(size * 14 / 320)
    body = packet() | {
        "rgb": encoded(image, jpeg=True),
        "right": encoded(np.roll(image, -disparity, axis=1), jpeg=True),
    }
    result = Pipeline(device="cpu").analyze(
        Packet(**body), "quest-local", f"stereo_{size}"
    )
    assert result["width"] == result["height"] == size
    assert result["depth_kind"] == "stereo"
    assert result["diagnostics"]["stereo_valid"]
    assert result["diagnostics"]["center_distance_m"] == pytest.approx(
        0.064 * 216.5 / 14, abs=0.1
    )
