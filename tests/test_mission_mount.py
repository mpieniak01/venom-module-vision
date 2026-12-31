import json

import numpy as np
import pytest

from venom_module_vision.mission_mount import estimate_mount


def _report(roll=2, pitch=-1, *, camera_roll=-2, camera_pitch=-1):
    return dict(
        imu_median_deg=dict(roll=roll, pitch=pitch, yaw=172),
        rider=dict(roll_deg=camera_roll, pitch_deg=camera_pitch),
    )


def _rotation(r, p, y):
    roll, pitch, yaw = np.deg2rad([r, p, y])
    cr, cp, cy = np.cos([roll, pitch, yaw])
    sr, sp, sy = np.sin([roll, pitch, yaw])
    return (
        np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
        @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
        @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    )


def _recordings(mount):
    cases = {}
    for i, (r, p) in enumerate([(0, 0), (-12, 10), (15, 5), (5, -15)]):
        x, y, z = (_rotation(r, p, 30 * i) @ mount)[2]
        cases[str(i)] = _report(
            r,
            p,
            camera_roll=float(np.degrees(np.arctan2(-y, z))),
            camera_pitch=float(np.degrees(np.arcsin(-x))),
        )
    return cases


def test_known_mount_full_rotation_and_signs():
    data = _recordings(_rotation(6, -3, 0))
    result = estimate_mount(data)
    json.dumps(result, allow_nan=False)
    fit = result["conditional"]
    assert fit["roll_deg"] == pytest.approx(6)
    assert fit["pitch_deg"] == pytest.approx(-3)
    assert fit["max_residual_deg"] < 1e-10
    assert fit["held_out_max_deg"] < 1e-10
    assert result["imu_span_deg"] == pytest.approx(dict(roll=27, pitch=25))
    assert len(result["signed_axis_alternatives"]) == 7
    assert all(
        f["held_out_max_deg"] > 1 for f in result["signed_axis_alternatives"].values()
    )
    assert result["axes_verified"] is False
    assert result["posture_verified"] is False
    assert result["mount_verified"] is False
    assert result["confirmed_free_pixels"] == 0


def test_signed_permutation_hypothesis():
    data = _recordings(_rotation(-2, 3, 0))
    for report in data.values():
        imu = report["imu_median_deg"]
        imu["roll"], imu["pitch"] = imu["pitch"], -imu["roll"]
    result = estimate_mount(data)
    assert result["conditional"]["held_out_max_deg"] > 1
    assert (
        result["signed_axis_alternatives"]["-pitch,+roll"]["held_out_max_deg"] < 1e-10
    )


@pytest.mark.parametrize("yaw", [-15, 15])
def test_yaw_sensitivity_is_conditional(yaw):
    result = estimate_mount(_recordings(_rotation(5, -4, yaw)))
    assert result["yaw_deg"] is result["translation_cm"] is None
    fit = next(f for f in result["yaw_sensitivity"] if f["assumed_yaw_deg"] == yaw)
    assert fit["held_out_max_deg"] < 1e-10
    assert fit["roll_deg"] == pytest.approx(5)
    assert fit["pitch_deg"] == pytest.approx(-4)
    assert result["conditional"]["held_out_max_deg"] > 1


def test_repeated_tilt_does_not_constrain_mapping_or_heading():
    a, b = _report(), _report()
    b["imu_median_deg"]["yaw"] = -86
    result = estimate_mount(dict(a=a, b=b))
    assert result["diagnostic_only"] and not result["axes_verified"]
    assert result["imu_span_deg"] == dict(roll=0, pitch=0)
    assert result["camera_span_deg"] == dict(roll=0, pitch=0)
    for fit in [
        result["conditional"],
        *result["signed_axis_alternatives"].values(),
        *result["yaw_sensitivity"],
    ]:
        assert fit["held_out_max_deg"] < 1e-10
    assert result["conditional"]["roll_deg"] == pytest.approx(0)
    assert result["conditional"]["pitch_deg"] == pytest.approx(0)


def test_two_series_leave_out_is_not_in_sample_error():
    result = estimate_mount(
        dict(
            a=_report(0, 0, camera_roll=0, camera_pitch=1),
            b=_report(0, 0, camera_roll=0, camera_pitch=3),
        )
    )
    assert result["max_imu_tilt_change_deg"] == pytest.approx(0)
    assert result["max_camera_tilt_change_deg"] == pytest.approx(2)
    assert result["fixed_rotation_max_error_lower_bound_deg"] == pytest.approx(1)
    assert result["conditional"]["max_residual_deg"] == pytest.approx(1)
    assert result["conditional"]["held_out_max_deg"] == pytest.approx(2)


@pytest.mark.parametrize(
    "value", [None, True, "2", float("nan"), float("inf"), 45, -45]
)
def test_invalid_angle(value):
    with pytest.raises(ValueError, match="invalid_near_level"):
        estimate_mount(dict(a=_report(), b=_report(camera_pitch=value)))


@pytest.mark.parametrize(
    "series",
    [
        {},
        {"a": _report()},
        {"a": _report(), "b": {}},
        {"a": _report(), " ": _report()},
        {
            "a": dict(_report(), manifest_sha256="b" * 64),
            "b": dict(_report(), manifest_sha256="B" * 64),
        },
    ],
)
def test_invalid_series(series):
    with pytest.raises(ValueError):
        estimate_mount(series)


def test_invalid_inverse_rejected_instead_of_nan():
    with pytest.raises(ValueError, match="incompatible_mount_hypothesis"):
        estimate_mount(dict(a=_report(), b=_report(44.9, 21, camera_pitch=44.9)))
