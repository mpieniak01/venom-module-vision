"""Shared metric projection convention across reconstruction and semantic geometry."""

from math import sqrt

import numpy as np
import pytest

from venom_module_vision.geometry import (
    calibration_digest,
    optical_to_local,
    project_depth_pixels,
)
from venom_module_vision.sources import Calibration, Intrinsics, Pose


def test_metric_optical_projection_and_active_xyzw_transform():
    lens = Intrinsics(fx=100, fy=200, cx=32, cy=32)
    points = project_depth_pixels(
        np.array([32, 52, 12]),
        np.array([32, 42, 22]),
        np.array([1.0, 2.0, 2.0]),
        lens,
    )
    np.testing.assert_allclose(points, [[0, 0, 1], [0.2, 0.2, 2], [-0.2, -0.2, 2]])
    result = optical_to_local(
        points,
        Pose(
            frame="map",
            orientation=[0, 0, sqrt(0.5), sqrt(0.5)],
            position_m=[1, 2, 3],
        ),
    )
    np.testing.assert_allclose(result, [[1, 2, 4], [0.8, 2.2, 5], [1.2, 1.8, 5]])
    with pytest.raises(ValueError, match="metric_6dof_pose_required"):
        optical_to_local(points, Pose(frame="map"))


def test_registered_calibration_digest_stable_and_bound_to_dimensions():
    calibration = Calibration(
        intrinsics=Intrinsics(fx=100, fy=200, cx=32, cy=32), depth_aligned=True
    )
    digest = calibration_digest(calibration, 64, 64)
    assert digest == "85f2d8dd45881f290caf925306a0799e624903c8cc7190f122e82641e3b4325f"
    assert calibration_digest(calibration, 65, 64) != digest
    assert calibration_digest(Calibration(), 64, 64) != digest
