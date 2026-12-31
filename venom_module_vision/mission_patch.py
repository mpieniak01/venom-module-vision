"""Conservative floor-mask projection for a single offline comparison."""

from typing import Annotated

import cv2
import numpy as np
from pydantic import Field, model_validator

from .calibration import Camera
from .mission import Mission, Row
from .mission_compare import CompareRequest, Comparison, compare
from .mission_pose import MAX_RESIDUAL_PX, PoseRequest, View, _floor_pose
from .sources import Contract, Millis

MaskRow = Annotated[str, Field(pattern=r"^[.#?]{1,1920}$")]


class PatchRequest(Contract):
    """Full-frame evidence for the pose exposure, using calibrated RGB pixels.

    '.' requires confirmed floor. '#' marks obstacles. Use '?' for occlusions,
    including the robot's silhouette, missing evidence and uncertain clearance.
    """

    mission: Mission
    pose: PoseRequest
    mask: list[MaskRow] = Field(min_length=64, max_length=1920)
    mask_frame: View
    mask_captured_ms: Millis

    @model_validator(mode="after")
    def consistent(self):
        if (
            self.mask_frame != self.pose.frame
            or self.mask_captured_ms != self.pose.captured_ms
        ):
            raise ValueError("mask_exposure_mismatch")
        camera = self.pose.camera
        if len(self.mask) != camera.height or any(
            len(row) != camera.width for row in self.mask
        ):
            raise ValueError("mask_size_mismatch")
        return self


class PatchResult(Contract):
    xiaomi_grid: list[Row]
    comparison: Comparison


def _bounds(camera: Camera, rays: np.ndarray):
    """Enclose the entire distorted footprint, including curved edges.

    Perspective maps a floor cell in front of the camera to a convex quad.
    Bound lens displacement over its normalized bounding box using the norm
    of the distortion Jacobian. This can deliberately include extra pixels.
    """
    quad = rays[:, :, :2] / rays[:, :, 2:]
    low, high = quad.min(axis=1), quad.max(axis=1)
    centre = (low + high) / 2
    radius = np.linalg.norm(np.maximum(abs(low), abs(high)), axis=1)
    k1, k2, p1, p2, k3 = abs(camera.D)
    # Derivative norm of v * |v|^(2n) is (2n+1)*|v|^(2n).
    # Each tangential term has derivative norm at most 6*|v|.
    variation = (
        3 * k1 * radius**2
        + 5 * k2 * radius**4
        + 7 * k3 * radius**6
        + 6 * (p1 + p2) * radius
    )
    displacement = variation * np.linalg.norm(high - low, axis=1) / 2
    centres = np.column_stack((centre, np.ones(len(centre))))
    zero = np.zeros(3)
    pixels = cv2.projectPoints(centres, zero, zero, camera.K, camera.D)[0].reshape(
        -1, 2
    )
    extent = ((high - low) / 2 + displacement[:, None]) * [camera.fx, camera.fy]
    # Account for the accepted calibration residual and pixel edges.
    extent += MAX_RESIDUAL_PX + 0.5
    # Reject possible lens foldovers and cells too thin to resolve. Quad area
    # divided by its diameter lower-bounds the width in every direction.
    a, b = quad[:, 2] - quad[:, 0], quad[:, 3] - quad[:, 1]
    area = abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) / 2
    resolvable = area * (1 - variation) * min(camera.fx, camera.fy) > np.linalg.norm(
        high - low, axis=1
    )
    return np.floor(pixels - extent), np.ceil(pixels + extent), resolvable


def _project(request: PatchRequest) -> list[str]:
    camera = request.pose.camera.pinhole()
    origin, matrix, _, _ = _floor_pose(request.pose, camera)
    grid = request.mission.grid
    rows, cols = len(grid), len(grid[0])
    starts = np.indices((rows, cols))[::-1].reshape(2, -1).T
    xy = (
        starts[:, None, :] + [[0, 0], [1, 0], [1, 1], [0, 1]]
    ) * request.mission.cell_m
    rays = (xy - origin[:2]) @ matrix[:, :2].T - origin[2] * matrix[:, 2]
    visible = np.flatnonzero((rays[:, :, 2] > 1e-5).all(axis=1))
    result = np.full(rows * cols, "?", dtype="<U1")
    if len(visible):
        low, high, resolved = _bounds(camera, rays[visible])
        inside = resolved & (low >= 0).all(axis=1) & (high < camera.size).all(axis=1)
        left, top = low[inside].astype(int).T
        right, bottom = high[inside].astype(int).T + 1
        pixels = np.frombuffer(
            "".join(request.mask).encode("ascii"), dtype="S1"
        ).reshape(camera.height, camera.width)

        def contains(symbol):
            sums = cv2.integral((pixels == symbol).astype(np.uint8))
            return (
                sums[bottom, right]
                - sums[top, right]
                - sums[bottom, left]
                + sums[top, left]
            ) > 0

        result[visible[inside]] = np.where(
            contains(b"#"), "#", np.where(contains(b"?"), "?", ".")
        )
    return ["".join(row) for row in result.reshape(rows, cols)]


def project_patch(request: PatchRequest) -> PatchResult:
    """Apply the same pose and patch qualification as a direct comparison."""
    try:
        grid = _project(request)
    except cv2.error as exc:
        raise ValueError("pose_calculation_failed") from exc
    # compare validates the robot, full calibration coverage, tag and clock.
    comparison = compare(
        CompareRequest(mission=request.mission, pose=request.pose, xiaomi_grid=grid)
    )
    return PatchResult(xiaomi_grid=grid, comparison=comparison)
