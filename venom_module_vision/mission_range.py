"""Visual-range estimates limited to a pre-existing Rider image reference."""

from typing import Annotated, Literal

import numpy as np
from pydantic import Field, model_validator

from .mission_joint_map import CODES, rider_projections
from .mission_overlap import PairReview
from .sources import Contract

Unit = Annotated[float, Field(ge=0, le=1)]
Cm = Annotated[float, Field(ge=0.1, le=1000)]
Edge = Annotated[
    list[Annotated[list[Unit], Field(min_length=2, max_length=2)]],
    Field(min_length=2, max_length=2),
]


class RangeValues(Contract):
    reference_pose: Literal["lowest"]
    visible: bool
    frame_size: list[Annotated[int, Field(ge=32, le=1920)]] = Field(
        min_length=2, max_length=2
    )
    camera_height_cm: Cm
    robot_width_cm: Cm
    track_width_cm: Cm
    left_edge: Edge
    right_edge: Edge
    markers: list[list[float]] = Field(min_length=4, max_length=8)

    @model_validator(mode="after")
    def geometry(self):
        if any(
            len(p) != 2 or not (0.1 <= p[0] <= 1000 and 0 <= p[1] <= 1)
            for p in self.markers
        ):
            raise ValueError("invalid_reference_sample")
        distance, y = np.array(self.markers).T
        left, right = np.array(self.left_edge), np.array(self.right_edge)
        if (
            np.any(np.diff(distance) <= 0)
            or np.any(np.diff(y) >= 0)
            or not np.array_equal(left[:, 1], right[:, 1])
            or left[0, 1] >= left[1, 1]
            or np.any(right[:, 0] - left[:, 0] < 0.01)
            or self.robot_width_cm > self.track_width_cm
            or max(y[-1], left[0, 1]) >= min(y[0], left[1, 1])
        ):
            raise ValueError("invalid_reference_geometry")
        return self


class RangeReference(Contract):
    purpose: Literal["visual_reference_only"]
    version: Literal[1]
    revision: int = Field(ge=1)
    values: RangeValues


def _fits(ref):
    distance, y = np.array(ref.markers).T
    # Reciprocal forward distance is approximately affine in image row
    # for a level ground plane. Hold out each original sample in turn.
    models = []
    held = []
    for i in [None, *range(len(y))]:
        keep = np.arange(len(y)) != i
        slope, offset = np.polyfit(y[keep], 1 / distance[keep], 1)
        if slope <= 0 or slope * y[-1] + offset <= 0:
            raise ValueError("nonphysical_range_fit")
        models.append((slope, offset))
        if i is not None:
            held.append(float(abs(1 / (slope * y[i] + offset) - distance[i])))
    return models, held


def _lane(ref, points):
    x, y = points.T
    left, right = np.array(ref.left_edge), np.array(ref.right_edge)
    lo = np.interp(y, left[:, 1], left[:, 0])
    hi = np.interp(y, right[:, 1], right[:, 0])
    return (
        (x >= lo)
        & (x <= hi)
        & (y >= max(left[0, 1], ref.markers[-1][1]))
        & (y <= min(left[1, 1], ref.markers[0][1]))
    )


def distance_layers(spec: PairReview, reference: RangeReference, labels: np.ndarray):
    """Use only the classified pixels of joint_map for this same review.

    Rows give forward distance, not radial range or distance to an obstacle.
    Min/max are sensitivity to model choice, never error bounds.
    """
    ref = reference.values
    models, held = _fits(ref)
    rows, cols = np.nonzero(
        np.isin(
            labels,
            [
                CODES[k]
                for k in (
                    "rider_only_rug",
                    "rider_only_floor",
                    "xiaomi_only_rug",
                    "xiaomi_only_floor",
                    "both_floor",
                    "both_rug",
                )
            ],
        )
    )
    points = np.column_stack((cols, rows)).astype(float)
    eligible = np.ones(len(rows), bool)
    low = np.full(len(rows), np.inf)
    high = np.zeros(len(rows))
    distance, y = np.array(ref.markers).T
    for i, coords in enumerate(rider_projections(spec, points)):
        norm = coords / ref.frame_size
        eligible &= _lane(ref, norm)
        v = np.clip(norm[:, 1], y[-1], y[0])
        estimate = 1 / np.interp(v, y[::-1], 1 / distance[::-1])
        if i == 0:
            central = estimate
        low = np.minimum(low, estimate)
        high = np.maximum(high, estimate)
        for slope, offset in models:
            trial = 1 / (slope * v + offset)
            low = np.minimum(low, trial)
            high = np.maximum(high, trial)
    layers = {}
    for name, value in (
        ("forward_cm", central),
        ("sensitivity_min_cm", low),
        ("sensitivity_max_cm", high),
    ):
        layer = np.full(labels.shape, np.nan, np.float32)
        layer[rows[eligible], cols[eligible]] = value[eligible]
        layers[name] = layer
    both = np.isin(labels, [CODES["both_rug"], CODES["both_floor"]])
    report = {
        "assumed_pose": ref.reference_pose,
        "reference_revision": reference.revision,
        "camera_height_cm": ref.camera_height_cm,
        "track_width_cm": ref.track_width_cm,
        "metric_verified": False,
        "held_out_errors_cm": held,
        "max_held_out_error_cm": max(held),
        "estimated_pixels": int(eligible.sum()),
        "both_views_estimated_pixels": int(both[rows[eligible], cols[eligible]].sum()),
        "forward_span_cm": [
            float(central[eligible].min()),
            float(central[eligible].max()),
        ]
        if eligible.any()
        else None,
    }
    return report, layers
