"""Contracts for operator-owned catalogue records and spatial placements."""

import itertools
from math import hypot
from typing import Annotated, Literal

from pydantic import Field, field_validator, model_validator

from .map_catalog import MapRef
from .object_taxonomy import CATEGORY_IDS, LabelMapping
from .sources import Contract
from .spatial_map import Digest, Identifier, Label, MapFrame, Millis, Point

Revision = Annotated[int, Field(ge=1, le=2**53 - 1)]
ObjectId = Annotated[str, Field(pattern=r"^[a-f0-9]{32}$")]
Aliases = Annotated[list[Label], Field(max_length=32)]
Axes = Annotated[list[Label], Field(min_length=3, max_length=3)]
Unit = Literal["m", "cell", "unknown"]
Mobility = Literal["fixed", "movable", "unknown"]
ObjectState = Literal["active", "archived", "merged"]
Reason = Annotated[str, Field(min_length=1, max_length=512, pattern=r"\S")]


class PointGeometry(Contract):
    kind: Literal["point"]
    point: Point


class PolygonGeometry(Contract):
    kind: Literal["polygon"]
    vertices: list[Point] = Field(min_length=3, max_length=128)

    @model_validator(mode="after")
    def check_shape(self):
        points = (
            self.vertices[:-1]
            if self.vertices[0] == self.vertices[-1]
            else self.vertices
        )
        if len(points) < 3 or len(set(map(tuple, points))) != len(points):
            raise ValueError("invalid_polygon")
        # Reject zero vector area and non-planar outlines. The last point is
        # implicitly connected to the first, regardless of explicit closure.
        base = points[0]
        area = [0.0, 0.0, 0.0]
        for a, b in itertools.pairwise(points):
            u = [a[i] - base[i] for i in range(3)]
            v = [b[i] - base[i] for i in range(3)]
            for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
                area[i] += u[j] * v[k] - u[k] * v[j]
        magnitude = hypot(*area)
        if magnitude <= 1e-12:
            raise ValueError("invalid_polygon_area")
        scale = max(hypot(*(p[i] - base[i] for i in range(3))) for p in points)
        if any(
            abs(sum(area[i] * (p[i] - base[i]) for i in range(3))) / magnitude
            > 1e-6 * scale
            for p in points
        ):
            raise ValueError("nonplanar_polygon")
        return self


class BoxGeometry(Contract):
    kind: Literal["oriented_box"]
    center: Point
    size: list[Annotated[float, Field(gt=0, le=1_000_000_000)]] = Field(
        min_length=3, max_length=3
    )
    orientation: list[Annotated[float, Field(ge=-1, le=1)]] = Field(
        min_length=4, max_length=4
    )

    @field_validator("orientation")
    @classmethod
    def normalized(cls, orientation):
        if abs(hypot(*orientation) - 1) > 0.001:
            raise ValueError("invalid_quaternion")
        return orientation


class MeshGeometry(Contract):
    kind: Literal["mesh_reference"]
    layer_id: Identifier


class UnknownGeometry(Contract):
    kind: Literal["unknown"]


Geometry = Annotated[
    PointGeometry | PolygonGeometry | BoxGeometry | MeshGeometry | UnknownGeometry,
    Field(discriminator="kind"),
]


class SpaceRef(Contract):
    space_id: Identifier
    revision: Identifier
    sha256: Digest


class PlacementInput(Contract):
    map: MapRef
    frame_id: Identifier
    unit: Unit
    axes: Axes
    geometry: Geometry
    method: Literal["manual_point", "manual_shape", "source_anchor"]
    space: SpaceRef | None = None

    @model_validator(mode="after")
    def check_geometry(self):
        if self.unit == "unknown" and self.geometry.kind != "unknown":
            raise ValueError("unknown_unit_requires_unknown_geometry")
        if self.geometry.kind == "oriented_box" and self.unit != "m":
            raise ValueError("metric_box_required")
        if self.unit == "cell":
            points = []
            if isinstance(self.geometry, PointGeometry):
                points = [self.geometry.point]
            elif isinstance(self.geometry, PolygonGeometry):
                points = self.geometry.vertices
            elif isinstance(self.geometry, MeshGeometry):
                raise ValueError("cell_mesh_not_supported")
            if any(point[2] != 0 for point in points):
                raise ValueError("cell_plane_normal_required")
        if self.method == "manual_point" and self.geometry.kind not in (
            "point",
            "unknown",
        ):
            raise ValueError("manual_point_geometry_required")
        if self.method == "manual_shape" and self.geometry.kind not in (
            "polygon",
            "oriented_box",
            "unknown",
        ):
            raise ValueError("manual_shape_geometry_required")
        return self


class Placement(PlacementInput):
    placement_id: ObjectId
    object_id: ObjectId
    source_layer_id: Identifier | None = None
    proposal_id: Digest | None = None
    status: Literal["local", "pending"]
    created_ms: Millis
    object_revision: Revision
    error_bound_m: None = None


class ObjectFields(Contract):
    category_id: Identifier
    display_name: Label
    aliases: Aliases = Field(default_factory=list)
    building_id: Identifier | None = None
    level_id: Identifier | None = None
    room_id: Identifier | None = None
    mobility: Mobility = "unknown"

    @field_validator("category_id")
    @classmethod
    def known_category(cls, value):
        if value not in CATEGORY_IDS:
            raise ValueError("unknown_category")
        return value

    @field_validator("aliases")
    @classmethod
    def unique_aliases(cls, value):
        if len(set(value)) != len(value):
            raise ValueError("duplicate_aliases")
        return value


class ObjectRecord(ObjectFields):
    object_id: ObjectId
    display_id: str = Field(pattern=r"^O-[a-f0-9]{12}$")
    state: ObjectState = "active"
    revision: Revision
    created_ms: Millis
    updated_ms: Millis
    merged_into: ObjectId | None = None
    current_placement: Placement | None = None


class Mutation(Contract):
    idempotency_key: Identifier
    reason: Reason | None = None


class Change(Mutation):
    expected_revision: Revision


class CreateObject(ObjectFields, Mutation):
    initial_placement: PlacementInput | None = None


class PatchObject(Change):
    category_id: Identifier | None = None
    display_name: Label | None = None
    aliases: Aliases | None = None
    building_id: Identifier | None = None
    level_id: Identifier | None = None
    room_id: Identifier | None = None
    mobility: Mobility | None = None
    state: Literal["active", "archived"] | None = None
    placement: PlacementInput | None = None

    @model_validator(mode="after")
    def check_fields(self):
        fields = self.model_fields_set - {
            "idempotency_key",
            "reason",
            "expected_revision",
        }
        if not fields or any(
            getattr(self, field) is None
            for field in fields
            if field not in ("building_id", "level_id", "room_id")
        ):
            raise ValueError("invalid_patch")
        return self


class SetPlacement(PlacementInput, Change):
    pass


class RevertObject(Change):
    target_revision: Revision


class MergeObject(Change):
    source_object_id: ObjectId
    source_expected_revision: Revision


class SplitObject(Change):
    display_name: Label


class HistoryEvent(Contract):
    revision: Revision
    action: Literal[
        "create",
        "patch",
        "placement",
        "revert",
        "merge",
        "merged",
        "split",
        "split_from",
        "proposal",
    ]
    created_ms: Millis
    reason: Reason | None = None
    related_object_id: ObjectId | None = None
    object: ObjectRecord


class SurfaceAnnotation(Contract):
    layer_id: Identifier
    position: Point
    monotonic_ms: float = Field(ge=0, le=2**53 - 1)


class AnnotationExport(Contract):
    schema_version: Literal[1]
    status: Literal["pending"]
    source_id: Literal["quest"]
    map_id: Identifier
    map_revision: Identifier
    frame: MapFrame
    clock_id: Literal["webxr-frame-monotonic"]
    annotations: list[SurfaceAnnotation] = Field(min_length=1, max_length=100)


class ImportProposals(Mutation):
    map: MapRef
    annotations: AnnotationExport | None = None


class Proposal(PlacementInput):
    proposal_id: Digest
    layer_id: Identifier
    raw_label: Label
    provider: str
    profile: str
    mapping: LabelMapping | None = None
    anchor_id: Identifier | None = None
    annotation: SurfaceAnnotation | None = None
    category_id: Identifier
    status: Literal["pending", "accepted", "rejected"] = "pending"
    object_id: ObjectId | None = None
    decision_reason: Reason | None = None


class DecideProposal(Mutation):
    decision: Literal["accept", "reject"]
    category_id: Identifier | None = None
    display_name: Label | None = None
