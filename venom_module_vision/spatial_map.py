"""Versioned, source-neutral interchange for measured spatial geometry.

A document can describe a source frame that has not been metrically qualified.
Only the explicitly qualified status is eligible for subsequent use as a map.
"""

import base64
import binascii
import hashlib
import json
from typing import Annotated, Literal

from pydantic import Field, JsonValue, model_validator

from .sources import Contract

MAX_MAP_BYTES = 32 * 1024 * 1024
MAX_DIMENSION = 2048
MAX_VERTICES = 250_000
MAX_TRIANGLES = 500_000
MAX_LAYERS = 512
MAX_METADATA_BYTES = 64 * 1024
Identifier = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.:-]{0,127}$")]
Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
Label = Annotated[str, Field(min_length=1, max_length=128, pattern=r"\S")]
Coordinate = Annotated[float, Field(ge=-1_000_000_000, le=1_000_000_000)]
Point = Annotated[list[Coordinate], Field(min_length=3, max_length=3)]
Point2 = Annotated[list[Coordinate], Field(min_length=2, max_length=2)]
Index = Annotated[int, Field(ge=0, lt=MAX_VERTICES)]
Triangle = Annotated[list[Index], Field(min_length=3, max_length=3)]
Cell = Annotated[int, Field(ge=-1, le=1)]
Millis = Annotated[int, Field(ge=0, le=2**53 - 1)]
Status = Literal["pending", "validated", "invalid"]


class MapSizeError(ValueError):
    """The input or canonical map exceeds the document size limit."""


def canonical_json(value: JsonValue) -> bytes:
    """Canonical representation used by the local catalogue and layer digests."""
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


class WithMetadata(Contract):
    metadata: dict[Label, JsonValue] = Field(default_factory=dict, max_length=128)

    @model_validator(mode="after")
    def check_metadata(self):
        if len(canonical_json(self.metadata)) > MAX_METADATA_BYTES:
            raise ValueError("metadata_too_large")
        return self


class MapFrame(WithMetadata):
    id: Identifier
    unit: Literal["m", "cell", "unknown"]
    handedness: Literal["right", "left", "unknown"]
    axes: Annotated[list[Label], Field(min_length=3, max_length=3)]

    @model_validator(mode="after")
    def check_axes(self):
        # A label describes each successive coordinate. Opposing signed labels
        # describe the same basis axis, and are not an independent pair.
        labels = [axis.strip().lower().lstrip("+-") for axis in self.axes]
        if len(set(labels)) != 3 or not all(labels):
            raise ValueError("invalid_frame_axes")
        return self


class SourceRevision(WithMetadata):
    source_id: Identifier
    revision: Identifier
    session_id: Identifier | None = None
    captured_ms: Millis | None = None
    sha256: Digest | None = None


class Layer(WithMetadata):
    layer_id: Identifier
    source_id: Identifier
    source_revision: Identifier
    frame_id: Identifier
    status: Status = "pending"
    semantic: Label | None = None
    data_sha256: Digest | None = None

    def digest(self) -> str:
        value = self.model_dump(mode="json", exclude={"data_sha256"})
        return hashlib.sha256(canonical_json(value)).hexdigest()

    @model_validator(mode="after")
    def check_digest(self):
        if self.data_sha256 is not None and self.digest() != self.data_sha256:
            raise ValueError("layer_digest_mismatch")
        return self


class GridLayer(Layer):
    kind: Literal["grid"]
    width: int = Field(ge=1, le=MAX_DIMENSION)
    height: int = Field(ge=1, le=MAX_DIMENSION)
    origin: Point2 | None = None
    step: float | None = Field(default=None, gt=0, le=1_000_000_000)
    cells: list[Cell] = Field(min_length=1, max_length=MAX_DIMENSION**2)
    raw_cells_base64: str | None = Field(
        default=None, max_length=4 * ((MAX_DIMENSION**2 + 2) // 3)
    )
    legend: dict[Label, Label] = Field(default_factory=dict, max_length=256)

    @model_validator(mode="after")
    def check_grid(self):
        count = self.width * self.height
        if len(self.cells) != count:
            raise ValueError("grid_cell_count_mismatch")
        if self.raw_cells_base64 is not None:
            try:
                raw = base64.b64decode(self.raw_cells_base64, validate=True)
            except (ValueError, binascii.Error):
                raise ValueError("invalid_raw_grid") from None
            if len(raw) != count:
                raise ValueError("raw_grid_cell_count_mismatch")
        if self.status == "validated" and (self.origin is None or self.step is None):
            raise ValueError("grid_origin_and_step_required")
        return self


class PolygonLayer(Layer):
    kind: Literal["polygon"]
    vertices: list[Point] = Field(min_length=3, max_length=MAX_VERTICES)

    @model_validator(mode="after")
    def check_polygon(self):
        if len({tuple(point) for point in self.vertices}) < 3:
            raise ValueError("polygon_requires_three_distinct_vertices")
        return self


class MeshLayer(Layer):
    kind: Literal["mesh"]
    vertices: list[Point] = Field(min_length=3, max_length=MAX_VERTICES)
    triangles: list[Triangle] = Field(min_length=1, max_length=MAX_TRIANGLES)

    @model_validator(mode="after")
    def check_triangles(self):
        count = len(self.vertices)
        if any(len(set(face)) != 3 or max(face) >= count for face in self.triangles):
            raise ValueError("invalid_triangle")
        return self


class PointsLayer(Layer):
    kind: Literal["pointcloud", "points"]
    vertices: list[Point] = Field(min_length=1, max_length=MAX_VERTICES)


GeometryLayer = Annotated[
    GridLayer | PolygonLayer | MeshLayer | PointsLayer, Field(discriminator="kind")
]


class MapDocument(WithMetadata):
    schema_version: int = Field(ge=1, le=1)
    map_id: Identifier
    revision: Identifier
    created_ms: Millis
    frame: MapFrame
    status: Status = "pending"
    previous_revision: Identifier | None = None
    building: Identifier | None = None
    level: Identifier | None = None
    room: Identifier | None = None
    sources: list[SourceRevision] = Field(min_length=1, max_length=64)
    layers: list[GeometryLayer] = Field(min_length=1, max_length=MAX_LAYERS)

    @model_validator(mode="after")
    def check_references(self):
        if self.previous_revision == self.revision:
            raise ValueError("self_referencing_revision")
        sources = {(source.source_id, source.revision) for source in self.sources}
        if len(sources) != len(self.sources):
            raise ValueError("duplicate_source_revision")
        if len({layer.layer_id for layer in self.layers}) != len(self.layers):
            raise ValueError("duplicate_layer_id")
        for layer in self.layers:
            if (layer.source_id, layer.source_revision) not in sources:
                raise ValueError("unknown_layer_source")
            if layer.frame_id != self.frame.id:
                raise ValueError("unknown_layer_frame")
            if layer.status == "validated" and (
                self.frame.unit != "m" or self.frame.handedness == "unknown"
            ):
                raise ValueError("metric_frame_required")
        if self.status == "validated" and any(
            layer.status != "validated" for layer in self.layers
        ):
            raise ValueError("validated_map_requires_validated_layers")
        return self

    def encoded(self) -> bytes:
        """Bound the canonical representation, even after programmatic creation."""
        data = canonical_json(self.model_dump(mode="json"))
        if len(data) > MAX_MAP_BYTES:
            raise MapSizeError("map_too_large")
        return data

    def digest(self) -> str:
        return hashlib.sha256(self.encoded()).hexdigest()

    def same_revision(self, other: "MapDocument") -> bool:
        # A provider may export a byte-identical source snapshot later. In that
        # case keep the first local creation timestamp instead of duplicating it.
        left = self.model_dump(mode="json", exclude={"created_ms"})
        right = other.model_dump(mode="json", exclude={"created_ms"})
        return canonical_json(left) == canonical_json(right)


def decode_map(data: bytes) -> MapDocument:
    if len(data) > MAX_MAP_BYTES:
        raise MapSizeError("map_too_large")
    return MapDocument.model_validate_json(data)
