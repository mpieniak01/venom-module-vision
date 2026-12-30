"""Portable input contract. A source describes a camera, never a network target."""

from math import hypot
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

MAX_BODY = 12 * 1024 * 1024
MAX_SKEW_MS = 35
Id = Annotated[str, Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")]
Millis = Annotated[float, Field(ge=0, le=2**53 - 1)]
Image64 = Annotated[str, Field(min_length=4, max_length=6 * 1024 * 1024)]
Positive = Annotated[float, Field(gt=0, le=100000)]


class Contract(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, allow_inf_nan=False, frozen=True
    )


class Source(Contract):
    id: Id
    name: str
    motion: Literal["fixed", "ptz", "robot", "head", "free"]
    streams: tuple[str, ...] = ("rgb",)
    capabilities: tuple[str, ...] = ()
    provider: str


def registry(*sources: Source) -> dict[str, Source]:
    result = {}
    for source in sources:
        if source.id in result or "rgb" not in source.streams:
            raise ValueError("invalid_source_registration")
        result[source.id] = source
    return result


SOURCES = registry(
    Source(
        id="xiaomi",
        name="Xiaomi C500 Pro",
        motion="ptz",
        capabilities=("pan", "tilt", "pose"),
        provider="smart_home",
    ),
    Source(id="usb", name="USB RGB", motion="fixed", provider="usb"),
    Source(
        id="rgbd",
        name="USB RGB-D",
        motion="fixed",
        streams=("rgb", "depth", "ir"),
        capabilities=("metric_depth",),
        provider="usb",
    ),
    Source(
        id="quest",
        name="Meta Quest 3",
        motion="head",
        streams=("rgb", "right"),
        capabilities=("pose", "stereo", "environment_depth"),
        provider="xr",
    ),
    Source(
        id="rider",
        name="Rider-Pi",
        motion="robot",
        capabilities=("pose", "frame_identity"),
        provider="rider",
    ),
    Source(
        id="loona",
        name="Loona",
        motion="robot",
        capabilities=("tilt", "pose"),
        provider="loona",
    ),
    Source(id="rtsp", name="IP / RTSP", motion="fixed", provider="decoder"),
    Source(
        id="recording",
        name="Replay",
        motion="free",
        streams=("rgb", "right", "ir", "depth"),
        capabilities=("pose", "stereo", "metric_depth"),
        provider="file",
    ),
)


class Intrinsics(Contract):
    fx: Positive
    fy: Positive
    cx: float = Field(ge=0)
    cy: float = Field(ge=0)


class Calibration(Contract):
    intrinsics: Intrinsics | None = None
    depth_aligned: bool = False
    rectified: bool = False
    baseline_m: float | None = Field(default=None, gt=0, le=5)


class Pose(Contract):
    frame: Id
    orientation: list[float] | None = Field(default=None, min_length=4, max_length=4)
    position_m: list[float] | None = Field(default=None, min_length=3, max_length=3)
    pan_deg: float | None = Field(default=None, ge=-360, le=360)
    tilt_deg: float | None = Field(default=None, ge=-180, le=180)
    zoom: Positive | None = None

    @model_validator(mode="after")
    def check_orientation(self):
        if self.orientation is not None and abs(hypot(*self.orientation) - 1) > 1e-3:
            raise ValueError("unit_quaternion_required")
        if (self.pan_deg is None) != (self.tilt_deg is None):
            raise ValueError("pan_and_tilt_required")
        if self.orientation is not None and self.pan_deg is not None:
            raise ValueError("ambiguous_orientation")
        return self


class Camera2Lens(Contract):
    width: int = Field(ge=64, le=8192)
    height: int = Field(ge=64, le=8192)
    intrinsics: tuple[float, float, float, float, float]
    rotation: tuple[float, float, float, float]
    translation: tuple[float, float, float]

    @model_validator(mode="after")
    def check_lens(self):
        fx, fy, cx, cy, skew = self.intrinsics
        if not (
            0.2 * self.width < fx < 3 * self.width
            and 0.2 * self.height < fy < 3 * self.height
            and 0.2 * self.width < cx < 0.8 * self.width
            and 0.2 * self.height < cy < 0.8 * self.height
            and abs(skew) < 1e-4
            and abs(hypot(*self.rotation) - 1) < 1e-3
            and hypot(*self.translation) < 1
        ):
            raise ValueError("camera2_invalid_lens")
        return self


class Camera2Pair(Contract):
    left: Camera2Lens
    right: Camera2Lens


class NativeSourceFrame(Contract):
    """Provider-declared native frame, separate from the uploaded preview bytes."""

    camera_session: Annotated[str, Field(pattern=r"^[a-zA-Z0-9_-]{1,160}$")]
    sequence: int = Field(ge=1, le=2**53 - 1)
    transport_epoch: int = Field(ge=0, le=2**53 - 1)
    pipeline_revision: int = Field(ge=1, le=2**53 - 1)
    frame_id: Annotated[str, Field(pattern=r"^[a-zA-Z0-9_-]{1,160}$")]
    sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]

    @model_validator(mode="after")
    def matching_identity(self):
        if self.frame_id != f"{self.camera_session}-{self.sequence}":
            raise ValueError("source_frame_identity")
        return self


class Packet(Contract):
    camera2: Camera2Pair | None = None
    source_id: Id
    session_id: Id
    device_id: Id | None = None
    transport_epoch: Id | None = None
    source_frame: NativeSourceFrame | None = None
    sequence: int = Field(ge=1, le=2**53 - 1)
    captured_ms: Millis
    profile: Id = "demo"
    rgb: Image64 | None = None
    right: Image64 | None = None
    depth: Image64 | None = None
    ir: Image64 | None = None
    pose: Pose | None = None
    calibration: Calibration | None = None
    timestamps: dict[Literal["ir", "right", "depth", "pose"], Millis] = Field(
        default_factory=dict
    )

    @model_validator(mode="after")
    def synchronized(self):
        if self.source_frame is not None and (
            self.source_id != "rider" or self.rgb is None
        ):
            raise ValueError("source_frame_requires_rider_rgb")
        if self.camera2 and (
            self.source_id != "quest" or not self.right or self.calibration
        ):
            raise ValueError("camera2_requires_raw_quest_pair")
        extra = {
            key
            for key in ("right", "depth", "ir", "pose")
            if getattr(self, key) is not None
        }
        if self.rgb is None and (extra or self.calibration):
            raise ValueError("missing_rgb")
        if extra != self.timestamps.keys():
            raise ValueError("timestamp_required_per_stream")
        times = [self.captured_ms, *self.timestamps.values()]
        if max(times) - min(times) > MAX_SKEW_MS:
            raise ValueError("unsynchronized_streams")
        if self.depth and not (self.calibration and self.calibration.depth_aligned):
            raise ValueError("depth_must_be_registered_to_rgb")
        return self

    def validate_source(self, sources: dict[str, Source]) -> Source:
        source = sources.get(self.source_id)
        if source is None:
            raise ValueError("unknown_source")
        allowed = set(source.streams)
        if "pose" in source.capabilities:
            allowed.add("pose")
        if not self.timestamps.keys() <= allowed:
            raise ValueError("stream_not_supported")
        return source
