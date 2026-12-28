"""Offline calibration of native observation exports, one stream per run."""

import sys
from base64 import b64decode
from collections.abc import Callable, Iterator
from hashlib import sha256
from time import perf_counter_ns
from typing import Annotated, BinaryIO, Literal

import numpy as np
from pydantic import Field

from .adapters import records
from .frames import decode
from .handoff_features import Reference, enrich_observation
from .quality import prepare
from .sources import Contract, Image64, Millis, Positive
from .tabletop import (
    SECONDARY_SOURCES,
    Corners,
    DisplayClock,
    Point,
    Table,
    TableSource,
    read_marker,
)

Name = Annotated[str, Field(min_length=1, pattern=r"\S")]


class Native(Contract):
    version: int = Field(ge=1, le=1)
    episode_id: Name
    source: TableSource
    session_id: Name
    epoch: Name
    pipeline_revision: Name
    frame_id: Name
    origin_id: str = Field(pattern=r"^[a-f0-9]{64}$")
    sequence: int = Field(ge=1)
    clock: Name
    time_kind: Literal["capture", "publication", "unknown"]
    source_ms: Millis | None
    age_floor_ms: Millis | None
    received_ms: Millis
    quality: Literal["unknown", "poor", "good"]
    profile: Name | None
    exposure: None
    calibration_id: None
    model_version: None
    track_id: None
    zone: None
    features: dict[str, float] = Field(default_factory=dict, max_length=0)

    def follows(self, previous: "Native") -> bool:
        fields = (
            "source",
            "episode_id",
            "session_id",
            "epoch",
            "pipeline_revision",
            "clock",
            "time_kind",
            "profile",
        )
        return (
            all(getattr(self, k) == getattr(previous, k) for k in fields)
            and self.sequence > previous.sequence
            and self.received_ms >= previous.received_ms
        )


class Sample(Contract):
    observation: Native
    jpeg: Image64
    references: Corners | None
    point: Point | None

    def pixels(self, table: Table) -> np.ndarray:
        raw = b64decode(self.jpeg, validate=True)
        if (
            table.source != self.observation.source
            or not raw.startswith(b"\xff\xd8")
            or sha256(raw).hexdigest() != self.observation.origin_id
        ):
            raise ValueError("unmatched_export")
        rgb = decode(self.jpeg, "rgb")
        if rgb.shape[:2] != (table.height, table.width):
            raise ValueError("calibration_size_mismatch")
        return rgb


class Setup(Contract):
    table: Table
    display: DisplayClock | None
    max_age_ms: Positive


class Timing:
    """Track a feasible Pi-to-host offset interval without assuming equal clock origins."""

    def __init__(self):
        self.offset = (-float("inf"), float("inf"))
        self.code = -1
        self.last_source = -1.0

    def estimate(self, obs: Native, display: DisplayClock | None, code: int | None):
        # A missing marker does not reset a known publication sequence.
        if obs.source_ms is not None:
            if obs.source_ms <= self.last_source:
                raise ValueError("time_reversal")
            self.last_source = obs.source_ms
        if display is None or code is None or obs.source_ms is None:
            return None
        if code < self.code:
            raise ValueError("time_reversal")
        self.code = code
        window = display.exposure(code, obs.received_ms, obs.age_floor_ms or 0)
        if not window:
            return None
        if (obs.source, obs.clock, obs.time_kind) == (
            "rider",
            "pi_monotonic",
            "capture",
        ):
            lo = max(self.offset[0], window["min_ms"] - obs.source_ms)
            hi = min(self.offset[1], window["max_ms"] - obs.source_ms)
            if lo > hi:
                raise ValueError("inconsistent_capture_clock")
            self.offset = lo, hi
        elif obs.source in SECONDARY_SOURCES and (obs.clock, obs.time_kind) == (
            "host_monotonic",
            "publication",
        ):
            # Publication is only an upper bound on the optical interval.
            if not window["min_ms"] <= obs.source_ms <= obs.received_ms:
                return None
            window["max_ms"] = min(obs.source_ms, window["max_ms"])
        else:
            return None
        return window


def replay(
    stream: BinaryIO,
    setup: Setup,
    *,
    candidate_provider: Callable[[np.ndarray, Native], list[dict]] | None = None,
    reference: Reference | None = None,
    model_version: str | None = None,
) -> Iterator[dict]:
    """Output an ObservationV1 and separate diagnostics, without the JPEG or code."""
    if candidate_provider is not None and (reference is None or not model_version):
        raise ValueError("candidate reference and model version required")
    if candidate_provider is None and (
        reference is not None or model_version is not None
    ):
        raise ValueError("candidate provider required")
    table = setup.table
    timing = Timing()
    previous = None
    seen = set()
    frame_ids = set()
    x, y, w, h = table.marker_xywh
    for line in records(stream):
        sample = Sample.model_validate_json(line)
        obs = sample.observation
        if (
            (previous and not obs.follows(previous))
            or obs.origin_id in seen
            or obs.frame_id in frame_ids
        ):
            raise ValueError("record_discontinuity")
        previous = obs
        seen.add(obs.origin_id)
        frame_ids.add(obs.frame_id)
        rgb = sample.pixels(table)
        start = perf_counter_ns()
        code = read_marker(rgb[y : y + h, x : x + w])
        # Neutral fill keeps the marker from manufacturing scene contrast.
        mask = np.ones(rgb.shape[:2], dtype=bool)
        mask[y : y + h, x : x + w] = False
        rgb[~mask] = np.median(rgb[mask], axis=0)
        exposure = timing.estimate(obs, setup.display, code)
        elapsed = perf_counter_ns() - start
        _, diagnostics = prepare(rgb)
        good = (
            obs.quality != "poor"
            and not diagnostics["limited_view"]
            and diagnostics["state"] != "low_contrast"
            and (candidate_provider is None or diagnostics["state"] == "ok")
        )
        zone = None
        if not exposure:
            reason = "unverified_time"
        elif obs.received_ms - exposure["min_ms"] > setup.max_age_ms:
            reason = "too_old"
        elif not table.aligned(sample.references):
            reason = "unverified_pose"
        elif not good:
            reason = "poor_view"
        else:
            zone = table.zone(sample.point)
            reason = "ok" if zone else "uncertain_zone"
        output = obs.model_dump()
        output.update(
            zone=zone,
            quality="good" if good else "poor",
            calibration_id=table.calibration_id,
            exposure=exposure,
        )
        if candidate_provider is not None:
            output.update(model_version=model_version, zone=None)
            if reason in ("ok", "uncertain_zone"):
                output = enrich_observation(
                    rgb, output, reason, table, candidate_provider(rgb, obs), reference
                )
                reason = "ok" if output["zone"] else "uncertain_zone"
        yield {"observation": output, "reason": reason, "marker_read_ns": elapsed}


def main():
    import json

    from .sources import MAX_BODY

    stream = sys.stdin.buffer
    setup = Setup.model_validate_json(stream.readline(MAX_BODY))
    for result in replay(stream, setup):
        print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
