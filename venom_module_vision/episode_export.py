"""Bind W1 and optical observations into one offline F1/F2 recording."""

import json
from collections.abc import Callable, Mapping
from typing import Annotated, BinaryIO, Literal

import numpy as np
from pydantic import Field, model_validator

from .handoff_features import Reference
from .observation_replay import Native, Setup, replay
from .research_handoff import Loss, MemoryStamp, Name, Target
from .sources import Contract, Millis
from .tabletop import SECONDARY_SOURCES, TableSource


class MemoryRow(MemoryStamp):
    source_id: Literal["rider"]
    session_id: Name
    epoch: Name
    instance_id: Name
    status: Literal["observed", "unobserved", "uncertain", "unknown"]
    reason: Name

    @classmethod
    def from_memory(cls, row: dict):
        return cls.model_validate({key: row.get(key) for key in cls.model_fields})


class MemoryEvent(Contract):
    """W1 frame envelope and a host receipt timestamp, with separate clocks."""

    host_ms: Millis
    sequence: int = Field(ge=1)
    captured_ms: Millis
    row: MemoryRow


class StreamBinding(Contract):
    session_id: Name
    epoch: Name
    pipeline_revision: Name

    def matches(self, observation: dict) -> bool:
        return all(
            observation[key] == getattr(self, key) for key in type(self).model_fields
        )


class Request(Contract):
    version: Literal[1] = 1
    episode_id: Name
    request_id: Name
    target_id: Name
    target_epoch: Name
    streams: dict[TableSource, StreamBinding]
    lost_ms: Millis
    deadline_ms: Millis
    max_frames: Annotated[int, Field(ge=1, le=1024)]
    max_cost: Millis
    max_age_ms: Annotated[float, Field(gt=0, le=1000)]
    reason: Name

    @model_validator(mode="after")
    def bounded(self):
        if (
            "rider" not in self.streams
            or len(self.streams) != 2
            or self.deadline_ms <= self.lost_ms
        ):
            raise ValueError("two bound streams and a loss window required")
        return self


def _matches_capture(event: MemoryEvent, observation: dict) -> bool:
    return (
        observation["source"] == "rider"
        and observation["session_id"] == event.row.session_id
        and observation["sequence"] == event.sequence
        and observation["clock"] == "pi_monotonic"
        and observation["time_kind"] == "capture"
        and observation["source_ms"] == event.captured_ms
        and observation["received_ms"] <= event.host_ms
        and observation["profile"] == event.row.profile
    )


def export_episode(
    request: Request,
    seen: MemoryEvent,
    missing: MemoryEvent | None,
    *,
    streams: Mapping[TableSource, BinaryIO],
    setups: Mapping[TableSource, Setup],
    providers: Mapping[TableSource, Callable[[np.ndarray, Native], list[dict]]],
    reference: Reference,
    revision: Name,
    mode: Literal["synthetic", "export"],
    cancelled_ms: Millis | None = None,
) -> dict:
    """Return a truth-free F2 trial plus pre-loss observations for provenance.

    Inputs include the last confirmed W1 frame in the native Rider stream.
    The W1 epoch is independent of the native epoch; the stream session,
    frame sequence and native capture clock link the two recordings.
    """
    sources = set(request.streams)
    if sources != set(streams) or sources != set(setups) or sources != set(providers):
        raise ValueError("incomplete bound recording")
    if (
        mode not in ("synthetic", "export")
        or not revision.strip()
        or (
            cancelled_ms is not None
            and not request.lost_ms <= cancelled_ms <= request.deadline_ms
        )
    ):
        raise ValueError("invalid mode, revision or cancellation")
    partner = next(source for source in SECONDARY_SOURCES if source in sources)
    if (
        providers["rider"] is providers[partner]
        or any(
            setup.table.source != source
            or setup.max_age_ms != request.max_age_ms
            or setup.display is None
            or setup.display != setups["rider"].display
            for source, setup in setups.items()
        )
        or seen.row.status != "observed"
        or seen.row.last_sequence != seen.sequence
        or seen.row.last_seen_ms != seen.captured_ms
        or request.target_id != seen.row.instance_id
        or request.target_epoch != seen.row.epoch
        or request.streams["rider"].session_id != seen.row.session_id
        or seen.host_ms >= request.lost_ms
    ):
        raise ValueError("unbound W1 seed, clocks or detector")
    if missing and (
        missing.host_ms != request.lost_ms
        or (missing.sequence, missing.captured_ms) != (seen.sequence, seen.captured_ms)
        and (
            missing.sequence != seen.sequence + 1
            or missing.captured_ms <= seen.captured_ms
        )
        or missing.sequence == seen.sequence
        and missing.row.reason not in {"no_frame", "stale", "expired", "camera_lost"}
    ):
        raise ValueError("discontinuous W1 loss")

    origins = set()
    before = []
    after = {source: [] for source in sources}
    seed_frame = None
    loss_frame = None
    for source in ("rider", partner):
        for item in replay(
            streams[source],
            setups[source],
            candidate_provider=providers[source],
            reference=reference,
            model_version=revision,
        ):
            obs = item["observation"]
            if (
                obs["episode_id"] != request.episode_id
                or not request.streams[source].matches(obs)
                or obs["origin_id"] in origins
                or obs["received_ms"] > request.deadline_ms
                or len(origins) >= request.max_frames + 2
            ):
                raise ValueError("discontinuous or oversized episode")
            origins.add(obs["origin_id"])
            if _matches_capture(seen, obs):
                seed_frame = obs
            elif missing and _matches_capture(missing, obs):
                loss_frame = obs
            elif obs["received_ms"] < request.lost_ms:
                if source == "rider" or obs["received_ms"] < seen.host_ms:
                    raise ValueError("unexpected pre-loss observation")
            else:
                after[source].append(obs)
                continue
            before.append(obs)

    if (
        seed_frame is None
        or seed_frame["exposure"] is None
        or seed_frame["zone"] is None
        or seed_frame["quality"] != "good"
        or seed_frame["track_id"] != str(seen.row.track_id)
        or missing
        and missing.sequence > seen.sequence
        and (loss_frame is None or loss_frame["exposure"] is None)
        or len(origins) - 1 - int(loss_frame is not None) > request.max_frames
    ):
        raise ValueError("missing W1 observation or qualified clock")
    target = Target.from_memory(
        seen.row.model_dump(),
        zone=seed_frame["zone"],
        host_seen_ms=seed_frame["exposure"]["max_ms"],
    )
    loss = Loss.from_memory(
        target,
        missing.row.model_dump() if missing else None,
        host_loss_ms=request.lost_ms,
    )
    if request.reason != loss.kind:
        raise ValueError("loss reason mismatch")
    trial = {
        "mode": mode,
        "request": request.model_dump(),
        "seen": seen.row.model_dump(),
        "missing": missing.row.model_dump() if missing else None,
        "zone": target.zone,
        "host_seen_ms": target.last_seen_ms,
        "cancelled_ms": cancelled_ms,
        **after,
    }
    if (
        len(json.dumps(trial, allow_nan=False, separators=(",", ":")).encode())
        > 1_999_999
    ):
        raise ValueError("oversized trial")
    return {
        "trial": trial,
        "pre_loss_observations": sorted(before, key=lambda obs: obs["received_ms"]),
        "seen_event": seen.model_dump(),
        "loss_event": missing.model_dump() if missing else None,
    }
