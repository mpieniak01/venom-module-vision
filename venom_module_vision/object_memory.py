"""Bounded memory of confirmed tracker observations in one capture clock."""

from collections.abc import Iterator
from itertools import combinations
from typing import Annotated, BinaryIO, Literal

from pydantic import ConfigDict, Field, TypeAdapter, model_validator

from .adapters import records
from .sources import Contract, Millis

FRESH_MS = 1_000
EXPIRE_MS = 10_000
MAX_OBJECTS = 128
Name = Annotated[str, Field(min_length=1, max_length=256, pattern=r"\S")]
Number = Annotated[int, Field(ge=1, le=2**53 - 1)]
Clock = TypeAdapter(Millis, config={"strict": True, "allow_inf_nan": False})


class _Stream(Contract):
    source_id: Name
    session_id: Name
    profile: Name
    epoch: Name


class _Detection(Contract):
    # Project actual Tracker rows onto the evidence retained by this layer.
    model_config = ConfigDict(extra="ignore")
    track_id: Number | Name
    label: Name
    bbox: list[Annotated[int, Field(ge=0, le=8192)]] = Field(min_length=4, max_length=4)
    score: float = Field(ge=0, le=1)

    @model_validator(mode="after")
    def ordered(self):
        x, y, u, v = self.bbox
        if x >= u or y >= v:
            raise ValueError("invalid_box")
        return self


AnalysisState = Literal["analyzed", "skipped", "occluded", "incomplete"]


class _Frame(Contract):
    sequence: Number
    captured_ms: Millis
    quality: Name
    camera_state: Name = "stable"
    objects: list[_Detection] = Field(max_length=MAX_OBJECTS)
    analysis_state: AnalysisState = "analyzed"

    @model_validator(mode="after")
    def consistent_analysis(self):
        if self.analysis_state != "analyzed" and self.objects:
            raise ValueError("unverified_frame_with_detections")
        return self


def _overlap(a, b):
    x, y, u, v = a
    left, top, right, bottom = b
    return x < right and y < bottom and left < u and top < v


def _ambiguous(current, previous):
    """Block same-class overlaps, merges and splits even if a track ID survives."""
    blocked = set()
    for a, b in combinations(current, 2):
        if a.label == b.label and _overlap(a.bbox, b.bbox):
            blocked.update((a.track_id, b.track_id))
    for obj in current:
        for prior in previous:
            if (
                obj.track_id != prior["track_id"]
                and obj.label == prior["label"]
                and _overlap(obj.bbox, prior["bbox"])
            ):
                blocked.update((obj.track_id, prior["track_id"]))
    return blocked


class ObjectMemory:
    """One tracker lifetime, with no pixels, predictions or external storage."""

    def __init__(
        self,
        *,
        source_id: str,
        session_id: str,
        profile: str,
        epoch: str,
        capacity: int = MAX_OBJECTS,
    ):
        self._stream = _Stream(
            source_id=source_id, session_id=session_id, profile=profile, epoch=epoch
        )
        if type(capacity) is not int or not 1 <= capacity <= MAX_OBJECTS:
            raise ValueError("invalid_memory_capacity")
        self._capacity = capacity
        self._states: dict[int | str, dict] = {}
        self._sequence = 0
        self._captured_ms = -1.0
        self._next_id = 1

    def snapshot(self, *, at_ms: float) -> list[dict]:
        """Read at a capture-clock instant, including when no packet arrived."""
        now = Clock.validate_python(at_ms)
        if now < self._captured_ms:
            raise ValueError("snapshot_before_frame")
        return self._snapshot(now, 0.0)

    def snapshot_after(self, elapsed_ms: float) -> list[dict]:
        """Read after the last capture, using a local elapsed duration."""
        elapsed = Clock.validate_python(elapsed_ms)
        return self._snapshot(self._captured_ms, elapsed)

    def _snapshot(self, now, elapsed):
        result = []
        for state in self._states.values():
            age = now - state["last_seen_ms"] + elapsed
            row = {**state, "age_ms": age, "bbox": state["bbox"].copy()}
            if age >= EXPIRE_MS:
                row.update(status="unknown", reason="expired")
            elif age > FRESH_MS:
                row.update(status="uncertain", reason="stale")
            elif state["status"] != "uncertain" and (
                now > self._captured_ms or elapsed > 0
            ):
                row.update(status="uncertain", reason="no_frame")
            result.append(row)
        return result

    def update(
        self,
        *,
        sequence: int,
        captured_ms: float,
        objects: list[dict],
        quality: str,
        camera_state: str = "stable",
        analysis_state: AnalysisState = "analyzed",
    ) -> list[dict]:
        """Consume tracker output for one scope, never infer physical absence.

        Non-analyzed inputs represent a whole unavailable observation, not
        occlusion of one track among visible neighbours. They advance the
        clock without renewing evidence or bridging instance identity.
        """
        frame = _Frame(
            sequence=sequence,
            captured_ms=captured_ms,
            objects=objects,
            quality=quality,
            camera_state=camera_state,
            analysis_state=analysis_state,
        )
        if sequence <= self._sequence or captured_ms <= self._captured_ms:
            raise ValueError("stale_frame")
        if len({obj.track_id for obj in frame.objects}) != len(frame.objects):
            raise ValueError("duplicate_track")
        if self._sequence and camera_state == "initial":
            raise ValueError("new_epoch_required")
        cause = None
        if quality not in ("ok", "good", "demo"):
            cause = "poor_quality"
        elif camera_state not in ("stable", "moving", "initial"):
            cause = "camera_lost"
        elif self._sequence and sequence != self._sequence + 1:
            cause = "sequence_gap"
        elif frame.analysis_state != "analyzed":
            cause = frame.analysis_state

        # Publish one terminal unknown state before releasing expired entries.
        previous = {
            k: v
            for k, v in self._states.items()
            if self._captured_ms - v["last_seen_ms"] < EXPIRE_MS
        }
        active = [
            v
            for v in previous.values()
            if captured_ms - v["last_seen_ms"] <= FRESH_MS
            and v["status"] != "uncertain"
        ]
        blocked = _ambiguous(frame.objects, active) if not cause else set()
        retained = {}
        for key, state in previous.items():
            reason = cause or ("ambiguous" if key in blocked else None)
            if not reason and state["status"] == "uncertain":
                reason = state["reason"]
            retained[key] = {
                **state,
                "status": "uncertain" if reason else "unobserved",
                "reason": reason or "not_detected",
            }
        if not cause:
            for obj in frame.objects:
                if obj.track_id not in blocked:
                    old = previous.get(obj.track_id)
                    retained.pop(obj.track_id, None)
                    retained[obj.track_id] = self._confirm(frame, obj, old)
        # Reconfirmed and new instances are last, after all residual history.
        self._states = dict(list(retained.items())[-self._capacity :])
        self._sequence, self._captured_ms = sequence, captured_ms
        return self.snapshot(at_ms=captured_ms)

    def _confirm(self, frame, obj, old):
        if (
            old is not None
            and old["status"] != "uncertain"
            and frame.captured_ms - old["last_seen_ms"] <= FRESH_MS
            and frame.sequence - old["last_sequence"] <= 2
            and obj.label == old["label"]
        ):
            instance = old["instance_id"]
            reason = (
                "tracker_recovered"
                if old["status"] == "unobserved"
                else "tracker_match"
            )
        else:
            instance = f"{self._stream.epoch}:{self._next_id}"
            self._next_id += 1
            reason = "new_track"
        return {
            **self._stream.model_dump(),
            **obj.model_dump(),
            "instance_id": instance,
            "last_seen_ms": frame.captured_ms,
            "last_sequence": frame.sequence,
            "quality": frame.quality,
            "status": "observed",
            "reason": reason,
        }


def replay(stream: BinaryIO) -> Iterator[list[dict]]:
    """One stream header followed by JSONL tracker metadata, without model I/O."""
    lines = records(stream)
    source = _Stream.model_validate_json(next(lines, b""))
    memory = ObjectMemory(**source.model_dump())
    for line in lines:
        frame = _Frame.model_validate_json(line)
        yield memory.update(**frame.model_dump())
