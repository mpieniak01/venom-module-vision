"""Image-space observations only. No robot pose, route or motion authority."""

from base64 import b64decode
from hashlib import sha256
from typing import Annotated, Literal

import cv2
from pydantic import Field

from .frames import decode
from .mission_dynamic_grid import update_grid
from .mission_pose import Robot
from .mission_multiview import recognize_views
from .mission_search import search_source_allowed
from .object_observations import Box, FrameRef
from .sources import Contract, Id, Image64

_MAX_GAP_MS = 2500


class Exposure(Contract):
    frame_ref: FrameRef
    rgb: Image64

    def pixels(self):
        ref = self.frame_ref
        if sha256(b64decode(self.rgb, validate=True)).hexdigest() != ref.sha256:
            raise ValueError("frame_digest")
        rgb = decode(self.rgb, "rgb")
        if rgb.shape[:2] != (ref.height, ref.width):
            raise ValueError("frame_size")
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


class GalleryView(Exposure):
    bbox: Box


class Recognition(Contract):
    view_index: int | None = Field(default=None, ge=0, le=2)
    status: Literal["matched", "ambiguous", "lost", "weak_reference"]
    bbox: Box | None
    score: float = Field(ge=0, le=1)
    reason: Id
    consecutive: int = Field(ge=0, le=1000)
    stable: bool


class Floor(Contract):
    grid: list[Annotated[str, Field(pattern=r"^[.#?]{11}$")]] = Field(
        min_length=7, max_length=7
    )
    clear_streak: list[Annotated[str, Field(pattern=r"^[0-3]{11}$")]] = Field(
        min_length=7, max_length=7
    )
    status: Literal["tracking", "unknown", "view_changed"]
    reason: Id
    reference_id: str = Field(pattern=r"^[0-9a-f]{32}$")


class TrackingResult(Contract):
    mode: Literal["advisory"] = "advisory"
    scope: str = Field(pattern=r"^[0-9a-f]{64}$")
    frame_ref: FrameRef
    recognition: Recognition | None
    floor: Floor | None


class TrackingRequest(Contract):
    robot: Robot
    reference: Exposure
    current: Exposure
    bbox: Box | None = None
    area: Box | None = None
    seed: Box | None = None
    gallery: list[GalleryView] = Field(default_factory=list, max_length=2)
    previous: TrackingResult | None = None


def _digests(ref: FrameRef) -> set[str]:
    # The same bytes must not count twice, even if a native frame is
    # replayed as a preview (or a preview as a native frame).
    return {ref.sha256, ref.source_frame.sha256} if ref.source_frame else {ref.sha256}


def _next(a: FrameRef, b: FrameRef):
    first, second = a.source_frame, b.source_frame
    if (
        any(
            getattr(a, key) != getattr(b, key)
            for key in (
                "source_id",
                "device_id",
                "session_id",
                "epoch",
                "transport_epoch",
                "width",
                "height",
            )
        )
        or a.sequence >= b.sequence
        or a.captured_ms >= b.captured_ms
        or not _digests(a).isdisjoint(_digests(b))
        or (first is None) != (second is None)
        or (
            first
            and second
            and (
                first.camera_session != second.camera_session
                or first.transport_epoch != second.transport_epoch
                or first.pipeline_revision != second.pipeline_revision
                or first.sequence >= second.sequence
            )
        )
    ):
        raise ValueError("frame_discontinuity")


def _continuous(old: Recognition | None, box: Box):
    if not old or old.status != "matched" or not old.bbox:
        return False
    # Require nearby centres and compatible sizes on both axes.
    for i in (0, 1):
        a = old.bbox
        s, t = a[i + 2] - a[i], box[i + 2] - box[i]
        if min(s, t) * 2 < max(s, t) or abs(
            a[i] + a[i + 2] - box[i] - box[i + 2]
        ) > max(s, t):
            return False
    return True


def _mask_target(state, area, box):
    """Do not show pixels of the observed object as free floor."""
    x0, y0, x1, y1 = area
    left, top, right, bottom = box
    for j in range(7):
        if y0 + (y1 - y0) * (j + 1) // 7 <= top or y0 + (y1 - y0) * j // 7 >= bottom:
            continue
        for i in range(11):
            if (
                x0 + (x1 - x0) * (i + 1) // 11 <= left
                or x0 + (x1 - x0) * i // 11 >= right
            ):
                continue
            for key, mark in (("grid", "#"), ("clear_streak", "0")):
                row = state[key][j]
                state[key][j] = row[:i] + mark + row[i + 1 :]


def _check_gallery(data: TrackingRequest):
    # Other cameras can supply appearance, never floor coordinates or a clock
    # for the live feed. Reject self-matches even across transport restarts.
    cur = data.current.frame_ref
    seen: set[str] = set()
    origins = set()
    native = set()
    for frame in [data.current, data.reference, *data.gallery]:
        ref = frame.frame_ref
        origin = (ref.source_id, ref.device_id, ref.session_id, ref.epoch, ref.sequence)
        digests = _digests(ref)
        if (
            not search_source_allowed(data.robot, ref.source_id)
            or origin in origins
            or seen.intersection(digests)
        ):
            raise ValueError("invalid_view")
        origins.add(origin)
        seen.update(digests)
        if ref.source_frame:
            key = (ref.source_id, ref.device_id, ref.source_frame.frame_id)
            if key in native:
                raise ValueError("duplicate_native_view")
            native.add(key)
        if frame is not data.current and origin[:-1] == (
            cur.source_id,
            cur.device_id,
            cur.session_id,
            cur.epoch,
        ):
            _next(ref, cur)


def track(data: TrackingRequest) -> TrackingResult:
    ref, cur = data.reference.frame_ref, data.current.frame_ref
    if (
        not search_source_allowed(data.robot, ref.source_id)
        or not (data.bbox or data.area)
        or bool(data.area) != bool(data.seed)
    ):
        raise ValueError("invalid_selection")
    _next(ref, cur)
    if data.gallery:
        if not data.bbox:
            raise ValueError("missing_reference_box")
        _check_gallery(data)
    scope = sha256(
        data.model_dump_json(
            exclude={
                "current": True,
                "previous": True,
                "reference": True,
                "gallery": {"__all__": {"rgb"}},
            }
        ).encode()
        + ref.model_dump_json().encode()
    ).hexdigest()
    prev = data.previous
    gap = False
    if prev:
        if (
            prev.scope != scope
            or bool(prev.recognition) != bool(data.bbox)
            or bool(prev.floor) != bool(data.area)
        ):
            raise ValueError("scope_changed")
        _next(ref, prev.frame_ref)
        _next(prev.frame_ref, cur)
        gap = cur.captured_ms - prev.frame_ref.captured_ms > _MAX_GAP_MS

    reference, current = data.reference.pixels(), data.current.pixels()
    match = floor = None
    if data.bbox:
        views = [(reference, tuple(data.bbox))]
        views.extend((view.pixels(), tuple(view.bbox)) for view in data.gallery)
        result = recognize_views(views, current)
        old = prev.recognition if prev and not gap else None
        count = 0
        if result["status"] == "matched":
            count = (
                min(old.consecutive + 1, 1000)
                if old and _continuous(old, result["bbox"])
                else 1
            )
        match = Recognition(**result, consecutive=count, stable=count >= 2)

    if data.area and data.seed:
        history = prev.floor.model_dump() if prev and prev.floor else None
        if history and gap:
            history.update(
                grid=["?" * 11] * 7, clear_streak=["0" * 11] * 7, status="unknown"
            )
        state = update_grid(
            reference, current, tuple(data.area), tuple(data.seed), history
        )
        if state["status"] == "tracking" and match and match.bbox:
            _mask_target(state, data.area, match.bbox)
        floor = Floor(**state)
    return TrackingResult(scope=scope, frame_ref=cur, recognition=match, floor=floor)
