"""Short-lived views and trusted metadata for the optional Smart Life rule engine."""

import asyncio
import os
import re
import secrets
from dataclasses import dataclass, field
from datetime import UTC, datetime
from time import monotonic

from fastapi import HTTPException

from .environment_depth import EnvironmentObservation
from .object_taxonomy import CATEGORIES_BY_ID, detectable_categories, resolve_label
from .quest_control import QuestControl
from .sources import SOURCES, Packet

VIEW_TTL = 2.5
MAX_VIEWS = 4
_PROFILE_CATEGORIES = {
    profile: detectable_categories(profile) for profile in ("hog", "segformer", "scene")
}
LABELS = sorted(set().union(*_PROFILE_CATEGORIES.values()) - {"person"})
SIGNALS = (
    "vision.person",
    "vision.motion",
    "vision.objects",
    *(f"vision.{label}" for label in LABELS),
)
_views: dict[str, tuple[dict, asyncio.TimerHandle]] = {}
_operator_quest: tuple[dict, float] | None = None
QUEST_SCOPES = ("local", "private", "operator")
QUEST_PROFILES = ("stereo_640", "stereo_1280", "rgb_640", "rgb_1280")
# Preserve stopped session identities longer than the transport retry window.
QUEST_SESSION_TTL = 900
MAX_QUEST_SESSIONS = 4096


@dataclass
class QuestSession:
    scope: str
    profile: str | None
    key: str | None
    sequence: int
    captured_ms: float
    updated: float
    in_flight: bool = False
    stopped: bool = False
    profile_control: bool = False
    profile_request: tuple[str, float] | None = None
    tracking_epoch: str | None = None
    retired_epochs: set[str] = field(default_factory=set)
    sample_times: dict[tuple[str, str, str], int] = field(default_factory=dict)


_quest_sessions: dict[str, QuestSession] = {}
quest_control = QuestControl()
_quest_public: tuple[str, float, str] | None = None
REFERENCE_TTL = 120


@dataclass
class EnvironmentSample:
    item: EnvironmentObservation
    repeated: set[str]
    depth_preview: str | None
    expiry: asyncio.TimerHandle


@dataclass
class EnvironmentReference:
    id: str
    sample: EnvironmentSample
    expiry: asyncio.TimerHandle
    expires: float
    mode: str
    measurement: dict | None = None

    @property
    def measured(self):
        return bool(self.measurement and self.measurement["status"] == "measured")


_environment_latest: EnvironmentSample | None = None
_environment_frozen: EnvironmentReference | None = None


def _clear_reference():
    global _environment_frozen
    if _environment_frozen:
        _environment_frozen.expiry.cancel()
        _environment_frozen = None


def _clear_environment(*, clear_reference=True):
    global _environment_latest
    if _environment_latest:
        _environment_latest.expiry.cancel()
        _environment_latest = None
    if clear_reference:
        _clear_reference()


def remember_environment(item: EnvironmentObservation, repeated: set[str]):
    global _environment_latest
    frame = operator_quest()
    if not frame or (frame["session_id"], frame["sequence"]) != (
        item.session_id,
        item.sequence,
    ):
        return
    if _environment_frozen:
        frozen = _environment_frozen.sample.item
        if item.geometry != frozen.geometry or (
            frozen.pose and frozen.pose.valid and (not item.pose or not item.pose.valid)
        ):
            _clear_reference()
    # Keep raw samples in RAM only and revoke them on the same live TTL as RGB.
    expires_in = max(0, VIEW_TTL - (monotonic() - _operator_quest[1]))
    timer = asyncio.get_running_loop().call_later(expires_in, _clear_environment)
    _environment_latest = EnvironmentSample(
        item, repeated.copy(), frame["images"].get("environment_depth"), timer
    )


def environment_sample():
    if operator_quest() is None:
        return None
    return _environment_latest


def freeze_environment(selection, expected: EnvironmentSample):
    global _environment_frozen
    sample = environment_sample()
    if (
        sample is None
        or sample is not expected
        or (sample.item.session_id, sample.item.tracking_epoch)
        != (
            selection.session_id,
            selection.tracking_epoch,
        )
    ):
        raise HTTPException(409, "sample_unavailable")
    _clear_reference()
    timer = asyncio.get_running_loop().call_later(REFERENCE_TTL, _clear_reference)
    _environment_frozen = EnvironmentReference(
        secrets.token_hex(16),
        sample,
        timer,
        monotonic() + REFERENCE_TTL,
        selection.mode,
    )
    return _environment_frozen


def environment_reference(reference_id: str | None = None):
    sample = environment_sample()
    reference = _environment_frozen
    if sample is None or reference is None or monotonic() >= reference.expires:
        return None
    if reference_id is not None and reference.id != reference_id:
        return None
    return reference


def _new_quest_session(session: str, scope: str, profile: str | None, key: str | None):
    now = monotonic()
    for ident, value in list(_quest_sessions.items()):
        if not value.in_flight and now - value.updated > QUEST_SESSION_TTL:
            del _quest_sessions[ident]
    scope_limit = MAX_QUEST_SESSIONS // len(QUEST_SCOPES)
    if sum(value.scope == scope for value in _quest_sessions.values()) >= scope_limit:
        raise HTTPException(429, "quest_sessions_busy")
    value = QuestSession(scope, profile, key, 0, -1, now)
    _quest_sessions[session] = value
    return value


def _matches(value: QuestSession, scope: str, key: str | None):
    return value.scope == scope and value.key == key


def _clear_private(session: str, key: str | None):
    value = _views.get(key) if key else None
    if value and value[0].get("session_id") == session:
        _views.pop(key)[1].cancel()


def begin_quest(
    packet: Packet,
    scope: str,
    profile: str,
    key: str | None,
    *,
    profile_control: bool = False,
):
    session = packet.session_id
    if scope == "operator" and not quest_control.allows_view(session):
        raise HTTPException(409, "quest_control_owner_busy")
    value = _quest_sessions.get(session)
    if value is None:
        value = _new_quest_session(session, scope, profile, key)
    if not _matches(value, scope, key):
        raise HTTPException(403, "quest_session_scope_denied")
    if value.stopped or value.profile != profile:
        raise HTTPException(409, "quest_session_closed")
    if value.in_flight:
        raise HTTPException(429, "quest_frame_busy", headers={"Retry-After": "1"})
    if packet.sequence <= value.sequence or packet.captured_ms <= value.captured_ms:
        raise HTTPException(409, "stale_frame")
    value.in_flight = True
    # Remote resolution changes must never open a second camera during an RGB-only session.
    value.profile_control = (
        scope == "operator"
        and profile_control
        and profile in ("stereo_640", "stereo_1280")
    )
    value.sequence, value.captured_ms, value.updated = (
        packet.sequence,
        packet.captured_ms,
        monotonic(),
    )
    return value


def quest_session_registered(session: str):
    return session in _quest_sessions


def begin_environment(item, received):
    session = item.session_id
    value = _quest_sessions.get(session)
    if value is None:
        value = _new_quest_session(session, item.scope, "environment", None)
    if not _matches(value, item.scope, None):
        raise HTTPException(403, "quest_session_scope_denied")
    if value.stopped or value.profile != "environment":
        raise HTTPException(409, "quest_session_closed")
    if value.in_flight:
        raise HTTPException(429, "quest_frame_busy", headers={"Retry-After": "1"})
    if item.sequence <= value.sequence or item.tracking_epoch in value.retired_epochs:
        raise HTTPException(409, "stale_frame")
    new_epoch = item.tracking_epoch != value.tracking_epoch
    if new_epoch and len(value.retired_epochs) >= 64:
        raise HTTPException(409, "quest_epoch_limit")
    sample_times = {} if new_epoch else value.sample_times.copy()
    repeated = set()
    for modality in ("rgb", "depth", "pose"):
        record = getattr(item, modality)
        if record is None or not record.valid:
            continue
        stamp = record.timestamp
        if stamp.kind == "unknown":
            continue
        # Compare only timestamps for the same modality, clock and sample kind.
        key = (modality, stamp.clock_domain, stamp.kind)
        current = int(stamp.ns)
        if current < sample_times.get(key, -1):
            raise HTTPException(409, "stale_sample")
        if current == sample_times.get(key):
            repeated.add(modality)
        if key not in sample_times and len(sample_times) >= 32:
            raise HTTPException(409, "quest_clock_limit")
        sample_times[key] = current
    if new_epoch and value.tracking_epoch is not None:
        value.retired_epochs.add(value.tracking_epoch)
    value.tracking_epoch = item.tracking_epoch
    value.sample_times = sample_times
    value.sequence, value.updated, value.in_flight = item.sequence, received, True
    return value, repeated


def finish_quest(value: QuestSession, result: dict | None):
    global _quest_public, _operator_quest
    value.in_flight = False
    if value.stopped or result is None:
        return
    if value.scope == "private":
        share(value.key, result, received=value.updated)
    elif value.scope == "operator":
        now = monotonic()
        session = result["session_id"]
        if now - value.updated >= VIEW_TTL:
            return
        if _quest_public and _quest_public[0] != session:
            if previous := _quest_sessions.get(_quest_public[0]):
                previous.stopped = True
                previous.updated = now
            _operator_quest = None
            _quest_public = None
            _clear_environment()
        share_operator_quest(result, received=value.updated)


def stop_quest(session: str, scope: str, key: str | None):
    global _operator_quest, _quest_public
    value = _quest_sessions.get(session)
    if value is None:
        value = _new_quest_session(session, scope, None, key)
    if not _matches(value, scope, key):
        raise HTTPException(403, "quest_session_scope_denied")
    value.stopped = True
    value.updated = monotonic()
    if scope == "private":
        _clear_private(session, key)
    elif scope == "operator" and _quest_public and _quest_public[0] == session:
        _operator_quest = None
        _quest_public = (session, monotonic(), "stopped")
        _clear_environment()


def share_operator_quest(result: dict, *, received: float | None = None):
    global _operator_quest, _quest_public
    now = monotonic()
    session = result["session_id"]
    if received is None and quest_session_registered(session):
        return
    if _quest_public and _quest_public[0] != session:
        previous = _quest_sessions.get(_quest_public[0])
        # Preserve the explicit operator session against an older legacy client.
        if (
            previous is not None
            and not previous.stopped
            and now - previous.updated < VIEW_TTL
        ):
            return
    if (
        _operator_quest
        and _operator_quest[0]["session_id"] == session
        and _operator_quest[0]["sequence"] >= result["sequence"]
    ):
        return
    stamp = now if received is None else received
    if now - stamp >= VIEW_TTL:
        return
    epoch = result.get("environment_observation", {}).get("tracking_epoch")
    previous_item = _environment_latest.item if _environment_latest else None
    same_epoch = previous_item is not None and (session, epoch) == (
        previous_item.session_id,
        previous_item.tracking_epoch,
    )
    _clear_environment(clear_reference=not same_epoch)
    _operator_quest = (result, stamp)
    _quest_public = (session, stamp, "live")


def operator_quest():
    global _operator_quest
    if (
        _operator_quest is None
        or monotonic() - _operator_quest[1] > VIEW_TTL
        or not quest_control.allows_view(_operator_quest[0]["session_id"])
    ):
        _operator_quest = None
        _clear_environment()
        return None
    return _operator_quest[0]


def quest_status():
    frame = operator_quest()
    if _quest_public is None:
        available, enabled, age, reason = None, None, None, "unknown"
        session = None
    else:
        session, stamp, reason = _quest_public
        age = max(0, monotonic() - stamp)
        fresh_state = age <= VIEW_TTL
        available = True if fresh_state else None
        enabled = (reason != "stopped") if fresh_state else None
        if (reason == "live" and frame is None) or (
            reason == "starting" and not fresh_state
        ):
            reason = "frame_expired"
        if _quest_public[2] != "live":
            age = None
    value = _quest_sessions.get(session) if frame is not None else None
    streaming = bool(
        frame
        and frame.get("images", {}).get("rgb", "").startswith("data:image/jpeg;base64,")
    )
    if frame and not streaming:
        reason = (
            "depth_only"
            if frame.get("images", {}).get("environment_depth")
            else "sample_unavailable"
        )
    return {
        "version": 1,
        "source_id": "quest",
        "available": available,
        "enabled": enabled,
        "streaming": streaming,
        "frame_age_seconds": age,
        "reason": reason,
        "session_id": session,
        "profile": frame.get("quest_profile") if frame else None,
        "profile_control": bool(value and not value.stopped and value.profile_control),
        "requested_profile": pending_quest_profile(value) if value else None,
    }


def pending_quest_profile(value: QuestSession):
    if not value.profile_control or value.stopped or value.profile_request is None:
        return None
    profile, expires = value.profile_request
    if monotonic() >= expires:
        value.profile_request = None
        return None
    return profile


def request_quest_profile(session: str, profile: str):
    frame = operator_quest()
    value = _quest_sessions.get(session)
    if (
        not frame
        or frame["session_id"] != session
        or not value
        or value.stopped
        or not value.profile_control
    ):
        raise HTTPException(409, "quest_profile_control_unavailable")
    if pending_quest_profile(value) not in (None, profile):
        raise HTTPException(409, "quest_profile_change_pending")
    if profile != value.profile:
        value.profile_request = (profile, monotonic() + 10)
    return quest_status()


@dataclass(frozen=True)
class Samples:
    session: str
    sequence: int
    received: float
    candidates: dict[str, bool | int]
    confirmed: dict[str, tuple[bool | int, datetime, float]]


_readings: dict[str, Samples] = {}


def valid_key(key: str | None) -> str:
    if key is None or re.fullmatch("[0-9a-f]{32}", key) is None:
        raise HTTPException(422, "invalid_view_key")
    return key


def share(key: str, result: dict, *, received: float | None = None):
    ttl = VIEW_TTL if received is None else VIEW_TTL - (monotonic() - received)
    if ttl <= 0:
        return
    previous = _views.pop(key, None)
    if previous:
        previous[1].cancel()
    if len(_views) >= MAX_VIEWS:
        _views.pop(next(iter(_views)))[1].cancel()
    handle = asyncio.get_running_loop().call_later(ttl, _views.pop, key, None)
    _views[key] = (result, handle)


def preview(key: str):
    value = _views.get(valid_key(key))
    if value is None or value[1].when() <= asyncio.get_running_loop().time():
        raise HTTPException(404, "view_inactive")
    return value[0]


def _token():
    token = os.environ.get("VISION_AUTOMATION_TOKEN", "")
    return token if len(token) >= 32 and token.isascii() else ""


def automation_sources():
    if not _token():
        return {}
    return {f"vision.{s.id}": s.name for s in SOURCES.values() if s.id != "recording"}


def authorize(token: str | None):
    if token is not None and not (
        _token() and token.isascii() and secrets.compare_digest(_token(), token)
    ):
        raise HTTPException(403, "invalid_provider")


def live_packet(packet: Packet, catalog: list[dict]):
    if (
        not packet.rgb
        or packet.source_id == "recording"
        or packet.profile not in ("auto", "hog", "segformer", "scene")
    ):
        raise ValueError("live_frame_required")
    if packet.profile != "auto":
        return packet
    semantic = any(m["id"] == "segformer" and m["available"] for m in catalog)
    return packet.model_copy(update={"profile": "segformer" if semantic else "hog"})


def observe(result: dict):
    """Debounce each signal independently. Keep the last confirmed timestamp while checking a change."""
    key = "vision." + result["source_id"]
    session = result["session_id"]
    seq = result["sequence"]
    now = monotonic()
    prior = _readings.get(key)
    if (
        prior
        and prior.session == session
        and now - prior.received <= VIEW_TTL
        and prior.sequence >= seq
    ):
        return
    quality = result.get("quality", {})
    if quality.get("limited_view") or quality.get("state") in (
        "too_dark",
        "overexposed",
    ):
        # A blind camera cannot confirm absence or keep an old detection alive.
        _readings[key] = Samples(session, seq, now, {}, {})
        return
    objects = [item for item in result["objects"] if item["score"] >= 0.6]
    profile = result.get("profile", "")
    supported = _PROFILE_CATEGORIES.get(profile, frozenset())
    seen = {
        mapping.category_id
        for obj in objects
        if (mapping := resolve_label("vision", profile, obj["label"]))
        and mapping.relation == "exact"
    }
    values = {
        "vision.person": any(item["label"] == "person" for item in objects),
        "vision.objects": len(objects),
        "vision.motion": any(item["motion"] == "moving" for item in objects),
    }
    values.update(
        {f"vision.{label}": label in seen for label in supported - {"person"}}
    )
    if (
        any(item.get("motion") in ("unknown", "new") for item in objects)
        and not values["vision.motion"]
    ):
        del values["vision.motion"]
    stable = {}
    observed = datetime.now(UTC)
    if (
        prior
        and prior.session == session
        and now - prior.received <= VIEW_TTL
        and seq == prior.sequence + 1
    ):
        for signal, value in values.items():
            if value == prior.candidates.get(signal):
                stable[signal] = (value, observed, now)
            elif signal in prior.confirmed:
                # An unavailable sample would reset Smart Life's transition
                # baseline. Reuse the old sample without refreshing its TTL.
                stable[signal] = prior.confirmed[signal]
    _readings[key] = Samples(session, seq, now, values, stable)


def signal_labels() -> dict[str, dict[str, str]]:
    return {
        f"vision.{key}": CATEGORIES_BY_ID[key].labels for key in ["person", *LABELS]
    }


def reading(device_id: str, capability: str):
    row = _readings.get(device_id)
    if not _token() or row is None:
        return None
    sample = row.confirmed.get(capability)
    if sample is None or monotonic() - sample[2] > VIEW_TTL:
        return None
    return sample[0], sample[1]
