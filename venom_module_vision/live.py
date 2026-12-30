"""Short-lived views and trusted metadata for the optional Smart Life rule engine."""

import asyncio
import os
import re
import secrets
from dataclasses import dataclass
from datetime import UTC, datetime
from time import monotonic

from fastapi import HTTPException

from .object_taxonomy import CATEGORIES_BY_ID, detectable_categories, resolve_label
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


_quest_sessions: dict[str, QuestSession] = {}
_quest_public: tuple[str, float, str] | None = None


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


def begin_quest(packet: Packet, scope: str, profile: str, key: str | None):
    session = packet.session_id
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
    value.sequence, value.captured_ms, value.updated = (
        packet.sequence,
        packet.captured_ms,
        monotonic(),
    )
    return value


def quest_session_registered(session: str):
    return session in _quest_sessions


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
    _operator_quest = (result, stamp)
    _quest_public = (session, stamp, "live")


def operator_quest():
    global _operator_quest
    if _operator_quest is None or monotonic() - _operator_quest[1] > VIEW_TTL:
        _operator_quest = None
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
    return {
        "version": 1,
        "source_id": "quest",
        "available": available,
        "enabled": enabled,
        "streaming": frame is not None,
        "frame_age_seconds": age,
        "reason": reason,
        "session_id": session,
    }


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
