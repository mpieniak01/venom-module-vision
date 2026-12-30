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


def share_operator_quest(result: dict):
    global _operator_quest
    _operator_quest = (result, monotonic())


def operator_quest():
    global _operator_quest
    if _operator_quest is None or monotonic() - _operator_quest[1] > VIEW_TTL:
        _operator_quest = None
        return None
    return _operator_quest[0]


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


def share(key: str, result: dict):
    previous = _views.pop(key, None)
    if previous:
        previous[1].cancel()
    if len(_views) >= MAX_VIEWS:
        _views.pop(next(iter(_views)))[1].cancel()
    handle = asyncio.get_running_loop().call_later(VIEW_TTL, _views.pop, key, None)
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
