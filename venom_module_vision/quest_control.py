"""Consent-scoped control of the Quest acquisition process."""

from dataclasses import dataclass
from time import monotonic
from typing import Literal

from fastapi import HTTPException
from pydantic import Field, StrictBool

from .sources import Contract, Id

LEASE = 10
COMMAND_TIMEOUT = 12
NAMES = ("rgb", "depth", "pose")


class Sensors(Contract):
    rgb: StrictBool
    depth: StrictBool
    pose: StrictBool

    def active(self):
        return any(getattr(self, name) for name in NAMES)

    def within(self, ceiling):
        return all(not getattr(self, name) or getattr(ceiling, name) for name in NAMES)


OFF = Sensors(rgb=False, depth=False, pose=False)


class Selection(Sensors):
    expected_revision: int | None = Field(default=None, ge=1)


class Poll(Contract):
    device_id: Id
    session_id: Id | None = None
    actual: Sensors
    state: Literal["idle", "starting", "active", "stopping", "error", "revoked"]
    revision: int | None = Field(default=None, ge=1)
    initial: Sensors | None = None
    authorized: StrictBool = True


@dataclass
class Grant:
    device_id: str
    ceiling: Sensors
    desired: Sensors
    actual: Sensors
    state: str
    seen: float
    session_id: str | None
    revision: int = 1
    applied: int | None = None
    authorized: bool = True
    pending_since: float | None = None
    timed_out: bool = False


class QuestControl:
    def __init__(self):
        self.grant: Grant | None = None
        self.retired: dict[str, None] = {}
        self.sessions: dict[str, tuple[str, int]] = {}

    def _expire(self):
        grant = self.grant
        if not grant or not grant.authorized:
            return
        now = monotonic()
        if now - grant.seen >= LEASE:
            self._retire(grant)
        elif (
            grant.pending_since is not None
            and now - grant.pending_since >= COMMAND_TIMEOUT
        ):
            grant.timed_out = True
            self._retire(grant)

    def _retire(self, grant):
        grant.authorized = False
        grant.desired = OFF
        self.retired[grant.device_id] = None
        if len(self.retired) > 4096:
            self.retired.pop(next(iter(self.retired)))

    def update(self, selection):
        self._expire()
        grant = self.grant
        if not grant or not grant.authorized:
            raise HTTPException(409, "quest_control_unavailable")
        if selection.expected_revision not in (None, grant.revision):
            raise HTTPException(409, "quest_control_revision_mismatch")
        desired = Sensors(**selection.model_dump(exclude={"expected_revision"}))
        if not desired.within(grant.ceiling):
            raise HTTPException(409, "quest_control_consent_required")
        if desired != grant.desired:
            grant.desired = desired
            grant.revision += 1
            grant.pending_since = monotonic()
        return self.snapshot()

    def poll(self, item):
        self._expire()
        grant = self.grant
        revoked = not item.authorized or item.state == "revoked"
        if item.device_id in self.retired:
            if revoked and grant and grant.device_id == item.device_id:
                grant.actual, grant.state, grant.seen = (
                    item.actual,
                    item.state,
                    monotonic(),
                )
                return self.snapshot()
            raise HTTPException(409, "quest_control_grant_expired")
        if grant is None or grant.device_id != item.device_id:
            if grant and grant.authorized:
                raise HTTPException(409, "quest_control_owner_busy")
            if revoked or item.revision is not None or item.initial is None:
                raise HTTPException(409, "quest_control_new_consent_required")
            if not item.actual.within(item.initial):
                raise HTTPException(409, "quest_control_consent_required")
            grant = Grant(
                item.device_id,
                item.initial,
                item.initial,
                item.actual,
                item.state,
                monotonic(),
                item.session_id,
                pending_since=monotonic(),
            )
            self.grant = grant
        elif item.revision is not None and item.revision > grant.revision:
            raise HTTPException(409, "quest_control_revision_mismatch")
        if not item.actual.within(grant.ceiling):
            raise HTTPException(409, "quest_control_consent_required")
        grant.seen, grant.actual, grant.state = monotonic(), item.actual, item.state
        grant.session_id = item.session_id
        if revoked:
            self._retire(grant)
        elif (
            item.revision == grant.revision
            and item.actual == grant.desired
            and item.state == ("active" if item.actual.active() else "idle")
        ):
            grant.applied = item.revision
            grant.pending_since = None
        return self.snapshot()

    def accepts(self, item):
        """Check consent and revision before publishing a controlled sample."""
        self._expire()
        grant = self.grant
        if item.control_id is None:
            return item.session_id not in self.sessions and not (
                grant and grant.authorized
            )
        if (
            not grant
            or not grant.authorized
            or item.control_id != grant.device_id
            or item.control_revision != grant.revision
            or not grant.desired.active()
            or not all(
                getattr(item, name) is None or getattr(grant.desired, name)
                for name in NAMES
            )
        ):
            return False
        identity = (item.control_id, item.control_revision)
        if self.sessions.get(item.session_id, identity) != identity:
            return False
        self.sessions[item.session_id] = identity
        if len(self.sessions) > 4096:
            self.sessions.pop(next(iter(self.sessions)))
        return True

    def allows_view(self, session_id):
        self._expire()
        grant = self.grant
        captured = self.sessions.get(session_id)
        if grant and grant.authorized:
            return (
                captured == (grant.device_id, grant.revision) and grant.desired.active()
            )
        return captured is None

    def snapshot(self):
        self._expire()
        grant = self.grant
        fresh = bool(grant and monotonic() - grant.seen < LEASE)
        can_control = bool(fresh and grant.authorized)
        state, reason = "unavailable", "quest_control_unavailable"
        if fresh:
            if not grant.authorized:
                state = (
                    "idle"
                    if not grant.actual.active() and grant.state in ("idle", "revoked")
                    else "stopping"
                )
                reason = "quest_control_revoked"
                if grant.timed_out and state != "idle":
                    state, reason = "error", "quest_control_timeout"
            elif grant.state == "error":
                state, reason = "error", "quest_sensor_error"
            elif grant.applied != grant.revision or grant.actual != grant.desired:
                state = (
                    "stopping"
                    if not grant.actual.within(grant.desired)
                    or not grant.desired.active()
                    else "starting"
                )
                reason = "quest_control_pending"
            else:
                state, reason = grant.state, "quest_control_confirmed"
        return {
            "available": True if fresh else None,
            "can_control": can_control,
            "state": state,
            "reason": reason,
            "desired": grant.desired.model_dump() if grant else None,
            "actual": grant.actual.model_dump() if fresh else None,
            "revision": grant.revision if grant else None,
            "applied_revision": grant.applied if grant else None,
            "capabilities": grant.ceiling.model_dump() if grant else OFF.model_dump(),
            "lease_seconds": LEASE,
        }
