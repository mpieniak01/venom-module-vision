"""Opt-in, single-threaded acquisition policy for offline replay (variant D).

The caller drives the host clock even when no images arrive. Reserve one
analysis slot before computing features. No device or background task here.
"""

from collections.abc import Callable
from fractions import Fraction
from typing import Literal

from pydantic import Field, TypeAdapter

from .research_handoff import Decision, Evidence, Handoff, Loss, Name
from .sources import Contract, Millis
from .tabletop import SecondarySource, TableSource

_TIME = TypeAdapter(Millis)


class Stream(Contract):
    session_id: Name
    epoch: Name
    pipeline_revision: Name


class Window(Contract):
    episode_id: Name
    request_id: Name
    rider: Stream
    partner: SecondarySource
    secondary: Stream
    deadline_ms: Millis
    max_age_ms: float = Field(default=500, gt=0, le=1000)
    wait_ms: Millis = 300
    response_ms: float = Field(gt=0, le=100000)
    max_frames: int = Field(ge=0, le=1024)
    partner_limit: int = Field(default=3, ge=1, le=3)
    max_cost: Millis
    probe_cost: Millis
    ask_cost: Millis
    analysis_cost: Millis = 1


class Header(Contract):
    episode_id: Name
    request_id: Name
    source: TableSource
    stream: Stream
    sequence: int = Field(ge=1)
    origin_id: Name
    received_ms: Millis


class Ask(Contract):
    episode_id: Name
    request_id: Name
    source: SecondarySource
    stream: Stream
    after_ms: Millis
    deadline_ms: Millis
    limit: int = Field(ge=1, le=3)


class Event(Decision):
    action: Literal["WAIT", "ASK", "CONFIRM", "ABSTAIN"]


class SelectiveHandoff:
    """One loss, one optional request, one active analysis and no queue."""

    def __init__(self, loss: Loss, window: Window):
        if loss.target.session_id != window.rider.session_id:
            raise ValueError("foreign Rider session")
        self.window = window
        self._judge = Handoff(
            loss,
            deadline_ms=window.deadline_ms,
            max_age_ms=window.max_age_ms,
            secondary_source=window.partner,
            max_evidence=max(1, window.max_frames),
            analysis_cost=0,
        )
        self.now = loss.lost_ms
        self.ask_at = max(
            self.now,
            min(self.now + window.wait_ms, window.deadline_ms - window.response_ms),
        )
        self.history: tuple[Event, ...] = ()
        self._cost = Fraction(0)
        self._budget = Fraction(str(window.max_cost))
        self._unit = Fraction(str(window.analysis_cost))
        self.result: Event | None = None
        self.pending: Ask | None = None
        self.active: Header | None = None
        self._checked = False
        self._seen: set[str] = set()
        self._cursor: dict[str, tuple[int, float]] = {}
        self._probing = False
        self.partner_frames = 0
        initial = self._judge.step(self.now)
        if initial.action == "ABSTAIN":
            self._record(Event.model_validate(initial.model_dump()))
        elif not self._room():
            self._stop("budget")

    @property
    def cost(self) -> float:
        return float(self._cost)

    def _record(self, event: Event):
        self.history += (event,)
        self._cost += Fraction(str(event.cost))
        if event.action in {"CONFIRM", "ABSTAIN"}:
            self.result = event
            self.active = self.pending = None

    def _event(self, action, reason, cost=0.0, origins=()):
        self._record(
            Event(
                action=action,
                decided_ms=self.now,
                reason=reason,
                cost=cost,
                origins=origins,
            )
        )

    def _stop(self, reason):
        self._event("ABSTAIN", reason)

    def _room(self):
        w = self.window
        return (
            len(self._seen) < w.max_frames and self._cost + self._unit <= self._budget
        )

    def _advance(self, now: float, *, finishing=False) -> bool:
        if self.result:
            return False
        if _TIME.validate_python(now, strict=True) < self.now:
            raise ValueError("nonmonotonic policy time")
        self.now = now
        if now > self.window.deadline_ms or (
            now == self.window.deadline_ms and not finishing
        ):
            self._stop("deadline")
            return False
        return True

    def cancel(self, now: float):
        """Use also on disconnect, stream replacement or revision change."""
        if self._advance(now):
            self._stop("cancelled")

    def tick(self, now: float, probe: Callable[[], bool] | None = None) -> Ask | None:
        """Return a single dispatch token. Probe must be a cheap cached flag."""
        if not self._advance(now) or self._checked or now < self.ask_at:
            return None
        self._checked = True
        w = self.window
        if now + w.response_ms > w.deadline_ms:
            self._stop("insufficient_time")
            return None
        if probe is None:
            self._event("WAIT", "no_provider")
            return None
        limit = min(w.partner_limit, w.max_frames - len(self._seen))
        base = self._cost + Fraction(str(w.probe_cost)) + Fraction(str(w.ask_cost))
        while limit and base + limit * self._unit > self._budget:
            limit -= 1
        if not limit:
            self._event("WAIT", "no_request_budget")
            return None
        self._event("WAIT", "availability_probe", w.probe_cost)
        self._probing = True
        try:
            available = probe() is True
        except OSError:
            available = False
        finally:
            self._probing = False
        if self.result or self.now != now:
            return None
        if not available:
            self._event("WAIT", "unavailable")
            return None
        self.pending = Ask(
            episode_id=w.episode_id,
            request_id=w.request_id,
            source=w.partner,
            stream=w.secondary,
            after_ms=now,
            deadline_ms=w.deadline_ms,
            limit=limit,
        )
        self._event("ASK", "selective_on_loss", w.ask_cost)
        return self.pending

    def _eligible(self, frame: Header) -> bool:
        w = self.window
        sequence, received = self._cursor.get(frame.source, (0, 0))
        if (
            frame.episode_id != w.episode_id
            or frame.request_id != w.request_id
            or frame.origin_id in self._seen
            or frame.sequence <= sequence
            or frame.received_ms < received
            or not self._judge.loss.lost_ms <= frame.received_ms <= self.now
        ):
            return False
        if frame.source == "rider":
            return frame.stream == w.rider
        return (
            self.pending is not None
            and frame.source == w.partner
            and frame.stream == w.secondary
            and frame.received_ms > self.pending.after_ms
        )

    def begin(self, now: float, frame: Header) -> bool:
        """Admit and charge before analysis. Busy arrivals are dropped."""
        if self._probing or not self._advance(now) or not self._eligible(frame):
            return False
        self._cursor[frame.source] = (frame.sequence, frame.received_ms)
        if self.active:
            return False
        self.active = frame
        self._seen.add(frame.origin_id)
        if frame.source != "rider":
            self.partner_frames += 1
            if self.partner_frames == self.pending.limit:
                self.pending = None
        self._event(
            "WAIT", "analysis_started", self.window.analysis_cost, (frame.origin_id,)
        )
        return True

    def finish(self, now: float, frame: Header, evidence: Evidence | None):
        """Only the admitted token may complete. None denotes a failed analysis."""
        if (
            self.active is None
            or frame is not self.active
            or not self._advance(now, finishing=True)
        ):
            return
        self.active = None
        if evidence is None or (
            evidence.source != frame.source
            or evidence.origin_id != frame.origin_id
            or evidence.received_ms != frame.received_ms
        ):
            self._event("WAIT", "analysis_failed")
        else:
            decision = self._judge.step(now, evidence)
            self._record(Event.model_validate(decision.model_dump()))
        if not self.result and now == self.window.deadline_ms:
            self._stop("deadline")
        if not self.result and not self._room():
            self._stop("budget")
