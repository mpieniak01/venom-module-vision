"""Conservative, offline research hand-off after a verified Rider loss.

Only calibrated evidence and pre-loss object memory are inputs. The caller
must validate the stream identity (session, epoch and revision) before
passing evidence here; the Cooperation Lab replay provides that boundary.
"""

from math import isfinite
from typing import Annotated, Literal

from pydantic import Field, model_validator

from .sources import Contract, Millis

Zone = Literal["A", "B", "C"]
Name = Annotated[str, Field(min_length=1, max_length=256)]
Unit = Annotated[float, Field(ge=0, le=1)]


class Target(Contract):
    instance_id: Name
    epoch: Name
    session_id: Name
    track_id: Name
    zone: Zone
    last_seen_ms: Millis

    @classmethod
    def from_memory(cls, row: dict, *, zone: Zone, host_seen_ms: float):
        """Use only the last confirmed W1 row and an independently mapped time."""
        if row["source_id"] != "rider" or row["status"] != "observed":
            raise ValueError("confirmed rider memory required")
        return cls(
            instance_id=row["instance_id"],
            epoch=row["epoch"],
            session_id=row["session_id"],
            track_id=str(row["track_id"]),
            zone=zone,
            last_seen_ms=host_seen_ms,
        )


class Loss(Contract):
    target: Target
    lost_ms: Millis
    kind: Literal["target_unobserved", "target_uncertain", "camera_unavailable"]

    @model_validator(mode="after")
    def ordered(self):
        if self.lost_ms <= self.target.last_seen_ms:
            raise ValueError("loss must follow the confirmed sighting")
        return self

    @classmethod
    def from_memory(cls, target: Target, row: dict | None, *, host_loss_ms: float):
        if row is None:
            return cls(target=target, lost_ms=host_loss_ms, kind="camera_unavailable")
        if (
            row["source_id"] != "rider"
            or row["instance_id"] != target.instance_id
            or row["epoch"] != target.epoch
            or row["session_id"] != target.session_id
        ):
            raise ValueError("loss must refer to the same memory instance")
        if row["status"] == "unobserved":
            kind = "target_unobserved"
        elif row["status"] in ("uncertain", "unknown"):
            kind = (
                "camera_unavailable"
                if row.get("reason")
                in {"no_frame", "camera_lost", "sequence_gap", "poor_quality"}
                else "target_uncertain"
            )
        else:
            raise ValueError("target still observed")
        return cls(target=target, lost_ms=host_loss_ms, kind=kind)


class Exposure(Contract):
    min_ms: Millis
    max_ms: Millis
    method: Literal["optical"]
    uncertainty_ms: Millis

    @model_validator(mode="after")
    def ordered(self):
        if self.max_ms < self.min_ms:
            raise ValueError("inverted exposure")
        return self


class Evidence(Contract):
    source: Literal["rider", "loona"]
    origin_id: Name
    received_ms: Millis
    age_floor_ms: Millis | None
    exposure: Exposure | None
    quality: Literal["unknown", "poor", "good"]
    calibrated: bool
    track_id: Name | None
    zone: Zone | None
    features: dict[Name, float] = Field(max_length=128)

    @model_validator(mode="after")
    def causal(self):
        if self.exposure and self.exposure.max_ms > self.received_ms:
            raise ValueError("exposure exceeds reception")
        return self


class Features(Contract):
    """Scores from a frozen, truth-blind candidate extractor, not probabilities."""

    candidate_count: Annotated[float, Field(ge=0, le=100)]
    appearance_match: Unit
    distinguishing_match: Unit
    competitor_match: Unit
    continuity: Unit

    @model_validator(mode="after")
    def whole_candidates(self):
        if not self.candidate_count.is_integer():
            raise ValueError("fractional candidate count")
        return self


class Decision(Contract):
    version: Literal[1] = 1
    action: Literal["WAIT", "CONFIRM", "ABSTAIN"]
    decided_ms: Millis
    cost: Millis
    reason: Name
    origins: tuple[Name, ...] = ()
    instance_id: Name | None = None
    zone: Zone | None = None


class Handoff:
    """One bounded decision window. A terminal decision is immutable."""

    def __init__(
        self,
        loss: Loss,
        *,
        deadline_ms: float,
        max_age_ms: float,
        min_zone_step_ms: float = 100.0,
        analysis_cost: float = 1.0,
        max_evidence: int = 128,
    ):
        if not loss.lost_ms < deadline_ms or not 0 < max_age_ms <= 1000:
            raise ValueError("invalid research window")
        if not 0 <= min_zone_step_ms or not 0 <= analysis_cost:
            raise ValueError("invalid research thresholds")
        if not 1 <= max_evidence <= 1024:
            raise ValueError("invalid evidence bound")
        if not all(map(isfinite, (deadline_ms, min_zone_step_ms, analysis_cost))):
            raise ValueError("nonfinite research threshold")
        self.loss = loss
        self.deadline_ms = deadline_ms
        self.max_age_ms = max_age_ms
        self.min_zone_step_ms = min_zone_step_ms
        self.analysis_cost = analysis_cost
        self.max_evidence = max_evidence
        self.history: tuple[Decision, ...] = ()
        self._seen: set[str] = set()
        self._now = loss.lost_ms
        self.last_seen_rider = loss.target.last_seen_ms
        self.last_seen_team = loss.target.last_seen_ms

    def _reason(self, now: float, frame: Evidence) -> str:
        target = self.loss.target
        exp = frame.exposure
        if not exp or not frame.calibrated or frame.quality != "good":
            return "unqualified_evidence"
        if frame.received_ms > now or exp.min_ms < self.loss.lost_ms:
            return "outside_loss_window"
        if now - exp.min_ms > self.max_age_ms or (
            frame.age_floor_ms is not None
            and frame.age_floor_ms > frame.received_ms - exp.min_ms
        ):
            return "stale_or_inconsistent_exposure"
        if frame.zone is None or frame.track_id is None:
            return "uncertain_zone_or_track"
        steps = abs(ord(frame.zone) - ord(target.zone))
        if exp.min_ms - target.last_seen_ms < steps * self.min_zone_step_ms:
            return "impossible_transition"
        try:
            features = Features.model_validate(frame.features)
        except ValueError:
            return "unavailable_candidate_features"
        if features.candidate_count != 1:
            return "ambiguous_or_missing_candidate"
        if features.appearance_match < 0.85 or (
            features.appearance_match - features.competitor_match < 0.15
        ):
            return "appearance_not_unique"
        # IDs are meaningful only in their local camera. After interruption
        # only an independently distinguishing feature permits confirmation.
        if features.distinguishing_match < 0.9:
            return "identity_not_distinguishable"
        return "confirmed"

    def step(self, now_ms: float, frame: Evidence | None = None) -> Decision:
        if self.history and self.history[-1].action != "WAIT":
            return self.history[-1]
        if not self._now <= now_ms or not isfinite(now_ms):
            raise ValueError("nonmonotonic decision time")
        self._now = now_ms
        cost = 0.0
        origins = ()
        if now_ms > self.deadline_ms:
            reason, action = "deadline", "ABSTAIN"
        elif len(self._seen) >= self.max_evidence:
            reason, action = "evidence_limit", "ABSTAIN"
        elif frame is None:
            reason, action = "awaiting_evidence", "WAIT"
        elif frame.origin_id in self._seen:
            reason, action = "duplicate_evidence", "WAIT"
        else:
            self._seen.add(frame.origin_id)
            cost = self.analysis_cost
            origins = (frame.origin_id,)
            reason = self._reason(now_ms, frame)
            action = "CONFIRM" if reason == "confirmed" else "WAIT"
        if action == "WAIT" and now_ms == self.deadline_ms:
            action = "ABSTAIN"
            reason = "deadline"
        decision = Decision(
            action=action,
            decided_ms=now_ms,
            cost=cost,
            reason=reason,
            origins=origins,
            instance_id=self.loss.target.instance_id if action == "CONFIRM" else None,
            zone=frame.zone if action == "CONFIRM" else None,
        )
        if action == "CONFIRM":
            self.last_seen_team = frame.exposure.min_ms
            if frame.source == "rider":
                self.last_seen_rider = self.last_seen_team
        # Store only distinct evidence decisions and the final record.
        if origins or action != "WAIT":
            self.history += (decision,)
        return decision
