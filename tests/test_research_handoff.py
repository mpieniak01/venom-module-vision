import numpy as np
import pytest

from venom_module_vision.handoff_features import Reference, candidate_features
from venom_module_vision.research_handoff import (
    Evidence,
    Exposure,
    Handoff,
    Loss,
    Target,
)


def target():
    return Target(
        instance_id="instance-1",
        epoch="epoch-1",
        session_id="session-1",
        track_id="17",
        zone="A",
        last_seen_ms=900,
    )


def memory_row(status="observed"):
    return {
        "source_id": "rider",
        "session_id": "session-1",
        "epoch": "epoch-1",
        "instance_id": "instance-1",
        "track_id": 17,
        "status": status,
        "profile": "segformer",
        "last_seen_ms": 40000,
        "last_sequence": 1,
    }


def policy(**changes):
    loss = Loss(target=target(), lost_ms=1000, kind="target_unobserved")
    return Handoff(loss, **({"deadline_ms": 3000, "max_age_ms": 500} | changes))


def evidence(**changes):
    data = {
        "source": "loona",
        "origin_id": "loona-1",
        "received_ms": 1180,
        "age_floor_ms": 20,
        "exposure": Exposure(
            min_ms=1100, max_ms=1150, method="optical", uncertainty_ms=5
        ),
        "quality": "good",
        "calibrated": True,
        "track_id": "2",
        "zone": "B",
        "features": {
            "candidate_count": 1.0,
            "appearance_match": 0.96,
            "distinguishing_match": 0.95,
            "competitor_match": 0.2,
            "continuity": 0.0,
        },
    }
    return Evidence(**(data | changes))


def test_memory_loss_and_missing_frame():
    seed = Target.from_memory(memory_row(), zone="A", host_seen_ms=900)
    assert seed.model_dump(exclude={"memory_stamp"}) == target().model_dump(
        exclude={"memory_stamp"}
    )
    assert seed.memory_stamp.last_seen_ms == 40000
    for row, kind in [
        (memory_row("unobserved"), "target_unobserved"),
        (memory_row("unknown"), "target_uncertain"),
        (None, "camera_unavailable"),
    ]:
        loss = Loss.from_memory(seed, row, host_loss_ms=1000)
        assert loss.kind == kind
    with pytest.raises(ValueError):
        Target.from_memory(memory_row("uncertain"), zone="A", host_seen_ms=900)
    with pytest.raises(ValueError):
        Loss.from_memory(seed, memory_row(), host_loss_ms=1000)
    with pytest.raises(ValueError):
        Loss.from_memory(
            seed, memory_row("unobserved") | {"epoch": "new"}, host_loss_ms=1000
        )
    with pytest.raises(ValueError):
        Loss.from_memory(seed, None, host_loss_ms=899)


def test_confirm_and_later_discordant_rider_does_not_change_history():
    p = policy()
    assert p.step(1000).action == "WAIT"
    d = p.step(1180, evidence())
    assert (
        d.action == "CONFIRM"
        and d.zone == "B"
        and d.instance_id == target().instance_id
    )
    assert (p.last_seen_rider, p.last_seen_team) == (900, 1100)
    before = p.history
    assert (
        p.step(1400, evidence(source="rider", track_id="17", zone="A", origin_id="r"))
        == d
    )
    assert p.history == before


@pytest.mark.parametrize(
    "changes,reason",
    [
        ({"quality": "poor"}, "unqualified_evidence"),
        ({"calibrated": False}, "unqualified_evidence"),
        ({"exposure": None}, "unqualified_evidence"),
        ({"track_id": None}, "uncertain_zone_or_track"),
        ({"zone": None}, "uncertain_zone_or_track"),
        ({"age_floor_ms": 100}, "stale_or_inconsistent_exposure"),
        ({"features": {}}, "unavailable_candidate_features"),
        (
            {"features": evidence().features | {"candidate_count": 2.0}},
            "ambiguous_or_missing_candidate",
        ),
        (
            {"features": evidence().features | {"candidate_count": 0.0}},
            "ambiguous_or_missing_candidate",
        ),
        (
            {"features": evidence().features | {"candidate_count": 1.5}},
            "unavailable_candidate_features",
        ),
        (
            {"features": evidence().features | {"appearance_match": 0.5}},
            "appearance_not_unique",
        ),
        (
            {"features": evidence().features | {"competitor_match": 0.91}},
            "appearance_not_unique",
        ),
        (
            {"features": evidence().features | {"distinguishing_match": 0.3}},
            "identity_not_distinguishable",
        ),
        (
            {
                "track_id": "17",
                "features": evidence().features
                | {"distinguishing_match": 0.3, "continuity": 1.0},
            },
            "identity_not_distinguishable",
        ),
    ],
)
def test_refuse_decoys(changes, reason):
    p = policy()
    out = p.step(1180, evidence(**changes))
    assert out.action == "WAIT" and out.reason == reason
    assert out.instance_id is None and out.zone is None
    assert p.step(3000).action == "ABSTAIN"


def test_stale_future_and_impossible_transition():
    p = policy(min_zone_step_ms=200)
    assert p.step(1100, evidence()).reason == "outside_loss_window"
    assert (
        p.step(1180, evidence(origin_id="2", zone="C")).reason
        == "impossible_transition"
    )
    assert (
        p.step(1700, evidence(origin_id="3")).reason == "stale_or_inconsistent_exposure"
    )
    assert p.step(1701, evidence(origin_id="3")).reason == "duplicate_evidence"
    assert p.step(3100).reason == "deadline"
    p = policy()
    preloss = Exposure(min_ms=999, max_ms=1100, method="optical", uncertainty_ms=1)
    assert p.step(1180, evidence(exposure=preloss)).reason == "outside_loss_window"


def test_rider_return_with_distinctive_evidence():
    p = policy()
    assert p.step(1180, evidence(source="rider")).action == "CONFIRM"
    assert p.last_seen_rider == p.last_seen_team == 1100


def test_research_bounds_and_bad_clock():
    for changes in (
        {"deadline_ms": 999},
        {"max_age_ms": 0},
        {"min_zone_step_ms": -1},
        {"analysis_cost": -1},
        {"max_evidence": 0},
        {"max_evidence": 1.5},
        {"max_evidence": True},
        {"deadline_ms": float("inf")},
    ):
        with pytest.raises(ValueError):
            policy(**changes)
    p = policy(max_evidence=1)
    with pytest.raises(ValueError):
        p.step(999)
    with pytest.raises(ValueError):
        p.step(float("nan"))
    with pytest.raises(ValueError):
        Exposure(min_ms=1100, max_ms=1000, method="optical", uncertainty_ms=0)
    with pytest.raises(ValueError):
        evidence(received_ms=1000)
    assert p.step(1180, evidence(quality="poor")).cost == 1
    assert p.step(1181, evidence(origin_id="new")).reason == "evidence_limit"


def test_candidate_features_and_competitor():
    rgb = np.random.default_rng(42).integers(0, 256, (96, 128, 3), dtype=np.uint8)
    rgb[:, 64:] = rgb[:, :64]
    obj = {"label": "box", "bbox": [0, 0, 64, 64], "track_id": 1}
    other = {"label": "box", "bbox": [64, 0, 128, 64], "track_id": 2}
    ref = Reference.enroll(
        label="box", rgb=rgb, bbox=obj["bbox"], distinguishing_bbox=[16, 16, 48, 48]
    )
    candidate, features = candidate_features(rgb, [obj], ref)
    assert candidate == obj and features["appearance_match"] > 0.99
    assert features["distinguishing_match"] > 0.99
    assert policy().step(1180, evidence(features=features)).action == "CONFIRM"
    candidate, features = candidate_features(rgb, [obj, other], ref)
    assert features["candidate_count"] == 2 and features["competitor_match"] > 0.99
    assert policy().step(1180, evidence(features=features)).action == "WAIT"
    assert candidate_features(rgb, [], ref) == (None, {})
    assert candidate_features(rgb, [obj | {"label": "other"}], ref) == (None, {})
    assert candidate_features(rgb, [obj | {"bbox": [0, 0, 8, 8]}], ref) == (None, {})
    with pytest.raises(ValueError):
        candidate_features(rgb, [obj] * 65, ref)
    with pytest.raises(ValueError):
        Reference.enroll(
            label="box",
            rgb=np.zeros_like(rgb),
            bbox=obj["bbox"],
            distinguishing_bbox=[16, 16, 48, 48],
        )


def test_tracked_candidate_provider(monkeypatch):
    from types import SimpleNamespace

    from venom_module_vision.handoff_features import TrackedCandidates
    from venom_module_vision.inference import Engine

    def analyze(self, rgb, profile):
        assert profile == "segformer"
        return {"objects": [{"label": "box", "bbox": [0, 0, 30, 30], "score": 0.9}]}

    monkeypatch.setattr(Engine, "analyze", analyze)
    rgb = np.random.default_rng(42).integers(0, 256, (64, 64, 3), dtype=np.uint8)
    provider = TrackedCandidates(device="cpu")
    native = SimpleNamespace(sequence=1, source_ms=1000.0)
    assert provider(rgb, native)[0]["track_id"] == 1
    assert (
        Loss.from_memory(
            Target.from_memory(memory_row(), zone="A", host_seen_ms=900),
            memory_row("uncertain") | {"reason": "no_frame"},
            host_loss_ms=1000,
        ).kind
        == "camera_unavailable"
    )


def test_real_w1_memory_loss_to_handoff():
    from venom_module_vision.object_memory import ObjectMemory

    memory = ObjectMemory(
        source_id="rider", session_id="s", epoch="epoch", profile="segformer"
    )
    (seed,) = memory.update(
        sequence=1,
        captured_ms=900,
        quality="good",
        objects=[{"label": "box", "track_id": 7, "bbox": [0, 0, 30, 30], "score": 0.9}],
    )
    target = Target.from_memory(seed, zone="A", host_seen_ms=900)
    (missing,) = memory.update(sequence=2, captured_ms=1000, quality="good", objects=[])
    loss = Loss.from_memory(target, missing, host_loss_ms=1000)
    assert loss.kind == "target_unobserved"
    policy = Handoff(loss, deadline_ms=3000, max_age_ms=500)
    decision = policy.step(1180, evidence())
    assert decision.instance_id == seed["instance_id"] and decision.action == "CONFIRM"
    (stale,) = memory.snapshot(at_ms=1100)
    assert (
        Loss.from_memory(target, stale, host_loss_ms=1100).kind == "camera_unavailable"
    )


def test_scaled_constant_template_cannot_confirm_a_shuffled_lookalike():
    # The five-pixel pattern vanishes at scale 0.8. A normalized
    # coefficient from that scale would falsely match any permutation.
    row = (128 + np.array([3, -21, 35, -21, 3]) * 3).astype(np.uint8)
    pattern = np.tile(row, (40, 8))
    rgb = np.repeat(pattern[:, :, None], 3, axis=2)
    obj = {"label": "box", "bbox": [0, 0, 40, 40], "track_id": 1}
    ref = Reference.enroll(
        label="box", rgb=rgb, bbox=obj["bbox"], distinguishing_bbox=obj["bbox"]
    )
    shuffled = np.random.default_rng(42).permutation(pattern.ravel()).reshape(40, 40)
    _, features = candidate_features(
        np.repeat(shuffled[:, :, None], 3, axis=2), [obj], ref
    )
    assert features["appearance_match"] == 1
    assert features["distinguishing_match"] < 0.9
    assert policy().step(1180, evidence(features=features)).action == "WAIT"


def test_reject_outdated_seed_when_same_instance_changed_zone():
    from venom_module_vision.object_memory import ObjectMemory

    memory = ObjectMemory(
        source_id="rider", session_id="s", epoch="e", profile="segformer"
    )
    obj = {"label": "box", "track_id": 7, "bbox": [0, 0, 30, 30], "score": 0.9}
    (initial,) = memory.update(
        sequence=1, captured_ms=10800, quality="good", objects=[obj]
    )
    (recent,) = memory.update(
        sequence=2,
        captured_ms=10980,
        quality="good",
        objects=[obj | {"bbox": [25, 0, 55, 30]}],
    )
    (missing,) = memory.update(
        sequence=3, captured_ms=11000, quality="good", objects=[]
    )
    assert initial["instance_id"] == missing["instance_id"]
    old = Target.from_memory(initial, zone="A", host_seen_ms=800)
    with pytest.raises(ValueError, match="same memory"):
        Loss.from_memory(old, missing, host_loss_ms=1000)
    latest = Target.from_memory(recent, zone="B", host_seen_ms=980)
    loss = Loss.from_memory(latest, missing, host_loss_ms=1000)
    p = Handoff(loss, deadline_ms=3000, max_age_ms=500, min_zone_step_ms=200)
    assert p.step(1180, evidence(zone="A")).reason == "impossible_transition"
    for change in (
        {"profile": "hog"},
        {"last_sequence": 1},
        {"last_seen_ms": 10800},
        {"track_id": "7"},
    ):
        with pytest.raises(ValueError, match="same memory"):
            Loss.from_memory(latest, missing | change, host_loss_ms=1000)


@pytest.mark.parametrize(
    "row,reason",
    [
        (None, "camera_unavailable"),
        (memory_row("uncertain") | {"reason": "camera_lost"}, "camera_unavailable"),
        (memory_row("uncertain") | {"reason": "ambiguous"}, "target_uncertain"),
        (memory_row("unknown") | {"reason": "expired"}, "target_uncertain"),
    ],
)
def test_unqualified_loss_cannot_confirm_even_with_good_evidence(row, reason):
    seed = Target.from_memory(memory_row(), zone="A", host_seen_ms=900)
    loss = Loss.from_memory(seed, row, host_loss_ms=1000)
    p = Handoff(loss, deadline_ms=3000, max_age_ms=500)
    decision = p.step(1180, evidence())
    assert decision.action == "ABSTAIN" and decision.reason == reason
    assert decision.cost == 0 and not decision.origins
    assert p.last_seen_team == p.last_seen_rider == 900


def test_stale_host_target_and_future_evidence():
    loss = Loss(target=target(), lost_ms=1901, kind="target_unobserved")
    p = Handoff(loss, deadline_ms=3000, max_age_ms=500)
    assert p.step(1901).reason == "stale_target"
    p = policy(max_evidence=1)
    frame = evidence()
    before = p.step(1100, frame)
    assert before.action == "WAIT" and not before.origins and before.cost == 0
    assert not p.history
    assert p.step(frame.received_ms, frame).action == "CONFIRM"


def test_consistency_of_external_candidate_and_exposure_bounds():
    frame = evidence()
    inconsistent = frame.features | {"competitor_match": 0.7}
    assert policy().step(1180, evidence(features=inconsistent)).action == "WAIT"
    assert policy().step(1180, evidence(age_floor_ms=31)).action == "WAIT"
    assert policy().step(1180, evidence(age_floor_ms=30)).action == "CONFIRM"


@pytest.mark.parametrize("secondary,other", [("xiaomi", "loona"), ("loona", "xiaomi")])
def test_one_secondary_source_per_window(secondary, other):
    p = policy(secondary_source=secondary, max_evidence=1)
    ignored = p.step(1180, evidence(source=other, origin_id="foreign"))
    assert ignored.action == "WAIT" and ignored.reason == "unexpected_source"
    assert not ignored.origins and ignored.cost == 0 and not p.history
    assert p.last_seen_team == p.last_seen_rider == 900
    decision = p.step(1180, evidence(source=secondary, origin_id="selected"))
    assert decision.action == "CONFIRM" and decision.origins == ("selected",)
    assert p.last_seen_team == 1100 and p.last_seen_rider == 900


def test_xiaomi_requires_optical_evidence_and_preserves_rider_return():
    with pytest.raises(ValueError, match="secondary source"):
        policy(secondary_source="rider")
    assert policy().step(1180, evidence(source="xiaomi")).reason == "unexpected_source"
    p = policy(secondary_source="xiaomi")
    unverified = evidence(source="xiaomi", origin_id="no-clock", exposure=None)
    assert p.step(1180, unverified).reason == "unqualified_evidence"
    assert p.step(1181, evidence(source="rider", origin_id="rider")).action == "CONFIRM"
    assert p.last_seen_team == p.last_seen_rider == 1100
