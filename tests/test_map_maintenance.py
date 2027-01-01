"""Synthetic and negative occupancy maintenance replay; no live data writes."""

from hashlib import sha256
from pathlib import Path
from typing import Literal

import pytest

from venom_module_vision.map_catalog import MapCatalog, MapRef
from venom_module_vision.map_maintenance import (
    MapMaintenanceRequest,
    MapObservation,
    ObservationState,
    review_map_maintenance,
)
from venom_module_vision.mobile_transforms import (
    MobileControl,
    MobileTransformRequest,
    TransformCatalog,
    TransformHead,
    make_transform_record,
)
from venom_module_vision.spatial_map import (
    GridLayer,
    MapDocument,
    MapFrame,
    SourceRevision,
)


def digest(value: str) -> str:
    return sha256(value.encode()).hexdigest()


class Scene:
    def __init__(self, path: Path):
        self.maps = MapCatalog(path / "maps")
        self.transforms = TransformCatalog(path / "transforms", self.maps)
        self.grid = GridLayer(
            kind="grid",
            layer_id="grid",
            source_id="fixture",
            source_revision="first",
            frame_id="room",
            status="validated",
            width=3,
            height=3,
            origin=[0.0, 0.0],
            step=1.0,
            cells=[-1, 0, 1, 1, 0, -1, 0, 0, -1],
        )
        self.document = MapDocument(
            schema_version=1,
            map_id="room",
            revision="first",
            created_ms=1,
            frame=MapFrame(
                id="room", unit="m", handedness="right", axes=["x", "y", "z"]
            ),
            status="validated",
            sources=[SourceRevision(source_id="fixture", revision="first")],
            layers=[self.grid],
        )
        self.baseline = self.maps.import_map(self.document).reference()
        self.maps.activate(self.baseline.map_id, self.baseline.revision)
        self.candidate = self.make_candidate([1, 0, 1, 1, 0, -1, 0, 0, -1])

    def make_candidate(self, cells: list[int], revision: str = "second") -> MapRef:
        successor = self.document.model_copy(
            update={
                "revision": revision,
                "previous_revision": "first",
                "status": "pending",
                "layers": [
                    self.grid.model_copy(update={"status": "pending", "cells": cells})
                ],
            }
        )
        return self.maps.import_map(successor).reference()

    def observation(
        self,
        source: Literal["rider", "loona"],
        session: str,
        marker: str,
        cell: tuple[int, int],
        state: ObservationState,
    ) -> MapObservation:
        positions = (
            (-1.0, -1.0),
            (4.0, -1.0),
            (-1.0, 4.0),
            (4.0, 4.0),
            (0.0, 0.0),
            (3.0, 1.0),
            (1.0, 3.0),
        )
        controls = tuple(
            MobileControl(
                point_id=f"control-{i}",
                source_xy=xy,
                target_xy=xy,
                evidence_sha256=digest(f"registration::{session}::{i}"),
            )
            for i, xy in enumerate(positions)
        )
        record = make_transform_record(
            MobileTransformRequest(
                transform_id=f"{source}-{session}",
                revision="first",
                source_id=source,
                session_sha256=digest(session),
                source_frame_id=f"local-{source}-{session}",
                source_basis_sha256=digest(f"basis::{session}"),
                target_map=self.baseline,
                target_frame_id="room",
                capture_clock_id="clock",
                valid_from_ms=0.0,
                valid_until_ms=100.0,
                basis="synthetic",
                qualification_sha256=digest("synthetic"),
                fit=controls[:4],
                check=controls[4:],
                max_fit_error_m=0.01,
                max_check_error_m=0.02,
            ),
            self.maps,
        )
        ref = record.reference()
        version = (
            self.transforms.root
            / "versions"
            / ref.transform_id
            / f"{ref.revision}.json"
        )
        version.parent.mkdir(parents=True, exist_ok=True)
        version.write_bytes(record.encoded())
        head = self.transforms.root / "heads" / f"{ref.transform_id}.json"
        head.parent.mkdir(parents=True, exist_ok=True)
        head.write_text(TransformHead(reference=ref, status="active").model_dump_json())
        return MapObservation(
            source_id=source,
            session_sha256=digest(session),
            evidence_sha256=digest(marker),
            capture_clock_id="clock",
            captured_ms=50.0,
            uncertainty_ms=1.0,
            transform=ref,
            cell=cell,
            local_xy=(cell[0] + 0.5, cell[1] + 0.5),
            position_error_bound_m=0.05,
            state=state,
        )

    def request(self) -> MapMaintenanceRequest:
        return MapMaintenanceRequest(
            baseline=self.baseline,
            candidate=self.candidate,
            layer_id="grid",
            evaluation_mode="synthetic",
            observations=(
                self.observation("rider", "update-a", "a", (0, 0), "static_occupied"),
                self.observation("loona", "update-b", "b", (0, 0), "static_occupied"),
            ),
            regression_controls=(
                self.observation("rider", "control-a", "c", (1, 0), "static_free"),
                self.observation("loona", "control-b", "d", (2, 0), "static_occupied"),
            ),
        )


@pytest.fixture
def scene(tmp_path: Path) -> Scene:
    return Scene(tmp_path)


def test_consistent_synthetic_review_is_read_only(scene: Scene):
    request = scene.request()
    before = {path: path.read_bytes() for path in scene.maps.root.rglob("*.json")}
    result = review_map_maintenance(request, scene.maps, scene.transforms)
    assert result.status == "diagnostic_consistent"
    assert result.changed_cell_count == result.proposed_change_count == 1
    assert result.declared_matches_proposal and result.control_count == 2
    assert result.cells[0].reason == "independent_static_agreement"
    assert result.cells[0].proposed_value == 1
    assert result.observations[0].combined_bound_m == pytest.approx(0.07)
    assert result.observations[0].projected_xy == pytest.approx((0.5, 0.5))
    assert not result.map_update_allowed and not result.fusion_allowed
    assert not result.qualified_geometry and not result.world_pose_available
    assert result.effects == "none" and result.evidence_basis == "submitted"
    assert before == {
        path: path.read_bytes() for path in scene.maps.root.rglob("*.json")
    }


@pytest.mark.parametrize(
    "state,reason",
    [
        ("dynamic", "dynamic_observation"),
        ("occluded", "occluded_geometry_retained"),
        ("unobserved", "unobserved_geometry_retained"),
        ("static_free", "independent_static_agreement"),
    ],
)
def test_non_supporting_static_change(
    scene: Scene, state: ObservationState, reason: str
):
    request = scene.request()
    rows = tuple(
        row.model_copy(update={"state": state}) for row in request.observations
    )
    result = review_map_maintenance(
        request.model_copy(update={"observations": rows}), scene.maps, scene.transforms
    )
    assert result.status == "blocked"
    assert "candidate_differs_from_proposal" in result.reasons
    assert result.cells[0].reason == reason


def test_conflicting_or_dependent_observations_cannot_change_grid(scene: Scene):
    request = scene.request()
    a, b = request.observations
    for rows, reason in (
        (
            (a, b.model_copy(update={"state": "static_free"})),
            "conflicting_static_observations",
        ),
        (
            (a, a.model_copy(update={"evidence_sha256": digest("new")})),
            "insufficient_independent_static_observations",
        ),
    ):
        result = review_map_maintenance(
            request.model_copy(update={"observations": rows}),
            scene.maps,
            scene.transforms,
        )
        assert result.status == "blocked" and result.cells[0].reason == reason


@pytest.mark.parametrize(
    "update,reason",
    [
        ({"local_xy": (0.03, 0.5)}, "position_not_contained_in_cell"),
        ({"local_xy": (-0.98, 0.5)}, "outside_control_support"),
        ({"session_sha256": digest("wrong")}, "transform_not_eligible"),
        ({"captured_ms": 100.0}, "transform_not_eligible"),
        ({"cell": (3, 0)}, "cell_outside_grid"),
    ],
)
def test_transform_scope_and_position_are_required(
    scene: Scene, update: dict, reason: str
):
    request = scene.request()
    a, b = request.observations
    result = review_map_maintenance(
        request.model_copy(update={"observations": (a.model_copy(update=update), b)}),
        scene.maps,
        scene.transforms,
    )
    assert result.status == "blocked" and "observation_rejected" in result.reasons
    assert result.observations[0].reason == reason


def test_synthetic_transform_cannot_pass_measured_review(scene: Scene):
    request = scene.request().model_copy(update={"evaluation_mode": "measured"})
    result = review_map_maintenance(request, scene.maps, scene.transforms)
    assert (
        result.status == "blocked"
        and result.observations[0].transform_status == "synthetic"
    )


def test_stale_and_missing_transform_blocks(scene: Scene):
    request = scene.request()
    ref = request.observations[0].transform
    head = scene.transforms.root / "heads" / f"{ref.transform_id}.json"
    head.write_text(
        TransformHead(
            reference=ref.model_copy(update={"revision": "new"}), status="active"
        ).model_dump_json()
    )
    result = review_map_maintenance(request, scene.maps, scene.transforms)
    assert (
        result.status == "blocked"
        and result.observations[0].transform_status == "stale"
    )
    head.write_text(
        TransformHead(reference=ref, status="invalidated").model_dump_json()
    )
    result = review_map_maintenance(request, scene.maps, scene.transforms)
    assert (
        result.status == "blocked"
        and result.observations[0].transform_status == "invalidated"
    )
    head.unlink()
    result = review_map_maintenance(request, scene.maps, scene.transforms)
    assert (
        result.status == "blocked"
        and result.observations[0].transform_status == "pending"
    )
    result = review_map_maintenance(request, scene.maps)
    assert (
        result.status == "blocked"
        and result.observations[0].reason == "transform_catalog_unavailable"
    )


def test_held_out_regression_controls_and_exact_candidate(scene: Scene):
    request = scene.request()
    result = review_map_maintenance(
        request.model_copy(update={"regression_controls": ()}),
        scene.maps,
        scene.transforms,
    )
    assert (
        result.status == "blocked"
        and "insufficient_independent_regression_controls" in result.reasons
    )
    a, b = request.regression_controls
    bad = b.model_copy(update={"state": "static_free"})
    result = review_map_maintenance(
        request.model_copy(update={"regression_controls": (a, bad)}),
        scene.maps,
        scene.transforms,
    )
    assert (
        result.status == "blocked" and "regression_control_rejected" in result.reasons
    )
    candidate = scene.make_candidate([1, 0, 1, 0, 0, -1, 0, 0, -1], "extra-change")
    result = review_map_maintenance(
        request.model_copy(update={"candidate": candidate}),
        scene.maps,
        scene.transforms,
    )
    assert result.status == "blocked" and result.changed_cell_count == 2
    assert result.proposed_change_count == 1 and not result.declared_matches_proposal


def test_exact_map_refs_active_requirement_and_no_change(scene: Scene):
    request = scene.request().model_copy(
        update={"observations": (), "regression_controls": ()}
    )
    mismatch = request.candidate.model_copy(update={"sha256": digest("bad")})
    result = review_map_maintenance(
        request.model_copy(update={"candidate": mismatch}), scene.maps
    )
    assert result.reasons == ("map_reference_mismatch",)
    result = review_map_maintenance(
        request.model_copy(update={"baseline": request.candidate}), scene.maps
    )
    assert result.reasons == ("active_validated_baseline_required",)
    candidate = scene.make_candidate(scene.grid.cells, "unchanged")
    result = review_map_maintenance(
        request.model_copy(update={"candidate": candidate}), scene.maps
    )
    assert result.status == "no_change" and result.changed_cell_count == 0


def test_duplicate_evidence_rejected(scene: Scene):
    request = scene.request()
    a, b = request.observations
    duplicate = b.model_copy(update={"evidence_sha256": a.evidence_sha256})
    result = review_map_maintenance(
        request.model_copy(update={"observations": (a, duplicate)}),
        scene.maps,
        scene.transforms,
    )
    assert result.reasons == ("reused_evidence",)


def test_regression_session_cannot_be_reused(scene: Scene):
    request = scene.request()
    reused = scene.observation(
        "rider", "update-a", "extra-control", (1, 0), "static_free"
    )
    result = review_map_maintenance(
        request.model_copy(
            update={"regression_controls": (reused, request.regression_controls[1])}
        ),
        scene.maps,
        scene.transforms,
    )
    assert result.status == "blocked"
    assert result.regression_controls[0].reason == "regression_session_reused"


@pytest.mark.parametrize("regression", [False, True])
def test_registration_evidence_reused_across_transforms(scene, regression):
    request = scene.request()
    rows = request.regression_controls if regression else request.observations
    reused = (
        scene.transforms._version(request.observations[1].transform)
        .request.fit[0]
        .evidence_sha256
    )
    changed = (rows[0].model_copy(update={"evidence_sha256": reused}), rows[1])
    key = "regression_controls" if regression else "observations"
    result = review_map_maintenance(
        request.model_copy(update={key: changed}), scene.maps, scene.transforms
    )
    assert result.status == "blocked"
    assert getattr(result, key)[0].reason == "registration_evidence_reused"


def test_repeated_transform_validated_once_and_row_clock_checked(scene, monkeypatch):
    from venom_module_vision import mobile_transforms

    request = scene.request()
    row = request.observations[0]
    rows = (
        *request.observations,
        row.model_copy(update={"evidence_sha256": digest("repeat")}),
        row.model_copy(
            update={"evidence_sha256": digest("expired"), "captured_ms": 101.0}
        ),
    )
    original = mobile_transforms.make_transform_record
    calls = []

    def counted(request, maps):
        calls.append(request.transform_id)
        return original(request, maps)

    monkeypatch.setattr(mobile_transforms, "make_transform_record", counted)
    result = review_map_maintenance(
        request.model_copy(update={"observations": rows}), scene.maps, scene.transforms
    )
    assert len(calls) == len(set(calls)) == 4
    assert result.observations[-2].status == "usable"
    assert result.observations[-1].transform_status == "expired"


def test_transform_revoked_during_review(scene, monkeypatch):
    request = scene.request()
    verify = scene.transforms.records_current

    def revoked(records):
        ref = request.observations[0].transform
        head = scene.transforms.root / "heads" / f"{ref.transform_id}.json"
        head.write_text(
            TransformHead(reference=ref, status="invalidated").model_dump_json()
        )
        return verify(records)

    monkeypatch.setattr(scene.transforms, "records_current", revoked)
    result = review_map_maintenance(request, scene.maps, scene.transforms)
    assert result.status == "blocked"
    assert "transform_records_changed" in result.reasons
