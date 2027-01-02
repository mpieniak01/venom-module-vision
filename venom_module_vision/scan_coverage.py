"""Read-only directional coverage over immutable, committed Quest captures.

Coverage describes headset observations. It never certifies optical alignment,
surface visibility, metric geometry or robot readiness.
"""

import json
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from math import asin, atan2, degrees, floor, hypot, isfinite
from threading import Lock

import numpy as np

from .capture_reconstruction import Archive
from .environment_depth import PoseRecord
from .map_catalog import CatalogError, MapCatalog, MapRef
from .scan_bundle import BundleView
from .scan_relocalization import plausible_native, read_polygons, verify_fit
from .scan_sessions import MAX_OPERATION_CAPTURES, ScanError, ScanStore
from .shared_space import RegistrationEnvelope
from .spatial_map import canonical_json

PITCHES = ("up", "level", "down")
CELL_METRES = 0.5
_CACHE_LIMIT = 128


@dataclass(frozen=True)
class Sample:
    position: tuple[float, float]
    forward: tuple[float, float]
    pitch: float
    rgb: bool
    depth: bool


@dataclass(frozen=True)
class Evidence:
    samples: tuple[Sample, ...]
    tracking_frame: str | None
    pose_frame: str | None
    reason: str | None = None


_cache: dict[str, Evidence] = {}
_cache_lock = Lock()


def _sample(pose, rgb, depth):
    x, y, z, w = pose.orientation_xyzw
    px, py, pz = pose.position_m
    if (
        not all(map(isfinite, (x, y, z, w, px, py, pz)))
        or max(abs(px), abs(py), abs(pz)) > 1000
    ):
        return None
    fx, fy, fz = -2 * (x * z + w * y), -2 * (y * z - w * x), 2 * (x * x + y * y) - 1
    if hypot(fx, fz) < 0.17:
        return None
    return Sample(
        (px, -pz), (fx, -fz), degrees(asin(max(-1.0, min(1.0, fy)))), rgb, depth
    )


def _read_evidence(view: BundleView, store: ScanStore) -> Evidence:
    meta = view.manifest.metadata
    frame = meta.get("tracking_frame_id")
    epoch = view.manifest.tracking_epoch
    if (
        meta.get("axes") != "right_up_back"
        or meta.get("unit") != "m"
        or not isinstance(frame, str)
        or not frame
        or epoch is None
    ):
        return Evidence((), None, None, "tracking_basis_unreported")
    archive = Archive(
        view.manifest,
        lambda artifact_id: store.read_bundle_artifact(view.capture_id, artifact_id),
        view.manifest_sha256,
    )
    declared = meta.get("coverage")
    pose_frame = declared.get("pose_frame_id") if isinstance(declared, dict) else None
    if not isinstance(pose_frame, str) or not pose_frame:
        pose_frame = None
    available = {
        item.artifact_id: item.modality for item in view.artifacts if item.verified
    }
    used = set()
    sequences = set()
    samples = []
    try:
        for record in archive.records():
            sequence = record.get("sequence")
            if (
                type(sequence) is not int
                or sequence in sequences
                or str(epoch) != record.get("tracking_epoch")
                or frame != record.get("tracking_frame_id")
            ):
                continue
            sequences.add(sequence)
            raw_pose = record.get("coverage_pose", record.get("pose"))
            pose = PoseRecord.model_validate(raw_pose) if raw_pose is not None else None
            if (
                pose is None
                or not pose.valid
                or (pose_frame is not None and pose.frame_id != pose_frame)
            ):
                continue
            ids = []
            for modality in ("rgb", "depth"):
                item = record.get(modality)
                artifact = (
                    item.get("artifact_id")
                    if isinstance(item, dict) and item.get("valid") is True
                    else None
                )
                ids.append(
                    artifact
                    if isinstance(artifact, str)
                    and available.get(artifact) == modality
                    and artifact not in used
                    else None
                )
            if not any(ids):
                continue
            value = _sample(pose, bool(ids[0]), bool(ids[1]))
            if value is not None:
                pose_frame = pose.frame_id
                used.update(artifact for artifact in ids if artifact is not None)
                samples.append(value)
    except ScanError:
        raise
    except (ValueError, TypeError):
        return Evidence((), frame, pose_frame, "invalid_capture_observations")
    return Evidence(
        tuple(samples),
        frame,
        pose_frame,
        None if samples else "no_directional_observations",
    )


def read_evidence(view: BundleView, store: ScanStore) -> Evidence:
    key = view.manifest_sha256
    with _cache_lock:
        if key in _cache:
            return _cache[key]
    evidence = _read_evidence(view, store)
    with _cache_lock:
        if len(_cache) >= _CACHE_LIMIT:
            _cache.pop(next(iter(_cache)))
        _cache[key] = evidence
    return evidence


@dataclass(frozen=True)
class Capture:
    view: BundleView
    evidence: Evidence

    @property
    def id(self):
        return self.view.capture_id

    @property
    def continuation(self):
        value = self.view.manifest.metadata.get("continuation")
        return (
            value
            if isinstance(value, dict) and value.get("schema_version") == 1
            else {}
        )

    @property
    def tracking_identity(self):
        space = self.view.manifest.metadata.get("tracking_space_id")
        if not isinstance(space, str) or len(space) < 16 or self.evidence.reason:
            return None
        return (
            space,
            self.view.manifest.tracking_epoch,
            self.evidence.tracking_frame,
            self.evidence.pose_frame,
        )


def _chain(capture, by_id):
    link = capture.continuation
    if not link:
        return capture.id, None
    root = link.get("root_capture_id")
    index = link.get("segment_index")
    if (
        not isinstance(root, str)
        or type(index) is not int
        or index < 0
        or index >= MAX_OPERATION_CAPTURES
    ):
        return capture.id, "invalid_continuation"
    current = capture
    while index:
        previous = current.continuation.get("previous_capture_id")
        if not isinstance(previous, str) or previous not in by_id:
            return capture.id, "continuation_predecessor_unavailable"
        parent = by_id[previous]
        if datetime.fromisoformat(
            parent.view.manifest.finished_at
        ) > datetime.fromisoformat(current.view.manifest.started_at):
            return capture.id, "invalid_continuation"
        index -= 1
        if (
            parent.continuation.get("segment_index", 0) != index
            or parent.continuation.get("root_capture_id", parent.id) != root
        ):
            return capture.id, "invalid_continuation"
        current = parent
    if (
        current.id != root
        or current.continuation.get("previous_capture_id") is not None
    ):
        return capture.id, "invalid_continuation"
    return root, None


def _ref(basis):
    return MapRef(map_id=basis.map_id, revision=basis.revision, sha256=basis.sha256)


def _capture_basis(capture, reference, catalog):
    """Accept only the received map or its immutable, qualification-only successor."""
    original = capture.view.map
    if original is None or original.map_id != reference.map_id:
        return False
    if original == reference:
        return True
    if catalog is None:
        return False
    try:
        received = catalog.get(original.map_id, original.revision)
        qualified = catalog.get(reference.map_id, reference.revision)
    except (CatalogError, OSError):
        return False
    old, new = received.document, qualified.document
    if (
        received.reference() != original
        or qualified.reference() != reference
        or old.status != "pending"
        or new.status != "validated"
        or new.previous_revision != old.revision
    ):
        return False
    # Qualification changes only status and immutable revision identity. Geometry,
    # coordinate frame, room scope and original capture provenance must stay exact.
    exclude = {"status", "created_ms", "revision", "previous_revision", "layers"}
    return old.model_dump(exclude=exclude) == new.model_dump(exclude=exclude) and [
        layer.model_dump(exclude={"status"}) for layer in old.layers
    ] == [layer.model_dump(exclude={"status"}) for layer in new.layers]


def _registered(capture, registrations, catalog):
    """Use only measured, bounded, exact horizontal registrations."""
    if not capture.view.map or not capture.evidence.samples:
        return None
    candidates = []
    for envelope in registrations:
        record = envelope.record
        result = record.result
        area = record.submission.qualification
        if (
            record.status != "registered"
            or record.submission.origin != "measured"
            or result.status != "validated"
            or result.method != "se2"
            or result.scale != 1.0
            or result.rotation is None
            or result.translation_m is None
            or record.source_basis != "right_up_back"
            or area is None
            or not _capture_basis(capture, _ref(result.source), catalog)
            or result.source.frame_id != capture.evidence.tracking_frame
        ):
            continue
        low, high = area.minimum_xy_m, area.maximum_xy_m
        if not all(
            all(a <= p <= b for a, p, b in zip(low, item.position, high, strict=True))
            for item in capture.evidence.samples
        ):
            continue
        rotation, translation = result.rotation, result.translation_m

        def transformed(vector, rotation=rotation):
            return tuple(
                sum(a * b for a, b in zip(row, vector, strict=True)) for row in rotation
            )

        samples = tuple(
            Sample(
                tuple(
                    a + b
                    for a, b in zip(
                        transformed(item.position), translation, strict=True
                    )
                ),
                transformed(item.forward),
                item.pitch,
                item.rgb,
                item.depth,
            )
            for item in capture.evidence.samples
        )
        candidates.append(
            (_ref(result.target), envelope.sha256, samples, result.target.frame_id)
        )
    # Multiple immutable registrations need an explicit selection to resolve ambiguity.
    return candidates[0] if len(candidates) == 1 else None


def _native_positions(capture, store):
    trajectory = [
        item
        for item in capture.view.artifacts
        if item.modality == "trajectory" and item.verified
    ]
    if len(trajectory) != 1 or trajectory[0].size_bytes > 8 * 1024 * 1024:
        return []
    data = store.read_bundle_artifact(capture.id, trajectory[0].artifact_id)
    positions = []
    lines = data.splitlines()
    if len(lines) > 32768:
        return []
    try:
        for line in lines:
            if len(line) > 16384:
                return []
            row = json.loads(line)
            if (
                str(row.get("tracking_epoch"))
                != str(capture.view.manifest.tracking_epoch)
                or row.get("tracking_frame_id") != capture.evidence.tracking_frame
            ):
                return []
            pose = PoseRecord.model_validate(row["pose"])
            if pose.valid and pose.frame_id == "quest_tracking_eye_center":
                positions.append(pose.position_m)
    except (ValueError, KeyError, TypeError, AttributeError):
        return []
    return positions


def _relocalized(capture, reference, store):
    plan = capture.continuation
    alignment = plan.get("alignment")
    if (
        plan.get("alignment_status") != "qualified"
        or not isinstance(alignment, dict)
        or alignment.get("method")
        not in ("unique_semantic_polygon_fit", "anchor_id_semantic_polygon_fit")
        or alignment.get("source_capture_id") != reference.id
        or alignment.get("target_capture_id") != capture.id
        or alignment.get("source_tracking_frame_id")
        != reference.evidence.tracking_frame
        or alignment.get("target_tracking_frame_id") != capture.evidence.tracking_frame
        or alignment.get("axes") != "right_up_back"
        or capture.evidence.pose_frame != "quest_tracking_head"
        or reference.evidence.pose_frame
        not in ("quest_tracking_head", "quest_tracking_eye_center")
        or not reference.evidence.samples
        or not capture.evidence.samples
    ):
        return None
    prior_scene = reference.view.manifest.metadata.get("scene_reference")
    current_scene = capture.view.manifest.metadata.get("scene_reference")
    if (
        isinstance(prior_scene, dict)
        and prior_scene.get("room_id")
        and (
            not isinstance(current_scene, dict)
            or current_scene.get("room_id") != prior_scene["room_id"]
        )
    ):
        return None
    try:
        source = read_polygons(reference.view, store)
        target = read_polygons(capture.view, store)
        if reference.evidence.pose_frame == "quest_tracking_eye_center" and (
            alignment.get("legacy_native_unity_agreement") is not True
            or not plausible_native(source, _native_positions(reference, store))
        ):
            return None
        fit = verify_fit(source, target, alignment)
    except ScanError:
        raise
    except (ValueError, TypeError, KeyError, StopIteration):
        return None
    if fit is None:
        return None
    rotation = fit.rotation[np.ix_([0, 2], [0, 2])].copy()
    rotation[0, 1] *= -1
    rotation[1, 0] *= -1
    translation = np.array([fit.translation[0], -fit.translation[2]])
    # Producer fitted reference → current; aggregate current → original reference.
    return (
        rotation.T,
        -(rotation.T @ translation),
        {
            "source_capture_id": reference.id,
            "source_manifest_sha256": reference.view.manifest_sha256,
            "target_capture_id": capture.id,
            "target_manifest_sha256": capture.view.manifest_sha256,
            "yaw_deg": degrees(fit.yaw),
            "translation_m": fit.translation.tolist(),
            "max_error_m": fit.error,
            "rms_error_m": fit.rms,
            "matched_polygons": fit.matched,
        },
    )


def _transform_samples(samples, rotation, translation):
    return tuple(
        Sample(
            tuple(rotation @ item.position + translation),
            tuple(rotation @ item.forward),
            item.pitch,
            item.rgb,
            item.depth,
        )
        for item in samples
    )


def _yaw(sample):
    return degrees(atan2(*sample.forward)) % 360


def _coverage(samples):
    if not samples:
        return None
    reference = _yaw(samples[0])
    bins = {pitch: [[0, 0, 0] for _ in range(12)] for pitch in PITCHES}
    cells = set()
    span = 0.0
    first = samples[0].position
    for sample in samples:
        pitch = "up" if sample.pitch > 25 else "down" if sample.pitch < -25 else "level"
        sector = floor((_yaw(sample) - reference + 15) / 30) % 12
        counts = bins[pitch][sector]
        counts[0] += int(sample.rgb)
        counts[1] += int(sample.depth)
        counts[2] += int(sample.rgb and sample.depth)
        cells.add(tuple(floor(value / CELL_METRES) for value in sample.position))
        span = max(
            span, hypot(*(a - b for a, b in zip(sample.position, first, strict=True)))
        )
    bands = [
        {
            "pitch_band": pitch,
            "sectors": [
                {
                    "yaw_index": i,
                    "rgb_count": rgb,
                    "depth_count": depth,
                    "paired_count": pair,
                }
                for i, (rgb, depth, pair) in enumerate(bins[pitch])
            ],
        }
        for pitch in PITCHES
    ]
    paired = sum(item[2] > 0 for band in bins.values() for item in band)
    return {
        "start_yaw_deg": reference,
        "bands": bands,
        "paired_bins": paired,
        "position_cells": len(cells),
        "position_cell_m": CELL_METRES,
        "position_span_m": span,
        "target_complete": paired == 36 and len(cells) >= 2 and span >= 1.0,
        "samples": len(samples),
    }


def operation_coverage(
    store: ScanStore,
    operation_id: str,
    registrations: list[RegistrationEnvelope],
    catalog: MapCatalog | None = None,
):
    attempts = store.attempts(operation_id)
    committed = [
        item
        for item in attempts
        if item.transfer_status == "committed" and item.capture_id
    ]
    if len(committed) > MAX_OPERATION_CAPTURES:
        raise ScanError("scan_capacity")
    committed.sort(
        key=lambda item: (datetime.fromisoformat(item.started_at), item.capture_id)
    )
    captures = []
    for attempt in committed:
        view = store.read_bundle(attempt.capture_id)
        if (
            view.manifest_sha256 != attempt.manifest_sha256
            or view.session_id != attempt.session_id
        ):
            raise ScanError("scan_conflict")
        captures.append(Capture(view, read_evidence(view, store)))
    by_id = {capture.id: capture for capture in captures}
    registration_by_capture = {
        capture.id: _registered(capture, registrations, catalog)
        for capture in captures
        if _chain(capture, by_id)[1] is None
    }
    targets = [
        (registration[0], registration[3], capture.evidence.pose_frame)
        for capture in captures
        if (registration := registration_by_capture.get(capture.id)) is not None
    ]
    groups = defaultdict(list)
    # Transform from each capture into its group's existing reference frame.
    frames = {}
    for capture in captures:
        root, chain_error = _chain(capture, by_id)
        registered = registration_by_capture.get(capture.id)
        if (
            registered is None
            and capture.view.map is not None
            and capture.evidence.samples
        ):
            references = {
                (target.map_id, target.revision, target.sha256): target
                for target, frame, pose in targets
                if frame == capture.evidence.tracking_frame
                and pose == capture.evidence.pose_frame
                and _capture_basis(capture, target, catalog)
            }
            if len(references) == 1:
                registered = (
                    next(iter(references.values())),
                    None,
                    capture.evidence.samples,
                    capture.evidence.tracking_frame,
                )
        identity = capture.tracking_identity
        reference_id = capture.continuation.get("reference_capture_id")
        reference = by_id.get(reference_id) if isinstance(reference_id, str) else None
        alignment = None
        if (
            reference is not None
            and reference.id in frames
            and chain_error is None
            and _chain(reference, by_id) == (root, None)
        ):
            alignment = _relocalized(capture, reference, store)
        if alignment is not None:
            key, parent_rotation, parent_translation = frames[reference.id]
            rotation, translation, evidence = alignment
            rotation, translation = (
                parent_rotation @ rotation,
                parent_rotation @ translation + parent_translation,
            )
            samples = _transform_samples(
                capture.evidence.samples, rotation, translation
            )
            target, digest = groups[key][0][3], None
        elif registered is not None and chain_error is None:
            target, digest, samples, _ = registered
            key = (
                "registered",
                target.map_id,
                target.revision,
                target.sha256,
                capture.evidence.pose_frame,
            )
            rotation, translation = None, None
            evidence = None
        elif identity is not None and chain_error is None:
            key = ("same_tracking_space", root, *identity)
            target, digest, samples = None, None, capture.evidence.samples
            rotation, translation = np.eye(2), np.zeros(2)
            evidence = None
        else:
            key = ("local_only", capture.id)
            target, digest, samples = None, None, capture.evidence.samples
            rotation, translation = np.eye(2), np.zeros(2)
            evidence = None
        if rotation is not None:
            frames[capture.id] = (key, rotation, translation)
        if (
            capture.continuation.get("alignment_status") == "qualified"
            and alignment is None
            and capture.continuation.get("previous_capture_id")
        ):
            chain_error = chain_error or "scene_relocalization_unverified"
        groups[key].append(
            (capture, root, samples, target, digest, chain_error, evidence)
        )
    reports = []
    for key, items in groups.items():
        anchor, _, _, target, _, _, _ = items[0]
        coverage = _coverage(
            [sample for _, _, samples, _, _, _, _ in items for sample in samples]
        )
        reports.append(
            {
                "group_id": sha256(canonical_json(key)).hexdigest(),
                "alignment": "scene_relocalized"
                if any(item[-1] is not None for item in items)
                else key[0],
                "anchor_capture_id": anchor.id,
                "target_map": target.model_dump(mode="json")
                if target is not None
                else None,
                "captures": [
                    {
                        "capture_id": capture.id,
                        "session_id": capture.view.session_id,
                        "manifest_sha256": capture.view.manifest_sha256,
                        "root_capture_id": root,
                        "tracking_epoch": capture.view.manifest.tracking_epoch,
                        "registration_sha256": digest,
                        "scene_alignment": evidence,
                        "reason": error or capture.evidence.reason,
                    }
                    for capture, root, _, _, digest, error, evidence in items
                ],
                "coverage": coverage,
                "geometry_qualification": "unverified",
                "resume_status": "relocalize_required"
                if coverage and not coverage["target_complete"]
                else "goal_reached"
                if coverage
                else "coverage_unknown",
            }
        )
    return {
        "schema_version": 1,
        "operation_id": operation_id,
        "quality": "approximate_unsynchronized",
        "groups": reports,
    }
