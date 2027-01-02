"""Independent, exact-revision visual selection for an estimated room model."""

import json
from hashlib import sha256
from pathlib import Path
from sqlite3 import Error as SqliteError
from typing import Literal

from .map_catalog import MapRef, _write
from .room_map_bindings import RoomRef
from .room_reference_layout import (
    QuestGroupModel,
    QuestSupplement,
    SceneTextureReference,
    _read_bounded,
)
from .scan_bundle import CaptureId
from .scan_sessions import ScanStore
from .sources import Contract, Id
from .spatial_map import Digest, canonical_json


class VisualSelection(Contract):
    operation_id: Id
    group_id: Digest
    result_id: Digest
    group_sha256: Digest
    map_ref: MapRef
    glb_sha256: Digest


class VisualSelectionChange(Contract):
    selection: VisualSelection | None


class SavedVisualSelection(Contract):
    schema_version: Literal[1] = 1
    room: RoomRef
    selection: VisualSelection | None
    summary_sha256: Digest | None


class VisualVariantError(ValueError):
    """Stable compatibility or storage failure."""


_MAX_ARTIFACT_BYTES = 256 * 1024 * 1024
_ARTIFACTS = {"map", "report", "ply", "glb", "scene_glb", "depth_glb"}


class AcceptedCapture(Contract):
    capture_id: CaptureId
    manifest_sha256: Digest
    contribution: str


def _selection_path(state: Path, room: RoomRef) -> Path:
    key = sha256(canonical_json(room.model_dump(mode="json"))).hexdigest()
    return state / "room-visual-variants" / (key + ".json")


def _result_folder(
    state: Path, operation_id: str, group: QuestGroupModel | VisualSelection
):
    root = state / "capture-reconstructions"
    parts = ("operations", operation_id, group.group_id, group.result_id)
    folder = root
    for part in parts:
        folder /= part
        if folder.is_symlink():
            raise VisualVariantError("visual_variant_incompatible")
    if root.is_symlink():
        raise VisualVariantError("visual_variant_incompatible")
    return folder


def _summary(folder: Path) -> tuple[dict, str]:
    path = folder / "summary.json"
    if path.is_symlink():
        raise VisualVariantError("visual_variant_incompatible")
    data = _read_bounded(path)
    return json.loads(data), sha256(data).hexdigest()


def _accepted(summary: dict) -> dict[str, AcceptedCapture]:
    rows = summary["accepted_captures"]
    result = {}
    for row in rows:
        item = AcceptedCapture.model_validate(
            {key: row[key] for key in AcceptedCapture.model_fields}
        )
        if item.capture_id in result:
            raise VisualVariantError("visual_variant_incompatible")
        result[item.capture_id] = item
    if not result or summary["captures"]["accepted"] != len(result):
        raise VisualVariantError("visual_variant_incompatible")
    return result


def _same_reference(summary: dict, supplement: QuestSupplement, group):
    room = supplement.room
    if (
        summary["operation_id"] != supplement.operation_id
        or summary["group_id"] != group.group_id
        or summary["result_id"] != group.result_id
        or summary["group_sha256"] != group.group_sha256
        or summary["map_ref"] != group.map_ref.model_dump(mode="json")
        or summary["scene_map_ref"] != supplement.root.map.model_dump(mode="json")
        or summary["anchor_capture_id"] != supplement.root.capture_id
        or summary["frame"]["id"]
        != supplement.root.capture_id.replace("capture-", "local-", 1)
        or summary["room"]
        != {"building": room.building_id, "level": room.level_id, "room": room.room_id}
        or summary.get("status") != "pending"
        or summary.get("glb_content") != "native_scene_texture"
    ):
        raise VisualVariantError("visual_variant_incompatible")


def _verify_receipts(store: ScanStore, supplement: QuestSupplement, captures):
    operation = store.get(supplement.operation_id)
    if (
        operation.parent_session_id is not None
        or operation.scan_profile != "quest_comprehensive"
        or (operation.building_id, operation.level_id, operation.room_id)
        != supplement.room.key()
    ):
        raise VisualVariantError("visual_variant_incompatible")
    attempts = {row.capture_id: row for row in operation.attempts if row.capture_id}
    owners = {item.session_id: item for item in store.list()}
    for capture_id, item in captures.items():
        attempt = attempts.get(capture_id)
        if (
            attempt is None
            or attempt.manifest_sha256 != item.manifest_sha256
            or attempt.transfer_status != "committed"
        ):
            raise VisualVariantError("visual_variant_incompatible")
        owner = owners[attempt.session_id]
        receipt = store.read_bundle(capture_id)
        if (
            (owner.parent_session_id or owner.session_id) != supplement.operation_id
            or (owner.building_id, owner.level_id, owner.room_id)
            != supplement.room.key()
            or receipt.session_id != owner.session_id
            or receipt.manifest_sha256 != item.manifest_sha256
            or receipt.status != "committed"
            or not all(artifact.verified for artifact in receipt.artifacts)
        ):
            raise VisualVariantError("visual_variant_incompatible")
    for ref in (supplement.root, supplement.latest):
        if (
            ref.capture_id not in captures
            or captures[ref.capture_id].manifest_sha256 != ref.manifest_sha256
        ):
            raise VisualVariantError("visual_variant_incompatible")


def _verify_artifacts(folder: Path, summary: dict, selection: VisualSelection):
    found = {}
    total = 0
    for item in summary["artifacts"]:
        kind, size, digest = item["kind"], item["size_bytes"], item["sha256"]
        if (
            kind not in _ARTIFACTS
            or kind in found
            or type(size) is not int
            or size <= 0
        ):
            raise VisualVariantError("visual_variant_incompatible")
        total += size
        path = folder / kind
        if (
            total > _MAX_ARTIFACT_BYTES
            or path.is_symlink()
            or not path.is_file()
            or path.stat().st_size != size
        ):
            raise VisualVariantError("visual_variant_incompatible")
        hashed = sha256()
        remaining = size
        with path.open("rb") as stream:
            while remaining:
                chunk = stream.read(min(1024 * 1024, remaining))
                if not chunk:
                    raise VisualVariantError("visual_variant_incompatible")
                hashed.update(chunk)
                remaining -= len(chunk)
            if stream.read(1):
                raise VisualVariantError("visual_variant_incompatible")
        if hashed.hexdigest() != digest:
            raise VisualVariantError("visual_variant_incompatible")
        found[kind] = digest
    if (
        found.get("map") != selection.map_ref.sha256
        or found.get("glb") != selection.glb_sha256
    ):
        raise VisualVariantError("visual_variant_incompatible")


def _validate_variant(
    state: Path, supplement: QuestSupplement, selection: VisualSelection
):
    base = supplement.group_model
    if (
        base is None
        or selection.operation_id != supplement.operation_id
        or selection.group_id != base.group_id
        or selection.group_sha256 != base.group_sha256
        or selection.map_ref != base.map_ref
    ):
        raise VisualVariantError("visual_variant_incompatible")
    base_summary, _ = _summary(_result_folder(state, selection.operation_id, base))
    folder = _result_folder(state, selection.operation_id, selection)
    summary, summary_digest = _summary(folder)
    _same_reference(base_summary, supplement, base)
    _same_reference(summary, supplement, selection)
    captures = _accepted(summary)
    if captures != _accepted(base_summary) or summary["frame"] != base_summary["frame"]:
        raise VisualVariantError("visual_variant_incompatible")
    _verify_receipts(ScanStore(state / "scan-sessions.sqlite3"), supplement, captures)
    _verify_artifacts(folder, summary, selection)
    texture = summary["scene"]["texture"]
    model = QuestGroupModel.model_validate(
        {
            **selection.model_dump(mode="json", exclude={"operation_id"}),
            "colored_vertices": summary["counts"]["colored_vertices"],
            "texture": {
                key: texture[key]
                for key in SceneTextureReference.model_fields
                if key in texture
            },
        }
    )
    if model.texture is None or model.texture.area_fraction <= 0:
        raise VisualVariantError("visual_variant_incompatible")
    return model, summary_digest


def _response(status: str, selection=None, model=None):
    return {
        "schema_version": 1,
        "status": status,
        "selection": selection,
        "model": model,
    }


_INVALID_EVIDENCE = (
    OSError,
    ValueError,
    TypeError,
    KeyError,
    AttributeError,
    SqliteError,
)


def read_visual_variant(state: Path, room: RoomRef, supplement: QuestSupplement | None):
    path = _selection_path(state, room)
    try:
        saved = SavedVisualSelection.model_validate_json(_read_bounded(path))
    except FileNotFoundError:
        return _response("baseline")
    except _INVALID_EVIDENCE:
        return _response("unavailable")
    if saved.room != room:
        return _response("unavailable")
    if saved.selection is None:
        return _response("baseline")
    try:
        if supplement is None or supplement.room != room:
            raise VisualVariantError("visual_variant_incompatible")
        model, summary_digest = _validate_variant(state, supplement, saved.selection)
        if summary_digest != saved.summary_sha256:
            raise VisualVariantError("visual_variant_incompatible")
    except _INVALID_EVIDENCE:
        return _response("unavailable", saved.selection)
    return _response("selected", saved.selection, model)


def save_visual_variant(
    state: Path,
    room: RoomRef,
    supplement: QuestSupplement | None,
    change: VisualSelectionChange,
):
    selection = change.selection
    if selection is None:
        model = None
        summary_digest = None
    else:
        try:
            if supplement is None or supplement.room != room:
                raise VisualVariantError("visual_variant_incompatible")
            model, summary_digest = _validate_variant(state, supplement, selection)
        except _INVALID_EVIDENCE as exc:
            raise VisualVariantError("visual_variant_incompatible") from exc
    saved = SavedVisualSelection(
        room=room, selection=selection, summary_sha256=summary_digest
    )
    _write(
        _selection_path(state, room),
        saved.model_dump_json().encode("utf-8"),
        replace=True,
    )
    return _response("selected" if selection else "baseline", selection, model)
