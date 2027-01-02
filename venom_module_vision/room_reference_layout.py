"""Read local, estimated room layouts for display using exact source revisions."""

import json
import logging
from datetime import datetime
from pathlib import Path
from sqlite3 import Error as SqliteError
from typing import Annotated, Literal

import numpy as np
from pydantic import Field, model_validator

from .map_catalog import MapRef
from .robot_room_model import read_robot_model
from .room_map_bindings import RoomRef
from .scan_bundle import CaptureId
from .scan_sessions import ScanStore
from .sources import Contract, Id
from .spatial_map import Digest, Identifier, Point2

logger = logging.getLogger(__name__)
PathPoints = Annotated[list[Point2], Field(min_length=2, max_length=2048)]
Polygon = Annotated[list[Point2], Field(min_length=3, max_length=2048)]


class Furniture(Contract):
    id: Identifier
    points: Polygon


class RiderReference(Contract):
    position: Point2
    heading_point: Point2
    cabinet_projection: Point2
    distance_m: float = Field(gt=0, le=20)


class CameraVerification(Contract):
    captured_at: datetime
    rider_wheel_midpoint: Point2
    rider_stripe_heading_point: Point2
    rider_reference_gap_m: float = Field(ge=0, le=20)
    rider_pixel_pick_sensitivity_m: float = Field(ge=0, le=20)
    floor_check_error_m: float = Field(ge=0, le=20)
    xiaomi_holdout_matched: int = Field(ge=0)
    xiaomi_holdout_total: int = Field(gt=0)
    rider_camera_status: Literal["reference_scene_matched"]
    loona_status: Literal["not_observed"]


class LayoutFit(Contract):
    plane_holdout_rmse_m: float = Field(ge=0, le=20)
    lateral_estimate_difference_m: float = Field(ge=0, le=20)
    h40_bbox_rmse_m: float = Field(ge=0, le=20)
    h40_room_iou: float = Field(ge=0, le=1)


class ReferenceLayout(Contract):
    schema_version: Literal[1]
    room: RoomRef
    quest: MapRef
    h40: MapRef
    profile_id: Identifier
    profile_revision: int = Field(ge=1)
    profile_sha256: Digest
    status: Literal["estimated"]
    floor: Polygon
    furniture: list[Furniture] = Field(max_length=128)
    h40_contours: list[Polygon] = Field(max_length=256)
    rug_visible_area: Polygon
    rug_edges: list[PathPoints] = Field(max_length=64)
    rug_pattern: list[PathPoints] = Field(max_length=64)
    calibration_outline: Polygon
    cabinet_front: Annotated[list[Point2], Field(min_length=2, max_length=2)]
    rider: RiderReference
    fit: LayoutFit
    camera_verification: CameraVerification | None = None


Vector3 = Annotated[list[float], Field(min_length=3, max_length=3)]


class QuestSupplementTransform(Contract):
    rotation: Annotated[list[Vector3], Field(min_length=3, max_length=3)]
    translation_m: Vector3

    @model_validator(mode="after")
    def rigid(self):
        matrix = np.asarray(self.rotation)
        if not np.allclose(matrix.T @ matrix, np.eye(3), atol=1e-6) or not np.isclose(
            np.linalg.det(matrix), 1, atol=1e-6
        ):
            raise ValueError("nonrigid_reference_transform")
        if not np.allclose(matrix[1], [0, 1, 0], atol=1e-6):
            raise ValueError("reference_gravity_mismatch")
        return self


class QuestCaptureReference(Contract):
    capture_id: CaptureId
    manifest_sha256: Digest
    map: MapRef
    scene_sha256: Digest


class QuestSupplementFit(Contract):
    floor_rmse_m: float = Field(ge=0, le=20)
    floor_max_m: float = Field(ge=0, le=20)
    orthogonal_floor_rmse_m: float = Field(ge=0, le=20)
    door_check_max_m: float = Field(ge=0, le=20)
    window_check_max_m: float = Field(ge=0, le=20)
    ceiling_check_max_m: float = Field(ge=0, le=20)
    continuation_rmse_m: float = Field(ge=0, le=20)
    continuation_max_m: float = Field(ge=0, le=20)
    continuation_polygon_count: int = Field(ge=5, le=48)


class SceneTextureReference(Contract):
    area_fraction: float = Field(ge=0, le=1)
    textured_area_m2: float = Field(ge=0)
    total_area_m2: float = Field(gt=0)
    depth_supported_triangles: int | None = Field(default=None, ge=0)
    depth_supported_area_m2: float | None = Field(default=None, ge=0)
    scene_visibility_only_triangles: int | None = Field(default=None, ge=0)
    scene_visibility_only_area_m2: float | None = Field(default=None, ge=0)


class QuestGroupModel(Contract):
    group_id: Digest
    result_id: Digest
    group_sha256: Digest
    map_ref: MapRef
    glb_sha256: Digest
    colored_vertices: int = Field(gt=0)
    texture: SceneTextureReference | None = None


class QuestSupplement(Contract):
    schema_version: Literal[1]
    room: RoomRef
    target: MapRef
    operation_id: Id
    root: QuestCaptureReference
    latest: QuestCaptureReference
    status: Literal["estimated"]
    transform: QuestSupplementTransform
    fit: QuestSupplementFit
    floor: Polygon
    furniture: list[Furniture] = Field(max_length=128)
    group_model: QuestGroupModel | None = None


def _read_bounded(path: Path) -> bytes:
    with path.open("rb") as stream:
        data = stream.read(512 * 1024 + 1)
    if len(data) > 512 * 1024:
        raise ValueError("reference_layout_too_large")
    return data


def _matches_capture(store: ScanStore, ref: QuestCaptureReference, sessions: set[str]):
    receipt = store.read_bundle(ref.capture_id)
    scene = next(item for item in receipt.artifacts if item.modality == "scene")
    return (
        receipt.session_id in sessions
        and receipt.manifest_sha256 == ref.manifest_sha256
        and receipt.map == ref.map
        and scene.verified
        and scene.sha256 == ref.scene_sha256
    )


def _matches_group_model(state: Path, supplement: QuestSupplement):
    group = supplement.group_model
    if group is None:
        return False
    folder = (
        state
        / "capture-reconstructions"
        / "operations"
        / supplement.operation_id
        / group.group_id
        / group.result_id
    )
    summary = json.loads(_read_bounded(folder / "summary.json"))
    texture = summary.get("scene", {}).get("texture", {})
    glb = next(
        (item for item in summary.get("artifacts", []) if item.get("kind") == "glb"),
        None,
    )
    return (
        summary.get("operation_id") == supplement.operation_id
        and summary.get("group_id") == group.group_id
        and summary.get("result_id") == group.result_id
        and summary.get("group_sha256") == group.group_sha256
        and summary.get("anchor_capture_id") == supplement.root.capture_id
        and summary.get("frame", {}).get("id")
        == supplement.root.capture_id.replace("capture-", "local-", 1)
        and any(
            item.get("capture_id") == supplement.latest.capture_id
            for item in summary.get("accepted_captures", [])
        )
        and summary.get("map_ref") == group.map_ref.model_dump(mode="json")
        and summary.get("counts", {}).get("colored_vertices") == group.colored_vertices
        and (
            group.texture is None
            or all(
                texture.get(key) == value
                for key, value in group.texture.model_dump(exclude_none=True).items()
            )
        )
        and glb is not None
        and glb.get("sha256") == group.glb_sha256
        and (folder / "glb").stat().st_size == glb.get("size_bytes")
    )


def read_quest_supplement(path: Path, layout: ReferenceLayout):
    """Keep the old layout visible if supplemental receipts become unavailable."""
    try:
        supplement = QuestSupplement.model_validate_json(_read_bounded(path))
        if supplement.room != layout.room or supplement.target != layout.quest:
            return None
        store = ScanStore(path.parent / "scan-sessions.sqlite3")
        operation = store.get(supplement.operation_id)
        if (
            operation.parent_session_id
            or (operation.building_id, operation.level_id, operation.room_id)
            != layout.room.key()
        ):
            return None
        sessions = {attempt.session_id for attempt in operation.attempts}
        if not all(
            _matches_capture(store, ref, sessions)
            for ref in (supplement.root, supplement.latest)
        ):
            return None
    except FileNotFoundError:
        return None
    except (OSError, ValueError, SqliteError):
        logger.warning("Invalid local Quest supplemental reference layout")
        return None
    try:
        if not _matches_group_model(path.parent, supplement):
            supplement = supplement.model_copy(update={"group_model": None})
    except (OSError, ValueError, TypeError, AttributeError):
        supplement = supplement.model_copy(update={"group_model": None})
    return supplement.model_dump(mode="json")


def read_reference_layout(path: Path, room: RoomRef, sources: list, profiles: list):
    """Hide a layout if its room, map digests, or calibration revision changed."""
    try:
        layout = ReferenceLayout.model_validate_json(_read_bounded(path))
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        logger.warning("Invalid local room reference layout")
        return None
    if layout.room != room:
        return None
    refs = [
        source["reference"]
        for source in sources
        if source["summary"]["status"] != "invalid"
    ]
    if any(
        ref.model_dump(mode="json") not in refs for ref in (layout.quest, layout.h40)
    ):
        return None
    profile = next((p for p in profiles if p["id"] == layout.profile_id), None)
    if not profile or (
        profile["revision"] != layout.profile_revision
        or profile["sha256"] != layout.profile_sha256
        or profile["status"] != "validated"
        or profile["scope_status"] != "scoped"
    ):
        return None
    if any(
        p["scope_status"] == "scoped"
        and p["template_id"] == profile["template_id"]
        and p["revision"] > profile["revision"]
        for p in profiles
    ):
        return None
    payload = layout.model_dump(mode="json")
    supplement = read_quest_supplement(
        path.with_name("room-quest-supplement.json"), layout
    )
    if supplement is not None:
        payload["quest_supplement"] = supplement
        if supplement.get("group_model"):
            try:
                robot_model = read_robot_model(path.parent, supplement["group_model"])
            except (OSError, ValueError, TypeError, KeyError):
                logger.warning("Invalid local robot room model")
            else:
                if robot_model is not None:
                    payload["robot_model"] = robot_model
    return payload
