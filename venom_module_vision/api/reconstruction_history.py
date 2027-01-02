"""Read-only catalogue of exact saved reconstructions and their input sessions."""

import re
from pathlib import Path

from fastapi import HTTPException

from ..scan_sessions import ScanSession, ScanStore

_DIGEST = re.compile(r"[a-f0-9]{64}")
_CAPTURE = re.compile(r"capture-[a-f0-9]{32}")
_ARTIFACTS = {"map", "report", "ply", "glb", "scene_glb", "depth_glb"}


def _room(session: ScanSession) -> tuple[str | None, ...]:
    return session.building_id, session.level_id, session.room_id


def _directories(folder: Path, pattern: re.Pattern) -> list[Path]:
    if not folder.is_dir() or folder.is_symlink():
        return []
    return [
        path
        for path in folder.iterdir()
        if pattern.fullmatch(path.name) and not path.is_symlink() and path.is_dir()
    ]


def _session_record(session: ScanSession) -> dict:
    record = session.model_dump(mode="json", exclude={"attempts", "sources"})
    record["sources"] = [
        source.model_dump(
            mode="json",
            include={
                "source",
                "status",
                "capture_status",
                "error",
                "map",
                "input_map",
                "layer_count",
                "point_count",
                "sample_count",
                "contribution",
            },
        )
        for source in session.sources
    ]
    return record


def _attempt_record(attempt) -> dict:
    record = attempt.model_dump(mode="json", exclude={"coverage", "statuses"})
    record["trajectory_samples"] = (attempt.coverage or {}).get("trajectory_samples")
    return record


def _result_record(path, summary, operation_id, session, saved_ms):
    """Return public identifiers/metadata only. Artifact hashes are verified on download."""
    artifacts = []
    entries = summary.get("artifacts", [])
    if not isinstance(entries, list):
        raise ValueError("invalid_artifact_list")
    for item in entries:
        if not isinstance(item, dict):
            raise ValueError("invalid_artifact_record")
        kind = item.get("kind")
        size = item.get("size_bytes")
        digest = item.get("sha256")
        if (
            kind not in _ARTIFACTS
            or not isinstance(digest, str)
            or not _DIGEST.fullmatch(digest)
            or type(size) is not int
            or size < 0
        ):
            continue
        artifact = path / kind
        available = (
            not artifact.is_symlink()
            and artifact.is_file()
            and artifact.stat().st_size == size
        )
        artifacts.append(
            {"kind": kind, "sha256": digest, "size_bytes": size, "available": available}
        )
    texture = (
        summary.get("scene", {}).get("texture")
        if isinstance(summary.get("scene"), dict)
        else None
    )
    result = {
        "result_id": path.name,
        "operation_id": operation_id,
        "session_id": session.session_id,
        "room": {
            "building_id": session.building_id,
            "level_id": session.level_id,
            "room_id": session.room_id,
        },
        "saved_ms": saved_ms,
        "status": summary.get("status"),
        "algorithm": summary.get("algorithm"),
        "map_ref": summary.get("map_ref"),
        "scene_map_ref": summary.get("scene_map_ref"),
        "counts": summary.get("counts"),
        "observations": summary.get("observations"),
        "qualification": summary.get("qualification"),
        "texture": texture,
        "artifacts": artifacts,
        "accepted_captures": [],
        "rejected_captures": [],
    }
    if "group_id" in summary:
        result.update(
            group_id=summary["group_id"], group_sha256=summary.get("group_sha256")
        )
        for key in ("accepted_captures", "rejected_captures"):
            entries = summary.get(key, [])
            if not isinstance(entries, list):
                raise ValueError("invalid_capture_list")
            result[key] = [
                {
                    field: item[field]
                    for field in (
                        "capture_id",
                        "manifest_sha256",
                        "contribution",
                        "reason",
                        "sensor_limitation",
                        "counts",
                        "observations",
                    )
                    if field in item
                }
                for item in entries
                if isinstance(item, dict)
            ]
    else:
        result.update(
            capture_id=summary["capture_id"],
            capture_sha256=summary.get("capture_sha256"),
        )
    return result


def _matches_active(record, active):
    if active is None:
        return False
    map_ref = record.get("map_ref")
    return (
        isinstance(map_ref, dict)
        and record.get("result_id") == active["result_id"]
        and record.get("operation_id") == active["operation_id"]
        and record.get("group_id") == active["group_id"]
        and map_ref == active["map_ref"]
        and record["room"] == active["room"]
    )


def read_history(
    root: Path,
    store: ScanStore,
    read_summary,
    room: tuple[str, str, str] | None,
    *,
    limit: int,
    offset: int,
    sort: str = "newest",
    status: str | None = None,
    usage: str | None = None,
    active: dict | None = None,
    result_id: str | None = None,
    operation_id: str | None = None,
) -> dict:
    """Discover saved results using session ownership; never recompute a current group.

    Directory timestamps describe persistence, not sensor acquisition. A missing
    or damaged result is counted explicitly and the other results remain usable.
    """
    sessions = [
        session for session in store.list() if room is None or _room(session) == room
    ]
    owners = {session.session_id: session for session in sessions}
    attempts = []
    candidates = []
    operation_captures = {}
    requested_operation = operation_id
    for operation in sessions:
        if (
            operation.parent_session_id
            or operation.scan_profile != "quest_comprehensive"
        ):
            continue
        operation_id = operation.session_id
        scoped = [
            attempt
            for attempt in store.attempts(operation_id)
            if attempt.session_id in owners
            and _room(owners[attempt.session_id]) == _room(operation)
        ]
        attempts.extend(_attempt_record(attempt) for attempt in scoped)
        operation_captures[operation_id] = {
            attempt.capture_id: attempt.manifest_sha256
            for attempt in scoped
            if attempt.capture_id and attempt.transfer_status == "committed"
        }
        for group in _directories(root / "operations" / operation_id, _DIGEST):
            for path in _directories(group, _DIGEST):
                candidates.append(
                    (
                        path.stat().st_mtime_ns // 1_000_000,
                        path,
                        operation_id,
                        operation,
                        None,
                    )
                )
        for attempt in scoped:
            if (
                attempt.transfer_status != "committed"
                or not attempt.capture_id
                or not _CAPTURE.fullmatch(attempt.capture_id)
            ):
                continue
            for path in _directories(root / attempt.capture_id, _DIGEST):
                candidates.append(
                    (
                        path.stat().st_mtime_ns // 1_000_000,
                        path,
                        operation_id,
                        owners[attempt.session_id],
                        attempt.manifest_sha256,
                    )
                )
    candidates.sort(
        key=lambda item: (item[0], item[1].name, item[2], item[1].parent.name),
        reverse=sort == "newest",
    )
    if result_id is not None:
        offset = 0
    results = []
    total = 0
    damaged = 0
    statuses = set()
    active_result = None
    for saved_ms, path, operation_id, session, capture_digest in candidates:
        try:
            summary = read_summary(path)
            if not isinstance(summary, dict) or not isinstance(
                summary.get("status"), str
            ):
                raise ValueError("invalid_summary")
            # Exact ownership is resolved using the stored operation/session, not a
            # room label in a summary. Reject cross-room or changed provenance.
            if capture_digest is not None:
                if (
                    "group_id" in summary
                    or summary.get("capture_sha256") != capture_digest
                ):
                    raise ValueError("capture_provenance")
            else:
                if "group_id" not in summary:
                    raise ValueError("group_provenance")
                captures = operation_captures[operation_id]
                accepted = summary.get("accepted_captures")
                if not isinstance(accepted, list):
                    raise ValueError("group_provenance")
                for item in accepted:
                    if (
                        not isinstance(item, dict)
                        or not isinstance(item.get("capture_id"), str)
                        or not isinstance(item.get("manifest_sha256"), str)
                        or not _DIGEST.fullmatch(item["manifest_sha256"])
                        or captures.get(item["capture_id"]) != item["manifest_sha256"]
                    ):
                        raise ValueError("group_provenance")
            record = _result_record(path, summary, operation_id, session, saved_ms)
            statuses.add(record["status"])
            is_active = _matches_active(record, active)
            if is_active:
                active_result = record
            if (
                (
                    requested_operation is not None
                    and operation_id != requested_operation
                )
                or (result_id is not None and path.name != result_id)
                or (status is not None and record["status"] != status)
                or (usage == "active" and not is_active)
                or (usage == "archive" and is_active)
            ):
                continue
            if offset <= total < offset + limit:
                results.append(record)
            total += 1
        except (HTTPException, OSError, KeyError, TypeError, ValueError):
            damaged += 1
    return {
        "schema_version": 1,
        "sessions": [_session_record(session) for session in sessions],
        "attempts": attempts,
        "results": results,
        "offset": offset,
        "limit": limit,
        "total": total,
        "damaged": damaged,
        "statuses": sorted(statuses),
        "active_result": active_result,
    }
