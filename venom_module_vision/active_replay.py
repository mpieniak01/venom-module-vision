"""Replay a bounded acquisition journal of exact qualified Packet samples."""

import argparse
import json
import sys
from copy import deepcopy
from hashlib import sha256
from typing import BinaryIO

import numpy as np
from pydantic import Field, ValidationError, model_validator

from .geometry import MAX_LOCAL_COORDINATE_M
from .reconstruction import (
    MAX_RECORD_BYTES,
    Reconstruction,
    Sample,
    Setup,
    export_map,
    merge_voxels,
    project_mask,
    qualified_frame,
    result_digest,
    voxel_additions,
)
from .sources import Contract, Id
from .spatial_map import MapDocument

MAX_BATCH = 8
MAX_RECORDS = 512
MAX_JOURNAL_BYTES = 256 * 1024 * 1024


class ObjectROI(Contract):
    frame_id: Id
    frame_revision: Id
    minimum_m: list[float] = Field(min_length=3, max_length=3)
    maximum_m: list[float] = Field(min_length=3, max_length=3)

    @model_validator(mode="after")
    def check_bounds(self):
        for low, high in zip(self.minimum_m, self.maximum_m, strict=True):
            if not -MAX_LOCAL_COORDINATE_M <= low < high <= MAX_LOCAL_COORDINATE_M:
                raise ValueError("invalid_roi_bounds")
        return self

    def includes(self, point):
        return all(
            low <= value <= high
            for low, value, high in zip(
                self.minimum_m, point, self.maximum_m, strict=True
            )
        )


class ActiveReplay:
    """Ordered replay with immutable capture identity and a separate uncertain layer.

    The caller retains the original journal. This state stores checksums and
    receipts, bounded voxel centroids and accepted pose evidence.
    """

    def __init__(self, setup: Setup, roi: ObjectROI | None = None):
        if roi and (roi.frame_id, roi.frame_revision) != (
            setup.frame_id,
            setup.frame_revision,
        ):
            raise ValueError("roi_frame_mismatch")
        self.cloud = Reconstruction(setup)
        self.roi = roi
        self.uncertain: dict[tuple[int, int, int], tuple[np.ndarray, int]] = {}
        self.receipts: list[dict] = []
        self.identities: dict[tuple[str, str, int], dict] = {}
        self.received_bytes = 0

    def ingest_batch(self, records: list[bytes]) -> list[dict]:
        """Accept at most eight complete raw records; preserve their order."""
        if not 1 <= len(records) <= MAX_BATCH:
            raise ValueError("invalid_batch_size")
        if any(len(record) > MAX_RECORD_BYTES for record in records):
            raise ValueError("replay_record_too_large")
        size = sum(map(len, records))
        if self.received_bytes + size > MAX_JOURNAL_BYTES:
            raise ValueError("replay_journal_too_large")
        if len(self.receipts) + len(records) > MAX_RECORDS:
            raise ValueError("replay_record_capacity_exceeded")
        self.received_bytes += size
        results = []
        for record in records:
            receipt = self._ingest(record)
            self.receipts.append(receipt)
            results.append(deepcopy(receipt))
        return results

    def _ingest(self, record: bytes) -> dict:
        receipt = {
            "record_index": len(self.receipts),
            "record_sha256": sha256(record).hexdigest(),
            "status": "rejected",
        }
        try:
            sample = Sample.model_validate_json(record)
        except ValidationError:
            return {**receipt, "reason": "invalid_sample"}
        packet = sample.packet
        identity = packet.source_id, packet.session_id, packet.sequence
        receipt.update(
            source_id=packet.source_id,
            session_id=packet.session_id,
            sequence=packet.sequence,
            captured_ms=packet.captured_ms,
        )
        prior = self.identities.get(identity)
        if prior is not None:
            if prior["record_sha256"] != receipt["record_sha256"]:
                return {**receipt, "reason": "capture_identity_conflict"}
            return {
                **receipt,
                "status": "retry",
                "original_record_index": prior["record_index"],
                "original_status": prior["status"],
                "reason": prior.get("reason"),
            }

        try:
            details = self._integrate(sample)
        except ValueError as exc:
            receipt["reason"] = str(exc)
        else:
            receipt.update(status="accepted", **details)
        self.identities[identity] = receipt
        return receipt

    def _integrate(self, sample: Sample) -> dict:
        setup = self.cloud.setup
        if len(self.cloud.observations) >= setup.max_frames:
            raise ValueError("frame_capacity_exceeded")
        frame, mask = qualified_frame(sample, setup)
        pose = sample.evidence.pose
        static, valid_static = project_mask(
            frame, mask, pose, setup, selected_value=255
        )
        uncertain, valid_uncertain = project_mask(
            frame, mask, pose, setup, selected_value=0
        )
        additions = voxel_additions(uncertain, setup.voxel_m)
        if len(self.uncertain.keys() | additions.keys()) > setup.max_voxels:
            raise ValueError("uncertain_voxel_capacity_exceeded")
        # No uncertain points are merged unless the static update succeeds.
        self.cloud._add_projected(sample, static, valid_static)
        merge_voxels(self.uncertain, additions, setup.max_voxels)
        return {
            "static_valid": valid_static,
            "static_integrated": len(static),
            "uncertain_valid": valid_uncertain,
            "uncertain_integrated": len(uncertain),
        }

    def result(self) -> dict:
        static = self.cloud.result()
        uncertain = [
            {"index": list(key), "point_m": (total / count).tolist(), "samples": count}
            for key, (total, count) in sorted(self.uncertain.items())
        ]
        layers = {"static-depth": static["voxels"], "uncertain-depth": uncertain}
        roi = None
        if self.roi:
            roi = {
                **self.roi.model_dump(mode="json"),
                "observed_voxels": {
                    name: sum(self.roi.includes(item["point_m"]) for item in voxels)
                    for name, voxels in layers.items()
                },
                "unobserved_volume": "unknown",
            }
        result = {
            "schema_version": 1,
            "status": "pending",
            "reconstruction": static,
            "uncertain_voxels": uncertain,
            "uncertain_semantic": "sensor_depth_excluded_from_static_mask",
            "coverage": "observed_points_only",
            "roi": roi,
            "receipts": deepcopy(self.receipts),
        }
        result_digest(result)  # Apply the same bounded canonical result budget.
        return result

    def map_document(self, *, map_id: str, revision: str, created_ms: int):
        """Export the pending static map eligible for the existing M01 catalog."""
        document = export_map(
            self.cloud, map_id=map_id, revision=revision, created_ms=created_ms
        )
        document["metadata"] = {"active_replay_sha256": result_digest(self.result())}
        result = MapDocument.model_validate(document)
        result.encoded()
        return result


def _without_line_delimiter(line: bytes) -> bytes:
    # Preserve all sample bytes, including terminal whitespace on an
    # unterminated record. Only LF/CRLF journal framing is excluded.
    return line[:-1].removesuffix(b"\r") if line.endswith(b"\n") else line


def read_replay(stream: BinaryIO, roi: ObjectROI | None = None) -> ActiveReplay:
    # Allow a full-size record plus CRLF and one byte to detect overflow.
    header = _without_line_delimiter(stream.readline(MAX_RECORD_BYTES + 3))
    if not header or len(header) > MAX_RECORD_BYTES:
        raise ValueError("invalid_replay_setup")
    result = ActiveReplay(Setup.model_validate_json(header), roi)
    while line := stream.readline(MAX_RECORD_BYTES + 3):
        record = _without_line_delimiter(line)
        if len(record) > MAX_RECORD_BYTES:
            raise ValueError("replay_record_too_large")
        result.ingest_batch([record])
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roi-json", help="ObjectROI JSON")
    parser.add_argument("--map-id")
    parser.add_argument("--revision")
    parser.add_argument("--created-ms", type=int)
    args = parser.parse_args(argv)
    map_args = (args.map_id, args.revision, args.created_ms)
    if any(v is not None for v in map_args) and not all(
        v is not None for v in map_args
    ):
        parser.error("--map-id, --revision and --created-ms are required together")
    try:
        roi = ObjectROI.model_validate_json(args.roi_json) if args.roi_json else None
        replay = read_replay(sys.stdin.buffer, roi)
        if args.map_id is not None:
            output = replay.map_document(
                map_id=args.map_id, revision=args.revision, created_ms=args.created_ms
            ).model_dump(mode="json")
        else:
            output = replay.result()
    except ValueError:
        print("active_replay_failed", file=sys.stderr)
        return 2
    json.dump(output, sys.stdout, separators=(",", ":"), allow_nan=False)
    print()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
