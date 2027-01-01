"""Export an immutable local map revision and optional geometry-study observation."""

import argparse
import sys
from contextlib import ExitStack
from hashlib import sha256
from math import sqrt
from pathlib import Path
from typing import Literal

from .geometry import calibration_bytes
from .map_catalog import MapCatalog, MapRef
from .sources import MAX_SKEW_MS, Calibration, Contract, Millis, Pose
from .spatial_map import Identifier, MapDocument, canonical_json
from .spatial_observation import Observation, ProjectionEvidence

Z_UP = ["right", "forward", "up"]
QUEST = ["right", "up", "back"]


class Sample(Contract):
    case_id: Identifier
    observation: Observation
    projection: ProjectionEvidence
    calibration: Calibration
    tracking: Literal["tracked", "lost", "unknown"]
    capture_clock_id: Identifier
    pose_clock_id: Identifier | None
    elapsed_ms: Millis


class ExportRequest(Contract):
    map: MapRef
    sample: Sample | None = None


def _rotate(point):
    x, y, z = point
    return [x, -z, y]


def z_up_map(source: MapDocument) -> MapDocument:
    frame = source.frame
    if (
        frame.unit != "m"
        or frame.handedness != "right"
        or frame.axes not in (Z_UP, QUEST)
        or source.status == "invalid"
        or any(
            layer.kind == "grid" or layer.status == "invalid" for layer in source.layers
        )
    ):
        raise ValueError("metric_spatial_geometry_required")
    if frame.axes == Z_UP:
        return source
    data = source.model_dump(mode="json")
    frame_id = "zup-" + sha256(frame.id.encode()).hexdigest()[:48]
    data["frame"].update(id=frame_id, axes=Z_UP)
    for layer in data["layers"]:
        layer.update(
            frame_id=frame_id,
            data_sha256=None,
            vertices=[_rotate(point) for point in layer["vertices"]],
        )
    return MapDocument.model_validate(data)


def _pose(pose: Pose, target: MapDocument, rotate: bool) -> Pose | None:
    if pose.position_m is None or pose.orientation is None:
        return None
    if not rotate:
        return pose
    x, y, z, w = pose.orientation
    # Left-compose optical->local with a proper +90 degree rotation about X.
    return Pose(
        frame=target.frame.id,
        position_m=_rotate(pose.position_m),
        orientation=[v / sqrt(2) for v in (x + w, y - z, z + y, w - x)],
    )


def _verify(sample: Sample, source: MapDocument) -> bytes:
    obs, ev = sample.observation, sample.projection
    calibration = calibration_bytes(sample.calibration, ev.width_px, ev.height_px)
    binding = (
        "map_id",
        "map_revision",
        "map_sha256",
        "calibration_id",
        "calibration_sha256",
        "session_id",
        "source_id",
        "origin",
        "pose_ms",
    )
    if (
        any(getattr(obs, k) != getattr(ev, k) for k in binding)
        or (obs.map_id, obs.map_revision, obs.map_sha256)
        != (source.map_id, source.revision, source.digest())
        or obs.frame_id != source.frame.id
        or ev.pose.frame != source.frame.id
        or sha256(calibration).hexdigest() != obs.calibration_sha256
        or sha256(canonical_json(ev.model_dump(mode="json"))).hexdigest()
        != obs.projection_evidence_sha256
    ):
        raise ValueError("observation_binding_mismatch")
    return calibration


def _tracked(sample: Sample, source: MapDocument) -> bool:
    obs, ev = sample.observation, sample.projection
    times = (obs.captured_ms, obs.pose_ms, obs.depth_ms)
    return (
        source.status == "validated"
        and sample.tracking == "tracked"
        and sample.capture_clock_id == sample.pose_clock_id
        and ev.status == "validated"
        and ev.convention == "optical_to_local_xyzw"
        and ev.depth_kind == "sensor"
        and obs.depth_sha256 == ev.depth_sha256
        and obs.depth_ms is not None
        and ev.valid_from_ms <= min(times) <= max(times) <= ev.valid_until_ms
        and max(times) - min(times) <= MAX_SKEW_MS
    )


def _prediction(sample: Sample, source: MapDocument, target: MapDocument):
    obs = sample.observation
    rotate = source.frame.axes == QUEST
    pose = (
        _pose(sample.projection.pose, target, rotate)
        if _tracked(sample, source)
        else None
    )
    region = obs.region if pose and obs.status == "qualified" else None
    point = region.median_m if region else None
    row = obs.model_dump(
        mode="json",
        include={
            "source_id",
            "session_id",
            "calibration_id",
            "calibration_sha256",
            "origin",
            "map_revision",
            "pose_ms",
        },
    )
    row.update(
        version=1,
        case_id=sample.case_id,
        frame_id=target.frame.id,
        map_sha256=target.digest(),
        capture_ms=obs.captured_ms,
        capture_clock_id=sample.capture_clock_id,
        pose_clock_id=sample.pose_clock_id,
        status="qualified" if region else "unavailable",
        position_m=_rotate(point) if point and rotate else point,
        position_error_bound_m=region.position_error_bound_m if region else None,
        zone=None,
        relation=None,
        elapsed_ms=sample.elapsed_ms,
    )
    return row, pose


def export(request: ExportRequest, catalog: MapCatalog, output: Path) -> None:
    request = ExportRequest.model_validate_json(request.model_dump_json())
    ref = request.map
    record = catalog.get(ref.map_id, ref.revision)
    if record.sha256 != ref.sha256:
        raise ValueError("source_map_digest_mismatch")
    source = record.document
    target = z_up_map(source)
    artifacts = {"map.json": target.encoded()}
    provenance = {
        "source": ref.model_dump(mode="json"),
        "source_frame": source.frame.model_dump(mode="json"),
        "map_sha256": target.digest(),
        "frame_id": target.frame.id,
        "coordinates": "x,-z,y" if source.frame.axes == QUEST else "x,y,z",
        "unit": "m",
        "reference": "visible_region_coordinate_median",
    }
    if sample := request.sample:
        artifacts["calibration.json"] = _verify(sample, source)
        row, pose = _prediction(sample, source, target)
        artifacts["prediction.jsonl"] = canonical_json(row) + b"\n"
        provenance.update(
            observation_sha256=sample.observation.digest(),
            capture=sample.observation.capture.model_dump(mode="json")
            if sample.observation.capture
            else None,
            tracking=sample.tracking,
            pose=pose.model_dump(mode="json") if pose else None,
            projection=sample.projection.model_dump(mode="json"),
        )
    artifacts["provenance.json"] = canonical_json(provenance)
    with ExitStack() as rollback:
        output.mkdir(mode=0o700)
        rollback.callback(output.rmdir)
        for name, data in artifacts.items():
            path = output / name
            with path.open("xb") as stream:
                rollback.callback(path.unlink, missing_ok=True)
                stream.write(data)
        rollback.pop_all()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        with args.request.open("rb") as stream:
            data = stream.read(1024**2 + 1)
        if len(data) > 1024**2:
            raise ValueError("export_request_too_large")
        export(
            ExportRequest.model_validate_json(data),
            MapCatalog(args.catalog),
            args.output,
        )
    except (ValueError, OSError) as exc:
        print(type(exc).__name__, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
