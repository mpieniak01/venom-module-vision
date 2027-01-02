"""Bounded, replayable reconstruction from an immutable Quest capture archive.

Derived surfaces remain pending. A provider's calibrated view and timestamps
alone do not establish physical accuracy or registration to a room.
"""

import json
import re
import struct
from base64 import b64decode, b64encode
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from hashlib import sha256
from math import cos, radians, sin

import numpy as np
from pydantic import Field, model_validator

from .environment_depth import EnvironmentObservation, PCAGeometry
from .environment_metric import alignment_reasons, native_reasons, pose_reasons
from .frames import decode
from .geometry import MAX_LOCAL_COORDINATE_M, optical_to_local, project_depth_pixels
from .scene_projection import scene_zbuffer
from .scene_texture_atlas import build_texture_glb, texture_statistics
from .sources import Contract, Pose
from .spatial_map import MAX_MAP_BYTES, MapDocument, canonical_json, decode_map

MAX_OBSERVATIONS_BYTES = 8 * 1024 * 1024
MAX_OBSERVATIONS = 2048
MAX_LINE_BYTES = 64 * 1024
MAX_ARTIFACT_BYTES = 12 * 1024 * 1024
MAX_READ_BYTES = 256 * 1024 * 1024
MAX_TRIANGLES = 400000
MAX_SCENE_VERTICES = 100000
MAX_SCENE_TRIANGLES = 200000
MAX_TEXTURE_IMAGES_BYTES = 128 * 1024 * 1024


class BuildSettings(Contract):
    voxel_m: float = Field(default=0.05, ge=0.01, le=0.5)
    stride_px: int = Field(default=4, ge=2, le=32)
    max_frames: int = Field(default=64, ge=1, le=512)
    max_vertices: int = Field(default=100000, ge=1, le=100000)
    min_depth_m: float = Field(default=0.2, ge=0.05, le=10)
    max_depth_m: float = Field(default=6.0, ge=0.1, le=20)

    @model_validator(mode="after")
    def depth_range(self):
        if self.min_depth_m >= self.max_depth_m:
            raise ValueError("invalid_depth_range")
        return self


class GroupBuildSettings(BuildSettings):
    scene_visibility_fallback: bool = True
    max_frames: int = Field(default=512, ge=1, le=512)
    stride_px: int = Field(default=8, ge=2, le=32)


class Archive:
    """Resolve only exact artifact IDs of the committed, verified manifest."""

    def __init__(
        self,
        manifest,
        read: Callable[[str], bytes],
        manifest_sha256=None,
        *,
        room=None,
        scene_map_ref=None,
    ):
        self.manifest = (
            manifest.model_dump(mode="json")
            if hasattr(manifest, "model_dump")
            else manifest
        )
        if self.manifest.get("schema_version") != 2:
            raise ValueError("capture_schema_required")
        self.capture_id = self.manifest["capture_id"]
        self.canonical_digest = sha256(canonical_json(self.manifest)).hexdigest()
        self.digest = manifest_sha256 or self.canonical_digest
        self.room = room or {}
        self.scene_map_ref = scene_map_ref
        self.artifacts = {
            item["artifact_id"]: item for item in self.manifest["artifacts"]
        }
        if len(self.artifacts) != len(self.manifest["artifacts"]):
            raise ValueError("duplicate_capture_artifact")
        self.read = read
        self.read_bytes = 0
        self._scene_tracking_frame = None
        self._scene_document = None
        self._scene_checked = False

    def scene_tracking_frame(self):
        if not self._scene_checked:
            self._scene_checked = True
            frame = self.manifest.get("metadata", {}).get("tracking_frame_id")
            scenes = [a for a in self.artifacts.values() if a["modality"] == "scene"]
            if (
                frame
                and self.manifest.get("tracking_epoch") is not None
                and len(scenes) == 1
            ):
                scene = decode_map(
                    self.artifact(scenes[0]["artifact_id"], "scene", MAX_MAP_BYTES)
                )
                geometry = scene.frame.model_dump(mode="json")
                if (
                    geometry.get("id") == frame
                    and geometry.get("unit") == "m"
                    and geometry.get("handedness") == "right"
                    and geometry.get("axes") == ["right", "up", "back"]
                ):
                    self._scene_tracking_frame = frame
                    self._scene_document = scene
        return self._scene_tracking_frame

    def scene_document(self):
        self.scene_tracking_frame()
        return self._scene_document

    def artifact(self, ident, modality, limit=MAX_ARTIFACT_BYTES):
        item = self.artifacts.get(ident)
        if not item or item["modality"] != modality:
            raise ValueError("capture_artifact_reference_mismatch")
        if not 0 <= item["size_bytes"] <= limit:
            raise ValueError("capture_artifact_too_large")
        if self.read_bytes + item["size_bytes"] > MAX_READ_BYTES:
            raise ValueError("capture_read_capacity")
        self.read_bytes += item["size_bytes"]
        data = self.read(ident)
        if (
            len(data) != item["size_bytes"]
            or sha256(data).hexdigest() != item["sha256"]
        ):
            raise ValueError("capture_artifact_digest_mismatch")
        return data

    def records(self):
        artifacts = [
            a for a in self.artifacts.values() if a["modality"] == "observations"
        ]
        if not artifacts:
            return
        if len(artifacts) != 1:
            raise ValueError("ambiguous_observation_manifest")
        data = self.artifact(
            artifacts[0]["artifact_id"], "observations", MAX_OBSERVATIONS_BYTES
        )
        lines = data.splitlines()
        if len(lines) > MAX_OBSERVATIONS:
            raise ValueError("capture_observation_capacity")
        for line in lines:
            if not line or len(line) > MAX_LINE_BYTES:
                raise ValueError("invalid_capture_observation_line")
            value = json.loads(line)
            if not isinstance(value, dict) or value.get("schema_version") != 1:
                raise ValueError("invalid_capture_observation_schema")
            yield value

    def observation(self, value):
        """Hydrate one exact observation using its separately stored raw bytes."""
        epoch = self.manifest.get("tracking_epoch")
        frame_id = self.manifest.get("metadata", {}).get("tracking_frame_id")
        if epoch is not None and str(epoch) != value.get("tracking_epoch"):
            raise ValueError("capture_tracking_epoch_mismatch")
        if frame_id is not None and frame_id != value.get("tracking_frame_id"):
            raise ValueError("capture_tracking_frame_mismatch")
        records = {}
        for name, field in (("rgb", "jpeg_base64"), ("depth", "data_base64")):
            raw = value.get(name)
            if raw is None:
                continue
            if not isinstance(raw, dict) or field in raw:
                raise ValueError("invalid_capture_sensor_record")
            record = raw.copy()
            ident = record.pop("artifact_id", None)
            if record.get("valid"):
                payload = self.artifact(ident, name)
                if name == "rgb" and not payload.startswith(b"\xff\xd8"):
                    raise ValueError("invalid_capture_rgb_format")
                record[field] = b64encode(payload).decode("ascii")
            elif ident is not None:
                raise ValueError("invalid_sensor_artifact_reference")
            records[name] = record
        body = {
            "version": 1,
            "source_id": "quest",
            "scope": "operator",
            "session_id": self.capture_id,
            "sequence": value["sequence"],
            "tracking_epoch": value["tracking_epoch"],
            **records,
        }
        for key in ("pose", "geometry"):
            if value.get(key) is not None:
                body[key] = value[key]
        return EnvironmentObservation.model_validate_json(canonical_json(body))


@dataclass
class Surface:
    points: np.ndarray
    colors: np.ndarray
    color_valid: np.ndarray
    faces: np.ndarray
    valid_samples: int


def _native_surface(item, settings, mode):
    depth = item.depth

    raw = b64decode(depth.data_base64, validate=True)
    if len(raw) != depth.width * depth.height * 4:
        raise ValueError("depth_payload_size")
    stride = settings.stride_px
    grid = np.frombuffer(raw, dtype="<f4").reshape(depth.height, depth.width)[
        ::stride, ::stride
    ]
    valid = (
        np.isfinite(grid)
        & (grid >= settings.min_depth_m)
        & (grid <= settings.max_depth_m)
    )
    rows, cols = np.nonzero(valid)
    z = grid[rows, cols].astype(np.float64)
    points = project_depth_pixels(rows * stride, cols * stride, z, depth.calibration)
    colors = np.zeros((len(points), 3), dtype=np.uint8)
    color_valid = np.zeros(len(points), dtype=bool)
    if mode in (2, 4):
        points, colors, color_valid = _color_projection(item, points)
    if mode == 4:
        points = optical_to_local(
            points,
            Pose(
                frame=item.pose.frame_id,
                position_m=item.pose.position_m,
                orientation=item.pose.orientation_xyzw,
            ),
        )
    elif mode == 3:
        if _pca_pose_verified(item):
            _, colors, color_valid = _color_projection(item, points, independent=True)
        points = optical_to_local(points, _depth_pose(item.depth.geometry))
    if not np.isfinite(points).all() or np.any(np.abs(points) > MAX_LOCAL_COORDINATE_M):
        raise ValueError("local_coordinate_out_of_bounds")
    index = np.full(grid.shape, -1, dtype=np.int64)
    index[rows, cols] = np.arange(len(points))
    faces = _surface_faces(index, points, z, depth.calibration, settings)
    return Surface(points, colors, color_valid, faces, len(points))


def _color_projection(item, points, independent=False, scene_support=False):
    """Depth-to-RGB projection using full native-resolution depth visibility."""

    rgb, depth = item.rgb, item.depth
    lens = rgb.calibration
    if independent:
        rgb_pose = _depth_pose(rgb.geometry)
        depth_pose = _depth_pose(depth.geometry)
        axes = optical_to_local(np.eye(3), rgb_pose) - np.asarray(rgb_pose.position_m)

        def transform_points(values):
            world = optical_to_local(values, depth_pose)
            return (world - np.asarray(rgb_pose.position_m)) @ axes.T

    else:
        transform = item.geometry.depth_to_rgb
        pose = Pose(
            frame=rgb.frame_id,
            position_m=list(transform.translation_m),
            orientation=list(transform.orientation_xyzw),
        )

        def transform_points(values):
            return optical_to_local(values, pose)

    target = transform_points(points)
    image = decode(rgb.jpeg_base64, "rgb")
    if image.shape[:2] != (rgb.height, rgb.width):
        raise ValueError("rgb_size_mismatch")

    def indices(projected):
        z = projected[:, 2]
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            x = np.rint(lens.fx * projected[:, 0] / z + lens.cx)
            y = np.rint(lens.fy * projected[:, 1] / z + lens.cy)
        inside = (z > 0) & (x >= 0) & (y >= 0) & (x < rgb.width) & (y < rgb.height)
        return inside, y[inside].astype(np.int64) * rgb.width + x[inside].astype(
            np.int64
        )

    # Occlusion test cannot use only subsampled vertices: an unsampled closer
    # surface may occupy the same RGB pixel.
    native = np.frombuffer(b64decode(depth.data_base64), dtype="<f4").reshape(
        depth.height, depth.width
    )
    rows, cols = np.nonzero(np.isfinite(native) & (native > 0) & (native <= 65.534))
    dense = transform_points(
        project_depth_pixels(rows, cols, native[rows, cols], depth.calibration)
    )
    inside_dense, pixel_dense = indices(dense)
    buffer = np.full(rgb.width * rgb.height, np.inf)
    np.minimum.at(buffer, pixel_dense, dense[inside_dense, 2])
    inside, pixel = indices(target)
    # 1 mm tolerance covers native quantization; uncertain/occluded colors are omitted.
    if scene_support:
        # Scene vertices may be between native depth samples. Use the closest
        # nearby depth observation as an additional occlusion gate for RGB.
        import cv2

        buffer = cv2.erode(
            buffer.reshape(rgb.height, rgb.width),
            np.ones((7, 7), dtype=np.uint8),
        ).ravel()
        visible = np.isfinite(buffer[pixel]) & (
            np.abs(target[inside, 2] - buffer[pixel]) <= 0.10
        )
    else:
        visible = target[inside, 2] <= buffer[pixel] + 0.001
    observed = np.flatnonzero(inside)[visible]
    colors = np.zeros((len(points), 3), dtype=np.uint8)
    colors[observed] = image.reshape((-1, 3))[pixel[visible]]
    flags = np.zeros(len(points), dtype=bool)
    flags[observed] = True
    return target, colors, flags


def _surface_faces(index, points, z, lens, settings):
    # Respect holes and discontinuities in the source camera grid; never make
    # a triangle across missing depth samples or incompatible surfaces.
    top_left = index[:-1, :-1].ravel()
    top_right = index[:-1, 1:].ravel()
    bottom_left = index[1:, :-1].ravel()
    bottom_right = index[1:, 1:].ravel()
    candidates = np.concatenate(
        (
            np.column_stack((top_left, bottom_left, top_right)),
            np.column_stack((top_right, bottom_left, bottom_right)),
        )
    )
    candidates = candidates[np.all(candidates >= 0, axis=1)]
    triangles = points[candidates]
    edges = np.linalg.norm(triangles - np.roll(triangles, 1, axis=1), axis=2)
    depths = z[candidates]
    expected = depths.min(axis=1) * settings.stride_px / min(lens.fx, lens.fy)
    limit = np.maximum(2 * settings.voxel_m, 3 * expected)
    keep = (edges.max(axis=1) <= limit) & (
        np.ptp(depths, axis=1) <= 2 * settings.voxel_m
    )
    return candidates[keep]


class SurfaceCloud:
    """Fuse measured vertex locations/colors and camera-grid faces in voxels."""

    def __init__(self, settings):
        self.settings = settings
        self.voxels = {}
        self.faces = {}

    def add(self, surface):
        keys = np.floor(surface.points / self.settings.voxel_m).astype(np.int64)
        uniq, inverse, counts = np.unique(
            keys, axis=0, return_inverse=True, return_counts=True
        )
        indices = [tuple(key) for key in uniq.tolist()]
        if len(set(indices) | self.voxels.keys()) > self.settings.max_vertices:
            raise ValueError("voxel_capacity_exceeded")
        sums = np.zeros((len(uniq), 3))
        rgb = np.zeros_like(sums)
        color_counts = np.zeros(len(uniq), dtype=np.int64)
        np.add.at(sums, inverse, surface.points)
        np.add.at(
            rgb, inverse[surface.color_valid], surface.colors[surface.color_valid]
        )
        np.add.at(color_counts, inverse[surface.color_valid], 1)
        mapped = inverse[surface.faces]
        new_faces = {}
        for row in mapped.tolist():
            if len(set(row)) == 3:
                face = tuple(indices[i] for i in row)
                new_faces.setdefault(tuple(sorted(face)), face)
        if len(new_faces.keys() | self.faces.keys()) > MAX_TRIANGLES:
            raise ValueError("triangle_capacity_exceeded")
        for index, key in enumerate(indices):
            old = self.voxels.get(key)
            current = (sums[index], counts[index], rgb[index], color_counts[index])
            self.voxels[key] = (
                tuple(a + b for a, b in zip(old, current, strict=True))
                if old
                else current
            )
        for key, face in new_faces.items():
            self.faces.setdefault(key, face)

    def arrays(self):
        keys = sorted(self.voxels)
        lookup = {key: i for i, key in enumerate(keys)}
        vertices, colors, observed = [], [], []
        for key in keys:
            total, count, rgb, color_count = self.voxels[key]
            vertices.append(total / count)
            colors.append(
                np.rint(rgb / color_count) if color_count else [128, 128, 128]
            )
            observed.append(bool(color_count))
        faces = [
            [lookup[key] for key in self.faces[face]] for face in sorted(self.faces)
        ]
        return (
            np.asarray(vertices, dtype=np.float32).reshape(-1, 3),
            np.asarray(colors, dtype=np.uint8).reshape(-1, 3),
            observed,
            np.asarray(faces, dtype=np.uint32).reshape(-1, 3),
        )


def _depth_pose(geometry):
    return Pose(
        frame=geometry.tracking_frame_id,
        position_m=list(geometry.position_m),
        orientation=list(geometry.orientation_xyzw),
    )


def _native_tracking_verified(item, tracking_frame_id, archive_frame):
    depth = item.depth
    geom = depth.geometry
    if (
        not isinstance(tracking_frame_id, str)
        or not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", tracking_frame_id)
        or tracking_frame_id != archive_frame
        or geom.tracking_frame_id != tracking_frame_id
        or geom.sample_association != "sdk_texture_view_projection"
        or not geom.sample_timestamp
        or geom.sample_timestamp.kind != "sample"
        or geom.sample_timestamp.clock_domain != "unity_realtime"
        or not geom.sampling_step
        or geom.source_width != depth.width * geom.sampling_step
        or geom.source_height != depth.height * geom.sampling_step
    ):
        return False
    # Rebuild the projection from the optical pose and exact source texel grid.
    # Row two is the SDK clip-plane transform; it does not determine the rays.
    try:
        pose = _depth_pose(geom)
        origin = np.asarray(pose.position_m)
        right, down, forward = optical_to_local(np.eye(3), pose) - origin
        lens = depth.calibration
        step = geom.sampling_step
        cx = 2 * (lens.cx * step + 0.5) / geom.source_width - 1
        cy = 2 * ((depth.height - 1 - lens.cy) * step + 0.5) / geom.source_height - 1
        rows = np.stack(
            (
                2 * lens.fx / depth.width * right + cx * forward,
                -2 * lens.fy / depth.height * down + cy * forward,
                forward,
            )
        )
        expected = np.column_stack((rows, -(rows @ origin)))
        actual = np.asarray(geom.view_projection_row_major).reshape(4, 4)
        return bool(
            np.isfinite(actual).all()
            and np.allclose(actual[[0, 1, 3]], expected, rtol=1e-4, atol=1e-4)
        )
    except ValueError:
        return False


def _pca_pose_verified(item, expected_tracking_frame=None):
    rgb = item.rgb
    if (
        not rgb
        or not rgb.valid
        or not rgb.calibration
        or not isinstance(rgb.geometry, PCAGeometry)
    ):
        return False
    geom = rgb.geometry
    if expected_tracking_frame is None:
        if not item.depth or not item.depth.geometry:
            return False
        expected_tracking_frame = item.depth.geometry.tracking_frame_id
    if (
        geom.tracking_frame_id != expected_tracking_frame
        or rgb.calibration.frame_id != rgb.frame_id
        or rgb.timestamp != geom.pose_timestamp
        or rgb.timestamp.clock_domain != "meta_pca_timestamp_utc"
        or rgb.timestamp.kind != "sample"
    ):
        return False
    try:
        optical_to_local(np.eye(3), _depth_pose(geom))
        if abs(np.linalg.norm(geom.lens_orientation_xyzw) - 1) > 1e-3:
            return False
        resolution = np.array([rgb.width, rgb.height])
        sensor = np.array(geom.sensor_resolution)
        scale = resolution / sensor
        crop = sensor * scale / scale.max()
        origin = (sensor - crop) / 2
        focal = np.array(geom.sensor_focal_length) * resolution / crop
        principal = (
            np.array(geom.sensor_principal_point) - origin
        ) * resolution / crop - 0.5
        principal[1] = rgb.height - 1 - principal[1]
        lens = rgb.calibration
        return bool(
            np.all(focal > 0)
            and np.allclose(
                [*focal, *principal],
                [lens.fx, lens.fy, lens.cx, lens.cy],
                rtol=1e-4,
                atol=1e-3,
            )
        )
    except ValueError:
        return False


def _mode(item, tracking_frame_id, archive_frame):
    native = native_reasons(item, set())
    alignment = alignment_reasons(item, set())
    pose = pose_reasons(item, set())
    if not pose and (
        not isinstance(tracking_frame_id, str)
        or not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", tracking_frame_id)
        or item.pose.frame_id != tracking_frame_id
    ):
        pose = ["pose_capture_frame_unverified"]
    if not alignment and not pose:
        return 4, (item.tracking_epoch, item.pose.frame_id), []
    if not native and _native_tracking_verified(item, tracking_frame_id, archive_frame):
        limitations = ["depth_exposure_timestamp_unavailable"]
        if _pca_pose_verified(item):
            limitations.append("independent_rgb_pose_static_scene_required")
        else:
            limitations.extend(alignment + ["rgb_tracking_pose_unavailable"])
        return 3, (item.tracking_epoch, tracking_frame_id), limitations
    if not alignment:
        return 2, (item.tracking_epoch, item.rgb.frame_id), pose
    if not native:
        return 1, (item.tracking_epoch, item.depth.frame_id), alignment + pose
    return 0, None, list(dict.fromkeys(native + alignment + pose))


def _ply(points, colors, observed, faces):
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        "comment pending geometry; color_observed=0 means unknown color\n"
        f"element vertex {len(points)}\nproperty float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\nproperty uchar color_observed\n"
        f"element face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n"
    ).encode("ascii")
    vertices = np.empty(
        len(points),
        dtype=[("xyz", "<f4", (3,)), ("rgb", "u1", (3,)), ("observed", "u1")],
    )
    vertices["xyz"], vertices["rgb"], vertices["observed"] = points, colors, observed
    triangles = np.empty(len(faces), dtype=[("count", "u1"), ("face", "<i4", (3,))])
    triangles["count"], triangles["face"] = 3, faces
    return header + vertices.tobytes() + triangles.tobytes()


def _glb(points, colors, faces):
    """GLB with observed per-vertex color; no fabricated texture atlas."""
    chunks, views, accessors = [], [], []
    offset = 0

    def append(data, component, count, kind, **metadata):
        nonlocal offset
        raw = data.tobytes()
        views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(raw)})
        padded = raw + b"\x00" * (-len(raw) % 4)
        chunks.append(padded)
        offset += len(padded)
        accessors.append(
            {
                "bufferView": len(views) - 1,
                "componentType": component,
                "count": count,
                "type": kind,
                **metadata,
            }
        )
        return len(accessors) - 1

    position = append(
        points.astype("<f4"),
        5126,
        len(points),
        "VEC3",
        min=points.min(axis=0).tolist(),
        max=points.max(axis=0).tolist(),
    )
    # glTF vertex colors are linear and vertex elements must be four-byte aligned.
    srgb = colors / 255.0
    linear = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    rgba = np.column_stack(
        (
            np.rint(linear * 255).astype(np.uint8),
            np.full(len(points), 255, dtype=np.uint8),
        )
    )
    color = append(rgba, 5121, len(points), "VEC4", normalized=True)
    primitive = {
        "attributes": {"POSITION": position, "COLOR_0": color},
        "mode": 0,
        "material": 0,
    }
    if len(faces):
        primitive["mode"] = 4
        primitive["indices"] = append(faces.astype("<u4"), 5125, faces.size, "SCALAR")
    doc = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [primitive]}],
        "materials": [
            {
                "doubleSided": True,
                "pbrMetallicRoughness": {"metallicFactor": 0.0, "roughnessFactor": 1.0},
            }
        ],
        "buffers": [{"byteLength": offset}],
        "bufferViews": views,
        "accessors": accessors,
    }
    encoded = canonical_json(doc)
    encoded += b" " * (-len(encoded) % 4)
    binary = b"".join(chunks)
    return (
        b"glTF"
        + struct.pack("<II", 2, 28 + len(encoded) + len(binary))
        + struct.pack("<I4s", len(encoded), b"JSON")
        + encoded
        + struct.pack("<I4s", len(binary), b"BIN\x00")
        + binary
    )


def _capture_data(archive: Archive, settings: BuildSettings, on_surface=None):
    cloud = SurfaceCloud(settings)
    best, frame = 0, None
    accepted, rejected, seen, samples, depth_artifacts, reasons = (
        [],
        [],
        set(),
        set(),
        set(),
        set(),
    )
    for record in archive.records():
        sequence = record.get("sequence")
        try:
            if best >= 3 and len(accepted) >= settings.max_frames:
                raise ValueError("frame_capacity_exceeded")
            item = archive.observation(record)
            identity = item.tracking_epoch, item.sequence
            if identity in seen:
                raise ValueError("duplicate_observation")
            seen.add(identity)
            mode, basis, limitations = _mode(
                item,
                record.get("tracking_frame_id"),
                archive.scene_tracking_frame()
                if item.depth
                and item.depth.geometry
                and item.depth.geometry.sample_association
                else None,
            )
            if mode == 0:
                raise ValueError(limitations[0])
            stamp = (
                item.depth.geometry.sample_timestamp
                if mode == 3
                else item.depth.timestamp
            )
            sample_key = (item.tracking_epoch, stamp.clock_domain, stamp.ns)
            depth_id = record["depth"]["artifact_id"]
            if mode == 3:
                # Readback time can change for a repeated SDK image. Reject identical
                # depth bytes and view projection as well as duplicate artifact IDs.
                depth_id = (
                    archive.artifacts[depth_id]["sha256"],
                    item.depth.geometry.view_projection_row_major,
                )
            if mode >= 3 and (sample_key in samples or depth_id in depth_artifacts):
                raise ValueError("duplicate_depth_sample")
            if mode < best or (mode == best and (mode < 3 or basis != frame)):
                raise ValueError("independent_frame_not_fused")
            if mode == best and len(accepted) >= settings.max_frames:
                raise ValueError("frame_capacity_exceeded")
            surface = _native_surface(item, settings, mode)
            if not len(surface.points):
                raise ValueError("no_valid_depth_samples")
            target = SurfaceCloud(settings) if mode > best else cloud
            target.add(surface)
            if mode == 3 and on_surface is not None:
                try:
                    on_surface(item)
                except (ValueError, KeyError, TypeError):
                    reasons.add("scene_color_projection_unavailable")
            if mode >= 3:
                samples.add(sample_key)
                depth_artifacts.add(depth_id)
            if mode > best:
                rejected.extend(
                    {
                        "sequence": old["sequence"],
                        "reason": "superseded_diagnostic_frame",
                    }
                    for old in accepted
                )
                accepted = []
                reasons = set()
            cloud, best, frame = target, mode, basis
            reasons.update(limitations)
            accepted.append(
                {
                    "sequence": item.sequence,
                    "tracking_epoch": item.tracking_epoch,
                    "valid_samples": surface.valid_samples,
                }
            )
        except (ValueError, KeyError, TypeError) as exc:
            reason = str(exc)
            rejected.append(
                {
                    "sequence": sequence if isinstance(sequence, int) else None,
                    "reason": reason
                    if reason.isidentifier() and len(reason) < 70
                    else "invalid_capture_observation",
                }
            )
    points, colors, observed, faces = cloud.arrays()
    reasons.update(
        (
            "external_qualification_required",
            "map_registration_unverified",
            "static_scene_unverified",
        )
    )
    if best < 3:
        reasons.add("multi_view_pose_unverified")
    if not any(observed):
        reasons.add("color_registration_unavailable")
    if not accepted:
        reasons.update(item["reason"] for item in rejected)
        if not rejected:
            reasons.add("no_capture_observations")
    report = {
        "schema_version": 1,
        "capture_id": archive.capture_id,
        "capture_sha256": archive.digest,
        "canonical_manifest_sha256": archive.canonical_digest,
        "room": archive.room,
        "scene_map_ref": archive.scene_map_ref,
        "algorithm": "quest_depth_voxel_surface_v2"
        if best == 3
        else "quest_depth_voxel_surface_v1",
        "settings": settings.model_dump(mode="json"),
        "status": "pending" if len(points) else "unavailable",
        "frame": {
            "tracking_epoch": frame[0],
            "id": frame[1],
            "basis": "tracked" if best >= 3 else "optical",
        }
        if frame
        else None,
        "qualification": {
            "geometry": "pending" if len(points) else "unavailable",
            "color": "pending" if any(observed) else "unavailable",
            "shared_space": "unqualified",
            "navigation": False,
            "reasons": sorted(reasons),
        },
        "observations": {"accepted": len(accepted), "rejected": len(rejected)},
        "accepted_observations": accepted,
        "rejected_observations": rejected,
        "counts": {
            "points": len(points),
            "triangles": len(faces),
            "colored_vertices": sum(observed),
        },
        "color_method": (
            "independent_pose_visible_rgb_vertex_average"
            if best == 3
            else "visible_rgb_vertex_average"
        )
        if any(observed)
        else None,
    }
    axes = (
        ["right", "up", "back"]
        if best == 3
        else ["x", "y", "z"]
        if best == 4
        else ["right", "down", "forward"]
    )
    return report, (points, colors, observed, faces), axes


def build(archive: Archive, settings: BuildSettings):
    report, arrays, axes = _capture_data(archive, settings)
    return _export(
        report, arrays, axes, archive.digest, {"capture_id": archive.capture_id}
    )


def _scene_layer_id(layer_id):
    # Reserve the digest namespace to avoid aliases with otherwise short IDs.
    if len(layer_id) <= 122 and not layer_id.startswith("hash-"):
        return "scene-" + layer_id
    return "scene-hash-" + sha256(layer_id.encode()).hexdigest()


def _export(report, arrays, axes, digest, source_metadata, scene=None):
    points, colors, observed, faces = arrays
    result_id = sha256(canonical_json(report)).hexdigest()
    report["result_id"] = result_id
    artifacts = {}
    if len(points) or scene is not None:
        source = "quest-rgbd-reconstruction"
        frame_id = "capture-" + result_id[:32]
        layer = {
            "layer_id": "measured-depth",
            "source_id": source,
            "source_revision": result_id,
            "frame_id": frame_id,
            "status": "pending",
            "semantic": "diagnostic_sensor_depth",
            "vertices": points.tolist(),
        }
        if len(faces):
            layer.update(
                kind="mesh", triangles=faces.tolist(), metadata={"double_sided": True}
            )
        else:
            layer["kind"] = "pointcloud"
        sources = [
            {
                "source_id": source,
                "revision": result_id,
                "sha256": digest,
                "metadata": {**source_metadata, "algorithm": report["algorithm"]},
            }
        ]
        layers = [layer] if len(points) else []
        if scene is not None:
            scene_source = "quest-scene-reference"
            sources.append(
                {
                    "source_id": scene_source,
                    "revision": result_id,
                    "sha256": scene.document.digest(),
                    "metadata": {"source_frame": scene.document.frame.id},
                }
            )
            for original in scene.document.layers:
                data = original.model_dump(mode="json", exclude={"data_sha256"})
                data.update(
                    source_id=scene_source,
                    source_revision=result_id,
                    frame_id=frame_id,
                    status="pending",
                    layer_id=_scene_layer_id(original.layer_id),
                )
                layers.append(data)
        document = MapDocument.model_validate_json(
            canonical_json(
                {
                    "schema_version": 1,
                    "map_id": "capture-" + digest[:32],
                    "revision": result_id,
                    "created_ms": 0,
                    "status": "pending",
                    **report["room"],
                    "frame": {
                        "id": frame_id,
                        "unit": "m",
                        "handedness": "right",
                        "axes": axes,
                        "metadata": report["frame"],
                    },
                    "sources": sources,
                    "layers": layers,
                }
            )
        )
        artifacts["map"] = document.encoded()
        report["map_ref"] = {
            "map_id": document.map_id,
            "revision": document.revision,
            "sha256": document.digest(),
        }
        if scene is not None and len(scene.points):
            scene_arrays = scene.arrays()
            if len(points):
                artifacts["depth_glb"] = _glb(points, colors, faces)
            if len(scene.faces) and np.any(scene.face_frame_ids >= 0):
                artifacts["glb"] = build_texture_glb(
                    scene.points,
                    scene.faces,
                    scene_arrays[1],
                    scene.face_frame_ids,
                    scene.face_uv_px,
                    scene.face_depth_m,
                    scene.images,
                )
            else:
                artifacts["glb"] = _glb(
                    scene_arrays[0], scene_arrays[1], scene_arrays[3]
                )
            # This alias provides explicit layer selection without a second build.
            artifacts["scene_glb"] = artifacts["glb"]
            points, colors, observed, faces = _combine_surfaces(arrays, scene_arrays)
        if len(points):
            artifacts["ply"] = _ply(points, colors, observed, faces)
            if "glb" not in artifacts:
                artifacts["glb"] = _glb(points, colors, faces)
    artifacts["report"] = canonical_json(report)
    report["artifacts"] = [
        {"kind": kind, "size_bytes": len(data), "sha256": sha256(data).hexdigest()}
        for kind, data in artifacts.items()
    ]
    return report, artifacts


class SceneColor:
    """Observe the unchanged Scene mesh with calibrated, independent PCA poses."""

    def __init__(self, document):
        self.document = document
        vertices, triangles = [], []
        offset = 0
        for layer in document.layers:
            if layer.kind != "mesh":
                continue
            vertices.extend(layer.vertices)
            triangles.extend(np.asarray(layer.triangles) + offset)
            offset += len(layer.vertices)
        self.points = np.asarray(vertices, dtype=np.float32).reshape(-1, 3)
        self.faces = np.asarray(triangles, dtype=np.uint32).reshape(-1, 3)
        if (
            len(self.points) > MAX_SCENE_VERTICES
            or len(self.faces) > MAX_SCENE_TRIANGLES
        ):
            raise ValueError("scene_color_capacity")
        self.colors = np.zeros((len(self.points), 3), dtype=np.float64)
        self.weights = np.zeros(len(self.points), dtype=np.float64)
        self.frames = 0
        self.face_frame_ids = np.full(len(self.faces), -1, dtype=np.int32)
        self.face_uv_px = np.zeros((len(self.faces), 3, 2), dtype=np.float32)
        self.face_depth_m = np.zeros((len(self.faces), 3), dtype=np.float32)
        self.face_scores = np.zeros(len(self.faces), dtype=np.float64)
        self.face_support = np.zeros(len(self.faces), dtype=np.uint8)
        self.face_area_m2 = _face_areas(self.points, self.faces)
        self.images = {}
        self.image_sources = {}
        self.next_image = 0

    @staticmethod
    def _supported(points, depth, native):
        z = points[:, 2]
        lens = depth.calibration
        with np.errstate(divide="ignore", invalid="ignore"):
            x = np.rint(lens.fx * points[:, 0] / z + lens.cx)
            y = np.rint(lens.fy * points[:, 1] / z + lens.cy)
        inside = (z > 0) & (x >= 0) & (x < depth.width) & (y >= 0) & (y < depth.height)
        indices = np.flatnonzero(inside)
        measured = native[y[indices].astype(int), x[indices].astype(int)]
        # Actual depth supports the scene surface within a bounded 5–10 cm gate.
        tolerance = np.minimum(0.10, 0.05 + 0.01 * z[indices])
        supported = (
            np.isfinite(measured)
            & (measured > 0)
            & (np.abs(measured - z[indices]) <= tolerance)
        )
        return indices[supported]

    def observe(self, item, rotation, translation):
        if not len(self.points) or not _pca_pose_verified(item):
            return
        depth = item.depth
        pose = _depth_pose(depth.geometry)
        position = np.asarray(pose.position_m)
        axes = optical_to_local(np.eye(3), pose) - position
        # The group's transform maps capture tracking to the anchor frame.
        optical = ((self.points - translation) @ rotation - position) @ axes.T
        native = np.frombuffer(b64decode(depth.data_base64), dtype="<f4").reshape(
            depth.height, depth.width
        )
        candidates = self._supported(optical, depth, native)
        if not len(candidates):
            return
        support = np.zeros(len(self.points), dtype=bool)
        support[candidates] = True
        eligible = np.flatnonzero(np.all(support[self.faces], axis=1))
        centers = optical[self.faces[eligible]].mean(axis=1)
        center_support = self._supported(centers, depth, native)
        eligible = eligible[center_support]
        centers = centers[center_support]
        target, colors, observed = _color_projection(
            item,
            np.concatenate((optical[candidates], centers)),
            independent=True,
            scene_support=True,
        )
        vertex_observed = observed[: len(candidates)]
        visible = candidates[vertex_observed]
        if not len(visible):
            return
        weight = 1.0 / np.maximum(optical[visible, 2], 0.2) ** 2
        self.colors[visible] += (
            colors[: len(candidates)][vertex_observed] * weight[:, None]
        )
        self.weights[visible] += weight
        self.frames += 1
        # Select a single actual frame for each textured triangle: all corners
        # and its center must pass the measured-depth and RGB occlusion gates.
        visible_flags = np.zeros(len(self.points), dtype=bool)
        visible_flags[visible] = True
        eligible = eligible[
            observed[len(candidates) :]
            & np.all(visible_flags[self.faces[eligible]], axis=1)
        ]
        if not len(eligible):
            return
        lens = item.rgb.calibration
        rgb_optical = target[: len(candidates)][vertex_observed]
        uv = np.zeros((len(self.points), 2), dtype=np.float64)
        uv[visible, 0] = lens.fx * rgb_optical[:, 0] / rgb_optical[:, 2] + lens.cx
        uv[visible, 1] = lens.fy * rgb_optical[:, 1] / rgb_optical[:, 2] + lens.cy
        projected = uv[self.faces[eligible]]
        a, b = projected[:, 1] - projected[:, 0], projected[:, 2] - projected[:, 0]
        area_px = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) / 2
        score = area_px / np.maximum(self.face_area_m2[eligible], 1e-10)
        image_bounds = np.all(
            (projected >= 0) & (projected < [item.rgb.width, item.rgb.height]),
            axis=(1, 2),
        )
        keep = (area_px >= 1) & image_bounds & (score > self.face_scores[eligible])
        selected = eligible[keep]
        if not len(selected):
            return
        optical_depth = np.zeros(len(self.points), dtype=np.float32)
        optical_depth[visible] = rgb_optical[:, 2]
        self._retain_texture(
            item,
            selected,
            score[keep],
            projected[keep],
            optical_depth[self.faces[selected]],
            support=2,
        )

    def _retain_texture(self, item, selected, scores, projected, depths, support):
        image = b64decode(item.rgb.jpeg_base64)
        # Discard unused source frames and bound retained verified JPEG bytes.
        existing = self.face_frame_ids.copy()
        existing[selected] = -1
        retained_ids = set(existing[existing >= 0].tolist())
        retained = {i: data for i, data in self.images.items() if i in retained_ids}
        if sum(map(len, retained.values())) + len(image) > MAX_TEXTURE_IMAGES_BYTES:
            return
        frame_id = self.next_image
        self.next_image += 1
        self.images = {**retained, frame_id: image}
        self.image_sources = {
            i: value for i, value in self.image_sources.items() if i in retained_ids
        }
        self.image_sources[frame_id] = {
            "frame_id": frame_id,
            "capture_id": item.session_id,
            "sequence": item.sequence,
            "jpeg_sha256": sha256(image).hexdigest(),
        }
        self.face_scores[selected] = scores
        self.face_frame_ids[selected] = frame_id
        self.face_uv_px[selected] = projected
        self.face_depth_m[selected] = depths
        self.face_support[selected] = support

    def observe_visibility(self, item, frame, rotation, translation):
        """Fill only previously unsupported faces using Scene-rendered visibility."""
        if not len(self.faces) or not _pca_pose_verified(item, frame):
            return
        pose = _depth_pose(item.rgb.geometry)
        position = np.asarray(pose.position_m)
        axes = optical_to_local(np.eye(3), pose) - position
        local = (self.points - translation) @ rotation
        optical = (local - position) @ axes.T
        z = optical[:, 2]
        lens = item.rgb.calibration
        with np.errstate(divide="ignore", invalid="ignore"):
            uv = np.stack(
                (
                    lens.fx * optical[:, 0] / z + lens.cx,
                    lens.fy * optical[:, 1] / z + lens.cy,
                ),
                axis=1,
            )
        inside = (z > 0.10) & np.all(
            (uv >= 0) & (uv < [item.rgb.width, item.rgb.height]), axis=1
        )
        eligible = np.flatnonzero(
            (self.face_support < 2) & np.all(inside[self.faces], axis=1)
        )
        if not len(eligible):
            return
        projected = uv[self.faces[eligible]]
        a, b = projected[:, 1] - projected[:, 0], projected[:, 2] - projected[:, 0]
        area_px = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) / 2
        score = area_px / np.maximum(self.face_area_m2[eligible], 1e-10)
        triangles = optical[self.faces[eligible]]
        cross = np.cross(
            triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
        )
        centers = triangles.mean(axis=1)
        # Native Scene mesh is double-sided. Reject grazing observations.
        incidence = np.abs(np.sum(cross * centers, axis=1)) / np.maximum(
            np.linalg.norm(cross, axis=1) * np.linalg.norm(centers, axis=1), 1e-10
        )
        keep = (
            (area_px >= 1) & (incidence >= 0.20) & (score > self.face_scores[eligible])
        )
        eligible, score, projected, triangles = (
            eligible[keep],
            score[keep],
            projected[keep],
            triangles[keep],
        )
        if not len(eligible):
            return

        # Test all corners, center and edge midpoints against the rasterized
        # nearest Scene surface in the exact RGB camera pose.
        samples = np.concatenate(
            (
                triangles,
                triangles.mean(axis=1)[:, None],
                (triangles + np.roll(triangles, 1, axis=1)) / 2,
            ),
            axis=1,
        )
        buffer, scale = scene_zbuffer(
            optical, self.faces, lens, item.rgb.width, item.rgb.height
        )
        # A conservative nearest-depth neighborhood avoids accepting a face
        # behind an adjacent nearer Scene surface at the raster resolution.
        import cv2

        near = cv2.erode(buffer, np.ones((3, 3), dtype=np.uint8))
        sample_z = samples[:, :, 2]
        px = np.rint(
            (lens.fx * samples[:, :, 0] / sample_z + lens.cx + 0.5) * scale - 0.5
        ).astype(int)
        py = np.rint(
            (lens.fy * samples[:, :, 1] / sample_z + lens.cy + 0.5) * scale - 0.5
        ).astype(int)
        px = np.clip(px, 0, near.shape[1] - 1)
        py = np.clip(py, 0, near.shape[0] - 1)
        raster_depth = near[py, px]
        tolerance = np.minimum(0.12, 0.05 + 0.015 * sample_z)
        visible = np.all(
            np.isfinite(raster_depth) & (np.abs(raster_depth - sample_z) <= tolerance),
            axis=1,
        )

        # The independent depth view, if present and calibrated to this Scene,
        # must not contradict any sampled location. Missing depth is explicit.
        depth = item.depth
        if (
            depth
            and depth.valid
            and depth.geometry
            and depth.calibration
            and _native_tracking_verified(item, frame, frame)
        ):
            depth_pose = _depth_pose(depth.geometry)
            depth_position = np.asarray(depth_pose.position_m)
            depth_axes = optical_to_local(np.eye(3), depth_pose) - depth_position
            world_samples = samples @ axes + position
            depth_samples = (world_samples - depth_position) @ depth_axes.T
            dz = depth_samples[:, :, 2]
            dl = depth.calibration
            with np.errstate(divide="ignore", invalid="ignore"):
                dx = np.rint(dl.fx * depth_samples[:, :, 0] / dz + dl.cx)
                dy = np.rint(dl.fy * depth_samples[:, :, 1] / dz + dl.cy)
            valid = (
                (dz > 0)
                & (dx >= 0)
                & (dx < depth.width)
                & (dy >= 0)
                & (dy < depth.height)
            )
            native = np.frombuffer(b64decode(depth.data_base64), dtype="<f4").reshape(
                depth.height, depth.width
            )
            measured = np.zeros_like(dz)
            measured[valid] = native[dy[valid].astype(int), dx[valid].astype(int)]
            measured_valid = valid & np.isfinite(measured) & (measured > 0)
            discrepancy = measured_valid & (
                np.abs(measured - dz) > np.minimum(0.10, 0.05 + 0.01 * dz)
            )
            visible &= ~np.any(discrepancy, axis=1)

        selected = eligible[visible]
        if len(selected):
            self._retain_texture(
                item,
                selected,
                score[visible],
                projected[visible],
                triangles[visible, :, 2],
                support=1,
            )

    def texture_summary(self):
        return {
            **texture_statistics(self.points, self.faces, self.face_frame_ids),
            "depth_supported_triangles": int(np.count_nonzero(self.face_support == 2)),
            "depth_supported_area_m2": float(
                self.face_area_m2[self.face_support == 2].sum()
            ),
            "scene_visibility_only_triangles": int(
                np.count_nonzero(self.face_support == 1)
            ),
            "scene_visibility_only_area_m2": float(
                self.face_area_m2[self.face_support == 1].sum()
            ),
            "scene_visibility_raster_size_px": 320,
        }

    def arrays(self):
        observed = self.weights > 0
        colors = np.full((len(self.points), 3), 128, dtype=np.uint8)
        colors[observed] = np.rint(
            self.colors[observed] / self.weights[observed, None]
        ).astype(np.uint8)
        return self.points, colors, observed.tolist(), self.faces


def _face_areas(points, faces):
    triangles = points[faces]
    return (
        np.linalg.norm(
            np.cross(
                triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
            ),
            axis=1,
        )
        / 2
    )


def _surface_metrics(points, faces, observed):
    areas = _face_areas(points, faces)
    colored = np.all(np.asarray(observed, dtype=bool)[faces], axis=1)
    return {
        "points": len(points),
        "triangles": len(faces),
        "colored_vertices": sum(observed),
        "color_supported_triangles": int(colored.sum()),
        "area_m2": float(areas.sum()),
        "color_supported_area_m2": float(areas[colored].sum()),
    }


def _combine_surfaces(first, second):
    a, b = first, second
    return (
        np.concatenate((a[0], b[0])),
        np.concatenate((a[1], b[1])),
        list(a[2]) + list(b[2]),
        np.concatenate((a[3], b[3] + len(a[0]))),
    )


def group_digest(group):
    """Hash the server-verified group membership and exact scene correspondences."""
    return sha256(canonical_json(group)).hexdigest()


def build_group(operation_id, group, archive_factory, settings: BuildSettings):
    """Fuse only native tracked surfaces through verified scene-relative transforms."""
    if group["alignment"] not in (
        "scene_relocalized",
        "same_tracking_space",
        "local_only",
    ):
        raise ValueError("group_three_dimensional_alignment_unavailable")
    rows = group["captures"]
    if not rows or len(rows) > 32:
        raise ValueError("reconstruction_group_capacity")
    anchor_id = group["anchor_capture_id"]
    anchor = archive_factory(anchor_id)
    anchor_frame = anchor.scene_tracking_frame()
    if not anchor_frame:
        raise ValueError("anchor_tracking_frame_unverified")
    reference = next((row for row in rows if row["capture_id"] == anchor_id), None)
    if reference is None or anchor.digest != reference["manifest_sha256"]:
        raise ValueError("group_capture_digest_mismatch")
    scene = SceneColor(anchor.scene_document())
    transforms = {}
    identities = {}
    cloud = SurfaceCloud(settings)
    accepted, rejected = [], []
    total_frames = 0
    reasons = {
        "external_qualification_required",
        "map_registration_unverified",
        "static_scene_unverified",
        "cross_capture_scene_alignment_approximate",
    }

    def identity(archive):
        space = archive.manifest.get("metadata", {}).get("tracking_space_id")
        return (
            space,
            str(archive.manifest.get("tracking_epoch")),
            archive.scene_tracking_frame(),
        )

    for index, entry in enumerate(rows):
        ident = entry["capture_id"]
        archive = anchor if ident == anchor_id else archive_factory(ident)
        if archive.digest != entry["manifest_sha256"] or archive.room != anchor.room:
            raise ValueError("group_capture_scope_mismatch")
        frame = archive.scene_tracking_frame()
        if not frame or entry.get("reason"):
            rejected.append(
                {
                    "capture_id": ident,
                    "reason": entry.get("reason") or "tracking_frame_unverified",
                }
            )
            continue
        evidence = entry.get("scene_alignment")
        current_identity = identity(archive)
        if ident == anchor_id:
            rotation, translation = np.eye(3), np.zeros(3)
        elif evidence:
            previous = evidence["source_capture_id"]
            if (
                previous not in transforms
                or evidence["source_manifest_sha256"] != identities[previous][0]
                or evidence["target_capture_id"] != ident
                or evidence["target_manifest_sha256"] != archive.digest
            ):
                rejected.append(
                    {
                        "capture_id": ident,
                        "reason": "scene_alignment_reference_unverified",
                    }
                )
                continue
            yaw = radians(evidence["yaw_deg"])
            c, s = cos(yaw), sin(yaw)
            forward = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
            shift = np.asarray(evidence["translation_m"], dtype=float)
            parent_rotation, parent_translation = transforms[previous]
            rotation = parent_rotation @ forward.T
            translation = parent_translation - rotation @ shift
        elif current_identity[0] and current_identity == identity(anchor):
            rotation, translation = np.eye(3), np.zeros(3)
        else:
            rejected.append(
                {"capture_id": ident, "reason": "scene_alignment_unavailable"}
            )
            continue
        transforms[ident] = rotation, translation
        identities[ident] = archive.digest, current_identity
        remaining_frames = settings.max_frames - total_frames
        if remaining_frames <= 0:
            rejected.append({"capture_id": ident, "reason": "frame_capacity_exceeded"})
            continue
        # Reserve a share for later supplements instead of letting the first
        # capture exhaust the operation-wide frame budget.
        share = max(1, remaining_frames // (len(rows) - index))
        report, arrays, axes = _capture_data(
            archive,
            settings.model_copy(update={"max_frames": share}),
            on_surface=partial(
                scene.observe, rotation=rotation, translation=translation
            ),
        )
        points, colors, observed, faces = arrays
        if (
            not len(points)
            or axes != ["right", "up", "back"]
            or not report["frame"]
            or report["frame"]["id"] != frame
        ):
            if ident == anchor_id and scene.document.layers:
                accepted.append(
                    {
                        "capture_id": ident,
                        "manifest_sha256": archive.digest,
                        "rotation": rotation.tolist(),
                        "translation_m": translation.tolist(),
                        "contribution": "scene_reference_only",
                        "observations": {
                            "accepted": 0,
                            "rejected": sum(report["observations"].values()),
                        },
                        "counts": {
                            "points": len(scene.points),
                            "triangles": len(scene.faces),
                            "colored_vertices": 0,
                        },
                        "scene_alignment": None,
                        "sensor_limitation": "native_tracked_surface_unavailable",
                    }
                )
            else:
                rejected.append(
                    {
                        "capture_id": ident,
                        "reason": "native_tracked_surface_unavailable",
                    }
                )
            continue
        points = points @ rotation.T + translation
        if not np.isfinite(points).all() or np.any(
            np.abs(points) > MAX_LOCAL_COORDINATE_M
        ):
            rejected.append(
                {"capture_id": ident, "reason": "local_coordinate_out_of_bounds"}
            )
            continue
        try:
            cloud.add(
                Surface(
                    points, colors, np.asarray(observed, dtype=bool), faces, len(points)
                )
            )
        except ValueError as exc:
            rejected.append({"capture_id": ident, "reason": str(exc)})
            continue
        total_frames += report["observations"]["accepted"]
        reasons.update(report["qualification"]["reasons"])
        accepted.append(
            {
                "capture_id": ident,
                "manifest_sha256": archive.digest,
                "rotation": rotation.tolist(),
                "translation_m": translation.tolist(),
                "observations": report["observations"],
                "counts": report["counts"],
                "scene_alignment": evidence,
                "contribution": "registered_depth_and_rgb",
            }
        )

    fallback = getattr(settings, "scene_visibility_fallback", False)
    fallback_frames = 0
    if fallback and len(scene.faces):
        for entry in rows:
            ident = entry["capture_id"]
            if ident not in transforms:
                continue
            archive = archive_factory(ident)
            if (
                archive.digest != entry["manifest_sha256"]
                or archive.room != anchor.room
            ):
                continue
            rotation, translation = transforms[ident]
            frame = archive.scene_tracking_frame()
            for raw in archive.records():
                rgb = raw.get("rgb") or {}
                if (rgb.get("geometry") or {}).get(
                    "projection_source"
                ) != "meta_passthrough_camera_access":
                    continue
                if fallback_frames >= settings.max_frames:
                    break
                try:
                    item = archive.observation(raw)
                    if _pca_pose_verified(item, frame):
                        scene.observe_visibility(item, frame, rotation, translation)
                        fallback_frames += 1
                except (ValueError, KeyError, TypeError):
                    reasons.add("scene_visibility_projection_unavailable")

    points, colors, observed, faces = cloud.arrays()
    scene_points, _, scene_observed, scene_faces = scene.arrays()
    scene_present = bool(scene.document.layers)
    digest = group_digest(group)
    report = {
        "schema_version": 1,
        "operation_id": operation_id,
        "group_id": group["group_id"],
        "group_sha256": digest,
        "anchor_capture_id": anchor_id,
        "room": anchor.room,
        "scene_map_ref": anchor.scene_map_ref,
        "algorithm": "quest_continuation_scene_rgbd_surface_v4",
        "settings": settings.model_dump(mode="json"),
        "status": "pending" if len(points) or scene_present else "unavailable",
        "frame": {
            "id": anchor_frame,
            "tracking_epoch": str(anchor.manifest.get("tracking_epoch")),
            "basis": "tracked",
        },
        "qualification": {
            "geometry": "pending" if len(points) or scene_present else "unavailable",
            "color": "pending"
            if any(observed) or any(scene_observed)
            else "unavailable",
            "shared_space": "unqualified",
            "navigation": False,
            "reasons": sorted(reasons),
        },
        "captures": {"accepted": len(accepted), "rejected": len(rejected)},
        "accepted_captures": accepted,
        "rejected_captures": rejected,
        "observations": {
            "accepted": total_frames,
            "rejected": sum(row["observations"]["rejected"] for row in accepted),
        },
        "counts": {
            "points": len(points) + len(scene_points),
            "triangles": len(faces) + len(scene_faces),
            "colored_vertices": sum(observed) + sum(scene_observed),
        },
        "depth": {
            **_surface_metrics(points, faces, observed),
            "surface_area_interpretation": "overlapping_observation_mesh_not_room_area",
        },
        "scene": {
            "layers": len(scene.document.layers),
            **_surface_metrics(scene_points, scene_faces, scene_observed),
            "texture_candidate_triangles": int(
                np.count_nonzero(scene.face_frame_ids >= 0)
            ),
            "texture_candidate_area_m2": float(
                scene.face_area_m2[scene.face_frame_ids >= 0].sum()
            ),
            "texture_source_frames": len(scene.images),
            "texture_sources": list(scene.image_sources.values()),
            "texture": scene.texture_summary(),
            "scene_visibility_frames": fallback_frames,
            "color_observation_frames": scene.frames,
            "color_support": "independent_pca_pose_with_depth_consistency",
            "color_support_tolerance_m": [0.05, 0.10],
        },
        "color_method": "independent_pose_visible_rgb_vertex_average"
        if any(observed) or any(scene_observed)
        else None,
        "glb_content": "native_scene_texture" if len(scene_faces) else "measured_depth",
        "texture_method": "independent_pca_triangle_atlas" if scene.images else None,
    }
    return _export(
        report,
        (points, colors, observed, faces),
        ["right", "up", "back"],
        digest,
        {"operation_id": operation_id, "group_id": group["group_id"]},
        scene=scene,
    )
