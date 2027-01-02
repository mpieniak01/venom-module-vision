# Offline RGB-D reconstruction (experimental)

Vision can merge qualified sensor depth observations from several camera stations into one local metric voxel cloud. This tool runs on saved files and emits a versioned JSON result. It needs no running Vision service.

## Required inputs

The input JSONL begins with one setup record followed by one or more sample records. Start with RGB-D packets exported by the [calibration tool](calibration.md) or an independently verified registered depth profile.

A setup specifies `frame_id` and `frame_revision`, identifying a single right-handed, local Cartesian frame. Optional controls and their defaults are:

| Field | Default | Bounds |
| --- | ---: | --- |
| `schema_version` | 1 | 1 |
| `voxel_m` | 0.05 | 0.005–0.5 m |
| `min_depth_m` / `max_depth_m` | 0.2 / 6 | positive, increasing, ≤ 65.534 m |
| `stride_px` | 4 | 1–64 |
| `max_samples_per_frame` | 100000 | 1–250000 |
| `max_voxels` | 200000 | 1–250000 |
| `max_frames` | 64 | 1–256 |

Each sample is an object containing:

- `packet` — existing Vision Packet with real RGB, aligned 16-bit millimetre sensor depth and intrinsics for the undistorted RGB grid. Keep the native source, session, sequence and exposure timestamps. Zero and 65535 are excluded.
- `evidence` — an external pose/calibration qualification bound to that capture. Supply the survey frame and its revision. Assign `validated` to calibration and pose only after independent verification. Pose timing must use the packet's capture clock (including static surveyed poses, which remain valid at exposure). When a packet already has a pose, it must agree with the evidence. A mobile or replay source must include the pose in the packet. Include the SHA-256 digests of the exact Base64 RGB and depth payloads and of the decoded static-mask PNG bytes to bind qualification to the actual capture.
- `static_mask` — standard Base64 PNG, grayscale 8-bit, exactly the RGB/depth size. Pixel 255 declares the corresponding measurement reliable and static. Pixel 0 excludes it, including low confidence, unknown or moving surfaces. This mask is required even for a fixed camera.

Example of assembling a sample in Python, using saved files from an independently surveyed stationary camera:

```python
import base64
import json
from hashlib import sha256
from pathlib import Path

from venom_module_vision.frames import decode
from venom_module_vision.geometry import image_digest
from venom_module_vision.reconstruction import calibration_digest
from venom_module_vision.sources import Packet

packet = Packet.model_validate_json(Path("pair.jsonl").read_text())
height, width = decode(packet.rgb, "rgb").shape[:2]
# Pose JSON uses the surveyed position_m, orientation (XYZW) and frame.
pose = json.loads(Path("surveyed-pose.json").read_text())
mask_bytes = Path("qualified-mask.png").read_bytes()
setup = {"frame_id": "local_room", "frame_revision": "survey_1"}
evidence = {
    "source_id": packet.source_id,
    "session_id": packet.session_id,
    "sequence": packet.sequence,
    "captured_ms": packet.captured_ms,
    "rgb_sha256": image_digest(packet.rgb),
    "depth_sha256": image_digest(packet.depth),
    "static_mask_sha256": sha256(mask_bytes).hexdigest(),
    "pose_ms": packet.captured_ms,
    "pose": pose,
    "frame_revision": "survey_1",
    "tracking": "fixed",
    "pose_status": "validated",
    "calibration_status": "validated",
    "calibration_sha256": calibration_digest(packet.calibration, width, height),
    "convention": "optical_to_local_xyzw",
    "camera_model": "undistorted_pinhole_axial_z",
    "depth_kind": "sensor",
}
sample = {
    "packet": packet.model_dump(mode="json"),
    "evidence": evidence,
    "static_mask": base64.b64encode(mask_bytes).decode(),
}
with Path("reconstruction.jsonl").open("x") as output:
    for record in (setup, sample):
        output.write(json.dumps(record) + "\n")
```

Append further qualified sample records to the same input without repeating setup. Changing a frame origin, axes, map revision or survey requires a different reconstruction. A tracked camera must provide a calibrated transform from its actual optical camera (including its rig extrinsics) into the same local frame at exposure. Lost or unknown tracking is rejected.

```bash
python -m venom_module_vision.reconstruction < reconstruction.jsonl > cloud.json
```

The command exits with code 2 and a generic error on rejected input. The Python API provides the rejection reasons. The CLI writes the cloud only after all sample records pass validation.

## Metric convention and output

For registered axial depth `z` in metres at pixel (u, v), the optical coordinate is `[(u-cx)*z/fx, (v-cy)*z/fy, z]`. Its axes are right, down and forward. The target frame has metre units and right-handed x, y, z axes whose orientation and origin are defined by the survey. `Pose.orientation` is a unit quaternion in **x, y, z, w** order describing the active rotation from optical to target frame. `Pose.position_m` is the camera's optical origin in the target frame. Each point is transformed as `R(q) @ P_optical + position_m`.

The voxel index is the floor of each local coordinate divided by voxel size. The output contains its centroid and contributing sample count, computed from the sum and count across captures. Indices are sorted, stride sampling is deterministic, and excess per-frame samples are evenly selected in row-major order. Duplicate captures, coordinate overflow and exceeding frame or voxel capacity are rejected. The result carries schema version, frame identity, settings, per-capture pose and RGB/depth payload and calibration/mask digests, counts, and `voxels` containing each index, `point_m` and `samples`. A capture with no eligible pixels contributes zero and remains visible in the observation metrics.

## Qualification

The output status is pending. The tool consumes explicit local qualification evidence; it does not establish tracking, estimate pose, detect motion or calibrate the optical rig. It accepts only sensor depth and excludes stereo/monocular estimates. It also checks identity, the 35 ms timestamp window, frame revision, aligned intrinsics and the calibration digest. A digest binds the declared camera model but cannot independently attest physical accuracy.

Before accepting the cloud for shared mapping, verify scale and alignment against physical distances from multiple stations and confirm stable/known surface masks, optical extrinsics and tracking reliability. The test fixtures verify metric projection, rotation, centroids, rejection and limits with synthetic measurements. Field validation and catalog registration are separate steps.

## Neutral map export (M01)

The same qualified JSONL can be exported directly as a pending source-neutral
map. Supply the intended catalogue map ID, revision and export time in
integer Unix milliseconds, explicitly:

```bash
python -m venom_module_vision.reconstruction \
  --map-id local_room --revision r1 --created-ms 1700000000000 \
  < reconstruction.jsonl > map.json
```

All three options are required together. Omitting all options emits the
original detailed cloud. Map IDs and revisions follow the v1 exchange
identifier syntax (1–128 ASCII characters beginning with a letter or digit,
then letters, digits, underscores, dots, colons or hyphens). An empty cloud
cannot be exported as a map.

The neutral envelope keeps the metric frame and its survey revision, one
pending pointcloud layer of voxel centroids and one derived source revision.
The latter is the SHA-256 digest of the complete detailed reconstruction
result, encoded as compact canonical UTF-8 JSON with sorted object keys,
preserved non-ASCII text and finite numeric values. Its metadata summarizes
the originating camera sessions, sample counts, convention and voxel size.
The detailed cloud retains the per-capture qualification evidence and voxel
indices/counts. Preserve it locally if provenance needs to be independently
rechecked. The digest calculation accepts up to 64 MiB of canonical detailed
cloud data and the neutral map is bounded to 32 MiB.

The export works without importing the catalogue module. It produces a
document suitable for the M01 spatial map interchange.
Import into a catalogue remains an explicit operator action. The export
status is pending and requires field qualification before activation.

## Comprehensive Quest capture replay (archive v2)

The comprehensive scan stores immutable captures with a v2 manifest, a scene
document and, when available, trajectory, observations, calibration records,
original RGB JPEG files and little-endian float32 depth in metres. The offline
replay consumes a committed archive through the ScanStore and verifies each
referenced sensor artifact against its size and SHA-256. An observation can
contribute geometry in four modes:

- Native axial sensor depth with explicit intrinsics and native depth geometry
  permits one diagnostic surface in the depth optical frame.
- Native-tracked depth permits multiple axial-depth observations to be fused
  in the exact capture Scene tracking frame and epoch when the native SDK
  view projection, calibrated geometry and associated pose pass verification.
  The SDK sample association does not establish exposure-time synchronization;
  independent PCA RGB geometry may contribute color for a static scene, and
  the resulting geometry and color remain pending.
- Independently synchronous RGB and depth records with a bound optical
  transform permit one colored surface in the RGB optical frame.
- Synchronous RGB, depth and RGB optical pose in one exact capture tracking
  frame and epoch permit multiple such surfaces to be fused. Duplicate sensor
  samples, epoch or frame transitions and capacity violations are excluded.

The strongest supported mode is selected, and the result records which
observations contributed to it. Missing measurements remain unavailable.
Voxel centroids preserve measured surfaces; triangles connect only neighboring
valid depth samples and are rejected at depth discontinuities. RGB vertex
colors come from visible projected pixels checked using all native depth
samples, not interpolated images or estimated textures. Unknown colors are
gray in the visual export, flagged explicitly in PLY. The GLB is a mesh or
point cloud with vertex colors; no watertight surface completion, UV atlas or
dynamic-scene segmentation is implied.

The operator-only API is rooted at
`/api/vision/v1/reconstruction/captures/{capture_id}`.

| Method and suffix | Result |
| --- | --- |
| GET | Latest replay result or `not_built` |
| POST `/build` | Immutable replay result constructed from validated archive bytes |
| GET `/results/{result_id}/preview` | Pending map document and its canonical digest |
| GET `/results/{result_id}/artifacts/{kind}` | Verified artifact, one of `map`, `ply`, `glb`, `report` |
| POST `/results/{result_id}/registration/preview` | Diagnostic metric SE(3) registration against an exact catalogued target |

Build settings include `voxel_m` (0.01–0.5 m, default 0.05), `stride_px`
(2–32, default 4 for capture builds and 8 for group builds), `max_frames`
(1–512, default 64 for capture builds and 512 for group builds),
`max_vertices` (1–100000, default 100000) and increasing `min_depth_m` / `max_depth_m`
(default 0.2 / 6). Replay is local and bounded, with a single active build,
256 MiB sensor-read budget and 256 MiB derived-result store. A result includes
the exact archive manifest digest, canonical manifest digest, algorithm
version, settings, accepted and rejected observations, artifact digests and
qualification reasons. Build and export require no robot motion. Replay
results are separate from the existing room-mapping catalogue.

Registration preview accepts `version: 1`, source and target basis objects
(exact map ID, revision, digest, frame ID, unit and metric-verification flag),
at least four noncoplanar fit controls, at least four independent noncoplanar
check controls, and maximum fit and check errors in metres. Each control
has a point ID, source XYZ, target XYZ and measurement SHA-256. A rigid
rotation and translation are fitted only to the fit subset; reflection,
degenerate volume and excessive fit or check residuals are invalid. Pending
source geometry remains pending even with perfect fit residuals. The
endpoint does not persist a shared room transform.

Current Quest native Environment Depth output does not provide verified
exposure time synchronized to the Camera2 RGB or the offered tracked pose.
Native-tracked fusion and independent PCA RGB projection are diagnostic
approaches that retain this limitation in the report. The timing and optical
geometry must be independently validated before qualifying the result. For
shared-space integration, use independent checks of scale and 3D control points in the
registered room frame, along with a verified static scene and camera pose.
Only qualified geometry may feed occupied/free observations or robot
navigation. Existing room and calibration revisions remain immutable.
