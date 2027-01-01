# Offline stereo and RGB-D calibration

The camera owner supplies **saved local files**. Vision handles pinhole cameras, Brown–Conrady distortion and a fixed rigid transform. Use the same camera order, focus, crop and resolution for calibration and replay. Recalibrate after changing them. Poses and timestamps must refer to the optical exposure, including when a moving headset is used.

## Natural room calibration

In Vision, open **Calibration** and the natural room wizard. Start with a new Xiaomi scene photograph. Keep the camera base fixed, stop head movement, patrol and tracking, and preserve the optical settings. Record the saved preset, pan/tilt and zoom when known, and confirm the current orientation. Reported camera-control state and operator-supplied settings have distinct provenance. A preset is a reported selection; the camera-control integration does not provide absolute measured head angles or an exposure-synchronized orientation. Existing historical photographs lack this information and are not offered as calibration captures in the wizard.

1. In the new Xiaomi photograph, mark the four corners of the rug's bright rectangle. Measure width A–B and length A–D in centimetres once. Optionally measure and save the E–G separation, then mark the two visible endpoints (or confirm their proposed locations). The cabinet front may also be marked in a Xiaomi view. Measure the drawer-bank width and height once. If a robot sees the adjacent right-hand door instead, record its width in the separate right-door field and reuse the common height. Both fronts must be coplanar and share the same top and bottom edges. Optionally measure the drawer seam height from the bottom.
2. Select an available Rider-Pi or Loona camera, choose a position on the confirmed Xiaomi floor photograph, and mark a second point toward the cabinet to indicate the robot's heading. Prefer an identifiable end of a dark stripe or a point near a rug corner, strictly inside the rectangle. Both the position and heading points must be inside. Position the robot manually with the front-centre footprint at the marked point and the front facing the indicated direction. Measure along the floor, perpendicular to the cabinet front from that footprint to the vertical projection of the front. Record the distance in centimetres for this station. A new station is needed when the robot is repositioned.
3. Capture a fresh photograph from the stationary robot. On that exact photograph select the visible cabinet region (drawers or right door) and mark its four corners. Reuse the appropriate shared dimensions. For a right-door view, the seam control is the visible endpoint at the adjacent drawer edge; for the drawers, use both seam endpoints. If a tape lies on the same plane, it can provide an additional independent metric check. The tape is optional. Repeat a capture or correct its marked points as necessary. A station can have more than one cabinet capture.
4. Review the calibrated results and save the room profile. Station coordinates and heading are local to the measured rug plane and the marked Xiaomi photograph. The measured cabinet distance is recorded as physical reference evidence for the robot station; it does not establish a camera optical centre, intrinsic parameters, depth accuracy or a robot-to-map transform. Use the existing local plane qualification for image measurements and separate physical qualification for metric depth and autonomy.

A four-corner fit establishes a local planar calibration. Independent natural or tape checks can validate it. Natural rug landmark tolerance is the smaller of 4 cm and the larger of twice the measurement precision or 6.5% of the measured segment; for cabinet natural checks and tape checks in rectangular mode, the tolerance is min(3 cm, max(2 × measurement precision, 5% of the measured length)). Results report the measured errors and validation status. The right-door width is saved with the other room dimensions, displayed on its image and in results, and included in the measurements export.

The wizard preserves drafts and exposes the current profile. Correct or remove draft dimensions, captures and stations, and repeat the session when needed. The stored internal profile revision preserves references used by downstream consumers.
Install private archive reference images using `python -m scripts.room_calibration_references --manifest <local-manifest> --archive-root <local-archive>`. The importer checks original capture digests and dimensions. Archived images can assist landmark proposals behind the scenes; confirm the proposed points on the fresh photograph. The operator-only endpoints under `/api/vision/v1/room-calibration` support templates, resumable sessions, capture, correspondences, solve, validation, commit and verification. The local state is `room-calibration` in the Vision module data directory.

The calibrated floor endpoint `/api/vision/v1/missions/calibrated-floor` accepts the current saved profile revision, a calibrated or validated capture identifier, its exact canonical RGB frame reference and pixel points inside the local support area. `/missions/calibration-measurements` exports measured endpoints for reuse. Both endpoints require the current profile revision; stale revisions return `calibration_revision_changed`. Map registration requires separate measured map control landmarks, as supported by existing detailed profiles. Quest map controls in X, −Z are converted to X, Z before fitting. The returned source_axis_transform and source_to_target_linear describe the input conversion and composed linear map respectively; apply source_to_target_linear to the original source coordinates, then add translation_m. Map and depth qualification and navigation retain their own criteria.

## Fit or import a rig

Activate the Venom Python environment in the module root. The following example uses at least six synchronized checkerboard pairs with **7 × 6 inner corners**, 30 mm squares and varied target angles, ranges and positions. Keep the whole board visible and use consistent orientation in both views. The two images of each pair must have equal resolution for fitting. For RGB-D, use RGB and infrared intensity images from the depth imager, with the same optics and pixel grid as the subsequent depth stream. Do not fit on a colorized depth map.

```bash
pairs=()
for i in 1 2 3 4 5 6 7 8 9; do
  pairs+=(--pair "left-$i.png" "right-$i.png")
done
python -m scripts.calibrate fit stereo --grid 7 6 --square-m 0.03 \
  "${pairs[@]}" --out rig.json
```

Replace `stereo` with `rgbd` for RGB plus infrared. The solver estimates both lenses and their relative transform, rejecting absent corners and stereo RMS reprojection error above 1 pixel. Inspect `rms_px` and independently compare the recovered baseline and distances against known references. Synthetic tests only verify the math and file pipeline.

To import manufacturer parameters, supply a JSON rig in the same format. Example values below describe **synthetic** stereo geometry.

```json
{
  "kind": "stereo",
  "first":  {"width":320,"height":180,"fx":200,"fy":200,"cx":160,"cy":90},
  "second": {"width":320,"height":180,"fx":200,"fy":200,"cx":160,"cy":90},
  "rotation": [[1,0,0],[0,1,0],[0,0,1]],
  "translation_m": [-0.08,0,0]
}
```

Each lens accepts `distortion` as [k1, k2, p1, p2, k3], defaulting to zero. Coordinates follow OpenCV, with x pointing right, y down and z forward. In metres, X₂ = rotation × X₁ + translation_m. In horizontal stereo the left camera is first and the right camera second. For `rgbd` RGB is first and depth second. A supplied RGB-D profile can have different resolutions for the two cameras.

## Export a packet

```bash
python -m scripts.calibrate apply rig.json left.png right.png \
  --session run1 --sequence 1 --first-ms 1000 --second-ms 1003 \
  --profile scene --out pair.jsonl
```

Use the original capture times on a shared clock, with at most 35 ms skew. Each output file is created exclusively and contains one Vision Packet. Submit it to the existing analysis route or concatenate successive packets in order for the replay adapter. Omit `--profile` for the synthetic color detector. `scene` requires [local weights](models.md). For in-memory use, call `Rig.model_validate_json(...).packet(capture, first, second, second_ms=...)` with a [Capture](adapters.md).

- **Quest stereo** takes two RGB images. The command rectifies them, stores the new focal length and baseline and exports a `quest` packet. Horizontal disparity drives the metric stereo estimate. The XR provider handles permissions and obtaining synchronized, supported optical views. A rendered WebXR view, a mirrored screen or a duplicated monocular image cannot substitute for a calibrated camera pair. The CLI does not open a headset or assume a headset pose. The source adapter can include a timestamped pose if its coordinate frame matches the rectified optics.
- **RGB-D** takes RGB and a 16-bit grayscale PNG with optical z in millimetres. Zero represents missing depth. The algorithm removes distortion, projects the depth cloud into RGB and keeps the nearest visible z at overlapping pixels. Missing pixels stay zero. The exported `rgbd` packet carries registered depth. Already registered data can use the [USB adapter](adapters.md) directly.

Do not use these pinhole profiles for raw fisheye or uncorrected non-pinhole views. No physical alignment or absolute distance accuracy is claimed from the synthetic tests.

## Native Quest 3 capture

Open **Vision · kamery Questa** in Venom XR on the headset. Grant headset camera permission on first use. Both live previews and detections use the local Venom endpoint. Stop the cameras before leaving. The Android activity also stops capture when paused. Entering WebXR is unnecessary.

For a raw pair, send `source_id=quest`, the left JPEG in `rgb`, right JPEG in `right`, and both capture timestamps. Set `camera2.left` and `camera2.right` to the factory width, height, intrinsics, quaternion and translation in metres. Use the same gyroscope reference for both lenses and full-field scaling. Leave `calibration` unset for this path. See [Android Camera2 lens pose](https://developer.android.com/reference/android/hardware/camera2/CameraCharacteristics#LENS_POSE_ROTATION).

Vision derives the baseline and rectifies both images. It reports stereo distance only when the time offset is at most 5 ms, there are at least 12 reliable feature matches with plausible disparity, and the median vertical error is at most 1.5 pixels. Inspect `diagnostics.skew_ms`, `stereo_matches`, `stereo_vertical_px`, `stereo_baseline_m` and `stereo_valid`. The app shows a center estimate when enough valid pixels are present. A blank reading can occur on plain surfaces, during head motion, or when cameras expose at different times. This estimates optical depth. Verify accuracy with measured distances for the intended environment.

### Optional CUDA stereo matcher (libSGM)

The default backend is OpenCV StereoSGBM on CPU. To build the optional libSGM 3.1 adapter on Linux/WSL, activate the project's existing CUDA toolkit and set its architecture (for example 86 on RTX 3060):

```bash
CUDA_HOME=/path/to/cuda CUDA_ARCHS=86 bash scripts/build_libsgm.sh
```

The build pins the upstream revision and prints the path to the adapter. It requires a working CUDA compiler, CMake, Git, patch and C++ compiler. Set these environment options on the Vision API:

| Variable | Default | Meaning |
| --- | --- | --- |
| `VISION_STEREO_BACKEND` | `cpu` | `cpu`, `auto` or `cuda`; both GPU modes fall back to CPU |
| `VISION_STEREO_LIBSGM_LIBRARY` | empty | Absolute path to the built adapter |
| `VISION_STEREO_CUDA_DISPARITIES` | 0 | 0 = adaptive (128 at 640, 256 at 1280); or 64/128/256 |
| `VISION_STEREO_CUDA_PATHS` | 4 | 4 or 8 aggregation paths |
| `VISION_STEREO_CUDA_P1` / `VISION_STEREO_CUDA_P2` | 10 / 120 | Smoothness penalties |
| `VISION_STEREO_CUDA_UNIQUENESS` | 0.95 | Uniqueness threshold |
| `VISION_STEREO_CUDA_LR_DIFF` | 1 | Left-right consistency threshold; -1 disables |
| `VISION_STEREO_CUDA_TIMEOUT_SECONDS` | 6 | Worker timeout |

An operator may switch the backend, range and path count in Vision under camera settings, or while streaming via `PUT /api/vision/v1/stereo-config`, for example `{"backend":"cuda","disparities":0,"paths":4}`. Runtime overrides last until API restart. Persistent defaults belong in the host environment. `GET /api/vision/v1/status` exposes the configured stereo settings. Frame diagnostics include actual backend, match time, disparity range, valid-pixel fraction and fallback reason. The native worker is isolated from the API; a crash, timeout or missing library automatically falls back to CPU and retries CUDA after 30 seconds. Calibration and sensor depth precedence remain shared.

For a dual Windows camera with separate infrared and color channels, follow the [USB board procedure](usb-ir.md).

## Qualify recorded sensor depth

The offline qualification CLI accepts one local Vision Packet and an independently recorded expected calibration. It measures valid registered optical z within a rectangular ROI against a reference distance in metres. The checked-in files below are synthetic samples. They exercise the same production decoder used for recorded RGB-D frames.

```bash
python -m scripts.qualify_depth tests/fixtures/depth_qualification_packet.json \
  --calibration tests/fixtures/depth_qualification_calibration.json \
  --reference-m 1.0 --roi 20 20 24 24
```

The example has 14 valid samples, one zero and one configured device-invalid value. It reports 87.5% coverage, MAE about 0.0143 m and p95 absolute error 0.100 m.

The expected calibration sidecar records a local calibration identifier, Vision source ID, registered RGB width and height, the exact Packet `calibration` metadata and any documented nonzero invalid-depth sentinels in millimetres. Use the actual calibrated profile, including registration to RGB. The sidecar identity is supplied by the operator. Matching metadata and dimensions demonstrate compatibility with that profile, while verification of physical calibration and device identity requires a measured target.

The ROI uses half-open RGB coordinates `left top right bottom` and must fully contain target pixels. Coverage is the number of valid depth pixels divided by all ROI pixels. Zero and the declared device-invalid values are separately counted, excluded from error metrics, and retained in the coverage denominator. MAE is the mean absolute deviation of valid samples from the reference optical z; p95 is the linear 95th percentile of those deviations. A 16-bit millimetre sensor plane, registered RGB image, synchronized capture timestamps, matching calibration and a metric-depth-capable source are required. The CLI rejects stereo-only, estimated monocular, IR-only and implicit demo packets. Packet provenance still relies on the operator supplying genuine sensor recordings.

Reports include capture identity and timestamps, ROI, reference, coverage, invalid counts, calibration profile and errors in metres. Exit code 0 means the metrics were calculated, 1 means no valid ROI depth remains (coverage zero, error metrics null), and 2 means invalid input. In all reports physical qualification remains unverified. The in-memory `measure_frame` helper is for already-decoded sensor Frames; use `qualify_packet` to validate recorded source/stream identity and avoid the implicit demo generator.

### Physical acceptance

1. Identify the actual RGB-D device and manufacturer depth scale, invalid values and operating range. Record the calibrated resolution and intrinsics independently, and produce the sidecar from that profile.
2. Save synchronized RGB and uncolorized registered 16-bit optical z recordings from the existing provider or calibrated recording workflow. Verify the raw capture provenance and ensure registration is applied only once.
3. Put a flat target perpendicular to the optical axis and measure the distance from the optical center to the target plane independently. Measure at five or more distances spanning the device working range, using repeat captures at each distance and several positions, textures and lighting conditions. Select ROIs inside the target.
4. Save the local report for each packet, together with the device identifier, calibration profile, measured distance and acquisition conditions. Review registration near edges and invalid-pixel coverage alongside MAE and p95. Establish acceptance thresholds based on the actual device specification and intended mapping range before qualifying the source. Keep failures and repeats in the evidence.
5. Establish the camera-to-map frame transform in a separate calibration before contributing geometry to a shared map.

The procedure requires a physical depth camera and a known target. The offline tool has no camera acquisition, automatic device configuration or spatial-map write side effects.
