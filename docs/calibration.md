# Offline stereo and RGB-D calibration

The camera owner supplies **saved local files**. Vision handles pinhole cameras, Brown–Conrady distortion and a fixed rigid transform. Use the same camera order, focus, crop and resolution for calibration and replay. Recalibrate after changing them. Poses and timestamps must refer to the optical exposure, including when a moving headset is used.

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

For a dual Windows camera with separate infrared and color channels, follow the [USB board procedure](usb-ir.md).
