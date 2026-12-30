# Vision camera results and remaining field checks

[Polski](field-checks-pl.md) · [Vision module](../README.md)

Baseline from 21 December 2026. Record the date, version, sample count and result of each follow-up. The detailed local report is in `test-results/vision-cameras-2026-12-21.md`.

## 13A–13F — Rider-Pi and Loona, 21 December 2026

Both robots were stationary. The existing API and a separate process running the revised Vision code received the same 48 unique JPEG samples per camera via the live endpoint. Source, session, sequence and sample timestamp matched. Both used SegFormer. The local report `test-results/final13.json` contains statistics only.

| Metric | Rider-Pi | Loona |
|---|---:|---:|
| Sample duration | 12.09 s | 10.14 s |
| Median luma (0–255) | 22 | 0 |
| Near-black pixels, median | 0.01% | 74.14% |
| Frames with detections, before → after | 48 → 45 | 48 → 0 |
| Object motion reports, before → after | 58 → 0 | 37 → 0 |
| Lost background estimates, before → after | 1 → 0 | 22 → 0 |
| Median inference after changes | 19.39 ms | 21.22 ms |

Motion counts include all detected objects. Loona lost all 156 proposals to filtering, including a spurious building label covering almost the entire room. This explains the zero motion count for automatic detection. Rider retained 78 detections and 36 IDs, with one camera motion report. Its most frequent label was `refrigerator`. The labels lack ground truth. Neither model identified the other robot automatically.

A separate check selected the other robot as a template in the first frame from each camera. OpenCV normalized template matching with a 0.75 threshold provided boxes to Tracker. Each sequence produced 48/48 matches, one ID and 47 static observations. Minimum correlations were 0.986 for Loona and 0.821 for Rider. This checks an indicated target independently of the model's labels.

A controlled test added a textured 54 × 48 patch to copies of 24 samples per camera and supplied known boxes. Tracker identified 12/12 shifts of 7 px and 11/11 stationary intervals per feed. No independently moving physical target was visible.

A separate Chromium check replayed 12 real samples from each camera through the XR HUD and the local API. One HTTP 503 at Loona preview startup was transient. Both sources displayed a low-light warning followed by expiry on a frozen input. Rider drew one label per box. Loona drew no boxes. This did not test a physical headset.

- [ ] Repeat in better light with an object moving in front of both cameras. Check motion, stops, ID recovery and class labels.
- [ ] Reload the API after safely ending the Loona reservation. Rebuild the Quest application and check the HUD in the headset.

## 12N.1 — USB RGB and infrared

Vision received 11/11 selected WinRT pairs. The scene lacked common features. Synthetic calibration passed. The device supplied no depth map.

- [ ] Print `test-results/usb-board.pdf` on matte A4 at actual size. Verify 22 mm squares and IR contrast. Follow the [USB guide](usb-ir.md#optical-calibration) to regenerate a missing PDF and load the PowerShell helper.
- [ ] Run `Start-VenomUsbVision calibrate --out test-results/usb-rig.json`. Show the entire 8 × 7 board and margin to both cameras in 10 different poses. Vary tilt, distance and position.
- [ ] Record pair skew (35 ms limit) and RMS reprojection error (1 px maximum). Verify alignment with `Start-VenomUsbVision live --remote --rig test-results/usb-rig.json`. Keep the profile local. Rectification alone cannot provide metric depth.

## 12O.2 — Meta Quest 3

Venom XR 1.1 Camera2 reached pair 240. The first 12 pairs yielded eight centre readings at 0.791–0.811 m and four missing readings. Pair 240 yielded 2.322 m. Logs are sampled and reference distances were unknown.

- [ ] Repeat the [headset trial](calibration.md#native-quest-3-capture) with the installed pairing change tested on the JVM. It prefers skew up to 5 ms, waits up to 150 ms for a better pair and allows up to 15 ms for RGB preview only.
- [ ] In the Quest camera view, centre a textured target at measured distances such as 0.5, 1 and 2 m. Collect a complete series at each distance including `skew_ms`, `reason`, match count and vertical error (at least 12 matches, at most 1.5 px).
- [ ] Report valid fraction, rejection reasons and median absolute error per distance. Sampled logs cannot establish a full-session success rate.

## 12M.1 — Xiaomi C500 Pro

After two confirmations of a stationary curtain, the camera corrected left once. Displacement was +91.19 and +1.30 px. After STOP and return the residual was −0.01 and −0.02 px at 640 × 360. Moving targets have only been tested in software.

- [ ] In Pilot open Smart Life → Xiaomi → preview → Vision. Select a [tracking target](motion.md) and move it both ways. Check target identity, centring and settling after corrections.
- [ ] Occlude the target and move it out of frame. Verify corrections stop, manual takeover and STOP. Record correction count and residual error. End tracking.

## 12Q — Smart Life

The trusted input accepted 8/8 Xiaomi samples. Each of seven sources exposes 17 signals. Six test samples yielded one decision after two chair detections. No scene ran and no Vision rules were left enabled.

- [ ] Optionally, after choosing a specific scene, verify one execution and suppression of repeated detections. Restore the prior rule state afterwards.

## Quest camera and native depth

Both native stereo profiles and the optional CUDA matcher were exercised on Quest 3. In a stationary 45-frame comparison per profile, the median end-to-end delay was about 413 ms at 640 and 1009 ms at 1280. Valid stereo coverage depended on the scene; independent distance references were unavailable. Continuous unattended capture after system sleep has not been qualified.

The separate native scanner demonstrated RGB, Environment Depth and pose ingestion. Native depth preview and frozen reference samples are available. Registered RGB-depth references remain unavailable until optical calibration and timing are verified. See [the measurement protocol](providers.md#native-depth-measurement-and-spatial-projection).

- [ ] Verify native depth against at least five independently measured distances with repeat samples and both error and coverage statistics.
- [ ] Establish the optical transform, matching intrinsics and synchronized timestamps with uncertainty before qualifying registered distances.
- [ ] Qualify the headset pose and map registration independently before using object projections in a shared 3D map.
- [ ] Confirm stationary capture under the intended headset lifecycle configuration if unattended operation is needed.

Local headset consent, remote acquisition stop/resume and the subsequent release of the app's Camera2 client were exercised. Platform tracking and system power remain independent.
