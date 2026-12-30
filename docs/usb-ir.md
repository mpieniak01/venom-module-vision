# Windows USB colour and infrared

The provider runs from the Venom WSL checkout and opens a single USB pair on the Windows host through Windows PowerShell 5.1 and WinRT. This version targets the dual-interface USB camera with ID `0c45:6375`, NV12 colour and L8 infrared. It refuses ambiguous pairs. Both readers are opened within a single WinRT source group, in shared read mode by default. An explicit `--mode exclusive` reserves the camera during the command. Do not select exclusive capture during Windows Hello sign-in. A named Windows mutex prevents simultaneous Venom WinRT providers; every capture has a bounded lifetime. Windows camera permission for desktop apps and WSL interop are required.

## Live preview

In Windows PowerShell, with the local Vision API running, use

```powershell
function Start-VenomUsbVision {
    wsl.exe -d Ubuntu-Venom -u ubuntu --cd /home/ubuntu/venom/modules/venom-module-vision --exec /home/ubuntu/venom/.venv/bin/python -m scripts.usb_ir @args
}
Start-VenomUsbVision live --remote
```

Paste the temporary view key into **Vision → Na żywo**. Stop with Ctrl+C. For a finite local test without sharing the preview, run `Start-VenomUsbVision live --frames 8`. The [provider settings](providers.md) for profile, remote preview and opt-in automation apply. The default and maximum submission rate is 10 pairs/s. Actual capture and preview rates depend on the USB transport, WinRT and local inference. The `rgbd` source represents the USB multi-stream slot, including pairs without a depth channel.

Windows supplies SystemRelativeTime timestamps on one clock. Up to three recent distinct frames per channel are considered for each pair. A measured skew above 35 ms, missing source or missing timestamp cannot produce a pair. This is a transport threshold; exposure synchronization and a stereo-specific threshold require independent measurements. The cameras retain their own exposure timing. Each frame is scaled to fit 640 × 480 with padding, preserving aspect ratio. Without calibration the views are synchronized in time only. Neither images nor sensor identifiers are written to disk by the provider. A saved profile contains a hash of the source IDs and the two native dimensions to reject mismatched profiles. A USB port change may require recalibration.

On a trusted local installation, enable `VISION_USB_AUTO_PREVIEW=true` in the API environment to maintain one shared native RGB/IR capture while the supported hardware is present. The environment flag sets the initial enabled state. The provider tracks local Windows device arrival and removal events and retries an enabled capture when the hardware becomes available. **Refresh cameras** checks physical USB presence again, including if WMI notifications are unavailable. Vision and Smart Life use the same provider state and RGB preview; opening either panel does not start capture. The managed capture renews daily and releases on API shutdown. Calibration can use the managed session. When preview is disabled through either panel, explicit calibration capture remains bounded to five minutes. Robot previews read the existing source sessions. Smart Life can enable its own powered camera preview with `SMART_LIFE_CAMERA_AUTO_PREVIEW=true`.

## Capture diagnostics and operator API

Run `Start-VenomUsbVision probe --frames 10` to enumerate the negotiated native RGB and IR streams, frame rates and measured pair statuses without sending frames. Use `--capture-profile native` to require the known 2592 × 1944 NV12 and 640 × 360 L8 profiles. The synchronized RGB/IR pair still uses the 640 × 480 padded canvas. The shared raw RGB preview is independently refreshed at up to 1600 × 1200 (native aspect ratio), even when the IR sample cannot form a valid synchronized pair.

The Vision operator endpoints under `/api/vision/v1/usb-rgb-ir` expose:

- `GET /devices` returns cached `available` (USB presence), `enabled` (capture requested or explicit session active), `streaming` (fresh RGB frame), `frame_age_seconds` and `preview_rgb`. `?refresh=true` explicitly checks the local PnP inventory.
- `WS /ws` streams state transitions for operator panels over a same-origin WebSocket. The browser uses a cached `GET /devices` fallback only while visible if the upgrade fails.
- `GET /events` streams state transitions via SSE for existing clients.
- `POST /preview` with `{"enabled":true}` or `{"enabled":false}` controls the provider-owned capture shared by both panels.
- `GET /preview.mjpg` and `/preview.jpg` read the same fresh RGB preview without opening the camera.
- `GET /status` returns the lifecycle state, capture status, negotiated stream size/conversion, sample counts, observed valid-pair rate and rolling skew percentiles. The percentiles include measured rejected skew. A missing metric is null.
- `POST /start` with `{"mode":"shared","profile":"preview","fps":10,"ttl_seconds":120}` requests a new capture. The TTL is 1–300 seconds. A successful response includes the session ID and temporary view key. Poll status while starting. Use the existing `/view` endpoint with that key.
- `POST /stop` with `{"session_id":"..."}` requests release of the readers. The state is `stopping` until the process has terminated. A competing start receives HTTP 409, including during termination. Explicit capture does not retry or promote to exclusive mode. The managed shared preview may resume after a manual session ends.

Only an operator can control this source. With no trusted local Windows bridge the capture state is unavailable. The bridge also terminates on stdin EOF, idle timeout or its own session deadline. The live preview is ephemeral. This provider never writes or activates a spatial map.

DEV hardware verification on the local Windows USB 0C45:6375 device (2026-12-29): two short single-group SharedReadOnly runs negotiated 2592 × 1944 NV12 and 640 × 360 L8 at nominal 30 FPS, returning 15/15 valid pairs. Measured skew ranged from 3.86 to 28.07 ms. Frames were discarded after in-memory geometry/status checks. These samples do not qualify sustained 10 FPS capture or stereo geometry. Windows Hello sign-in after capture and exclusive-mode behavior with the new bridge await an operator check.

## Optical calibration

1. In a fresh checkout, create the output folder with `wsl.exe -d Ubuntu-Venom -u ubuntu --cd /home/ubuntu/venom/modules/venom-module-vision --exec mkdir -p test-results`. From the same PowerShell session, run `Start-VenomUsbVision board --out test-results/usb-board.pdf` to create a new A4 target under the Vision module's `test-results/` directory. The command preserves existing files. Print at actual size, with scaling disabled. Measure a square (22 mm by default). Use matte paper with black ink or toner that remains dark in infrared. Monitor displays are often invisible in IR. If needed, choose the same `--square-mm` value for both commands.
2. Run `Start-VenomUsbVision calibrate --out test-results/usb-rig.json`. Show the entire flat target, including a white margin around the 8 × 7 squares. Hold still for each sample. Move and tilt it after the Polish confirmation. Cover the centre and the edges at different distances. Keep the two sensors fixed. The provider needs ten distinct poses in both streams. The default time limit is 180 seconds. Increase it with `--seconds 300`.
3. Run `Start-VenomUsbVision live --remote --rig test-results/usb-rig.json`. Keep the JSON outside version control, for example use an existing `test-results/` directory in all commands. Reuse an existing calibration only with the same physical pair and optics. Regenerate after changing mounting or focus.

The solver uses 7 × 6 inner corners in each view, fits a pinhole model and distortion for each camera, and estimates their relative transform. RMS reprojection error above one pixel rejects the fit. Board poses are discarded after solving. A failed trial produces no new profile. No image is transmitted during calibration.

Rectification aligns corresponding epipolar lines. Parallax remains, so an RGB pixel and the same IR pixel need not represent the same point. Infrared intensity alone does not measure range. The provider never creates a depth map or claims metric object distances. A scene model can still produce relative depth from RGB.

## Guided calibration in Vision

Open **USB RGB–IR · camera and calibration** in Live or in a scan session that includes USB. The camera controls use the same local operator API and request the known native profile. For a manually started capture, the session expires after five minutes and Stop releases the readers immediately. The automatic shared preview uses a managed daily capture with renewal; the calibration controls cannot stop it. To release the managed readers and use manual capture, disable the USB camera from the Vision or Smart Life panel. Prepare the printed target before starting. Closing the workspace hides the preview. Camera capture and a spatial scan session have independent lifecycles.

1. Print the 8 × 7 square board (7 × 6 inner corners) from the PDF control. Enter its measured square size in integer millimetres, 10–23 mm. Keep the sensors fixed throughout the trial.
2. Begin a guided trial and add fresh, complete paired observations. The sharpness indicator is Laplacian variance in the board region (minimum 20, provisional DEV threshold). Duplicate poses are rejected. The fit requires at least ten unique poses, a centre cell and both horizontal and vertical edges in a 3 × 3 grid for each channel. The grid excludes resize padding. Move and tilt the board; vary its distance. Up to 30 poses are retained in memory until fitting or capture termination.
3. Fit the profile, requiring joint reprojection RMS ≤ 1 px. The geometry is fitted in the padded 640 × 480 preview coordinates. Neither the saved candidate nor the rectified images supply depth.
4. Collect three or more independent board poses at measured distances of 0.15–5 m (separated by at least 3 cm). Measure from the RGB optical centre to the board centre; use new placements. The software computes per-channel reprojection and epipolar residual RMS, all ≤ 1 px, plus an independent distance residual. The provisional DEV distance tolerance is 3 cm or 5% of the measured distance, whichever is larger. A failing check prevents saving. These thresholds permit a candidate only.
5. Save the optical candidate to the private Vision module state. It contains schema version, fitted RGB/IR intrinsics and distortion, relative rigid transform, source fingerprint and native sizes, NV12/L8 format, preview size, coverage, fit count and independent check results. No target images are persisted.
6. Select a stored candidate and switch between raw (unrectified) and rectified previews. The dashed polygon approximates the common valid image support, excluding padding. It is not a correspondence map; residual parallax depends on scene distance. The RGB object labels are W1 local tracks only. Export the rig JSON for the existing CLI `live --rig` workflow. Invalidate the stored candidate after changes in lens focus, mounting or camera geometry; matching device/size alone does not establish continued validity.

### Station position

A separate survey is needed to place a fixed camera in a common space. Select a stored optical candidate and fill the JSON template. Record:

- `frame_id`, `frame_revision` and `station_id`, identifying a right-handed metric reference frame and station;
- at least six noncoplanar distinct FIT points in `fit` and at least three independent CHECK points in `check`, each with `world_m:[x,y,z]` and `pixel:[u,v]` in the **unrectified RGB 640 × 480 padded view**;
- an independently surveyed `reference_pose` with that frame, translation in meters and camera-to-world optical XYZW quaternion (optical axes right/down/forward).

The solver checks distinct measured and pixel points, positive depths and 3D geometry. It fits RGB PnP, evaluates untouched CHECK points, compares position/orientation against the supplied reference and reports approximate pinhole FOV, fit and check RMS, check P95, position and angular errors. A candidate requires FIT/CHECK RMS ≤ 1 px, position error ≤ 0.10 m and angle error ≤ 5°. Candidate files include the optical-profile digest and survey. Invalidating the optical candidate invalidates its dependent station calibration. This path does not apply the station pose to live frames automatically.

The operator endpoints under `/api/vision/v1/usb-rgb-ir/calibration` are:

| Method | Path | Request |
|---|---|---|
| GET | /status | Current in-memory trial and quality, coverage and checks |
| GET | /board?square_mm=22 | A4 PDF bytes, base64 JSON |
| POST | /begin | session_id, square_mm |
| POST | /sample, /solve, /save | session_id |
| POST | /check | session_id, distance_m |
| GET | /profiles, /profiles/{profile_id} | List current candidates / read profile |
| POST | /align | session_id, profile_id or null |
| POST | /invalidate | profile_id |
| POST | /station | station survey JSON (max. 32 KiB) |

The trial requires a fresh paired sample and the same capture session; capture termination frees trial data. Profile writes are immutable and atomic. Invalidated profiles are excluded from active selection. None of these candidates activate spatial maps, establish real depth or qualify a globally located observation. B2 remains pending until two independent optical and station procedures are run physically in day, dim-light and IR conditions.
