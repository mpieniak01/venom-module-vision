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

## Capture diagnostics and operator API

Run `Start-VenomUsbVision probe --frames 10` to enumerate the negotiated native RGB and IR streams, frame rates and measured pair statuses without sending frames. Use `--capture-profile native` to require the known 2592 × 1944 NV12 and 640 × 360 L8 profiles. The preview still uses the 640 × 480 padded canvas.

The Vision operator endpoints under `/api/vision/v1/usb-rgb-ir` expose:

- `GET /status` returns the lifecycle state, capture status, negotiated stream size/conversion, sample counts, observed valid-pair rate and rolling skew percentiles. The percentiles include measured rejected skew. A missing metric is null.
- `POST /start` with `{"mode":"shared","profile":"preview","fps":10,"ttl_seconds":120}` requests a new capture. The TTL is 1–300 seconds. A successful response includes the session ID and temporary view key. Poll status while starting. Use the existing `/view` endpoint with that key.
- `POST /stop` with `{"session_id":"..."}` requests release of the readers. The state is `stopping` until the process has terminated. A competing start receives HTTP 409, including during termination. No automatic retry or promotion to exclusive mode occurs.

Only an operator can control this source. With no trusted local Windows bridge the capture state is unavailable. The bridge also terminates on stdin EOF, idle timeout or its own session deadline. The live preview is ephemeral. This provider never writes or activates a spatial map.

DEV hardware verification on the local Windows USB 0C45:6375 device (2026-12-29): two short single-group SharedReadOnly runs negotiated 2592 × 1944 NV12 and 640 × 360 L8 at nominal 30 FPS, returning 15/15 valid pairs. Measured skew ranged from 3.86 to 28.07 ms. Frames were discarded after in-memory geometry/status checks. These samples do not qualify sustained 10 FPS capture or stereo geometry. Windows Hello sign-in after capture and exclusive-mode behavior with the new bridge await an operator check.

## Optical calibration

1. In a fresh checkout, create the output folder with `wsl.exe -d Ubuntu-Venom -u ubuntu --cd /home/ubuntu/venom/modules/venom-module-vision --exec mkdir -p test-results`. From the same PowerShell session, run `Start-VenomUsbVision board --out test-results/usb-board.pdf` to create a new A4 target under the Vision module's `test-results/` directory. The command preserves existing files. Print at actual size, with scaling disabled. Measure a square (22 mm by default). Use matte paper with black ink or toner that remains dark in infrared. Monitor displays are often invisible in IR. If needed, choose the same `--square-mm` value for both commands.
2. Run `Start-VenomUsbVision calibrate --out test-results/usb-rig.json`. Show the entire flat target, including a white margin around the 8 × 7 squares. Hold still for each sample. Move and tilt it after the Polish confirmation. Cover the centre and the edges at different distances. Keep the two sensors fixed. The provider needs ten distinct poses in both streams. The default time limit is 180 seconds. Increase it with `--seconds 300`.
3. Run `Start-VenomUsbVision live --remote --rig test-results/usb-rig.json`. Keep the JSON outside version control, for example use an existing `test-results/` directory in all commands. Reuse an existing calibration only with the same physical pair and optics. Regenerate after changing mounting or focus.

The solver uses 7 × 6 inner corners in each view, fits a pinhole model and distortion for each camera, and estimates their relative transform. RMS reprojection error above one pixel rejects the fit. Board poses are discarded after solving. A failed trial produces no new profile. No image is transmitted during calibration.

Rectification aligns corresponding epipolar lines. Parallax remains, so an RGB pixel and the same IR pixel need not represent the same point. Infrared intensity alone does not measure range. The provider never creates a depth map or claims metric object distances. A scene model can still produce relative depth from RGB.
