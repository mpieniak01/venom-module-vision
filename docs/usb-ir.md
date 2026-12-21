# Windows USB colour and infrared

The provider runs from the Venom WSL checkout and opens a single USB pair on the Windows host through Windows PowerShell 5.1 and WinRT. This version targets the dual-interface USB camera with ID `0c45:6375`, NV12 colour and L8 infrared. It refuses ambiguous pairs. The device is opened for shared read access during an explicit command. Windows camera permission for desktop apps and WSL interop are required.

## Live preview

In Windows PowerShell, with the local Vision API running, use

```powershell
function Start-VenomUsbVision {
    wsl.exe -d Ubuntu-Venom -u ubuntu --cd /home/ubuntu/venom/modules/venom-module-vision --exec /home/ubuntu/venom/.venv/bin/python -m scripts.usb_ir @args
}
Start-VenomUsbVision live --remote
```

Paste the temporary view key into **Vision → Na żywo**. Stop with Ctrl+C. For a finite local test without sharing the preview, run `Start-VenomUsbVision live --frames 8`. The [provider settings](providers.md) for profile, remote preview and opt-in automation apply. The maximum rate here is 10 pairs/s. The `rgbd` source represents the USB multi-stream slot, including pairs without a depth channel.

Windows supplies timestamps on one clock. Pairs with skew above 35 ms are skipped. The cameras retain their own exposure timing. Each frame is scaled to fit 640 × 480 with padding, preserving aspect ratio. Without calibration the views are synchronized in time only. Neither images nor sensor identifiers are written to disk by the provider. A saved profile contains a hash of the source IDs and the two native dimensions to reject mismatched profiles. A USB port change may require recalibration.

## Optical calibration

1. In a fresh checkout, create the output folder with `wsl.exe -d Ubuntu-Venom -u ubuntu --cd /home/ubuntu/venom/modules/venom-module-vision --exec mkdir -p test-results`. From the same PowerShell session, run `Start-VenomUsbVision board --out test-results/usb-board.pdf` to create a new A4 target under the Vision module's `test-results/` directory. The command preserves existing files. Print at actual size, with scaling disabled. Measure a square (22 mm by default). Use matte paper with black ink or toner that remains dark in infrared. Monitor displays are often invisible in IR. If needed, choose the same `--square-mm` value for both commands.
2. Run `Start-VenomUsbVision calibrate --out test-results/usb-rig.json`. Show the entire flat target, including a white margin around the 8 × 7 squares. Hold still for each sample. Move and tilt it after the Polish confirmation. Cover the centre and the edges at different distances. Keep the two sensors fixed. The provider needs ten distinct poses in both streams. The default time limit is 180 seconds. Increase it with `--seconds 300`.
3. Run `Start-VenomUsbVision live --remote --rig test-results/usb-rig.json`. Keep the JSON outside version control, for example use an existing `test-results/` directory in all commands. Reuse an existing calibration only with the same physical pair and optics. Regenerate after changing mounting or focus.

The solver uses 7 × 6 inner corners in each view, fits a pinhole model and distortion for each camera, and estimates their relative transform. RMS reprojection error above one pixel rejects the fit. Board poses are discarded after solving. A failed trial produces no new profile. No image is transmitted during calibration.

Rectification aligns corresponding epipolar lines. Parallax remains, so an RGB pixel and the same IR pixel need not represent the same point. Infrared intensity alone does not measure range. The provider never creates a depth map or claims metric object distances. A scene model can still produce relative depth from RGB.
