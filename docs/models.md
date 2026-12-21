# Local vision profiles

The input to every profile is a decoded RGB frame in HWC order with unsigned 8-bit channels. Select one profile per frame. The engine does not open cameras, move devices, contact an inference service or fetch missing weights.

| Profile | Output | Interpretation |
| --- | --- | --- |
| `demo` | Red, green and blue components and an RGB mask | Checks framing, overlays and tracking. A score of 1 denotes a color rule match. |
| `hog` | Person boxes from the OpenCV HOG pedestrian detector | Scores are sigmoid-transformed SVM margins. Best suited to upright people. Frames below the 64 × 128 detection window after resizing give no boxes. |
| `segformer` | ADE20K semantic mask and boxes around connected foreground regions | Regions belonging to adjacent objects of the same class may merge. Scores average the winning class probabilities over each region. |
| `depth` | Monocular indoor depth estimate | Learned estimate from RGB. Keep it separate from calibrated sensor depth. |
| `scene` | Both SegFormer and depth outputs | Runs both models on the same input frame. Requires both snapshots. |

Boxes use original RGB pixel coordinates `[left, top, right, bottom]` with exclusive right and bottom bounds. Each result contains at most 64 boxes. Compare scores only within the same profile. The segmenter ignores common background classes when extracting boxes, keeps regions with mean confidence at least 0.4, and retains the complete color mask. Both color and semantic regions require at least four pixels and approximately 0.1% of their analysis grid. The mask is a visualization. Monocular depth uses a separate float32 plane aligned with the RGB grid. No profile authorizes movement.

## Exposure and confidence

HOG, SegFormer and scene profiles return `quality` computed on the original RGB frame. The luma percentiles (5, 50 and 95) use a 0–255 scale. Black and white fractions count values up to 8 and from 247 respectively. These diagnostics describe pixels, not lux.

* `too_dark` (p95 below 16) and `overexposed` (p05 above 239) suppress all boxes and invalidate presence signals.
* `low_contrast` (p95 minus p05 below 16) requires a score of 0.65.
* `low_light` (median below 55) uses bilateral noise reduction and a bounded tone curve with gain up to 3. The display threshold is 0.60, or 0.50 if p05 exceeds 8 and p95 is below 247. The automation threshold stays at 0.60 or higher. If more than half the frame is clipped or exposure is unusable, `limited_view` prevents automation signals, including false absence reports.
* `ok` keeps the standard threshold of 0.40.

In low light or low contrast at least half the pixels in a box must retain detail outside the clipped tails. `rejected` counts discarded proposals. Only detection and segmentation receive the corrected input. Motion, depth and the preview use original pixels. The segmentation mask can contain regions discarded from the detection list. A confident region label can still be wrong, especially in dark rooms.

## Weights and execution

NumPy and OpenCV suffice for `demo` and `hog`. For the other profiles, install the module's `models` dependency group in the host environment and provision the following trusted snapshots locally. Model files remain outside this repository.

| Hugging Face model | Pinned snapshot |
| --- | --- |
| `nvidia/segformer-b0-finetuned-ade-512-512` | `489d5cd81a0b59fab9b7ea758d3548ebe99677da` |
| `depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf` | `8078d68a9c75a972131914f6afd0c1723be0da7f` |

The engine checks `HF_HUB_CACHE` or `$HF_HOME/hub`, defaulting to `~/.cache/huggingface/hub`. Each directory `models--<owner>--<model>/snapshots/<revision>/` must resolve both `config.json` and `model.safetensors`. The catalog checks packages and files without loading weights. First use loads the selected model into a process cache. Missing snapshots make profiles unavailable and the engine raises an error if requested. A corrupt snapshot can still fail at load time. The engine never substitutes a demo result.

SegFormer receives a 512 × 512 frame. Depth Anything uses a longest side of 518 pixels with both dimensions rounded to a multiple of 14. Both use ImageNet normalization. Serialize calls through the host pipeline and measure latency for each deployment before choosing the analysis frequency.

## Device selection

Set `VISION_DEVICE=auto` (default), `cpu` or `cuda` on the Vision process. OpenCV profiles run exclusively on CPU. For local neural profiles, auto and cuda try CUDA when available. They use inference mode, automatic FP16 mixed precision on CUDA and FP32 softmax and depth output. The cache keys include model, snapshot and device. An unavailable CUDA runtime, failed CUDA probe or inference failure selects CPU. On inference failure the engine retries the whole profile once on CPU, preserving error reporting if that also fails. Once degraded it stays on CPU for its lifetime. Recreate the pipeline after fixing CUDA.

Per-frame diagnostics include `requested_device`, actual `device`, `precision` and `fallback`. The status field `compute` reflects the engine state and starts on CPU until first neural inference. Capture, decoding, tracking and preview generation stay on CPU. A GPU label describes model execution only. See [measurements](performance.md).

## Offline verification

From this repository with the Venom environment activated, run the following command. The optional snapshot test is strict when enabled and requires both models.

```sh
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  VISION_TEST_LOCAL_MODELS=1 python -m pytest -q tests/test_inference.py
```

All inputs are synthetic. This verifies model loading, output shapes, numeric validity and overlay coordinates. It does not evaluate detection accuracy or distance errors on a physical camera.
