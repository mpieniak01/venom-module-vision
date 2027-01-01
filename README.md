# Venom Vision

Requires a Venom host with module ABI 1.12.0 (introduced by the Vision integration). Update the host before upgrading this module.

[Polski](README_PL.md) · [Adapters](docs/adapters.md) · [Models](docs/models.md) · [Motion](docs/motion.md) · [Benchmarks](docs/performance.md) · [USB RGB + IR](docs/usb-ir.md) · [Camera2 depth](docs/calibration.md#native-quest-3-capture) · [Xiaomi](docs/providers.md#xiaomi-through-smart-life)

[Mission planner, live object matching and floor grid](docs/missions.md)

Mission previews include footprint-aware Quest and H40 corridor hypotheses for Rider Pi and Loona, with independent source frames and a hypothetical H40 scale. See the [implementation status](docs/missions.md#implementation-and-deployment-status) for field qualification.

Venom Vision is an optional module for local object detection, semantic segmentation, depth and motion analysis. The Simulation and files tab compares up to four sources, steps through a sequence and accepts JPEG, PNG, MP4 and WebM files that the browser can decode. The browser samples video every 200 ms of media time and sends only selected frames to the configured Venom API. Playback slows down when analysis takes longer.

The eight source profiles cover Xiaomi C500 Pro, USB RGB, USB RGB-D with infrared, Meta Quest stereo, Rider-Pi, Loona, decoded IP video and recordings. Profile buttons generate synthetic frames. A profile describes an input contract and does not indicate that a device is online. Vision can manage the local USB RGB/IR provider and request camera power through Smart Life. It does not scan networks or open robot pilot sessions. Smart Life owns PTZ, XR owns headset capture, and the respective robot modules own robot motion. Providers can import the adapters or submit already acquired frames to the API.

[Camera results and remaining field checks](docs/field-checks.md)

## Natural room calibration

Open the room calibration wizard in Vision. Take a new Xiaomi scene photograph with a stationary head and record the known camera settings. Mark the rug rectangle and enter its two measured sides in centimetres. Select Rider-Pi or Loona, place the robot manually at the indicated point and heading, measure its distance to the cabinet and capture a separate photograph from its camera. Mark the four corners of the visible cabinet front. The drawer-bank width and right-door width are separate shared measurements, with a common height for coplanar fronts. Natural control segments and a tape in the image are optional checks. Correct measurements or repeat captures, then save the local room profile and export the dimensions.

See [the natural calibration contract](docs/calibration.md#natural-room-calibration) for camera metadata, measurement instructions and validation limits.

## Enable in Venom

1. Place this repository in `modules/venom-module-vision` under the Venom checkout. Use Python 3.13 or later with the dependencies in `pyproject.toml`. Install the optional `models` group and provision the [local snapshots](docs/models.md) for semantic analysis. Keep a single OpenCV distribution in the environment.
2. Append `manifest:/absolute/path/to/venom/modules/venom-module-vision/module.json` to `API_OPTIONAL_MODULES`, preserving existing entries. Set `NEXT_PUBLIC_FEATURE_VISION=true` before generating the frontend.
3. Run `npm run prepare` in the host's `web-next`, rebuild the frontend and reload the API through the host's normal deployment procedure. Open `/vision`. The module is disabled by default.

## Live panels

Open **Venom Vision → Live** at `/vision`. The grid separates device availability, camera enablement and fresh shared images. A configured Xiaomi camera or managed USB RGB/IR camera can be enabled from its card. The same producer serves Vision and Smart Life; leaving a panel detaches its viewer. Provider status uses WebSocket updates and a visible-panel cache fallback. **Refresh cameras** explicitly checks known devices. The page never starts robot pilot sessions.

Set the default live view above the grid or choose a model on each source card. Raw bypasses Vision inference, depth estimation and tracking. Source settings honor the sender’s model request. All sessions of a source share its selection. The API stores these choices in `~/.config/venom/vision-live.json`. Offline jobs, trusted automation and on-device settings remain independent.

To reuse an existing preview, in another tab of the same browser and Venom origin, open Smart Life, Pilot, Rider-Pi, Loona or Venom XR. Start the existing preview and select **Vision**. The control panel samples its own video, posts one JPEG at a time to `POST /api/vision/v1/live` and shares fresh results via BroadcastChannel. Other open pages on the same origin can receive these results. Close the preview or switch off Vision to stop sharing. Xiaomi tracking requires selecting an object in Smart Life or Pilot. XR overlays also work in the headset. A different browser or headset does not share the PC's tabs.

The live grid shows available cameras and up to 12 live views, including four private view keys. Expand a feed or use **Available only** to hide inactive sources. Stale frames disappear independently. In the native Quest panel, choose analysis without publication, private sharing with a temporary view key, or operator sharing. Operator sharing automatically appears in both Vision and Smart Life. The private key can be entered in Vision and is kept only in the open live panel. Stopping the headset session clears its shared preview; if the transport is lost, the previous preview expires after 2.5 seconds. The older XR client still accepts its original view-key workflow. See [Quest protocol](docs/providers.md#native-quest-camera).

In the Quest camera settings, the native stereo launcher exposes 640 × 640 and 1280 × 1280 profiles and the configurable CUDA/CPU matcher. The separate [Venom Quest Scan](https://github.com/mpieniak01/venom-module-xr/tree/main/quest-scanner) app supplies native Environment Depth, RGB and pose. With explicit headset consent, **Quest measurements** in Vision and Smart Life can pause or resume each granted modality, including all at once. STOP confirmation comes from the headset; its operating system manages system tracking and sleep. See the [provider protocol](docs/providers.md#quest-environment-observations) and [qualification limits](docs/field-checks.md#quest-camera-and-native-depth).

Compatible Loona and Rider modules expose camera controls in both panels. Loona privacy changes require a stopped, reserved pilot; disabling camera or microphone closes the shared media session. Rider uses its native Pi camera-pipeline contract. Device availability, sensor enablement and fresh images are reported independently.

For [USB, RTSP or packet providers](docs/providers.md) use `--remote`. Enter the temporary view key at `/vision`. The API holds the last shared result in memory for up to 2.5 seconds and reads it through `POST /api/vision/v1/view` with `X-Vision-View`. Live analysis requires RGB. The auto profile uses local SegFormer when provisioned, otherwise HOG. Set `VISION_DEVICE=auto`, `cpu` or `cuda` on the API. See [calibration](docs/calibration.md) for stereo and RGB-D measurements. The optional [CUDA libSGM stereo backend](docs/calibration.md#optional-cuda-stereo-matcher-libsgm) supports configurable matching and automatic CPU fallback. A monocular WebXR feed alone cannot provide stereo measurements.

Only explicitly trusted providers can publish Smart Life metadata. Configure the API and USB, Xiaomi or RTSP provider with the same private `VISION_AUTOMATION_TOKEN` of at least 32 ASCII characters and start the provider with `--automation`. Never enter the secret in a browser. Ordinary panel previews, generated scenes and file playback do not trigger rules.

## Analyze a frame

The API exposes `GET /api/vision/v1/status` for the registry, `GET /api/vision/v1/schema` for the input JSON schema and `POST /api/vision/v1/analyze` for one sample. The following example generates a demonstration frame locally.

```python
from venom_module_vision.pipeline import Pipeline
from venom_module_vision.sources import Packet

pipeline = Pipeline()
packet = Packet(source_id="rgbd", session_id="desk", sequence=1, captured_ms=0)
result = pipeline.analyze(packet)
print(result["camera"], result["objects"])
```

Supply `rgb` as raw base64 JPEG or PNG for an external frame. Use a new session per stream and after reconnects. Sequence numbers start at one. Capture times use a common clock in milliseconds. Timestamps for auxiliary streams must fit a 35 ms window including RGB. The API accepts up to 12 MiB of JSON, 6 MiB per encoded image, 64 to 1920 pixels per side and 2,073,600 pixels total per image. All streams in a packet must have the same dimensions.

The default `demo` profile identifies colored regions. Select `segformer` for semantic regions, `hog` for upright people, `depth` for monocular estimation or `scene` for both learned models. The preview distinguishes aligned millimetre sensor data, calibrated rectified stereo and learned estimates. Object distances use the median of valid central samples only for sensor and stereo data. Missing measurements produce `null`. Synthetic distances describe the generated scene.

Detection profiles in the API publish bounded W1 object memory in `diagnostics.object_states`. Use the returned memory key to read aging between frames. See the [W1 HTTP contract](docs/motion.md#http-contract).

The [perception planning interface](docs/perception-planning.md) evaluates temporal hypotheses and prioritizes requests for missing observations in a read-only operator dry run.

Tracking is local to one process. Route a stream to the same worker. The pipeline holds up to 24 tracker states and evicts idle sessions on the next analysis after 60 seconds. It keeps the previous grayscale view and tracks in memory. It does not archive input media. Four HTTP requests can be in flight, with one serialized inference at a time. Discard old frames rather than building a queue. HTTP 409 indicates stale sequence or time, 413 a large packet, 415 a wrong media type, 422 invalid input, 429 backpressure and 503 unavailable analysis.

Offline research on cross-camera appearance uses [V21 spatial foreground evidence](docs/V21_SPATIAL_EVIDENCE.md), [V20 stable visible regions and foreground evidence](docs/V20_PARTIAL_EVIDENCE.md), [V19 contour recovery and mask stability](docs/V19_CONTOUR_STABILITY.md), [V18 adaptive masks](docs/V18_ADAPTIVE_MASKS.md), and [V17 selective handoff](docs/V17_BUDGETED_HANDOFF.md).

The [spatial map exchange](docs/spatial-map.md) supports operator import, inspection and activation of versioned maps with explicit source provenance and qualification state.
The [stored world context](docs/perception-planning.md#stored-world-context-m11m12) links the map evidence, room bindings, local calibrations and confirmed observation memory to the operator panel and private chat.

M15 adds [independent mobile transform review](docs/mobile-transforms.md) and [static occupancy maintenance diagnostics](docs/map-maintenance.md).
The [scan session API](docs/scan-sessions.md) and [operator scanning guide (PL)](docs/scan-operator.md) cover H40, Quest and recorded USB RGB-D acquisition, catalogue staging and control-point registration.

## Offline validation

From this repository with the Venom environment and test dependencies active, run the following. Set `VISION_TEST_LOCAL_MODELS=1` for strict tests of the two cached snapshots. The native Rider contract test needs the sibling Rider package.

```sh
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python -m ruff check .
python -m ruff format --check .
python -m pytest -q --cov=venom_module_vision --cov-report=term-missing tests
python -m scripts.check_host
python -m scripts.benchmark --sources 1 4 8 --frames 30
```

The host check requires the Venom checkout, installed web dependencies, Playwright Chromium and FFmpeg with libvpx. It generates a temporary frontend registry, loads this module alone in the real backend registry and runs the React panel against an ephemeral loopback API. It writes a synthetic screenshot to `test-results/panel.png` and shuts the fixture down. The standalone mock test is `node tests/web/panel.cjs`. No physical device is required.


Robot recognition compares the current view with local references saved by `save_reference(label, rgb, bbox)` in `~/.local/share/venom/vision/robots`. A match indicates visual similarity to a registered view. It cannot verify device identity.
