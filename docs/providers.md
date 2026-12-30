# Sending local frames to Vision

Run a provider only on the machine hosting the Venom API. Use the module root and activate the Venom Python environment. No camera opens on module import, browser navigation or API startup. The CLI opens just the selected source. Stop it with Ctrl+C, or set a finite `--frames` limit. Follow local permissions for camera use.

| Input | Example |
| --- | --- |
| USB color camera | `python -m scripts.provider usb --index 0 --remote` |
| RTSP camera | `python -m scripts.provider rtsp --profile scene --remote` |
| Calibrated RGB-D or Quest data | `python -m scripts.provider packets --profile scene --remote < stream.jsonl` |

For RTSP, provide `VISION_RTSP_URL` to the process through a trusted environment. Use an OpenCV build with the FFmpeg backend and the required codecs. Only RTSP or RTSPS URLs are accepted. Avoid persistent shell history, debug logging and shared terminals when configuring credentials. Network access is from this explicit process. Neither the camera URL nor the USB index goes to Venom.

`packets` reads one Vision JSON record per line from standard input. Supply a [calibrated](calibration.md) RGB-D or Quest stream from a local process or file with increasing sequence and capture time, a consistent source and a single input session. The source owner handles acquiring depth, optical synchronization and calibration. The CLI validates the packet contract and preserves image streams and timestamps. Every invocation sets a new random session ID and its chosen analysis profile.

## Analysis and display

The producer issues direct POST requests to `http://127.0.0.1:8800/api/vision/v1/live`. It ignores proxy settings and stops on redirects or HTTP errors except 429, where it skips the current frame. The default `--profile auto` selects SegFormer if provisioned, otherwise HOG. Explicit choices are `hog`, `segformer` and `scene`. See [model provisioning](models.md). The default submission limit is 2 FPS. Use `--fps` between 0.1 and 30. The live camera reader keeps one newest frame, timestamps decoded images at host receipt and sends JPEG at the original size. The input must satisfy Vision's size limits. Configure unsupported modes at the source. The command does not control camera motion.

For display, use `--remote` from an interactive terminal. Paste the per-run view key shown there into **Vision** at `/vision`. Treat it as a secret, use a trusted connection and avoid terminal recording. The view key travels in `X-Vision-View` and is unrelated to the automation credential. The shared result expires after 2.5 seconds without a new submission. Without the flag the CLI submits for analysis only, unless automation is explicitly enabled.

## Optional Smart Life signals

For a trusted live USB, Xiaomi or RTSP feed, provision the **same random secret** in the API and provider environments as `VISION_AUTOMATION_TOKEN` (at least 32 printable ASCII characters, no surrounding whitespace). Start the producer with `--automation` to send it in `X-Vision-Automation` only to the loopback API. The CLI never prints this credential. Never paste it into the browser. The option enables metadata for configured Smart Life rules. Verify those rules before activating it. The CLI rejects automation on replayable standard input.

The test suite substitutes both the camera and local HTTP transport. It exercises packet conversion, credentials, non-interactive rejection, HTTP overload, redirects and stream cleanup without opening cameras, connecting to a network or running rules.

## Xiaomi through Smart Life

Smart Life is the owner of the configured Xiaomi camera and its shared producer. Both panels consume the existing preview and provider status. Switch camera power from either panel. For a CLI reader, choose the configured camera entity in Smart Life and supply its identifier, for example `python -m scripts.provider xiaomi --entity switch.cam --frames 8`. Replace the example ID with the camera's actual ID. The provider reads the local Smart Life JPEG stream. It sends no PTZ commands. Use the panel to select a tracking target and stop following.

Add `--automation` to a trusted local provider to allow Smart Life rules to use these readings. The provider sends the private credential only on the Vision POST. In **Smart Life → Automations**, choose a state change, a Vision source, the signal and the target value, then select an existing scene. Save disabled and simulate the rule before enabling it. An automation needs a running provider for that source. Each source ID should have only one trusted publisher.

A detection needs a score of at least 0.60. Each signal needs two consecutive consistent frames from the same session and expires after 2.5 seconds. Unknown or missing observations do not mean absence. Use a boolean for presence, motion or individual categories. Use an integer from 0 to 64 for the object count. Semantic profiles expose chair, door, table, bottle, plant, sofa, car, bicycle, monitor, television, cabinet, curtain, lamp and animal. HOG leaves these category signals unavailable. Browser previews and the native Quest app do not carry the secret. No cameras or rules start when a user opens the Vision tab.


## Managed USB preview state

`GET /api/vision/v1/usb-rgb-ir/devices` reports the cached physical `available` state (`true`, `false` or `null`), the effective `enabled` state (`null` when the hardware is absent or unconfirmed), `streaming` for fresh RGB frames, `frame_age_seconds` and `reason`. The reasons are `unknown`, `unavailable`, `powered_off`, `starting`, `frame_expired`, `capture_failed` and `live`. The supervisor preserves the requested preview preference across a disconnect. An explicit refresh or a device-change notification rechecks physical presence. The operator status WebSocket `/api/vision/v1/usb-rgb-ir/ws` reports transitions without changing the state on each frame. `POST /api/vision/v1/usb-rgb-ir/preview` with `{"enabled":true}` or `{"enabled":false}` controls the existing capture shared by both panels.

## Native Quest camera

The native client negotiates `GET /api/vision/v1/quest/capabilities` before capture. Protocol version 1 advertises `local`, `private`, and `operator` scopes, `stereo_640`, `stereo_1280`, `rgb_640`, and `rgb_1280` profiles, and the 12 MiB JSON limit. Submit to `POST /api/vision/v1/quest/live` with both `X-Vision-Quest-Scope` and `X-Vision-Quest-Profile`. The response echoes `quest_scope` and `quest_profile`. Each scope or capture profile change starts a new session. Stereo packets contain equal-sized 640² or 1280² images with Camera2 calibration and both exposure timestamps. RGB packets omit the stereo fields. Returned image coordinates retain the decoded image size.

- `local` returns analysis to the sender without sharing, observation history or automation signals.
- `private` requires `X-Vision-View` with a 32-character hexadecimal key. A viewer with the same key can read the fresh result through `POST /api/vision/v1/view`. Private sessions never appear in operator status or aggregated previews.
- `operator` requires existing Venom operator transport authorization. The current frame can appear in the operator-only Vision and Smart Life panels through cached `/camera-previews` or `/quest/preview.mjpg`. The operator `/quest/status` or `/quest/ws` reports availability, enablement, streaming, frame age in seconds and a reason. No ADB device discovery is performed. Without current evidence the status becomes unknown.

Use `POST /api/vision/v1/quest/stop` with `session_id` and `scope` and the matching authorization or private key. STOP invalidates the corresponding preview and pending publication. Closed session identifiers are retained for 15 minutes. A shared frame expires 2.5 seconds after receipt even if the headset disconnects without STOP. The old `/live` route retains its original packet and view-key compatibility. New senders use `/quest/live` so an older API cannot accidentally accept an explicitly scoped packet as a legacy public preview.

An active native operator sender using `stereo_640` or `stereo_1280` can advertise `X-Vision-Quest-Profile-Control: 1`. Operator status then reports `profile`, `profile_control` and `requested_profile`. An authorized `PUT /api/vision/v1/quest/profile` accepts the current `session_id` and `profile` (`stereo_640` or `stereo_1280`). A pending selection is delivered as `quest_requested_profile` in a fresh response to that session, expires after ten seconds, and is confirmed by the new stream's profile and session ID. Local, private, RGB-only, stopped and older senders cannot receive profile requests.

## Quest environment observations

The OpenXR operator can optionally grant remote acquisition control for the selected RGB/depth/pose modalities. A grant is per explicit local consent; the browser cannot create a grant or expand its modalities. `GET /api/vision/v1/quest/control` reads the cached command and confirmed sensor state; `PUT /api/vision/v1/quest/control` accepts the desired RGB/depth/pose booleans and an optional expected revision. Both panels receive these same states through `/quest/status` and `/quest/ws`. An idle authorized device stays available even when it sends no image. A pending stop is confirmed only when the device reports the corresponding revision with all requested sensors released.

The operator-authorized native app calls `POST /api/vision/v1/quest/control/poll` with its per-consent identifier, actual modality flags, lifecycle state, current applied revision and selected initial modality ceiling. A ten-second lease expires without device acknowledgement. A requested sensor change must be confirmed within twelve seconds even when the device keeps polling; otherwise the grant is retired and both panels report a control timeout. Revoked or expired grants cannot resume; a new local consent is required. Controlled observations contain `control_id` and `control_revision` and use a new capture session when the requested mode changes. Older revisions cannot republish images or frozen references. The device stops Camera2 and the requested depth acquisition while off. The headset's system tracking, OS camera use and power state are outside this contract. The separate `raw` live-analysis profile controls host inference independently.

The OpenXR provider uses its own version 1 contract (`GET /api/vision/v1/quest/environment-schema`). An authorized operator session posts to `/api/vision/v1/quest/environment-observation` after capture consent. Each envelope has a session, increasing sequence and tracking epoch, with independently optional RGB, depth and pose records. Every supplied record identifies its own clock domain and time kind. Nanoseconds and their uncertainty are decimal strings, or omitted when unknown. Predicted pose time is independent of RGB exposure and depth sample times. Width, height, validity, coordinate frame and available calibration are supplied by the provider. A changed capture session or tracking epoch must not reuse observations from an earlier one.

This synthetic depth-only envelope illustrates the format. The little-endian float32 sample contains 1, 2, 0 and 3. Zero is an invalid pixel.

```json
{
  "version": 1,
  "source_id": "quest",
  "scope": "operator",
  "session_id": "environment-example",
  "sequence": 1,
  "tracking_epoch": "epoch-1",
  "depth": {
    "timestamp": {"ns": "9007199254740993", "clock_domain": "quest-depth", "kind": "sample"},
    "valid": true,
    "width": 2,
    "height": 2,
    "encoding": "float32-le-meters",
    "data_base64": "AACAPwAAAEAAAAAAAABAQA=="
  }
}
```

The Vision preview exposes `images.environment_depth`, a validity fraction, an independent native-depth legend and `environment_observation.map_status: "unqualified"`. RGB detections and monocular estimates are generated separately according to the existing analysis profile. Native depth values do not qualify object distances or spatial registration until a common clock, geometry, external calibration and registration have measured evidence accepted by the shared-space qualification and spatial-observation contracts. A room model remains a separate source of geometry. Invalid, missing and repeated samples are visible as unavailable. The shared frame expires after the existing reception TTL. A depth-only session reports `streaming: false` and `reason: "depth_only"`, because Smart Life consumes only fresh RGB JPEG frames.

To end consent, send `POST /api/vision/v1/quest/environment-stop` with `version`, `source_id`, `scope` and `session_id`. The existing session tombstone and preview expiry rules apply. Superseding a public Quest session requires a fresh session identifier and removes the preceding preview. The environment route does not create stored maps, observation history or automation signals.

### Native depth measurement and spatial projection

`GET /api/vision/v1/quest/environment-readiness` reports native reference and RGB-registered reference availability separately. Diagnostic Camera2 lens pose relative to the gyroscope and Meta depth view-projection relative to tracking are available independently. A GPU readback request timestamp and a predicted tracking pose cannot establish synchronized sensor exposure or the optical transform between the two cameras.

An operator can freeze the current sample using `POST /api/vision/v1/quest/environment-reference` with `session_id`, `tracking_epoch` and `mode` (`native` or `registered`). Native mode displays the independent axial depth pixel grid, while registered mode requires a verified undistorted axial pinhole model, a depth-optical-to-RGB-optical rigid transform, matching frame identities, and exposure/sample timestamps with uncertainty in a common clock domain. The RGB registration keeps the nearest Z at projected occlusions and leaves missing pixels invalid. The response includes the sequence, dimensions, corresponding preview, `reference_id` and `geometry_sha256`.

`POST /api/vision/v1/quest/environment-measure` accepts the reference ID, geometry digest, independently established `DepthCalibration` and a physical `DepthReference` (target optical Z in metres and the pixel ROI of the chosen grid). A stationary flat target is required for native measurements when exposure time is unknown. Results report validity and error statistics and always retain `physical_qualification: "unverified"`. A measurement alone does not qualify the device, map or object distance. The server keeps this reference in RAM for at most 120 seconds and revokes it on live expiry, STOP, session replacement or tracking epoch change.

The operator may request a transient spatial projection using `POST /api/vision/v1/quest/environment-project` (schema at `/quest/environment-projection-schema` under the same API prefix). It requires a registered frozen reference, an independently measured and validated `ProjectionEvidence` with the SHA-256 of its canonical JSON, matching calibration and depth payload digests, a physical reference consistency check (minimum 16 valid pixels, 80% coverage and p95 error within the external depth bound), a sample-bound mask and a pre-existing validated metre/right-handed map with its exact immutable revision/hash. The optical RGB pose must be synchronized in the map frame. Optional shared-space projection requires its exact independently qualified revision and digest too. This endpoint neither changes maps nor creates durable observations; it rejects fixture evidence and cannot produce a qualified projection from the current diagnostic-only XR provider.

## Robot camera controls

Compatible robot modules own the camera-control contracts used by Vision and Smart Life. Read cached state through `GET /api/loona/v1/camera/control` or `GET /api/v1/rider/camera/power`. Rider accepts an explicit `?refresh=true` to query its selected device. Its POST accepts `enabled`, `session` and the observed `revision`. Loona accepts a POST with `key` (`camera`, `microphone`, `voice_interaction` or `ai_draw`), `enabled` and the current `reservation_generation`. The latter requires a stopped reserved pilot and confirmed supported privacy settings. Closing media uses the existing reservation; enabling a privacy permission does not automatically start WebRTC. The robot's own admission and safety rules apply.

The USB switch stops its software capture process, and the Rider switch controls its camera pipeline. Hardware power rails and platform-wide power states are managed by the respective device. Host analysis is configured separately.
