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


## Native Quest camera

The native client negotiates `GET /api/vision/v1/quest/capabilities` before capture. Protocol version 1 advertises `local`, `private`, and `operator` scopes, `stereo_640`, `stereo_1280`, `rgb_640`, and `rgb_1280` profiles, and the 12 MiB JSON limit. Submit to `POST /api/vision/v1/quest/live` with both `X-Vision-Quest-Scope` and `X-Vision-Quest-Profile`. The response echoes `quest_scope` and `quest_profile`. Each scope or capture profile change starts a new session. Stereo packets contain equal-sized 640² or 1280² images with Camera2 calibration and both exposure timestamps. RGB packets omit the stereo fields. Returned image coordinates retain the decoded image size.

- `local` returns analysis to the sender without sharing, observation history or automation signals.
- `private` requires `X-Vision-View` with a 32-character hexadecimal key. A viewer with the same key can read the fresh result through `POST /api/vision/v1/view`. Private sessions never appear in operator status or aggregated previews.
- `operator` requires existing Venom operator transport authorization. The current frame can appear in the operator-only Vision and Smart Life panels through cached `/camera-previews` or `/quest/preview.mjpg`. The operator `/quest/status` or `/quest/ws` reports availability, enablement, streaming, frame age in seconds and a reason. No ADB device discovery is performed. Without current evidence the status becomes unknown.

Use `POST /api/vision/v1/quest/stop` with `session_id` and `scope` and the matching authorization or private key. STOP invalidates the corresponding preview and pending publication. Closed session identifiers are retained for 15 minutes. A shared frame expires 2.5 seconds after receipt even if the headset disconnects without STOP. The old `/live` route retains its original packet and view-key compatibility. New senders use `/quest/live` so an older API cannot accidentally accept an explicitly scoped packet as a legacy public preview.
