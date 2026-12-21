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

Choose the configured camera entity in Smart Life. With live preview enabled for that entity, supply its identifier, for example `python -m scripts.provider xiaomi --entity switch.cam --frames 8`. Replace the example ID with the camera's actual ID. The provider reads the local Smart Life JPEG stream. It sends no PTZ commands. Use the panel to select a tracking target and stop following.

Add `--automation` to a trusted local provider to allow Smart Life rules to use these readings. The provider sends the private credential only on the Vision POST. In **Smart Life → Automations**, choose a state change, a Vision source, the signal and the target value, then select an existing scene. Save disabled and simulate the rule before enabling it. An automation needs a running provider for that source. Each source ID should have only one trusted publisher.

A detection needs a score of at least 0.60. Each signal needs two consecutive consistent frames from the same session and expires after 2.5 seconds. Unknown or missing observations do not mean absence. Use a boolean for presence, motion or individual categories. Use an integer from 0 to 64 for the object count. Semantic profiles expose chair, door, table, bottle, plant, sofa, car, bicycle, monitor, television, cabinet, curtain, lamp and animal. HOG leaves these category signals unavailable. Browser previews and the native Quest app do not carry the secret. No cameras or rules start when a user opens the Vision tab.
