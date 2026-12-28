# Camera adapters

Adapters consume frames that a provider has already acquired. The provider owns device access, credentials, decoding, camera motion and the capture clock. No adapter opens a camera, follows a URL or sends a command. Each returns a `Packet` accepted by the Vision pipeline. Use a distinct session for each physical stream and after reconnecting.

| Input | Python entry point | Provider responsibility |
| --- | --- | --- |
| Xiaomi C500 Pro | `capture.snapshot("xiaomi", jpeg)` | Smart Life supplies a preview JPEG. Optional pan and tilt must reflect the actual capture. |
| Loona | `capture.snapshot("loona", jpeg)` | Provide the JPEG exported by the preview. For tilt-only motion, pan is relative to the robot body. |
| USB RGB | `capture.usb(rgb)` | Convert to RGB8 in HWC order. |
| USB RGB-D | `capture.usb(rgb, depth_mm=mm, ir=ir, calibration=cal, timestamps=times)` | Register depth to the RGB grid. Use uint16 millimetres and uint8 or uint16 IR. |
| IP or RTSP | `capture.rtsp(bgr)` | Decode to BGR8 before handing off the frame. |
| Quest | `capture.quest(left, right=right, pose=pose, timestamps=times, calibration=cal)` | Supply RGB8 per eye and synchronized camera pose. Headset capture and permissions remain with XR. |
| Rider-Pi | `rider(frame.payload, source_headers(frame, now))` | Use a native frame from the Rider module as described below. |
| JSONL replay | `replay(stream, session_id="run_2")` | Provide a binary stream containing one serialized Packet per line. |

For a synchronized USB sample using arrays already in memory, construct the packet as follows.

```python
from venom_module_vision.adapters import Capture
from venom_module_vision.sources import Calibration

capture = Capture(session_id="desk_1", sequence=1, captured_ms=1000.0)
packet = capture.usb(
    rgb,
    depth_mm=millimetres,
    ir=infrared,
    calibration=Calibration(depth_aligned=True),
    timestamps={"depth": 1001.0, "ir": 1004.0},
)
```

All additional streams require their own capture times in milliseconds on the RGB clock. Use `pose_ms` for snapshots and Rider. The maximum difference across the sample is 35 ms. The provider must supply truthful registration and calibration. For stereo ranging, supply rectified frames, the intrinsics of the left frame and the measured baseline in metres.

## Rider identity

Only this adapter needs the optional Rider module on the Python import path. The native source description in `x-rider-source-json` carries a SHA-256 digest of the bytes **before** rotation and flips. Pass the original JPEG from the same `NativeFrame` as the headers. The adapter checks identity fields and the payload digest, rejects stale or placeholder headers, then calls Rider's `canonical_jpeg` once. The browser preview may already contain a transformed JPEG, which cannot verify the original digest. Calibration and pose must refer to the displayed orientation.

The session key includes the camera session, transport epoch and pipeline revision. Capture time comes from the Pi monotonic clock. It cannot be compared directly to a clock on a different host. Freshness here uses the supplied header at handoff. The adapter does not authorize control or measure current network latency.

## Replay

Write `packet.model_dump_json()` followed by a newline for each frame. Keep one source and session per stream and use strictly increasing sequence numbers and timestamps. The iterator assigns the recording source and a fresh caller-selected session. A line with no RGB payload is rejected, so a recorded frame cannot silently turn into a generated demo. Validation of the decoded image happens when the packet enters the analysis pipeline.

For native Rider, Loona and Xiaomi observation exports with uncertain capture time, use
[offline tabletop calibration](observation-replay.md). This separate reader keeps
the original JPEG digest and time domain without fabricating a Packet timestamp.
