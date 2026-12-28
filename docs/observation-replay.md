# Offline tabletop calibration

Run one native stream per invocation with `python -m venom_module_vision.observation_replay < input.jsonl`. The process reads from stdin only. Treat input as private image data. Output contains metadata and diagnostics only. A malformed record or a discontinuity aborts the stream. Discard partial results on a nonzero exit.

## Setup

The first line is a Setup object. This example uses synthetic times and pixels. Replace these values with measurements before use.

```json
{"table":{"source":"rider","calibration_id":"left_v1","width":320,"height":160,"corners":[[10,30],[310,30],[310,150],[10,150]],"controls":[[60,90],[160,90],[260,90]],"margin":0.04,"pose_tolerance_px":2,"marker_xywh":[0,0,160,20]},"display":{"clock":"host_monotonic","first_code":40,"swaps_ms":[1000,1050,1100,1150],"period_ms":50,"tolerance_ms":2,"delay_min_ms":3,"delay_max_ms":8,"uncertainty_ms":5},"max_age_ms":100}
```

- Calibrate each fixed camera independently in its **native JPEG orientation**, before preview transforms. Identify the same four physical corners in both views, starting at the same corner and walking around the table in the same direction. They map to (0,0), (1,0), (1,1), (0,1).
- A, B and C divide the first axis into thirds. Leave a margin in normalized coordinates on either side of each boundary and inside the perimeter. Use three independent control points, one per zone in order. The mapping is valid only on that plane. Use the contact point of an object. No metric distance or object identity is inferred.
- For each frame, supply the observed positions of those four landmarks in `references`. Do not fill missing measurements with calibration corners. Measure acceptable jitter and choose a margin that covers projection error. Recalibrate after moving either camera.
- Use one display sequence and one host monotonic clock for both recordings. Render `venom_module_vision.tabletop.marker(code)` by nearest-neighbour scaling with no interpolation. The strip has 16 Gray-code cells above their complements. Supply the tight axis-aligned rectangle in native pixels with at least 4 pixels per cell per axis. The reader samples cell centres and rejects unclear or inconsistent pairs. Mask this rectangle before measuring candidates.
- Log actual successive display swaps in milliseconds, increasing the code by one at each swap. Never wrap or reuse codes within a run. Include a final closing swap. Check cadence and cumulative drift with `tolerance_ms`. Bound display latency using measured min and max delay. Include camera exposure, rolling shutter and timestamp error in `uncertainty_ms`. The window runs from the first swap plus minimum delay minus uncertainty through the next swap plus maximum delay plus uncertainty, capped by receipt less the age floor and by host publication where applicable. A missing log (`display: null`) disables assignment. A schedule alone cannot verify a physical display.
- At receipt, the age interval is [received_ms − max_ms, received_ms − min_ms]. Recompute at decision time with the decision timestamp. The replay guard uses the oldest possible age at receipt. Capture timestamps from the Pi constrain a feasible offset interval across frames. No common origin with the host is assumed.

## Records

Each subsequent line combines the original producer metadata, the exact JPEG and independent image measurements. The following helper also works with an in-memory stream for `observation_replay.replay(stream, setup)`.

```python
import base64
import json


def record(metadata, jpeg, references, point):
    return (
        json.dumps(
            {
                "observation": metadata,
                "jpeg": base64.b64encode(jpeg).decode("ascii"),
                "references": references,
                "point": point,
            },
            allow_nan=False,
        ).encode()
        + b"\n"
    )
```

Use the pair from `RiderObservationReader.latest()` or `(sample.metadata, sample.jpeg)` from `LoonaObservationReader.read()`. Pass null for unavailable reference or candidate measurements. Separate manual measurements from detector results. Do not supply an expected zone, a scene label or a later frame. Start a fresh run for each episode, epoch or pipeline change. Keep the original origin ID through transformations. A digest alone cannot detect externally re-encoded copies.

For a Xiaomi preview, pair the original JPEG with its producer metadata. Set
`source` to `xiaomi` in both the record and table calibration. Supply the actual
publication time as `source_ms` in the `host_monotonic` clock with
`time_kind="publication"`, as for Loona. Publication bounds the latest
possible exposure. An optical marker and a calibrated display log are still
required. Leave unavailable timestamps null. A PTZ adjustment invalidates the
fixed calibration. Restart with a new session and verified landmarks.

Each output line contains `observation` ready for the Cooperation Lab validator, `reason` and `marker_read_ns` (local decoding of the strip, masking and timing checks). Charge this overhead separately. It varies by machine and is excluded from policy input. A null zone indicates insufficient evidence. No command, device discovery or live model is involved. See `tests/test_observation_replay.py` for executable synthetic examples.
