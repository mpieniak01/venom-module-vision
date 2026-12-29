# Motion compensation and short-term tracks

Use one `Tracker` per source, session and analysis profile. Supply RGB8 images, detection labels and integer bounding boxes in half-open pixel coordinates. Each consecutive frame is compared with the preceding frame in memory.

1. Mask detections in both frames. Follow up to 220 background features using forward and backward Lucas–Kanade flow.
2. Fit translation, rotation and uniform scale with RANSAC. Discard inconsistent or spatially clustered evidence.
3. If background tracking fails, calibrated rotation can project old image coordinates onto the new frame. This assumes a fixed optical centre and uses the projection `K_new R_newᵀ R_old K_old⁻¹`. Position changes or zoom changes disable this fallback.
4. Predict each box in the current image. Match by label, relative size and distance to the predicted centre, using each detection at most once. Ambiguous matches start fresh tracks.
5. For a residual over the larger of 2.5 pixels and 3% of the predicted diagonal, compare two patches on the original image. The object shift must correlate at least 0.60 and improve the camera-only score by more than 0.10 to report movement. A camera-only score of at least 0.60 supports a static object. Insufficient evidence gives unknown motion. The reported residual measures box displacement.

Pose uses camera-to-reference unit quaternions in XYZW order. Camera axes point right, down and forward. Pan is positive to the right and tilt is positive upward, in degrees. For a moving headset supply the pose of the camera itself and a consistent tracking origin. Supply calibrated focal lengths and principal points in pixels. Without pose the image estimator remains available.

| Field | Interpretation |
| --- | --- |
| `camera.state` | `initial`, `stable`, `moving` or `lost` |
| `camera.dx_px`, `camera.dy_px` | Predicted image displacement at the centre, positive right and down. Ignore when initial or lost. |
| `camera.method`, `camera.inliers` | Flow consensus, calibrated rotation or unavailable. Rotation around the centre can move corners while centre displacement stays zero. |
| `track_id` | Local association for consecutive frames. Has no identity meaning across sessions. |
| `motion`, `residual_px` | Relative image motion after compensation. New and unknown objects have no residual. |
| `center_offset` | Normalized image offset from −1 to +1 per axis, positive right and down. A provider can use this as a framing hint. Vision sends no PTZ command. |

A sequence gap, non-increasing timestamp, interval above one second, image resize, changed pose origin, rotation above 20 degrees, abrupt zoom or excessive projected displacement resets associations. A lost estimate produces fresh identifiers and unknown motion. One isolated miss may retain a stationary object's ID when both image comparisons score at least 0.85. No box is emitted during the miss. A second miss ends the track.

This is an image-space estimate. Parallax, independently moving backgrounds, rapid viewpoint changes, weak texture and crossing objects can affect associations. Pixel displacement alone gives neither physical speed nor camera angles.

## W1 object memory

The HTTP pipeline enables W1. In standalone Python, use `pipe = Pipeline(object_memory=True)` with a detection profile. The call
`pipe.analyze(packet)["diagnostics"]["object_states"]` returns the last confirmed
boxes, labels, scores, quality, capture times and sequence numbers. The regular
`objects` array still contains only current detections. No packet fields change.
Each memory lifetime gets its own epoch within the pipeline. Treat instance
IDs as local to that epoch, source, session, profile, origin and channel.
A successful analysis with a different profile for the same stream ends the
previous memory epoch, including a switch to raw. Use a new session ID after
reconnection. Restart and capacity or idle eviction of the session also end
the epoch. Expiry or eviction of individual object records does not end it.

- `observed` means a confirmed observation on this frame. One missed detection
  can retain the instance ID if the tracker recovers it within one second.
- `unobserved` means the frame supplied no matching detection.
- `uncertain` covers ambiguous overlaps, weak image quality, lost tracking,
  missing frames and observations older than one second. Check `reason`.
- `unknown` begins at ten seconds without confirmation. Expired records are
  removed on the next update. Each session retains up to 128 records.

### HTTP contract

`GET /api/vision/v1/status` advertises `object_memory.enabled`, the fresh
and expiry limits, memory and session limits, and readback support.
`POST /api/vision/v1/analyze` and `POST /api/vision/v1/live` return
`diagnostics.object_states` with the accepted detection frame, plus
`diagnostics.object_memory_key`. Raw and depth profiles have no W1 fields.

To inspect the memory between frames, send
`POST /api/vision/v1/object-states` with the `X-Vision-Memory` header
set to the opaque key from the latest analysis. The endpoint returns the
source, session, profile, origin, last accepted sequence and capture time,
`elapsed_since_frame_ms` and the aged `object_states` snapshot. The age
combines capture-clock differences with monotonic time elapsed on the API
host since the last accepted frame. It makes no assumption that host and sensor
clocks are synchronized. For example, a paused replay ages while no replay
packet arrives, and each next accepted packet uses its own capture clock.
Reads never advance the capture sequence or refresh the session idle timer.
While another frame is being analyzed, a read returns the last committed
memory and its sequence without waiting for inference to finish. Existing
uncertainty reasons remain available until the observation becomes stale or
expires.

Keep the memory key private. It belongs to one source/session/profile/origin
and analysis channel and is revoked on session eviction, expiry of the 60-second
session idle timer, accepted profile switch, or API restart. Trusted live
providers must supply their existing `X-Vision-Automation` credential for
readback. Paired previews omit the memory key and omit trusted memory states.
Ordinary live feeds and offline analyses cannot read trusted memory. A
malformed memory key yields HTTP 422, an inactive or inaccessible memory
HTTP 404, and a busy readback queue HTTP 429. The readback queue is independent
of the analysis queue. No capture is started by reading memory. Smart Life
rules continue to consume current detections.

### Standalone replay

When no frame arrives, call `pipe.object_states(packet, at_ms=now)` with the
last packet and a time in the same capture clock. Reads never refresh sessions.
No status proves that an object has left the scene.

For offline replay, pass a binary JSONL stream to
`venom_module_vision.object_memory.replay`. Use a new header and stream for
each tracker lifetime. Each subsequent line yields a snapshot.

```jsonl
{"source_id":"xiaomi","session_id":"sample","profile":"segformer","epoch":"1"}
{"sequence":1,"captured_ms":100,"quality":"ok","camera_state":"initial","objects":[{"track_id":1,"label":"cup","bbox":[10,20,30,40],"score":0.9}]}
{"sequence":2,"captured_ms":200,"quality":"ok","camera_state":"stable","objects":[]}
```
