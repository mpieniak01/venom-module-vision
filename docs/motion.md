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
