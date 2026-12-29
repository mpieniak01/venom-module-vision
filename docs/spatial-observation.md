# M07a. Offline map-bound spatial observations

The helper in `venom_module_vision.spatial_observation` consumes the existing Vision
`Packet` and a frame-sized foreground mask. It is an offline evidence consumer
for a separately qualified metric map and camera calibration. Its output concerns
the visible measured surface of a foreground region.

## Inputs

- A real encoded RGB sample and RGB-aligned 16-bit PNG depth channel in the
  existing packet format (axial Z depth in millimetres). The normal packet
  contract verifies per-stream timestamps within 35 ms. The helper decodes it
  through `frames.unpack`. A generated demo scene, RGB-only, inferred depth and
  stereo-only input have no qualified result.
- `MaskEvidence` supplies explicit validation status, the source, session,
  sequence, capture time and RGB payload digest from
  `SampleReference.from_packet(packet)`, and `mask_digest(mask)`. Masks are
  binary bool, uint8 0/1 or uint8 0/255 arrays in native RGB coordinates. The
  mask qualifier remains external.
- An M01 `MapDocument` with validated status, metres and right-handed frame.
  `ProjectionEvidence` binds the exact map ID, revision and canonical digest,
  source and session, calibration ID and canonical M06-compatible
  `geometry.calibration_digest(calibration, width, height)` including the image
  dimensions, validity interval on the packet clock, and calibrated 6DoF
  camera-to-map pose time. Mobile sources require that exact pose in the packet;
  a fixed source may supply it independently. The pose frame ID must
  match the map frame. Packet and projection timestamps must agree within
  35 ms across all packet channels and the external pose. Supply the camera
  model `undistorted_pinhole_axial_z`, convention
  `optical_to_local_xyzw`, depth kind `sensor`, and the
  `geometry.image_digest(packet.depth)` of the exact depth payload.
- The projection qualifier supplies bounds for translation, rotation, optical
  ray calibration and axial depth error, a supported depth interval and
  allowed ROI depth span. Bounds include calibration, pose error, clock skew
  and motion over synchronization intervals, plus depth quantization. Sensor
  depth quantization alone is at least 0.5 mm. The helper propagates bounds
  without estimating confidence from pixel count. External evidence identifies
  its origin as `fixture` or `measured`.
- Optional `RelationRequest` entries identify actual validated layers in the
  same map revision, a metric tolerance and a geometry error bound.

## Output

Call `observe(packet, mask, mask_evidence, map_document, projection_evidence,
relations=())`. Its `ObservationResult` contains a serializable observation
record (schema version 1), including source/sample identity, timestamps,
map/revision/frame, calibration and input digests, counts, source of
qualification and optional visible region statistics. The in-memory array
`points_m` contains every valid sampled point in the map frame, read-only.

Projection shares the M06 `geometry` helpers, using the right-handed OpenCV
optical axis convention (x right, y down, z forward) and active XYZW quaternion
rotating a camera vector into the map frame. Translation is the camera origin
in map metres.

Zero and saturated 65535 sensor values are excluded. Both the camera position
and projected points are bounded to 10000 m in each local coordinate.
At least 16 valid depth samples and 80% of the foreground are required, spanning
at least four rows and columns. A depth span beyond the qualified ROI limit
causes abstention. The component-wise median, minimum and maximum summarize
the visible samples and a single conservative position error bound applies
to each point. Occluded volume and object centre are unobserved.

## Relationships

The initial geometric vocabulary deliberately requires explicit layer roles and
shapes. A `container_volume` is a validated mesh depicting a closed,
axis-aligned rectangular volume with eight corners and twelve triangles
covering six faces. A `support_surface` is a validated polygon depicting
a rectangular horizontal surface with four perimeter vertices; `on` requires
map axes `["right", "forward", "up"]`.

- `inside` supports visible containment if every visible point, with its
  error bound, lies inside the explicit volume with at least the requested
  clearance.
- `on` supports visible contact if the footprint stays within the rectangle,
  points do not penetrate beyond tolerance and at least four visible depth
  samples lie within the contact tolerance after accounting for error.
- `near` supports visible proximity if every visible sample is within the
  requested distance of the explicit rectangle or volume after accounting
  for error.

All criteria include the supplied geometry error. Unsupported geometry,
inconsistent measurements, or ambiguous margins yield `unknown`, with a
reason. Results describe visible geometry only, including for `inside` and
`on`; physical support or containment of unobserved portions requires further
evidence.

## Offline verification

`python -m pytest -q tests/test_spatial_observation.py tests/test_geometry.py`
uses encoded synthetic RGB-D fixtures, depth holes and conflicting calibration,
pose, mask, source and map evidence. Fixture qualification stays marked as
`fixture` in the output. This helper has no camera acquisition, background
services, object identity assignment, catalogue activation or Voyager wiring.
W1 real-device qualification and M04/M06 validation are prerequisites for W2
measured use.
