# Planar spatial registration

Use this offline command against a local Vision map catalog.

```bash
python -m venom_module_vision.spatial_registration request.json --catalog /path/to/catalog
```

The request follows RegistrationRequest v1. The source and target each name a map ID, revision, frame ID, SHA-256, unit and metric verification state. The CLI resolves both distinct revisions and checks their identity, frame and compatible declared building and level. A claimed metric basis requires a validated right-handed map. Coordinates must already be projected into corresponding planar right-handed coordinate bases by the operator.

Supply at least four distinct fitting controls and three independent held-out controls. Each control carries a stable point ID, source_xy and target_xy. Set maximum fitting and held-out residuals in metres using the study protocol before fitting. Both sets must span the plane.

The rigid SE(2) fit returns rotation and translation, plus residuals for both partitions. Cell-based source coordinates use a diagnostic similarity transform with scale; the result remains pending until the metric basis is established. Degeneracy, reflection and excessive residual produce an invalid result. The request SHA-256 and map digests allow the measurement to be reproduced. The command leaves the active map pointer untouched.

## Prepare a Quest scan for PC calibration

Run this offline in the Vision checkout. Use a fresh private output directory
for each sample. Copy the exact map reference from the Vision map list.

```bash
python -m venom_module_vision.voyager_geometry request.json --catalog /path/to/catalog --output scan
```

```json
{"map":{"map_id":"example","revision":"r1","sha256":"0000000000000000000000000000000000000000000000000000000000000000"}}
```

The example digest is a placeholder. The command checks the pinned revision
and digest and leaves the catalogue and its active pointer unchanged.
`scan/map.json` contains canonical MapDocument bytes, without a catalogue wrapper
or trailing newline. `scan/provenance.json` records the source reference and
derived digest. Keep the two files together. Do not import the derived view
over its source revision.

Quest right/up/back metres become right/forward/up metres via (x, −z, y).
This rotation preserves winding, distances and the optical camera basis.
The optical-to-local XYZW quaternion is left-multiplied by the +90° X rotation.
Right/forward/up maps pass through unchanged. Unknown scales, ambiguous axes,
reflections and grids are rejected. For planar controls use the first two
coordinates in the exported view and the original source reference in the
registration request. Record this choice of basis with the controls.
A pending scan stays pending. H40 cell coordinates still require their own
scale and independent check points.

## Optional geometry study sample

Add a `sample` object to the same request using the fields of
`voyager_geometry.Sample`. Supply a trusted Vision `observe(...).observation`,
the matching `ProjectionEvidence` as `projection`, the packet's `calibration`,
a unique `case_id`, measured `elapsed_ms`, `capture_clock_id`, `pose_clock_id`
and `tracking` (tracked, lost or unknown). Preserve the acquisition clocks.
Use null for an unknown pose clock. No image bytes are required.
The export checks evidence and calibration bindings and relies on the producer
for sample qualification. A missing pose, lost tracking, different clocks,
stale timing or unqualified geometry yields an unavailable prediction.

For Cooperation Lab use the derived frame ID and map digest, the exact
`calibration.json` bytes and `prediction.jsonl`. Bind the same calibration
ID and digest in the study manifest. The position is the coordinate-wise
median of the visible depth region. Label that same visible fragment in the
independent reference. The whole-object centre cannot be inferred. The
metric upper error bound survives the rotation unchanged. No zone or
relation is inferred from this point.
