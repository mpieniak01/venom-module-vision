# Static map maintenance review (M15)

Vision supports read-only maintenance analysis through `review_map_maintenance`.
It accepts exact immutable `MapRef` values (map ID, revision and canonical
SHA-256) for an active validated baseline and a previously imported pending
direct successor. The review compares normalized metric occupancy grids. It
requires identical right-handed metric frames, room scope, grid geometry,
semantics, legends and metadata, preserves previous source revisions and
unrelated layers, and reports the observed difference. Meshes, polygons, raw
provider grids, nonmetric frames and inactive or pending baselines are outside
the supported review scope.

## Submitted observations

Each observation carries a source ID, session and evidence digests, capture
clock, capture time and uncertainty, an exact mobile transform reference,
local planar coordinates, a declared grid cell, a positive position error
bound and one of five states.

- `static_occupied` and `static_free` can support a change.
- `dynamic` retains existing static geometry for the cell.
- `occluded` and `unobserved` provide no static occupancy vote. Missing
  observations also retain existing geometry.

The local transform catalogue must resolve an active, exact, session-scoped
SE(2) record tied to the baseline map revision and capture validity window.
The measured review requires a qualified transform and a synthetic review
requires an explicitly synthetic transform. The projected point and the
submitted uncertainty plus the larger transform fit/check tolerance must lie
inside the control-point support and within the entire declared cell. A
missing, stale, invalidated, mismatched, expired or unqualified transform is
rejected. Control evidence cannot be reused as observation evidence.

Every proposed change requires agreement on a static state from at least two
distinct sources and sessions, with unique evidence digests. Conflicting static
states, dynamic observations and insufficient independent support retain the
baseline. The result includes baseline, candidate and proposed cell values,
support counts, the actual and proposed change counts, and whether the
candidate exactly matches the proposed difference.

For a changed map, held-out regression controls must remain stable in both
revisions, include at least two distinct cells, sources and sessions, and use
sessions separate from the proposed changes. Any rejected submitted observation
or regression control blocks consistency. Reviews are bounded to 1024 relevant
cells and 4096 submitted rows of either kind.

## Interpretation

`diagnostic_consistent` records agreement between submitted evidence and the
candidate difference. `no_change` records an unchanged occupancy comparison.
`blocked` carries reason codes for unsupported, inconsistent or unavailable
data. Per-observation details include transform status and reasons, projected
coordinates and the combined declared position bound when available. All
observations and regression controls have `evidence_basis=submitted`: the
review does not verify the physical correctness of observations, actual robot
poses, a global geometric error bound or independent physical provenance.

Every result has `effects=none`, `qualified_geometry=false`,
`map_update_allowed=false`, `fusion_allowed=false` and
`world_pose_available=false`. There is no map publication, active pointer
switch, controller command, object relocation or world model mutation. Tests
use isolated synthetic maps and transforms. Physical measurement, independent
qualification and operational map publication require separate workflows.
