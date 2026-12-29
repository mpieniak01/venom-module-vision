# Shared horizontal space and durable registration

Vision stores immutable source maps. Shared spaces add a versioned index of
exact map references and independently fitted planar transforms. They retain
each source's geometry, semantic layers and native vertical datum separately.
This is the SMX-14 backend contract for the static-scene path.

## Register two maps

The operator selects source and target map revisions from /api/vision/v1/maps.
Every reference must include catalogue SHA-256, frame, units and metric
qualification. POST /api/vision/v1/spaces/registrations accepts application/json
(256 KiB maximum). Example request:

    {
      "schema_version": 1,
      "building_id": "home",
      "level_id": "ground",
      "origin": "fixture",
      "evidence_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
      "registration": {
        "version": 1,
        "source": {"map_id": "quest", "revision": "r1", "frame_id": "quest-frame",
                   "sha256": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
                   "unit": "m", "metric_verified": true},
        "target": {"map_id": "usb", "revision": "r1", "frame_id": "usb-frame",
                   "sha256": "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc",
                   "unit": "m", "metric_verified": true},
        "fit": [
          {"point_id": "fit1", "source_xy": [-4, -4], "target_xy": [9, -2]},
          {"point_id": "fit2", "source_xy": [4, -4], "target_xy": [9, 6]},
          {"point_id": "fit3", "source_xy": [-4, 4], "target_xy": [1, -2]},
          {"point_id": "fit4", "source_xy": [4, 4], "target_xy": [1, 6]}
        ],
        "check": [
          {"point_id": "check1", "source_xy": [-1, 0], "target_xy": [5, 1]},
          {"point_id": "check2", "source_xy": [1, 0], "target_xy": [5, 3]},
          {"point_id": "check3", "source_xy": [0, 1], "target_xy": [4, 2]}
        ],
        "max_fit_error_m": 0.1,
        "max_check_error_m": 0.1
      },
      "qualification": {
        "minimum_xy_m": [-2, -2], "maximum_xy_m": [2, 2], "error_bound_m": 0.05
      }
    }

The digests and control points above are placeholders. For physical operation
use exact existing map digests, independently measured control data and the
digest of its external evidence bundle. **origin: fixture** always produces a
pending durable registration, even when the solver reports a valid fit.
**origin: measured** records the authorized operator's evidence assertion.
The hash identifies the external bundle, which must be maintained and verified
in the field campaign alongside the registration. The service does not collect
that physical evidence itself.

The horizontal convention is right/forward for both metric source and target.

| Map frame axes and unit | Coordinate pair |
| --- | --- |
| right, forward, up, metres | (x, y) |
| right, up, back, metres (Quest) | (x, -z) |
| column, row, plane_normal, cells (H40) | (column, row), diagnostic |

For an active metric transform both maps must be validated, right-handed and
explicitly scoped to the same building and level. The existing SE(2) solver
rejects scale differences, reflections, degeneracy and failed independent
CHECK points. H40 cell data can produce a pending Sim(2) diagnostic with scale
and residuals. Conversion to metric geometry requires independent calibration
and a new validated source revision.

The qualification rectangle is expressed in metric source horizontal
coordinates. It must lie strictly inside the convex hull of FIT controls, with
independent CHECK controls in the rectangle. The external measured positional
error bound must cover the maximum FIT and CHECK residuals. The area is declared
and inspected. Control points alone cannot establish coverage percentages.
Qualification stays pending if scope, basis, or error evidence is insufficient.

The response includes the deterministic registration_id (submission SHA), the
stored record SHA, status, reason, exact request, planar result, separate
FIT/CHECK diagnostics and source/target horizontal basis. Exact resubmission
returns the existing immutable record. The map frame and vertical datum are
unchanged. An invalid transform is visible with its diagnostic reason.

## Create and read a shared space revision

POST /api/vision/v1/spaces (application/json) with:

    {
      "schema_version": 1,
      "space_id": "home-ground",
      "revision": "r1",
      "previous_revision": null,
      "created_ms": 1000,
      "building_id": "home",
      "level_id": "ground",
      "target": {"map_id": "usb", "revision": "r1",
                 "sha256": "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc"},
      "registrations": [
        "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd"
      ]
    }

Use the real target MapRef and accepted registration IDs. Every registration
must target that exact revision. The reference map must already be qualified
and explicitly scoped. The catalogue allows up to 32 registrations and one
revision per source map in a shared revision. Duplicate map sources and
registration references are rejected. A new source or target revision requires
a new registration and shared-space revision.

POST and GET return the record and content SHA. Each member has map reference,
frame, layer count, horizontal basis, status, reason and (for registered
members) registration ID and SHA. Every member keeps vertical_reference: native.
Rendering can look up the exact source layers from the catalogue.
Conflicting source geometry remains available separately with its provenance.
The overall space is pending while any member is pending or invalid.

Read endpoints:

- GET /api/vision/v1/spaces lists stored shared-space revisions.
- GET /api/vision/v1/spaces/revisions/{space_id}/{revision} reads a revision.
- GET /api/vision/v1/spaces/registrations lists registration summaries.
- GET /api/vision/v1/spaces/registrations/{registration_id} returns the full
  registration envelope.

All routes use the existing operator transport and module mutation policy.
Objects are local files in the map catalogue's shared-spaces namespace with
exclusive atomic writes and digest validation. Duplicate revision content is
idempotent. A changed record with the same revision returns a conflict.

## Project a qualified M07 observation

The offline internal entry point is
SharedSpaceCatalog.project_observation(observation, space_id, revision, space_sha256).
Pass the Observation returned by the existing metric-depth M07 pipeline, which
binds sensor depth, mask, calibrated pose, timestamps and exact map revision.
The helper checks the shared revision digest, exact source revision and frame,
measured origin, qualification and sample availability. It transforms all
horizontal corners of the visible bounds and keeps the original observation
as the native vertical reference.

A mapped non-reference observation must be wholly within the qualified
registration rectangle after accounting for its own position error. The output
contains horizontal bounds, combined error allowance, source map reference,
observation SHA and registration SHA. A qualified reference-member observation
uses its own map coordinates and error directly. Other pending members do not
invalidate a qualified individual projection. This output describes what was
visible at acquisition time. It does not assert persistence or physical object
identity across frames. No automatic 3D layer fusion, height transfer or
collision-free space is inferred.

Missing or stale map binding, pending registration, fixture observation,
missing calibrated depth, failed M07 qualification and geometry outside the
inspected area produce unknown with a reason and no horizontal bounds.
RGB/IR-only cameras and robot sources without independent metric depth or
qualified pose remain usable by the local recognition pipeline. The optional
plane-intersection path requires separate physical qualification and is not
enabled by this contract.

## Verification

tests/test_shared_space.py covers synthetic FIT/CHECK registration,
H40 diagnostic scale, Quest horizontal axes, persistence and exact revisions,
unknown cases, operator access, and integration with the existing M07
synthetic sensor fixture. M04/M07 regression suites cover reflection,
degeneracy, bad independent CHECK, occlusion and mask/pose/calibration checks.
All fixtures run under temporary storage.

Physical gate D1 remains pending. It requires two independently measured
registration sessions and the separate W2 field experiment. Active Quest/USB
depth and robot/IR projection require their own physical evidence. The Vision page exposes these records under Spatial maps / Shared space.
The operator can inspect exact member revisions and registration diagnostics,
open a member in the existing source map renderer, download JSON evidence,
import a RegistrationSubmission file, and create a shared-space revision using
a matching target and registrations. A local M07 output can be opened in an
existing revision, where its map, revision and registration references are
checked against that space. The displayed value is the reported offline
result, without a new server-side physical qualification. Pending members
retain their native geometry; the shared-space panel does not fuse vertical
layers or infer full room coverage.
