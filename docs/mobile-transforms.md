# Mobile transform qualification

An independent mobile transform revision binds a single Rider or Loona local
frame and transport session to one exact validated right-handed metric map
revision and frame. Its capture clock and inclusive validity interval are part
of its identity. The capture time and its complete uncertainty interval must
fit inside that interval.

`MobileTransformRequest` identifies the source metric-basis evidence and the
independent qualification evidence by SHA-256. It carries separate fit and
check control groups, their evidence digests and tolerances in metres. Fit and
check cannot share point identifiers, coordinate pairs or evidence digests.
`make_transform_record` fits the rigid planar registration, evaluates the
held-out controls and binds the calculated result and all provenance in the
record digest. Residuals describe the controls, and a downstream observation
still needs its own provenance, uncertainty and spatial support checks.

## Read-only catalogue

The catalogue root is `mobile-transforms` beside the map catalogue. A
separately reviewed offline qualification process must establish metric source
coordinates, the independence and identity of the evidence, acceptance
tolerances, applicability and the validity interval before installing measured
records. The reader itself does not establish the physical provenance of the
evidence represented by the digests. Protect this directory from submitted
observations and candidate producers.

- `versions/<transform_id>/<revision>.json` contains the canonical record
  envelope produced by `MobileTransformRecord.encoded()`. Revisions are
  immutable; a successor may identify its preceding exact revision and digest.
- `heads/<transform_id>.json` contains a `TransformHead` with its exact
  `reference` and `status` (`active` or `invalidated`). A publisher must install
  new revisions exclusively and switch heads atomically. No writer API is
  provided by Vision.

`TransformCatalog.assess` reads bounded records, checks their identity and
digest, verifies the current head and the exact active map, checks capture
scope and recomputes the registration. Missing or malformed files, missing
provenance, revocation, stale map or transform versions, scope mismatch and
expired validity are exposed explicitly. Only records with current scope and
successful independent metric controls carry a registration in the assessment.
Successful synthetic controls have status `synthetic`; they cannot establish a
physical transform. A measured offline record that passes the checks has
status `qualified` within its declared scope.

Mobile replay remains diagnostic. A candidate may reference a qualified
transform, but the submitted pose, control digest, session, timestamps and
error bound still require observation-level verification. The replay response
reports the transform assessment and always keeps world pose and fusion
unavailable. The absence of the transform directory causes no creation or
writes.
