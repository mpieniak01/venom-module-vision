# Spatial object catalogue

The operator catalogue is available under Vision → Environment maps. It starts
empty and can be edited without activating a camera, VR headset or map. An object
ID remains stable across renames, relocations and archival; display names and
category labels are editable. A merge keeps the merged source and history
accessible. A split creates a new identity and leaves its placement blank until
an operator supplies one.

## Map references and placement

Every placement identifies an exact map ID, revision, SHA-256, frame, units and
axis order. An optional shared-space reference likewise identifies a revision
and digest. Manual points, planar polygons and metric boxes are accepted, as
are source mesh references in a scene proposal. A cell coordinate uses zero
along the perpendicular plane axis, with no established metric height.

Metric positions remain pending and cell positions remain local. The catalogue
does not qualify camera poses, infer physical dimensions, derive a global
coordinate system, activate maps or change their source layers. Moving an
object adds a placement and a revision. The history includes previous
placements. Reverting a compatible earlier revision adds a new revision;
merging requires explicit operator action, with both object revisions supplied.

Quest Scene imports create reviewable proposals from supported producer layer
semantics. Exact repeat imports preserve proposal IDs and decisions. WebXR
annotations can be supplied as an optional sidecar tied to the original map
revision and frame; an out-of-surface point is rejected. Source layer geometry,
labels and mapping version are recorded independently of the manually accepted
category. Unknown labels become unknown categories. Multiple layers can yield
individual proposals; no automatic object-identity merge is applied.

## Operator API

All routes below are prefixed with `/api/vision/v1/objects`. They require the
operator transport policy and return `Cache-Control: no-store`. Mutation routes
also use the module mutation guard.

| Method and path | Purpose |
| --- | --- |
| GET `/categories`, `/label-mappings` | Stable category IDs, localized labels and versioned mappings |
| GET `/` | Paginated objects, optional category, map, building, level, room or state filter |
| POST `/` | Create object, optionally with initial placement |
| GET/PATCH `/{object_id}` | Detail and revision-checked edit |
| GET/POST `/{object_id}/placements` | Placement history and manual relocation |
| GET `/{object_id}/history` | Revision history |
| POST `/{object_id}/revert`, `/merge`, `/split` | Explicit revision-checked identity actions |
| POST `/import-proposals` | Import the semantic layers from a specific map reference and optional annotation sidecar |
| GET `/proposals`, POST `/proposals/{proposal_id}/decision` | Review, accept or reject a proposal |
| GET `/suggestions?observation_id=...` | Advisory candidate page from saved observation provenance |
| GET `/export`, POST `/import` | Versioned additive catalogue snapshot |

The collection routes use the path `/api/vision/v1/objects` without a trailing
slash. Mutations of individual objects use a bounded idempotency key and the
expected revision. A stale revision or reuse of the key with a different
request returns HTTP 409. Ordinary request bodies are limited to 64 KiB.

Candidate suggestions compare mapped category evidence to active catalogue
entries and expose compatible, conflict or unknown for category. The API
requires an existing immutable observation originally recorded through the
manual-link workflow. Missing, mismatched or ambiguous mapping is unknown.
Appearance and spatial compatibility remain unknown; the stored observations
contain no qualified projection, appearance comparison or physical
distance evidence. Confirmation still uses the current-frame manual-link
endpoint in the observation API. A stale observation cannot confirm a new
identity or placement.

## Export and restore

The GET response is a JSON envelope of `schema_version: 1`, `sha256` and
`catalog` containing object records, events and proposals. SHA-256 is calculated
over canonical UTF-8 JSON of the catalogue (sorted keys, compact separators,
no NaN). POST the full envelope to restore. The import is additive and
transactional: an identical object's entire history and an identical proposal
are accepted idempotently; any conflicting identity or history returns HTTP
409. Tampering, malformed references and incomplete history are rejected.
Restore revalidates exact map and shared-space references against the local
catalogue and verifies proposal geometry and annotations. Import the original
map revisions first. It creates no maps or active map pointers.

The snapshot limit is 16 MiB including the envelope, with at most 10,000
objects, 50,000 history events and 10,000 proposals. The import response counts
records in the accepted snapshot. This is a portable object-catalogue
snapshot, not a byte-for-byte operational database backup. Observation and
decision databases, mutation idempotency keys, image data and source map
geometry are excluded. Existing local mutation retry history is preserved.
Import validates the history transitions, reciprocal merge and split events,
revert targets, and placement provenance as well as the snapshot digest.
For a full backup use the SQLite backup interface for the catalogue and
observation databases plus the referenced map catalogue.

Keep exported files private: labels, scopes, object geometry and exact map
references may describe a household.

## Context and field qualification

The filtered operator list/detail provide bounded read access with names,
categories, rooms, status, placement and map reference. The operator memory
endpoint at `/{object_id}/memory` includes the latest valid manual confirmation
and its provenance. `/api/vision/v1/perception/world-context` combines the
stored map, room, calibration and object evidence with explicit availability
and qualification. A manual placement and an image-plane observation carry
independent evidence. A confirmation remains historical after a camera stops
or the volatile tracking state is lost. Revoking the last valid confirmation
leaves the catalogue record and its revision history available. The
observation history status distinguishes unavailable history from an available
history without any valid confirmation. Every history decision retains its event
status and includes the Boolean field `is_current`, evaluated against the latest
decision for its observation across the whole catalogue. A historical
confirmation superseded by revocation or reassignment remains visible with
`is_current: false`. Only a current confirmed decision is eligible for
observation suggestions or revocation.

The host's private Vision conversation provider handles operator-authorized
Direct questions. Catalogue and spatial replies come from the same stored
records as the operator API and preserve unknown or conflicting information.
The host treats this provider's replies as private; ordinary runtime prompting
and conversation memory do not receive the catalogue data. The provider does
not open a camera, VR session or device connection for a question.

### Offline operator workflow

1. Open Vision → Environment maps and select an existing map revision or use
   the catalogue without a map. A pending map can support manual local edits.
2. Create and name an object, optionally supply a local placement, then save.
   Review its history and use a revision-checked revert if a correction is needed.
3. If an actual camera frame is available, explicitly link the current frame to
   the existing object and inspect its observation history. A stale frame must
   be rejected; an unavailable camera leaves the catalogue usable.
4. Review the object's memory and, from an operator-authorized Direct chat,
   ask Vision for the same object. Treat the last manual confirmation as a
   historical observation when the current location is unknown.
5. Export the catalogue and store the file privately. For restore, import the
   exact referenced map revisions before the snapshot. Check the returned
   record counts and compare the restored revision history. Reimport of the
   same unchanged snapshot is idempotent. Local edits that conflict with an
   older snapshot require operator review; the import cannot overwrite them.
6. For recovery of manual confirmations, also back up and restore the separate
   observation database. The portable catalogue snapshot alone restores the
   catalogue and its history, without manufacturing observation decisions.

The catalogue and offline fixtures can be evaluated without any device
activation. Cross-session registration, physically qualified depth/pose,
automatic identity predictions and field acceptance depend on separate
measured evidence; a successful catalogue import does not certify these.
