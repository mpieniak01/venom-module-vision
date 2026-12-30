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
For a full backup use the SQLite backup interface for the catalogue and
observation databases plus the referenced map catalogue.

Keep exported files private: labels, scopes, object geometry and exact map
references may describe a household.

## Context and field qualification

The filtered operator list/detail provide bounded read access with names,
categories, rooms, status, placement and map reference. The Vision module
currently exposes a router, with no assistant-side catalogue tool registered.
A future integration with assistant context should be explicitly scoped in
Core and covered by its access policy, without copying private catalogue
contents into generic conversation memory.

The catalogue and offline fixtures can be evaluated without any device
activation. Cross-session registration, physically qualified depth/pose,
automatic identity predictions and field acceptance depend on separate
measured evidence; a successful catalogue import does not certify these.
