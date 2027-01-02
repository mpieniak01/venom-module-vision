# Room workspace API

Vision exposes a private room workspace over existing catalogues. The room
identifier is the triple `building_id`, `level_id`, `room_id`. The endpoints
require the same operator transport and access policy as the map catalogue,
return `Cache-Control: no-store`, and are read-only.

## Resolve and read the context

`GET /api/vision/v1/rooms/resolve?map_id=...&revision=...` returns
`{room, ambiguous}`. The room is the scoped identifier object or null. Exact
SHA-verified assignments take priority. Multiple distinct room assignments
set `ambiguous=true`; multiple zones of the same room resolve to that room.
When a revision has no explicit assignments, matching map metadata can resolve
to a known room in the location directory. Unknown map revisions return 404.

`GET /api/vision/v1/rooms/context?building_id=...&level_id=...&room_id=...`
returns `schema_version: 1` and the following fields.

| Field | Meaning |
| --- | --- |
| `room`, `locations` | Scoped room identity and location directory |
| `binding_revision`, `bindings` | Current binding revision and assignments for the room |
| `source_refs` | Unique exact map reference, existing map summary, all matching room bindings, optional singular binding, preference (explicit binding), registration status and native layer references with room assignment flags |
| `coordinate_frame` | Shared target exact reference, frame ID, unit, right/forward horizontal axes and native target axes, or null |
| `shared_space_ref` | Selected shared-space `{space_id, revision, sha256}`, or null |
| `shared_space_status` | `qualified`, `partial`, `pending`, or `conflict` |
| `shared_space_candidates` | Current non-superseded matching space revisions with their catalogue status |
| `registrations` | Existing registration summaries relevant to the room's exact maps and building/level |
| `camera_profiles` | Scoped calibration profile summaries with SHA; a legacy room-id match is `scope_status: unverified` and is shown only when the room id is unique |
| `semantic_objects` | Read-only active room object references, capped at 100, with total count, truncation status and revision of the entire scoped active set; map placements only when their exact reference belongs to this room |
| `robots` | Rider and Loona, with `pose: null`, `pose_status: unknown` |
| `readiness` | Shared geometry, possible occupancy input, robot-navigation flags and reason codes |
| `context_revision` | Stable SHA-256 of the response state and occupancy algorithm version; also returned as a quoted ETag |

Source assignment is scoped and exact. A map with an explicit binding to one
room does not fall back to metadata for another. Historical revisions remain
available for inspection. Only references included in the selected shared space
with status `reference` or `registered` can contribute to spatial fusion.
Pending and invalid registrations are visible. A shared-space reference may be
on a different room in the same level; only the selected room's own assigned
geometric evidence is fused. Competing active candidate spaces require operator
resolution and yield a context without a selected shared frame.

`readiness.occupancy` indicates that a qualified source has a supported input
layer. The occupancy endpoint determines whether it actually contributes valid
evidence. Robot pose, a common vertical datum, physical clearance, and traversal
qualification are independent of this context. `readiness.robot_navigation`
is currently false, even when both occupancy and geometry are available.

Context reads are appropriate on room selection, explicit refresh, and after
catalogue, binding, shared-space or calibration changes. Repeated reads of the
same state have the same context revision. A room missing from the directory
returns 404; a location or binding revision changed during a read returns 409.

## Derived shared occupancy

`GET /api/vision/v1/rooms/occupancy?building_id=...&level_id=...&room_id=...&context_revision=...`
requires the context revision obtained by the client. A stale revision yields
409 `room_context_changed`; reload the context before requesting occupancy
again. The response includes `context_revision`, `shared_space_ref`, `status`,
`reason`, `grid`, and `sources`. `grid` may be null if the shared frame or
qualified evidence is unavailable.

The grid is right/forward in the shared target map's horizontal frame. The
origin `origin_xy_m` is the lower edge of cell `[0,0]`. Cell centers are
`origin_xy_m + [(col + 0.5) * cell_m, (row + 0.5) * cell_m]`. The flat `cells`
array is row-major with rows increasing along forward Y. Cell size is at least
0.05 m and may increase to fit a maximum 256 × 256 grid. The legend is:

| Code | Evidence |
| --- | --- |
| -1 | Unknown or uncovered |
| 0 | Supported free cell |
| 1 | Supported occupied cell |
| 2 | Conflicting free and occupied evidence |

Validated metric grids in the `right, forward, up` basis contribute their
normalized occupancy values. Their index-zero coordinate is the first source
cell center. Registered sources contribute only within their measured planar
qualification area and use the exact SE(2) transform and measured error bound.
An output cell is free for a source only when its entire error-inflated
footprint is covered by exclusively free source cells. Overlapping occupied
evidence is retained at coverage boundaries. Validated floor polygons with
matching Quest mesh geometry contribute occupied evidence via the existing
provisional 2–40 cm obstacle band and right/up/back to right/forward conversion.
The floor polygon alone, unobserved mesh area, point clouds, unsupported grid
bases, fixture-only registrations, and H40 native-cell diagnostic transforms
do not establish free cells. Explicitly labelled H40 zones are excluded from
shared metric occupancy until their zone masks can be qualified in that frame.
Only validated Quest meshes matching the floor layer's exact source revision
and frame contribute obstacle evidence.

Each source reports its exact reference, binding zone identifiers, registration
status and id, contributing layer IDs, and inclusion status/reason. For included
sources `free_mask_base64` and `occupied_mask_base64` contain compact row-major
bit masks. Decode base64 and read bit `(index % 8)` of byte `index // 8`, where
`index = row * width + col`. The final byte is zero-padded. Grid arrays
`evidence_free` and `evidence_occupied` contain the source/zone counts for each
cell. Disagreeing evidence is explicit and must remain blocked for route
previews. A source may supply no usable evidence; the source entry remains.

This derived workspace previews a static scene and performs no saved map or
calibration changes, robot movements, live pose inference, or mission dispatch.
