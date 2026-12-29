# Spatial map exchange (v1)

Vision accepts source-neutral spatial documents from an offline provider or a
controlled operator request. Source-specific metadata stays attached to its
source. Importing a document records an immutable map revision. Activation is
an explicit, separate operation. Existing vision analysis and observation
contracts are unchanged.

## Envelope

The JSON schema is available at `GET /api/vision/v1/maps/schema` or locally
from `MapDocument.model_json_schema()` in `venom_module_vision.spatial_map`.
A small synthetic grid looks like this:

```json
{
  "schema_version": 1,
  "map_id": "sample-room",
  "revision": "r1",
  "created_ms": 1000,
  "status": "pending",
  "frame": {
    "id": "sample-grid",
    "unit": "cell",
    "handedness": "unknown",
    "axes": ["image_right", "image_down", "normal"]
  },
  "sources": [
    {"source_id": "h40", "revision": "s1"}
  ],
  "layers": [
    {
      "kind": "grid",
      "layer_id": "g1",
      "source_id": "h40",
      "source_revision": "s1",
      "frame_id": "sample-grid",
      "width": 2,
      "height": 2,
      "origin": [0, 0],
      "step": 1,
      "cells": [-1, 0, 1, -1]
    }
  ]
}
```

Identifiers are 1–128 ASCII characters, starting with a letter or digit and
continuing with letters, digits or `_.:-`. Paths and URLs do not identify
files in the catalogue. An envelope uses one frame, described by declared
units, handedness and three independent axis labels. Qualification of the
actual axis conventions and measurements is an operator procedure. Incoming
unqualified measurements have status `pending`; unknown source units and
native cell units are allowed in such documents.

Optional envelope fields include `previous_revision` (which must exist for
the same map on import), `building`, `level`, `room` and `metadata`.
The source record can supply `session_id`, `captured_ms`, a provenance
`sha256` and `metadata`; the source digest describes an external artifact.
Source and layer references must be unique and resolve inside the document.

Geometry kinds:

- `grid`: width and height at most 2048 each; `cells` in row-major order
  at index `y * width + x`, exactly width times height entries. Occupancy
  values are -1 (unknown), 0 (free), and 1 (occupied). `origin` is the
  coordinate of the index origin and `step` is the positive coordinate
  increment in frame units, with null for either when not established.
  Optional `raw_cells_base64` stores exactly one original byte per cell.
  Optional `legend` preserves source code descriptions. An original code
  alone does not establish a normalized occupancy state.
- `polygon`: ordered 3D vertices, at least three distinct points.
- `mesh`: 3D vertices and triangular faces by zero-based vertex indices.
- `pointcloud` / `points`: one or more 3D vertices, e.g. measured points or
  source-local route samples.

Layers explicitly name the source id and revision, frame id and optional
`semantic` label. Sources, frames, layers and the map may carry auxiliary
`metadata` (JSON object, up to 128 keys and 64 KiB canonical UTF-8 JSON per
record). Metadata has no metric status of its own. Limits are 512 layers,
64 source revisions, 250,000 vertices and 500,000 triangles per layer.
Both the raw import JSON and the complete canonical document (including
normalized numbers and model defaults) must fit within 32 MiB. Exceeding
either bound returns HTTP 413 `map_too_large`, including when the raw
request fits but the normalized document exceeds the limit.

An optional `data_sha256` is the digest of that layer's normalized JSON
object excluding `data_sha256`. Use the parsed layer's `digest()` method
to reproduce it. This digest uses UTF-8 JSON, sorted object keys, compact
separators, non-ASCII text preserved, finite numeric values and normalized
model defaults. A provided digest is verified before storing. The catalogue
calculates a separate SHA-256 of every normalized full document and
verifies the stored record on read.

## Operator routes and storage

All catalogue data routes use the integrated host's existing operator
transport checks, same-origin rules and no-store response headers. Import
and activation use the core module mutation policy and write to
`resolve_module_state_path(module_id="vision", file_name="spatial-maps")`.
Standalone module tests use an isolated temporary directory; there is no
implicit fallback to a user home or global path.

| Method | Path (relative to /api/vision/v1/maps) | Effect |
| --- | --- | --- |
| GET | /schema | JSON exchange schema |
| GET | (empty) | List revisions and their metadata |
| GET | /{map_id}/{revision} | Return one document and its digest |
| GET | /active | Return the active document, or null |
| POST | /import | Import bounded application/json containing a MapDocument |
| PUT | /active | Activate a qualified revision using map_id and revision |

Import does not activate a document. The body contains data only, and the
server chooses its storage path. Repeating an equivalent document at the
same revision returns the first record (a later local `created_ms` is
ignored); any other revision conflict returns HTTP 409. A missing
predecessor also returns 409. A pending revision can be preserved and
inspected, then a later qualified revision can be built with a reference to
it. A validated document requires every layer to be validated, metre frame
units with known handedness, and a known origin and step for grids. Only an
explicit request to activate such a revision changes the active pointer.
Activation accepts an application/json body of at most 4 KiB.

Each immutable revision is stored as a complete JSON record. File writes use
atomic publication, with exclusive creation of revisions and atomic
replacement of the active pointer. A failed publication or a same-revision
conflict preserves the existing state. If activation is interrupted, query
`GET /active` to determine which complete revision is currently active.
Power-loss durability depends on the filesystem's directory entry
persistence guarantees. If a stored revision is corrupt, listing returns
HTTP 503 `map_storage_corrupt` so the operator sees the storage problem;
an intact revision can still be fetched by its map ID and revision.

The catalogue provides interchange, validation and storage. It does not
perform geometric registration, verify sensor accuracy, produce world-space
poses from unknown inputs, or update Voyager object identity. These require
independent measurement and subsequent integration. Use synthetic fixtures
for shared tests; actual floorplans and raw geometry remain local.

## Read-only Vision panel

Open **Spatial maps** in the Vision workspace to load saved map summaries and
select a specific revision. The independent panel requests only the catalogue
and selected revision over same-origin GET requests and works alongside the
camera wall and replay views. Closing it clears local preview state.

Each map shows the declared revision, qualification status, unit, handedness
and frame axes. The layer selector shows the source and source revision,
layer qualification and optional semantic label. A grid displays the normalized
occupancy values (-1 unknown, 0 free, 1 occupied). When its origin and step
are known, the bounds are expressed in the map frame; otherwise the preview
shows row and column indices. Polygon, mesh, pointcloud and points layers
can be inspected in any of the three coordinate planes, with equal scale
on both axes. Positive coordinates go right and down on screen; the selected
native axis labels and original coordinate bounds are visible. Large geometry
is sampled for display only, and the canvas is a visual preview.

View selection is local to the panel. It has no activation, import, editing,
registration or camera-control operations. A qualified revision indicates
the catalogue status of the source data in its declared frame.
