# Active RGB-D acquisition replay (SMX-12 draft)

The offline adapter accepts the current Vision `Packet` + reconstruction
`Evidence` + `static_mask` contract, from a qualified sensor and its
local optical-camera pose. It can replay successive observations while
keeping rejected samples and their reasons linked to the original input.
No new depth or pose capability is declared by this adapter.

## Acquisition journal

Keep the original newline-delimited acquisition journal in local,
access-controlled storage. The first record is the existing reconstruction
`Setup` (see [the qualification contract](reconstruction.md)). Append each
complete `Sample` as one UTF-8 JSON record, including failed qualifications
and their original payloads. The adapter does not store a second copy of
the raw measurements or publish them to the map catalog. The caller must
retain the input journal to make receipt provenance independently replayable.

```bash
python -m venom_module_vision.active_replay < survey.jsonl > preview.json
```

The Python entry point accepts one to eight complete record byte strings
at a time using `ActiveReplay.ingest_batch`. A record hash covers its exact
bytes, excluding the JSONL line delimiter. A repeated capture identity
(source, session, sequence) with the same bytes returns a retry receipt
referencing its first receipt, including whether the first was accepted or
rejected. Changed bytes for that identity are rejected as a conflict. An
invalid sample receives a hash, index and rejection reason even when its
identity cannot be decoded. A corrected capture must receive a new capture
identity. A batch that exceeds a resource limit is refused before it changes
state; sample-level qualification failures get individual receipts.

Replay order is the acquisition journal order. To recover after stopping,
rebuild the in-memory state from the complete original journal and append
the next observations to the journal. This is a deterministic offline replay
checkpoint, not a transactional native acquisition log or a live transfer
protocol. It does not roll over between frame revisions: use a separate
journal/Setup when the frame changes.

Limits are enforced on the wire record length, total journal sample bytes
(256 MiB), number of attempts including retries (512), batch size (8),
qualified frames and voxel counts. The existing per-frame sample and voxel
bounds apply separately to the static and uncertain previews. A capture
that would exceed either voxel capacity is rejected without updating either
preview. The result is subject to the 64 MiB canonical result limit. Input
and output size errors cause the command to exit with code 2.

## Preview and ROI

The existing metric reconstruction transforms measured, registered axial
depth into the survey frame with the independently qualified optical pose.
Range outliers, zero, saturated values and invalid pose/calibration are
excluded. Mask value 255 enters the static cloud. Valid sensor samples with
mask value 0 enter a separate uncertain cloud. The latter is a view of
measurements excluded from the static mask. It may include moving objects,
low-confidence returns or other uncertain surfaces, and does not establish
object identity or persistent occupancy. Measurements outside the valid depth
range enter neither cloud.

The result includes the pending static reconstruction, uncertain voxel
centroids, qualified observation metadata, and ordered receipt indexes and
hashes. The two voxel clouds may overlap. The mask is supplied by the
qualified acquisition process. No segmentation or automatic motion inference
is performed.

Optional object ROI is a local, axis-aligned box, bound to the exact frame
and revision:

```bash
python -m venom_module_vision.active_replay \
  --roi-json '{"frame_id":"local_room","frame_revision":"survey_1","minimum_m":[0,0,0],"maximum_m":[1,1,1]}' \
  < survey.jsonl > object-preview.json
```

The ROI reports counts of observed voxel centroids in the box in each
cloud. Unobserved volume remains unknown. There is no free-space or
occlusion-completion calculation and no inferred coverage percentage.
This is sufficient for a future interactive viewer to display observed
surface candidates and uncertain measurements in their local frame.

## Pending static map

Export a map document carrying the deterministic replay digest, while
retaining the complete replay output and original measurements locally:

```bash
python -m venom_module_vision.active_replay \
  --map-id room --revision active-r1 --created-ms 1700000000000 \
  < survey.jsonl > room-map.json
```

The neutral M01 map contains the static pointcloud only, retains its survey
frame/revision and reconstruction provenance, and is pending. The uncertain
overlay remains in `preview.json`. Catalog import remains an explicit
operator action. A capture without any static points can result in a
preview, but cannot export a map.

## Offline Vision viewer

Open **Offline reconstruction** in the Vision panel and select the detailed
`preview.json` emitted by the replay command above. The browser reads the
file locally (maximum 64 MiB) and checks the replay schema, local frame,
geometry limits, capture receipts, counts and ROI references before drawing.
This is structural verification of a pending result; retain the raw journal
for reconstruction verification and physical qualification.

Use the existing orbit renderer to rotate, pan and zoom. Static and uncertain
centroids appear as separate, independently toggleable overlays. The object's
ROI is an optional dashed box; its counts refer to observed centroids within
the box. The remaining volume and gaps have unknown status. The file is not
transferred to any backend, saved to the catalog or activated.

For a reproducible browser fixture, use the synthetic
`tests/fixtures/active_replay_preview.json`. The Python test reconstructs it
from the exact `active_replay_samples.jsonl` journal. The fixture has two
accepted observations, one tracking rejection, an exact retry, a static
voxel and a separate uncertain voxel. Use the same command with the journal
and the ROI from the fixture to reproduce it.

## Current qualification boundary and acceptance

- Automated tests use synthetic, sparse RGB-D captures to check deterministic
  incremental/full replay, exact retries, conflicts, pose/revision/calibration
  rejection, bounds, range outliers, mask-separated moving observations,
  ROI, and neutral decoder compatibility.
- The current Quest source registry advertises stereo and pose. Raw Camera2
  stereo, estimated depth, IR or headset-only pose cannot satisfy this
  metric contract. Native SMX-10/11 must supply actual synchronized,
  registered sensor depth and an independently qualified optical-to-local
  transform, or explicitly remain measurement-only.
- Integration with the live scan session, room/object candidate segmentation
  and physically confirmed coverage/lacuna visualization needs the actual
  SMX-10/11 producer contract. Mesh/TSDF and physical comparison
  remain deferred.
- C3 field acceptance still requires measured checkpoints at three or
  more stations and the return route, plus stationary and moving targets.
  Synthetic tests are no substitute for that physical qualification.