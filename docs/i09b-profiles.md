# I09B offline instance profiles

This is a parallel DEV comparison for [I09](i09-campaign.md). It does not update
the live registry, gallery or world state. The offline instance worker chooses
RF-DETR-Seg Nano on both CUDA and CPU with the argument `auto`.
Pass the corresponding local checkpoint and interpreter. For a batch with a
known target, use `instance_policy.default_profile(device, target)` first.
It returns YOLOE for the eight additional indoor labels. Select
`scene=True` for SegFormer context. The CLI does not switch models mid-batch.
The policy is a starting point for measurement, not permission to confirm IDs.

## Default launcher

From the Vision checkout, pipe a validated RGB stream into
`python -m scripts.voyager_detect "$RUNTIME" "$OUT" --device cuda`.
Omit the device for CPU. The launcher selects the interpreter in
`$RUNTIME/<profile>/bin/python` and pinned weights in
`$RUNTIME/checkpoints/<profile>/`. Use a trusted local runtime only.
The launcher preserves the input protocol and exclusive output creation.
Use `--profile yolo26n-seg` for the lower-latency CPU option.
For a homogeneous batch, `--target door` routes to YOLOE. The target in
each input record still controls region selection. Split batches before
launch if they require different models.

## Runtime

Run the input validator and scorer in the Vision environment with Cooperation
Lab on PYTHONPATH. Set PYTHONPATH to absolute checkout roots for workers too.
Use an isolated model environment with NumPy, Pillow and the appropriate
local model dependencies. The tested versions were torch 2.8, rfdetr 1.14.3,
ultralytics 8.4.270 and transformers 4.57.6 for OmDet. No installation in the
host process is needed. The worker checks checkpoint digests before loading.
For YOLOE run in the directory containing the pinned mobileclip2_b.ts.
OmDet expects a local model directory, RF and YOLO expect a .pt file.
SegFormer uses the existing Vision snapshot and ignores the weights argument.

Use a private empty destination and enable pipefail. D contains the approved
I09 archive requests under masks/requests.jsonl and the synthetic controls
under controls/ (208 × 136). FRAMES is the original archive. No raw image is
written by the detector. Treat the receipts and pipe contents as private.

```bash
set -eo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 YOLO_OFFLINE=true
"$VISION_PY" -m scripts.i09b_inputs "$D" "$FRAMES" |
  "$MODEL_PY" -m scripts.i09b_detect auto cuda "$RF_WEIGHTS" "$OUT/rf.jsonl"
"$VISION_PY" -m scripts.i09b_score "$D" "$FRAMES" "$OUT/rf.jsonl"
```

For extraction only, use `i09b_inputs --requests-only REQUESTS FRAMES` with
the [DEV request contract](i09-masks.md). Discard incomplete outputs on error.
Use the paired scorer only on complete mixed campaigns with paired archive
episode names ending in -rider and -xiaomi. It checks ordered RGB hashes,
profile, threshold and dimensions, then writes a separate .score.json.
Each frame has one JSON receipt. The mask is a flattened, big-bit-order
numpy.packbits byte sequence in hexadecimal, or null. Box coordinates are
xyxy with exclusive right and bottom. OmDet supplies boxes only.

## Interpretation

Thresholds are frozen before prediction. The archive uses its requested
category. Synthetic trials have no class oracle and accept only a single
candidate in the fixed 16-class set. No reference pixels, previous tracking
decision or target identity enter the detector. A shared singleton class
in both cameras is only an opportunity for matching. Multiple candidates
produce an abstention. Report the unsupported vocabulary separately.

The scorer runs V21 and multiview RGB444 on the native region. The secondary
archived_track arm replays historical track loss. Combined latency sums
per-frame detection and matching service time, excluding startup, IPC and
gallery creation. Report detection coverage with latency because a missing
region skips matching.

For the optional appearance experiment, load a pinned local DINOv2-small
snapshot with `instance_embeddings.load_embedder(path, device)`. Call the
returned function on RGB and a binary mask. Use `match_identity(vector,
views, threshold=..., margin=...)` with (ID, vector) gallery pairs. Choose
both parameters on disjoint DEV evidence. The rectangle retains background.
A missing vector yields no ID. Scores are rescaled similarities, not
probabilities. Keep gallery and query sessions separate.
