# I09 offline V21 baselines

Use Linux with Vision and the optional Cooperation Lab checkout containing
`perception.voyager_gallery`. The two baselines consume precomputed detections
and tracks. No device, calibration, training, weights or query identity labels
are needed here. Keep images and all generated files in a private DEV directory.

## Inputs

* `draft.json` follows Lab's Voyager gallery Plan v1, omitting exactly
  `segformer_v21`, `instance` and `baselines_sha256`. Include the exact
  SHA-256 digests of the trials, query file and independently held labels.
  Reserve sessions by ID and use disjoint gallery and query sessions.
* Enroll at least two identities, each with at least two different views.
  Preselect their order before prediction. Each view records the session,
  original digest, instance ID, RGB and a foreground mask. V21 uses the first
  view per identity. Lab's separate multiview variant uses all views.
* `trials.jsonl` is the I06 DEV export. `queries.jsonl` follows Lab's Query v1,
  one selected frame per episode. Fields are version, episode_id, origin_id,
  rgb_hex, detected_mask, tracked and verified_mask. Supply exact RGB8 bytes
  as lowercase hex in row order. A mask uses width, height and pixels, a
  sorted list of unique zero-based row-major foreground indices. An absent
  detection requires null and tracked=false. A present mask with tracked=false
  represents loss of track. Use independent verification for the reference mask.
* For externally generated masks add `--masks "$D/masks.jsonl"`. Each row
  contains version (1), episode_id, origin_id, segformer_v21 and instance.
  The last two values are masks or null. The semantic mask must match the
  query detection exactly. Both arms share the query's track status. A missing
  mask always implies no track. Archive upstream model revisions, prompts and
  timings separately. File digests cannot certify how masks were produced.

## Generation

From the host checkout with D set to the absolute private study directory,
run the following to generate just the two baseline files. The campaign
runner invokes this step internally, so use a fresh directory for each run.

```sh
export PYTHONPATH="$PWD/modules/venom-module-vision:$PWD/modules/venom-module-cooperation-lab:$PWD"
.venv/bin/python -B -m scripts.i09_baselines --root "$D" \
  --draft "$D/draft.json" --trials "$D/trials.jsonl" \
  --queries "$D/queries.jsonl" --masks "$D/masks.jsonl" \
  --baselines "$D/baselines.jsonl" --plan "$D/plan.json"
```

Omit `--masks` for the local V13 diagnostic. This estimates a closed boundary
inside the semantic proposal padded on each side by one quarter of its longer
coordinate span, clipped to the image. An unavailable estimate stays a miss.
Report this separately from an independent prompted instance model.

The generated plan binds the baseline bytes, ordered gallery, matcher revision,
NumPy and OpenCV versions, arm and mask source (including the external instance
file digest when supplied). Keep the original draft and all inputs. Lab validates
DEV provenance and performs final scoring separately. Outputs must be new.
If writing the plan fails, the baselines file may already exist.

## Interpretation

Both arms compare the selected foreground with the same gallery using
[V21](V21_SPATIAL_EVIDENCE.md) on the supplied RGB grid. Use native crops
within V21 bounds and retain some surrounding background. Very small,
oversized, disconnected, flat or ambiguous regions can cause refusal.
Only one consistent candidate with all rivals explicitly inconsistent earns
an ID. A single unavailable rival prevents a claim. This conservative study
rule can yield low coverage as the catalog grows. It does not update runtime
memory or establish physical identity.

Automatic scoring uses the detection and track. The verified pass uses only
the reference mask with an active track. Both verified arms therefore make
the same decisions. Compare their automatic outcomes to isolate mask effects.
Latency measures mask unpacking and V21 matching after enrollment, excluding
detection, segmentation and file I/O. Peak memory is Linux process RSS high
water in bytes, shared across calls. Keep upstream costs separate.
