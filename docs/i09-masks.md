# I09 automatic masks on local DEV frames

Run [i09_masks](../scripts/i09_masks.py) in a private workspace with the
Vision models extra installed, the pinned SegFormer snapshot in the local
Hugging Face cache and a local SAM-family safetensors snapshot. The tool
uses CPU, never requests a camera and loads both models locally.

## Inputs

Freeze one unmodified JPEG or PNG and one target ADE20K class per episode
before inference. Keep gallery and reserved sessions out of the input.
Check consent, source provenance and privacy before preparing the JSONL.
One example request with a placeholder digest follows.

```json
{"version":1,"partition":"dev","privacy_review":false,"episode_id":"probe-01","origin_id":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","target":"cabinet","file":"session-a/frame-007.jpg"}
```

Set origin_id to SHA-256 of the original encoded file. Use relative paths
under the input root. The CLI rejects flagged inputs, duplicate episodes or
origins, additional fields such as labels and verified masks, and invalid
digests. Keep the image within Vision decode limits and 4,718,592 bytes.
Use the exact trimmed model class name. Background and person targets are
unsupported. A false privacy flag alone cannot establish consent or eligibility.

```sh
HF_HUB_OFFLINE=1 python -m scripts.i09_masks \
  --root "$FRAMES" --requests "$D/requests.jsonl" --sam "$SAM_SNAPSHOT" \
  --masks "$D/masks.jsonl" --audit "$D/mask-audit.jsonl"
```

Use new private output paths with restrictive permissions. Discard partial
outputs if the command fails. The limits are 10,000 rows and 64 MiB of masks.

## Outputs and interpretation

SegFormer B0 returns class scores. The tool keeps only one unambiguous
connected component of the requested class, using Vision's minimum area and
mean confidence thresholds before image projection. No component or multiple
eligible components yield two null masks. A connected component may contain
several adjacent objects. The component bounding box prompts the existing
PromptedMaskEstimator. An unsupported crop or rejected proposal leaves the
instance mask null. Model execution failures stop the run.

Each mask uses full image width, height and sorted zero-based row-major
pixel indices. The audit includes the decoded RGB8 SHA-256, reasons, model
calls and timings including first-use costs. Record both model revisions and
freeze the request, masks and audit with the campaign. No RGB file is exported.

To use the sidecar with [i09_baselines](../scripts/i09_baselines.py), keep
the same episode and origin IDs, pass masks.jsonl through `--masks`, and
use segformer_v21 as Query.detected_mask. Use the same decoded full-frame
RGB bytes as Vision frames.decode and compare their hash with the audit.
Provide actual tracker state and separately verified masks in the query.
The mask generator supplies neither tracking nor identity truth. Counts of
accepted proposals measure availability only.
