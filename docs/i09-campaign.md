# I09 offline DEV campaign

Use the Vision checkout and Cooperation Lab with voyager_gallery on Linux.
Keep data, logs and outputs outside Git in a fresh private directory D. These
commands do not start devices or promote a model. Only the optional extraction
step needs local weights. Each output is created once. After a partial run,
keep the logs and use a new directory with the original inputs.

## Preparing an observational run

1. Freeze the DEV gallery order, query sessions, selected I06 export frames,
   thresholds and reserved session IDs before reviewing predictions. Never pass
   holdout images to the tools. Confirm image retention permission and privacy.
2. Follow [mask extraction](i09-masks.md) to create masks.jsonl from
   requests.jsonl in D. Keep the audit and model revisions. Each query must
   reference the original file under FRAMES. Keep a single target per episode.
3. Store the I06 export in trials.jsonl. In regions.jsonl provide exactly
   episode_id, origin_id, tracked and verified_mask. The boolean tracked must
   come from the actual tracker. Without a semantic detection use false.
   An independent observer supplies the foreground mask in original pixels.
   Mask format is documented in [baselines](i09-baselines.md).
4. Store study.json with version 1, partition "dev", dev_sessions,
   reserved_sessions, trials_sha256, labels_sha256, minimum, margin and views.
   Use SHA-256 of exact file bytes. The annotator can supply labels_sha256
   without revealing labels. Each view contains session_id, instance_id,
   mask and request. The nested request follows the same schema as a query
   image request, with a unique reference key as episode_id. Use at least
   two views of each of at least two individuals from separate gallery sessions.
   The first reference per individual is used for both V21 variants.
5. The custodian retains labels.jsonl and review.jsonl separately through
   prediction. Both use Lab Label v1 with version, episode_id, origin_id,
   instance_id, verified_mask and conditions (similar, occlusion or dusk).
   The second reviewer checks each annotation without predictions. Resolve
   disagreements before freezing the study. Both final records must agree
   exactly after parsing, in any row order. Matching files cannot prove
   reviewer independence. Re-freeze and rerun if any annotation changes.

From the host checkout with D and FRAMES set to absolute paths, run

```sh
export PYTHONPATH="$PWD/modules/venom-module-vision:$PWD/modules/venom-module-cooperation-lab:$PWD"
.venv/bin/python -B -m scripts.i09_campaign --root "$D" prepare --images "$FRAMES" &&
.venv/bin/python -B -m scripts.i09_campaign --root "$D" predict --kind observational --masks
```

Preparation packs approved RGB bytes into draft.json and queries.jsonl.
Allow for six hex characters per pixel and indices for each mask. Split large
campaigns in advance into disjoint batches under the Lab file limits.
Prediction writes baselines, plan, outputs, manifest and prediction.json.
Automatic decisions use detected regions. Verified decisions receive the
reference region and a valid track, without the target identity.

After prediction, place the two sealed annotation files in D and run

```sh
.venv/bin/python -B -m scripts.i09_campaign --root "$D" score
```

For synthetic controls with prepacked draft, queries and trials, skip prepare,
use predict --kind control and provide labels.jsonl for scoring. Omit --masks
only to evaluate the V13 fallback. Document simulated detector inputs explicitly.

## Interpreting paired.json

Lab reports coverage, errors, refusals, lost tracks, missed detections and
resource metrics for each arm. The campaign adds the kind, per-episode
[automatic, verified] outcomes and transition counts split by membership
in the gallery. For unseen items distinguish refusal from failure to detect.
The verified pass changes both region and track availability. Improvements
after a missing detection or lost track cannot be attributed to mask shape
alone. Compare times only over equivalent work boundaries. The script keeps
the baseline and makes no acceptance decision.

See [I09B offline profiles](i09b-profiles.md) for independent detector and appearance comparisons.

Gallery and query images must fit the V21 limit of 1,000,000 pixels each. Preparation and baseline scoring reject larger frames before matching.
