# Single-camera object memory replay

From the Vision checkout with the module installed, run
`python -m scripts.w1_replay trace.jsonl truth.jsonl --label cup`.
Use a separate pair of files for each tracker epoch. The CLI runs ObjectMemory
on tracker output offline. It needs no video, model weights or running API.

Example trace with one detection per frame

```jsonl
{"source_id":"xiaomi","session_id":"trial1","epoch":"first","profile":"segformer"}
{"sequence":1,"captured_ms":0,"quality":"ok","objects":[{"track_id":1,"bbox":[4,0,24,20],"label":"cup","score":0.93}]}
{"sequence":2,"captured_ms":90,"quality":"ok","objects":[{"track_id":1,"bbox":[4,0,24,20],"label":"cup","score":0.93}]}
```

Corresponding independent annotations

```jsonl
{"source_id":"xiaomi","session_id":"trial1","epoch":"first","profile":"segformer"}
{"sequence":1,"captured_ms":0,"visible":{"A":[4,0,24,20]}}
{"sequence":2,"captured_ms":90,"visible":{"A":[4,0,24,20]}}
```

Use the same header and one row per frame in order, up to 10,000 frames.
Match sequence and capture time exactly. Label up to two physical targets
of the requested class consistently across the epoch, without consulting predictions.
Use integer XYXY boxes in the same pixel coordinates as the tracker.
Omit hidden targets and use `"visible":{}` when neither is visible.
Missing annotations invalidate the trial. A new epoch starts with no owners.

## Reading the JSON result

For each visible target the scorer considers same-class detections with IoU ≥ 0.5.
No candidate counts as `missed` (including class or localization errors).
Ambiguous matches in either direction and unconfirmed states count as `uncertain`.
For a unique observed match, the first association of each instance ID counts as
`initial` and fixes its owner. Subsequent associations count as `correct` for
that owner and `incorrect` otherwise. The example yields one initial and one correct.

A target changing instance ID also counts toward `id_switches` across adjacent
matched frames or `fragmentation` after a gap. These counters overlap the assignment
counts. `unmatched_observed` includes unused observed instances, including ambiguous
ones. `states` counts all memory states of the class across snapshots, including
retained objects. Compare `targets_seen` with `targets_labeled` and inspect coverage
and fragmentation before interpreting errors. The CLI makes no acceptance decision.
