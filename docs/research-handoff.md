# Offline hand-off research (V05)

This path is isolated from live camera APIs, overlays and motor control. It is an experimental procedure for a fixed tabletop with a qualified Rider view and one separately calibrated secondary view. F1 qualification and independent ground truth are required for physical claims.

Choose the second camera before each run. Use
`Handoff(loss, deadline_ms=deadline, max_age_ms=age, secondary_source="xiaomi")`
for Xiaomi. The default secondary source is `"loona"`. Either configuration
accepts a Rider return. An observation from the other camera consumes no
evidence slot or analysis cost. Use a fresh `TrackedCandidates` provider per
stream. The [calibration procedure](observation-replay.md) applies to both
secondary sources.

## Data and decision

1. Keep one W1 ObjectMemory per source, session, profile and tracker epoch. Enroll the target from the final **observed** Rider row before loss. Map its capture time onto the host clock using the optical calibration, record its zone and construct `Target.from_memory`. Use the first `unobserved` row of that instance to construct `Loss.from_memory`. Use complete W1 rows. Both rows must share the same profile, local track, last sequence and last capture timestamp. Missing frames, ambiguous loss, camera failure or a sighting over one second old at loss lead to abstention.
2. Enroll `Reference` from the confirmed target crop and a preselected visually distinctive textured patch. An instance without a discriminating visible feature must remain uncertain. Freeze the reference and the detector profile before examining the evaluation episodes. Do not select candidates, patches or thresholds using evaluation labels.
3. Run V04 `observation_replay.replay(..., candidate_provider=TrackedCandidates(device="cpu"), reference=reference, model_version=revision)` separately on each calibrated source. The provider uses the existing local SegFormer and tracker. The caller supplies the pinned model revision, matching native observations, optical clock and calibration. Each stream must have a stable profile and distinct frame IDs and origins. Candidate extraction requires normal exposure. The bottom edge, including the half-pixel margins of its endpoints, must fit a single zone. A target-class crop overlapping the clock marker prevents confirmation. The replay stores only metadata. The injected provider can be substituted for deterministic tests.
4. Construct a fresh `Handoff(loss, deadline_ms=..., max_age_ms=...)` for each strategy. The evaluator validates the native session, epoch, revision and origin and supplies its truth-blind `Evidence` as Vision `Evidence` (convert the nested exposure to a dictionary). `Handoff.step(now_ms, evidence)` returns a versioned decision with an explicit reason, originating image, modelled analysis cost and timestamp. Serialize using `model_dump` for Cooperation Lab `DecisionV1`. A frame supplied before reception consumes no cost or evidence slot. A missing event at the deadline can be closed with `step(deadline_ms)`.

The initial thresholds (0.85 histogram appearance, 0.15 lead over the next crop, 0.9 texture match, exactly one plausible candidate scoring at least 0.70 and 100 ms per adjacent zone) are experimental. A stale or unqualified view, boundary, missing candidate, two similar candidates, implausible transition or insufficient distinguishing feature cannot confirm identity. Local track numbers are never used as cross-camera identity. The policy records separate last-confirmed times for Rider and the team. A later observation cannot alter a terminal decision. Its bounded in-memory history is separate from application state.

This is a deterministic pilot for visibly distinguishable targets. A similar-looking substitution, a change of viewing angle or inadequate segmentation can make image matching unreliable. The thresholds and reference method require validation on F1/F2 material before coverage of physical scenarios can be assessed. The replay analyzes retained images or supplied detections, so a simulated decision cost does not measure CPU/GPU, stream traffic or actual savings. Ground truth remains in the evaluator, separate from the policy.

See [selective acquisition](selective-handoff.md) for the optional offline scheduling experiment.

## Experimental geometry-only comparison

The independent handoff_geometry module supports offline comparisons with the V05 appearance baseline. Enroll a GeometryReference with a known, textured, distinctive patch relative to the reference object's RGB crop. The geometry_candidates function evaluates all detections in the reference class, returning a selection or an abstention and the per-candidate evidence. The match_geometry function is also available for inspecting an individual crop.

The matcher uses bounded SIFT features, reciprocal ratio matches, distinct point locations, a RANSAC homography, coverage of the reference and projection, bidirectional reprojection error and ambiguity checks. Its score measures local geometric support. It may return abstain even when a physical target is present, for example when a small crop cannot furnish enough distinct points. A single copied pattern can also be present on different physical instances. Independent instance labels and a genuinely distinguishing patch are required to assess identity accuracy.

Evaluate the geometry variant alongside the existing appearance method on frozen regions and candidate sets. Include positive and negative instances, changes of scale, viewpoint and natural illumination, repeated textures and multiple plausible candidates. Measure exact matches, wrong matches, abstentions, enrollment coverage and runtime. Use separate ground truth; local track numbers have no cross-camera identity semantics.

The experiment is isolated from live APIs and the V05 decision policy. A geometry match does not establish exposure age, zone calibration, freshness or source identity, and is insufficient to confirm a physical handoff.

A second independent variant, handoff_normalized, uses crop-local CLAHE on the Lab luminance channel with clip limit 2.0 and a 4 × 4 tile grid. It exposes enroll_normalized and normalized_candidate_features and retains the V05 evidence calculation and ambiguity thresholds. Enroll a reference and compare candidates using the same fixed transform; the output has the existing V05 feature shape. Any target-class crop that cannot be evaluated leaves the frame unqualified. Compare this inexpensive normalization with unmodified V05 and the geometry-only matcher, with the same frozen inputs and separately prepared labels.

## Experimental full-object observability (I4)

I4 evaluates the entire pre-loss detector crop with the same geometric correspondence and conservative candidate-selection rules. Use `enroll_observability(label=..., rgb=..., bbox=...)` from `handoff_observability`, supplying the frozen pre-loss Rider region. Pass the resulting enrollment to `observability_candidates(rgb, objects, enrollment)` for the secondary view. Candidate support records and geometry matches correspond to detections of the enrolled class in input order.

The exploratory quality gate requires a shortest native crop axis of at least 48 px, at least 10 distinct 3 px feature cells and a convex-hull feature spread of at least 0.18 of the described crop area. SIFT sees at most 512 px on the longest axis, with no upsampling. Native texture uses the existing luminance standard deviation (12) and Canny edge density (4/255) gates. Reject over-limit input area, thin downscaled crops and SIFT detections exceeding the 640-feature matching budget. These thresholds are fixed before comparison with the physical evaluation data.

Region support reports native and described dimensions, luminance standard deviation, edge fraction, SIFT keypoint count, distinct locations and feature spread where available. Unavailable measurements are null. A valid crop can fail the observability gate. Report enrollment and candidate support separately, including failures and their reasons. Match scores retain the same geometric thresholds as I2. If a target-class detection lacks adequate support, it cannot be ruled out as a competitor.

The wider region can include contextual background or texture shared between distinct object instances. I4 measures available image support and remains an offline research comparison. Physical identity, freshness and the F2 decision depend on separately qualified evidence and independent ground truth.

## V10 planar overlap qualification and passive proposal

A global cross-camera image match is a different question from instance identity.
The offline `cross_view_calibration` module separates explicit landmark
qualification from an automatic whole-view feature diagnostic.

For actual calibration, an operator independently identifies the same stable,
planar surface in both cameras and supplies two disjoint sets of landmarks to
`fit_planar_calibration(fit_pairs, heldout_pairs)`. Each pair is
`((source_x, source_y), (target_x, target_y))` in normalized frame coordinates
within [0, 1], where the last pixel has coordinate 1 along each axis. Record
source and camera profile, pair exposure qualification, plane identifier,
observation session and landmarks separately. Never reuse automatic proposals
as independent manual truth. The caller must ensure that the camera poses,
optics and surface remain valid. A mapping qualified for one plane cannot be
extrapolated to floor, wall or objects at different depths.

The initial manual thresholds are fixed before evaluation.

- 4–128 landmarks in **each** set. Landmarks at either end must be distinct
  across both partitions (minimum separation 0.003 in normalized coordinates).
- Convex-hull coverage in each view must be at least 0.01 of frame area on the
  fit set and 0.005 on the separately held-out set.
- Fit a homography using the fit landmarks alone. Every fit and held-out
  correspondence must have normalized symmetric reprojection error at most
  0.02, and each set must have median error at most 0.012. The error for one
  pair is the larger of the forward and inverse Euclidean errors, so neither
  view can hide large geometric disagreement. These dimensionless errors are
  fractions of the normalized image axes; they are not physical distances.
- Reject degeneracy, excessive condition number (>10,000), mirrored
  projection, a projective horizon inside the observed support, or projection
  outside either image.

Only a qualified manual result exposes a matrix and support hulls.
`project_planar_roi(result, (x, y, right, bottom))` returns the four projected
normalized target corners if the source ROI lies inside both the fit and
held-out hulls and its projected corners lie inside both target hulls.
Otherwise it returns `None`. This is conservative interpolation for the
specified plane, not a way to label a detector region or confirm visibility.

`inspect_cross_view(first_rgb, second_rgb)` is an alternative diagnostic
for passive paired RGB frames whose landmark truth is unavailable. It reports
only aggregate numbers and reasons. It uses bounded native SIFT input (minimum
axis 48 px, maximum 1920 × 1080 pixels), the existing texture gates, no
upsampling, longest described axis at most 512 px and at most 640 detected
features. Reciprocal ratio matches (0.75) are deduplicated in 3 px cells in
both described views and ordered by normalized source position. Alternating
rows form disjoint fit and held-out feature partitions of at least eight
matches each. RANSAC fits the first partition only, at a normalized threshold
of 0.02 and at most 2,000 iterations. The second partition is evaluated against
that fixed fit. Each partition must supply at least eight geometrically
supported matches, at least 65% inliers by symmetric error (at most 0.02), a
median symmetric error of at most 0.012 across all pairs, and the same spatial
coverage thresholds as the manual route. Refuse a competing coherent
one-way correspondence group in either view and implausible projections.

For diagnostic results, fit/held-out counts are the tentative partition sizes.
Coverage describes the tentative convex hull where no valid fit was available,
and the inlier hull when errors were measured. Error fields for both partitions
include outliers; unavailable measurements are null. A supported proposal can
be associated with a shared textured plane, but held-out keypoints from the
same images are not independently annotated landmarks. A failed proposal
cannot prove that the views are disjoint. The result has no matrix, calibration
qualification or identity assertion, and cannot be passed to
`project_planar_roi`. Neither route changes the V05/F2 decision policy, live
APIs, camera configurations, motor controls or image retention.

## V11 bounded automatic region proposals (I5)

The offline region search compares the frozen pre-loss Rider detection and
every detection of the same class in a paired secondary frame. Use
`region_search.inspect_region_candidates(reference_rgb, reference_bbox,
candidate_rgb, candidates, max_hypotheses=100)`. Both images are native
RGB uint8 arrays. The reference bbox and each member of the sequence
`[(candidate_id, bbox), ...]` are half-open integer pixel rectangles
`(left, top, right, bottom)` in their respective full image. Candidate IDs
must be unique nonempty strings. The caller is responsible for a complete
same-class candidate set and must preserve the frozen detector inputs.

I5 declares at most five windows per bbox before inspecting any image:
the full rectangle and four corner-anchored tiles, each 75% of the bbox
width and height, rounded up to native pixels. If the tiles would have an
axis shorter than 48 native pixels, use the whole rectangle alone. An
invalid or smaller whole rectangle prevents evaluation. The Cartesian
product of reference and candidate windows defines at most 25 hypotheses
per candidate. The hard limit is four candidates and 100 total hypotheses.
An optional lower limit must be a positive integer no greater than 100.
If the complete plan exceeds the requested budget, I5 returns an abstention
without evaluating any hypothesis. It never truncates the competitor set.

Each window description is computed only once per bbox. V10's identical
feature and fit/held-out diagnostic is evaluated on all declared window
pairs. The maximum query performs 25 window description attempts and 100
pair comparisons, including failed texture gates. A full-crop input or SIFT
work-limit can be recovered by all four tiles. A tile work-limit, unexpected
OpenCV failure or candidate with no evaluable pair leaves its region
unresolved. Candidate ordering is canonical by ID, and acceptance requires
the complete search. Two or more supported candidates, or any V10 competing
feature mapping, cause ambiguity. A single supported candidate can be
proposed only if every other candidate has completed an evaluable search.
No supported candidate leads to abstention.

The result is a dataclass suitable for `dataclasses.asdict`. Its status
is `proposal_supported`, `ambiguous` or `abstain`. Only the first has
a selected `candidate_id`. Each candidate diagnostic includes its ID and
status (`proposal_supported`, `ambiguous`, `unavailable` or `abstain`),
reason, planned/executed/evaluable hypothesis counts, count of supporting
hypotheses and counts grouped by V10 reason. `reference_roi` and
`candidate_roi` are the first supporting window pair in fixed full,
top-left, top-right, bottom-left, bottom-right iteration order, or null if
none supported. They are normalized half-open rectangle edges by full
image width and height, distinct from V10's normalized keypoint coordinates.
These windows are diagnostic bounds for the supporting hypothesis, not a
localized object or a qualified planar projection. The query also reports
the planned and attempted hypotheses, window description attempts and
elapsed wall time in milliseconds. Failed preflight performs zero feature
work. No pixels, raw feature descriptors or homographies are returned.

Compare I5 against V10 whole-bbox diagnostics on exactly the same paired
observations and separate physical truth. Report both successes and
abstentions, candidate ambiguity, description and hypothesis counts, and
elapsed runtime. Searching multiple windows increases opportunities for
coincidental geometric support. Holdout features in each V10 hypothesis
remain disjoint features from the same images, and the hypotheses themselves
are correlated because the windows overlap. A supporting region can be
background, copied texture or a shared surface. This offline experiment
does not qualify physical identity, freshness or the F2 policy and has no
connection to live camera acquisition or actuation.

## V12 foreground and background proposals (I6)

I6 adds an offline diagnostic over the same detector candidate list used by
I5. Each bbox can carry a native, bbox-local binary foreground mask (bool or
uint8 with values 0/1 or 0/255). The complement inside the bbox defines the
separate background channel. Both channels are measured from the unmodified
RGB image. The mask is a spatial prior supplied by the caller, which can
come from semantic segmentation or independent annotation; its provenance and
accuracy must be recorded externally. Semantic regions can cover multiple
physical instances.

`inspect_foreground_candidates(reference_rgb, reference_bbox, candidate_rgb,
candidates, reference_mask=..., candidate_masks=...)` returns per-candidate
foreground and background diagnostics using the V10 geometric fit/holdout
checks and the bounded five-window enumeration from V11. Native scale and
input/feature limits apply. The image is never altered to draw a new boundary:
SIFT keypoint support near a mask border is excluded with a conservative
descriptor-radius margin. Each channel uses its own normalized support extent.

A supported foreground proposal must be unique across the full candidate set.
Background-only correspondence, an unevaluable foreground or a competing
foreground proposal cannot select a candidate. If the background has no
observable texture, it remains explicitly unavailable; processing failures or
uncovered work limits in the background diagnostic block selection. Identical
background can coexist with independent foreground evidence. A caller mask
that covers the wrong surface can still give a false proposal, so independent
negative controls and truth remain necessary.

Without a supplied mask the central bbox inset is measured as a
`bbox_proxy`. A proxy is strictly diagnostic and cannot support or rule out a
candidate. I6 reports the mask mode for the reference and for each candidate,
and separate channel outcomes, reasons, aggregate hypothesis counts, normalized
window bounds and elapsed time. It does not expose RGB frames, masks, point
coordinates, descriptor arrays or a new identity confidence score.

The input cap remains four candidates and up to five predeclared windows for
each bbox. I6 allows at most 200 total hypotheses (100 foreground and 100
background), refusing an incomplete planned budget before description. The
existing V11 I5 API and its independently bounded 100-hypothesis evaluation
remain available for paired comparisons. Foreground correspondence is an
experimental geometric proposal and does not qualify synchronization,
visibility, identity, freshness or actuation.

## V13 instance-region estimation and feature-support audit

The offline helper `instance_masks.estimate_instance_mask(rgb, bbox,
semantic_hint=None, *, refine=False)` returns a read-only native bbox-local
binary mask for use in I6. It also reports its status, provenance strategy,
reason, area fraction, largest processing region in pixels, evaluated
rectangle count, requested refinement iterations and elapsed time. The mask
is a segmentation hypothesis whose accuracy must be evaluated separately.
Caller-supplied semantic hints use the same local binary contract as I6.

The low-cost path searches at most ten distinct row and column edge
positions on a crop resized to at most 384 pixels per side. It requires a
closed rectangular hypothesis with distributed edge support. A valid
semantic hint can instead provide a single connected foreground component
without running the image-boundary search in low-cost mode. Multiple
significant components or separated cores and competing closed boundaries
produce explicit abstention. Competing disjoint closed regions are also
compared independently of the size bonus in rectangle ranking.
Rectangular evidence may fit some objects poorly, including partial views
and irregular silhouettes.

An explicit refinement request expands the search to at most sixteen edge
positions and 512 pixels per side. If the boundary is unresolved, two
fixed-seed GrabCut trials each request two iterations. Their regions must
agree, have independent border contrast and contain a single component.
Neither refinement nor a semantic hint establishes physical identity.
Refinement compares a valid semantic hint with independently detected
boundary or refined evidence when available. Region disagreement is an
ambiguous result, with no supplied foreground mask. Cheap and refined
status can therefore differ. Weak or unsupported evidence can remain
unavailable. A failed refinement can retain a valid semantic hint with its original strategy
reported. No implicit model loading or camera operation occurs.

Each native crop is limited to one million pixels. Rectangle enumeration
has a hard combinatorial bound of 2,025 cheap or 14,400 refined hypotheses.
The caller owns the per-query candidate budget and the decision to request
refinement, with I6's existing four-candidate and 200 matching-hypothesis
limits unchanged. Keep mask arrays in memory.

For independently generated synthetic truth,
`measure_feature_support(rgb, bbox, mask, truth_mask)` compares a common
SIFT feature cohort using I6's conservative descriptor-footprint margin.
It returns counts of retained, true-supported, falsely retained and
truth-supported features. Its independent truth is never passed into the
estimator. This diagnostic reports aggregate counts only. Identification
accuracy, negative controls, selective invocation costs and physical
qualification are separate empirical measurements.

## V14 pretrained box-prompted instance masks (I8)

The offline `prompted_masks.PromptedMaskEstimator` optionally uses a pretrained
SAM-family segmentation model independently of the detector and V13's boundary
and appearance proposals. It accepts a native RGB uint8 frame and the complete
half-open detector bbox `(left, top, right, bottom)`. The caller must supply a
local model snapshot explicitly. The module needs the optional `models`
dependencies for real model inference; deterministic tests inject a backend.

The tested checkpoint is [Zigeng/SlimSAM-uniform-50](https://huggingface.co/Zigeng/SlimSAM-uniform-50/tree/d67c795ed0caaec7423d799da25cdeded48aac40),
revision `d67c795ed0caaec7423d799da25cdeded48aac40`, Apache-2.0, with
`model.safetensors` SHA-256
`c6146291d993f315ae1951e1209555d6c9dea1404546dc54edbc3f15fb1d8e69`.
The model card describes SlimSAM as a pruning and distillation method using
pretrained SAM. This research path does not train or fine-tune the model.

Supply the snapshot previously downloaded and verified by the operator:

```python
from venom_module_vision.prompted_masks import PromptedMaskEstimator

estimator = PromptedMaskEstimator.from_snapshot(snapshot_path, device="cuda")
result = estimator.estimate(rgb, bbox)
```

Both `cpu` and `cuda` are explicit devices. The loader requires local
`config.json`, `preprocessor_config.json`, and `model.safetensors`; it uses
`local_files_only=True` and `use_safetensors=True`. There is no model load at
import, application startup or camera request. Repeat inference reuses the
loaded model. Model/device initialization failures are reported by the loader.

For bounded native crops (at most one million pixels), a 10% margin limited to
64 pixels adds context around the box, clipped to the frame. The context can be
at most 1152 pixels on either side. Each eligible crop triggers one SAM forward
with a single bbox prompt and at most three output mask proposals. The decoder
logits are projected to native context coordinates and then clipped to the
original box. Predicted IoU must be between 0.70 and 1; stability, measured as
the area ratio of the `logit > +1` and `logit > -1` masks in the bbox, must be at
least 0.75. The existing component and area checks require one significant
region with area fraction 0.08–0.94 and reject weakly joined sizeable cores.
Near-tied eligible masks (quality lead at most 0.05) with mask disagreement
`1 - IoU > 0.50` lead to ambiguity. The quality, stability and component
thresholds are fixed for the initial experiment.

The result carries a read-only native crop binary uint8 mask (0/1) only when
`status == "estimated"`. Other statuses are `ambiguous` and `unavailable`.
Diagnostics include elapsed milliseconds, the selected proposal's predicted
IoU, stability, area fraction, the largest near-tie disagreement if any,
context pixel count, proposal count, and attempted model-call count. Invalid
inputs make zero model calls. These scalar model predictions describe mask
quality and cannot confirm physical identity. Missing or unstable masks require
an explicit abstention or a separately declared fallback policy. No annotations,
identity labels or calibration results enter the estimator. No images or
masks are written to disk by this module, and the live decision policy,
service, camera and robot settings are unaffected.

### One W1 / F1 / F2 recording

For a continuous offline recording, use
`venom_module_vision.episode_export.export_episode`. Supply the frozen request
and both native streams (Rider and Loona or Xiaomi), their calibrations, the
same displayed host clock, separate per-camera candidate providers, the
enrolled appearance reference and model revision. Store the last observed W1
row and the W1 loss in `MemoryEvent` envelopes with the tracker frame sequence,
capture time and separately recorded host receipt time. The envelope's row can
be obtained with `MemoryRow.from_memory` from the tracker update. Use
`missing=None` only for a camera-unavailable event with no loss row.

Include the exact Rider native sighting in the recording and, for loss on a
new frame, the immediately following native Rider frame. Their session,
sequence, tracker profile and Pi capture timestamp must match the W1 envelopes. The native
epoch and tracker-memory epoch describe different lifetimes; both are retained.
The replay-derived sighting must place the same track in a qualified zone and
provide a verified optical interval. Its upper bound initializes the F2 host
sighting time. Loss on a frame requires a qualified optical interval on that
frame too. The subsequent observations keep their own capture or publication
clock; absent partner clock evidence leaves exposure unknown. Duplicate images,
stream resets, changed bindings and out-of-window observations fail the
recording. An optional cancellation timestamp preserves the decision window.

The returned object contains the F2 `trial` metadata and the pre-loss
observations and memory envelopes for audit. Serialize the trial as one JSONL
line for F2; retain the rest as private provenance. The frame budget covers
observations other than the two bound W1 frames. Supply physical identity
labels separately to the evaluator. This function performs no device access
or persistence and neither includes image bytes nor accepts evaluation truth.
A fixture recording qualifies the export path only; physical measurements
require independently annotated episodes.
