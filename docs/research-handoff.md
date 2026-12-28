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
