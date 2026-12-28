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
