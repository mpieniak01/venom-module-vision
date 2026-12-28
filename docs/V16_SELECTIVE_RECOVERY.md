# V16 offline mask recovery and selective target/context validation

Both APIs are available in `venom_module_vision.recovering_handoff`.
The original V14 estimator and V15 matcher are unchanged.

## Recover missing masks

`recover_instance_mask(rgb, bbox, cheap_result, semantic_hint=None)`
takes the previous `InstanceMaskResult` from the V14 cheap estimator. It returns a
frozen `RecoveredMask` with the crop-local binary mask or None, status
(estimated, unavailable or ambiguous), reason, strategy, elapsed time in
milliseconds and recovery_attempted flag. A valid accepted mask, including its
strategy and reason, is carried through. A cheap ambiguous result is final.
Invalid crops, incompatible hints and work-limit rejections cannot generate a
new mask.

Recovery is explicitly attempted on a valid unavailable crop. It compares
the existing V14 refined estimator and an independent border-colour estimate.
The original estimator is bounded to one million native ROI pixels and a
512-pixel work side, with at most 14,400 rectangle hypotheses and four
GrabCut iterations across its two independent seed rectangles. The
border-colour method uses a work side of at most 384 pixels and two thresholds:

- Sample an outer image band of 1/20 of the smaller side (at least two pixels).
  Compute a Lab median and the 90th percentile of the distances from that
  median. Reject a border with spread above 30.
- Use thresholds max(12, spread + 8) and that value + 6. Each foreground
  region must be closed within the image, satisfy the existing V14 component
  and area checks, and have visible boundary contrast.
- Accept both colour regions only at IoU ≥0.72. Reject multiple regions and
  conflicting estimates. When both refined and colour masks are available,
  require IoU ≥0.72 and a valid common component. Output their intersection.
- A supported refined image mask can survive an unavailable colour estimate.
  The colour estimate can survive an unavailable refined estimate only when
  its two thresholds and independent boundary evidence agree. A semantic hint
  alone does not support recovery. Refinement ambiguity is final.

The result exposes an in-memory mask for local matching. Report only scalar
mask metadata when persisting experiment diagnostics. Estimated masks remain
image-derived spatial priors and have limited recall under heterogeneous
background, viewpoint shifts, noise and low contrast. Additional work has
a measurable cost.

## Selective target-specific context

`inspect_target_context_candidates(reference_rgb, reference_bbox,
candidate_rgb, candidates, reference_mask=None, candidate_masks=None,
*, use_context_veto=True)` preserves the V15 cohort and diagnostics contract.
With veto disabled it directly uses the original V15 local matcher. With
veto enabled, V15 local selection runs first over the entire candidate cohort.

Unavailable, abstained and ambiguous selections end immediately.
Only a unique proposal incurs additional descriptor work, recomputing its
target pair and describing the two expanded context regions. Over a cohort of
up to four candidates there are at most nine descriptions and six geometry
comparisons (four local, two cross-channel).

Cross-channel target/context and context/target comparisons use the existing
V10 held-out geometry validation. A supported or competing mapping vetoes the
local winner. Unavailable descriptors yield context_not_evaluable; execution
failures yield context_geometry_unavailable. Both lead to conservative
abstention. Context/context geometry is never computed, so matching global
background alone cannot veto a valid local proposal. No veto can select an
alternative candidate or promote insufficient local evidence.

The additional scalar context_evaluated indicates whether the context stage
was attempted, including unavailable or failed evaluations. The legacy
context_matches, context_inliers and context_reason fields stay null. Only the
winning candidate has cross-channel fields populated. The output excludes
pixels, masks or descriptors.

These are CPU offline research methods with no change to production handoff,
calibration or actuation.
