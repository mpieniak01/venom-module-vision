# V21 spatial foreground evidence under changing viewpoints and lighting

This offline CPU research comparison extends the histogram and texture
summary in [V20](V20_PARTIAL_EVIDENCE.md) with the layout of observable
foreground details. It uses V20's existing masks and receipt schema without
changing the established recovery or identity decision.

## Pair contract

`compare_spatial_evidence(first_rgb, first_mask, second_rgb, second_mask)`
in `venom_module_vision.spatial_evidence` accepts native crop-local RGB uint8
arrays and binary masks (bool or uint8 0/1 or 0/255). The input bounds are
at least 24 pixels on the shorter native and working sides, at most
1,000,000 native pixels, and at most 384 pixels on the longer working side.
The result is V20's immutable `PartialEvidence` with `status`, `shape_score`,
`appearance_score`, `partial` and `reason`. External callers measure elapsed
time for the invocation.

## Spatial alignment

1. Validate the significant connected foreground in both native and bounded
   working masks. Resize RGB with mask-weighted area averages. Erode the
   working foreground by one pixel to keep at least 24 interior samples
   and at least floor(25% of foreground area).
2. Whiten the visible silhouette covariance, preserving chirality, and
   align the centroid to a 64 × 64 canvas. Covariance eigenvalues must be
   at least 4 square pixels and their ratio cannot exceed 36. Normalized
   standard deviation is at most 10 pixels, with extent limited to the
   canvas. This compensates for moderate scale, rotation, shear and
   foreshortening. Non-planar viewpoint changes and strong projective
   distortion may remain.
3. Compute log luminance and two log channel ratios on the visible core
   with an additive intensity floor of 8. Subtract the foreground medians.
   Normalize luminance by its 5th–95th percentile span (floor 0.35), use
   0.60 for each channel ratio, and clip to [-2, 2]. The original contrast
   must have luminance span ≥0.20 or channel-ratio span ≥0.16. Require
   at least 24 inner canvas samples and the 90th percentile local detail
   residual ≥0.022 after foreground-weighted Gaussian smoothing.
   This rejects nearly uniform appearance and smooth illumination gradients.
4. Search the 36 orientations 0°, 10°, …, 350° in each direction and compare
   actual overlapping foreground features. Weighted linear resampling uses
   only core-supported features, with weight ≥0.99. Complete silhouettes use
   IoU, partial ones use intersection over geometric mean of occupied
   areas. The overlap score is the smaller of silhouette agreement and
   core intersection divided by the greater core area.
5. The candidate appearance residual weights luminance, red/green
   and blue/green log ratios by 0.40, 0.30 and 0.30. It combines the mean
   overlapping residual (45%) and the 95th percentile local residual (55%),
   using supported 7 × 7 neighborhoods with at least 24 common samples or
   the pixel percentile when none exists. The appearance score is
   exp(-1.8 × residual). Accept candidates only within 0.12 of the best
   overlap and choose the maximum appearance + 0.15 × overlap; break ties
   by overlap then fixed traversal order. Distinct orientations separated
   by at least 60° whose agreement and overlap fall within 0.035 and 0.05
   of the chosen candidate signal ambiguous alignment.
6. Both search directions must have adequate overlap. Report the lower
   overlap and average appearance score. The result is symmetric under
   swapping input order.

## Decision and abstention

| Condition, checked in order | Status | Reason |
|---|---|---|
| Invalid or missing region | unavailable | invalid_or_missing_region |
| Either foreground has weak local detail | unavailable | weak_spatial_evidence |
| No adequate alignment in either direction (overlap ≥0.55 complete or ≥0.45 partial) | unavailable | insufficient_spatial_overlap |
| Appearance ≥0.76 and either alignment ambiguous | unavailable | ambiguous_spatial_alignment |
| Appearance ≥0.76 | consistent | compatible_spatial_foreground |
| Complete pair with appearance ≤0.57 | inconsistent | spatial_appearance_conflict |
| Other cases | unavailable | inconclusive_spatial_pair |

Invalid input gives null scores and `partial=False`. Weak local detail gives
null scores. Insufficient overlap gives finite `shape_score` and null
`appearance_score`. All remaining outcomes report finite scores in [0,1].
The partial flag is set if either significant native foreground contacts
an ROI edge. Interior occlusion may leave this flag false. Low agreement for
partial pairs abstains because the visible regions may differ.

## Research interpretation

The spatial layout is supplementary image evidence, with at most 72
64 × 64 alignment candidates. Background pixels, invisible parts and
downloaded models are outside the comparison. A region can lose a
distinguishing marker when it is occluded, cropped, blurred, undersampled
or excluded by a mask. Two objects can share the same visible markings.
A consistency receipt therefore only indicates compatibility of the
observable foreground, and pair agreement alone cannot establish identity.
Exposure and channel-gain normalization reduces some camera differences;
illumination gradients, shadows, saturation, RGB/IR transitions and strong
viewpoint changes can still cause uncertainty.

Compare V20 and V21 on identical inputs, preserving preceding identity
decisions. Use held-out independently labeled same, different and ambiguous
pairs, report availability and conflicts separately, and freeze source and
thresholds before independent evaluation. Separate mask accuracy from the
spatial comparison using ground-truth synthetic masks only for an explicitly
reported diagnostic. Archived physical observations without independent
identity labels measure availability and agreement. This method has no
runtime integration, camera commands or robot controls.

## Podsumowanie po polsku

V21 porównuje położenie detali barwnych i teksturalnych wewnątrz zachowanych
masek V20. Normalizacja wewnętrzna kompensuje część zmian perspektywy,
ekspozycji i balansu kanałów. Metoda rezygnuje ze wskazania zgodności przy
słabym detalu, niedostatecznym pokryciu i niejednoznacznym obrocie. Małe lub
niepełne maski mogą pomijać elementy różniące dwa obiekty. Zgodność obrazu
pozostaje pomocniczym dowodem badawczym i nie potwierdza tożsamości fizycznej.
