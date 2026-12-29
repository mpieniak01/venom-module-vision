# V20 stable visible regions and cross-view foreground evidence

This offline CPU experiment extends [V19](V19_CONTOUR_STABILITY.md) to
smaller native crops, potentially clipped visible silhouettes and objects
whose outer shapes are similar.

## Visible-region recovery

`estimate_partial_mask(rgb, bbox, cheap_result=None, *, contour_result=None)`
in `venom_module_vision.partial_masks` retains V19 estimated and ambiguous
results. A precomputed contour result must describe the exact same RGB image
and xyxy ROI. The additional stage requires a recoverable V19 abstention,
including a valid 24–31-pixel crop previously rejected as invalid input.
Each valid uint8 RGB crop must have a native short side of at least 24
pixels, at most 1,000,000 native pixels and a working short side of at least
24 pixels after any downsampling. The rounded working dimensions are
checked before allocating a resized image. The maximum working side is 384
pixels.

1. Estimate a background in OpenCV Lab using three or four homogeneous
   corners with pairwise median distance ≤15 and within-patch 90th
   percentile residual ≤16. The threshold is the greater of 18 and pooled
   90th percentile residual plus 10.
2. With no agreeing corner set, estimate a pooled border median. Require
   75th percentile Lab residual ≤26 and at least three individual sides
   each with at least half their samples within max(18, spread + 4)
   of that median. The trial threshold is max(18, spread + 6).
   Require at least 45% of the full border to support the selected background.
3. Independently threshold residuals at the selected threshold and the
   threshold plus 8. Require a single significant component under existing
   component and split-core rules. Reject components contacting opposing
   sides or occupying more than 85% of any border side. Require at least
   max(12, floor(working short side / 2)) observed internal boundary
   transitions, at least 65% with Lab gradient ≥10, and mean gradient ≥14.
4. Require the trial masks to agree at IoU ≥0.72. Return their common
   significant region. Recovery preserves holes and includes only pixels
   supported by both trials. The result is immutable, restored to native
   dimensions via nearest-neighbour interpolation if downsampled.

The frozen `PartialMask` extends `ContourMask` and retains its prior work
receipt. `partial_attempted` indicates an extra trial,
`partial_work_pixels` counts one extra working ROI (at most 147,456
pixels), and `partial_stability` reports trial IoU if both proposals were available for comparison. A stability below 0.72 records
threshold disagreement. The accepted strategy is `stable_visible_region`
with reason `stable_visible_component`. Competitors and threshold
disagreement yield explicit ambiguity, and unavailable evidence causes
abstention. Skipped stages preserve zero extra work and a null stability;
failed trials retain their work cost. As in earlier stages, `elapsed_ms`
measures the current invocation.

## Paired visible foreground

`compare_partial_evidence(first_rgb, first_mask, second_rgb, second_mask)`
accepts corresponding crop-local native RGB uint8 and binary mask arrays
(bool or uint8 values 0/1 or 0/255). Each crop must meet the above size
bounds and contain a single significant region. `PartialEvidence` has the
fields `status`, `shape_score`, `appearance_score`, `partial` and
`reason`.

- Shape uses the 96 × 96 centroid/radius-normalized silhouette representation
  from V19. Search 48 rotations in 7.5-degree steps in each direction.
  Complete masks use IoU. If either native mask touches the ROI border,
  compare intersection over geometric mean of occupied areas, maximizing
  across five translations (zero and four cardinal shifts of 5 normalized
  pixels). This allows some missing area and centroid displacement. An
  empty normalized raster abstains. The symmetric search is bounded by 96
  rotations and at most 480 overlaps.
- When downsampling, use area averages weighted by the native binary mask
  so that background RGB samples cannot contaminate the visible foreground.
  The working mask uses nearest-neighbour sampling and excludes cells with
  zero foreground support. Appearance uses observed foreground after
  one-pixel erosion, requiring
  at least 24 samples and at least floor(25% of foreground area). Average
  the Bhattacharyya coefficient of smoothed 8 × 8 joint Lab chroma
  histograms and an exponential agreement on median chroma with distance
  scale 30. Texture agreement uses an exponential of the negative mean
  absolute log1p difference of luminance IQR and Sobel gradient
  quantiles (50th, 75th, 90th). The combined appearance score is their
  harmonic mean. Informative appearance requires median chroma distance
  from neutral ≥10, chroma span (75th percentile) ≥8, or luminance IQR
  ≥12 with 75th percentile gradient ≥5.

The result follows this order:

| Condition | Status | Reason |
|---|---|---|
| Invalid or missing RGB/region | unavailable | invalid_or_missing_region |
| Appearance <0.35 | inconsistent | appearance_conflict |
| Complete shape <0.40 | inconsistent | shape_conflict |
| Either foreground has weak appearance | unavailable | weak_foreground_evidence |
| Shape ≥0.65 complete or ≥0.60 partial, and appearance ≥0.65 | consistent | compatible_foreground |
| Other cases | unavailable | inconclusive_pair |

Valid pairs expose both finite scores in [0,1], including inconclusive
pairs. Invalid input exposes two null scores and `partial=False`. The
`partial` flag is only an observed ROI border contact proxy. Occlusion
wholly within an ROI can leave this flag false. The method estimates the
visible region only and cannot infer hidden parts. An unrelated object with
the same shape, chroma distribution and texture statistics can receive
compatible evidence. Spatial arrangements can be lost in summary
descriptors; perspective, lighting, IR modality, weak illumination and
sampling may impair matching. The pair result is a research diagnostic
and cannot establish identity or replace local geometry and context vetoes.

## Reproducible research

Evaluate V20 and V19 on identical inputs. Preserve preceding accepted
regions and ambiguity, compare independent visible-mask truth, report
performance separately for small, clipped and similar-object cases, and
record conflicts, abstentions, identity decisions and work. Freeze the
method and thresholds before independent testing. Physical replay without
independent truth measures availability and observed consistency only.
No runtime integration or downloaded model is required for these experiments.

## Podsumowanie po polsku

V20 dodaje ograniczone odzyskiwanie widocznego obszaru po niedostępnym
wyniku V19, także dla natywnych ROI od 24 pikseli krótszego boku. Dwa progi
muszą potwierdzić wspólny obszar. Stabilność progów nie potwierdza prawdy
maski. Porównanie dwóch obrazów uwzględnia częściowe sylwetki oraz barwę
i teksturę widocznego wnętrza. Wynik może wskazać zgodność, sprzeczność
lub brak wystarczających danych. Podobieństwo nie potwierdza tożsamości,
a kontakt z krawędzią ROI jest przybliżonym wskaźnikiem częściowej
widoczności.
