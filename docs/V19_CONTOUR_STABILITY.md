# V19 contour recovery and cross-view mask stability

This experimental CPU path builds on [V18](V18_ADAPTIVE_MASKS.md). A new
foreground contour may be useful for nonrectangular objects, including
objects with concavities and spatially varying appearance. Closed texture
boundaries and background contours can resemble a foreground. The estimator
therefore requires observable edges, absence of competing significant spatial
regions and agreement across two fixed edge maps.

## Bounded contour estimator

`estimate_contour_mask(rgb, bbox, cheap_result=None, *, adaptive_result=None)`
in `venom_module_vision.contour_masks` accepts the same native RGB uint8
image, xyxy ROI and optional same-ROI cheap estimate as V18. A supplied
`adaptive_result` is a trusted V18 result from that exact input, including its
work receipt. Otherwise the function evaluates V18 first. Previously accepted
masks are reused unchanged, and explicit ambiguity is preserved. The extra
stage runs only after an unavailable V18 result with a recoverable colour
failure or `spatial_region_unavailable`. Work requires a native short side
of at least 48 pixels, an area of at most 1,000,000 native pixels and a working
short side of at least 16 pixels. In particular, a 32–47-pixel native short
side can be handled by the V17/V18 baseline but is ineligible for the V19
contour trial. The stage downsamples only as needed to a
maximum working side of 384 pixels.

1. Convert the working RGB crop to OpenCV Lab. Apply a fixed 5 × 5 Gaussian
   blur. In each of two perturbations, take the union of per-channel Canny
   edges, using L2 gradients and threshold pairs (32,72) and (48,96).
2. Close small gaps with a 3 × 3 elliptical kernel. Search for closed filled
   contours with area 8–94% of the working ROI, away from its outer border.
   More than 12 eligible contours cause abstention. Each candidate requires
   at least 65% of its morphological boundary to lie within one kernel
   dilation of observed edges, prior to artificial gap closing.
3. Choose the largest supported region only when each other significant
   candidate is at least 90% enclosed by it. This retains interior texture
   boundaries without accepting disjoint or overlapping competitors. Reuse
   the V13 significant component and separated-core checks.
4. Require the two independently obtained contour masks to overlap at IoU
   at least 0.72. Return their common connected region if it is significant.
   Reject missing edges, competitors and threshold disagreement. A recovered
   mask is immutable and is mapped back to its native crop using nearest
   neighbour interpolation when necessary.

Filling a contour estimates an outer silhouette. It can fill actual holes
in an object or capture closed background patterns. The agreement score is
stability against two edge perturbations, not measured object-mask accuracy.
Only an independent mask annotation provides such accuracy. The method is
bounded by one additional work ROI; it uses no model, downloaded weights,
mask truth, GrabCut or image magnification to manufacture segmentation support.

The frozen `ContourMask` dataclass extends `AdaptiveMask` and preserves all
its fields. `contour_attempted` and `contour_work_pixels` describe the extra
V19 work only (at most 147,456 working ROI pixels). `contour_stability` is
`None` if the two individual proposals are unavailable or conflicting
within a perturbation; when both proposals exist it measures their IoU in
[0,1], including an unsuccessful disagreement. An accepted contour strategy
is `stable_contour` with reason `stable_closed_contour`. Extra-work fields
remain zero/`None` when the stage is skipped. `elapsed_ms` includes the
computed baseline unless `adaptive_result` is precomputed. A failed contour
attempt retains its work accounting.

## Cross-view mask stability

`compare_mask_stability(first_mask, second_mask)` returns frozen
`MaskStability(status, score)`. It accepts binary crop-local masks (bool or
uint8 values 0/1 or 0/255), validates input bounds, and excludes missing,
clipped, too small or spatially ambiguous silhouettes. To bound work, the
function downsamples masks larger than a 384-pixel maximum side before
silhouette analysis. A single significant component is centered at its
centroid and isotropically scaled using its maximum occupied radius to
fit a 96 × 96 grid with radius 36 pixels. As a representation, this is
independent of ROI translation and approximately independent of image scale.

The function maximizes IoU between these silhouettes over 24 rotations,
spaced 15 degrees apart, and repeats the search in the reverse direction
(48 rotations total). The resulting symmetric scalar score is `consistent`
for IoU ≥ 0.65 and `inconsistent` for lower IoU. `unavailable` always has a
null score, and the other statuses always have a finite score in [0,1].
This is a fixed diagnostic, not geometric registration or calibration of two
cameras. Perspective distortion, occlusion and sampling differences may
reduce overlap even for two views of the same physical object. The fixed
15-degree grid can leave a residual orientation difference of up to 7.5
degrees; thin elongated silhouettes are especially sensitive to that residual
and can be judged inconsistent under rotation alone. Unrelated objects may
also share silhouettes. The score therefore cannot establish
identity or replace the existing local features, geometry and full context
veto from V17/V18. Experiments may use it conservatively to remove a new
proposal involving a newly recovered mask, without creating identity or
switching to another candidate.

## Reproducible research

Keep accepted V18 masks and their explicit ambiguity unchanged; compare V18
and V19 on paired input samples with the V17 matching and contextual veto.
Freeze all thresholds before held-out testing. Measure newly accepted
masks by independent truth (IoU ≥ 0.5), false acceptances, mask and pair
coverage, agreement by identity class, identification and relative cost.
Physical replay without independent annotations supports availability and
consistency diagnostics. A stable silhouette alone is no proof of identity.

## Podsumowanie po polsku

V19 dodaje ograniczoną próbę odzyskania nieregularnej maski po niedostępnym
wyniku V18. Zachowuje poprzednie zaakceptowane maski i wieloznaczności.
Poszukuje pojedynczego domkniętego konturu widocznego dla dwóch stałych
konfiguracji krawędzi i odrzuca konkurujące kontury. Wypełnienie zewnętrznego
obrysu może błędnie wypełnić otwory; stabilność względem parametrów krawędzi
nie potwierdza prawdy maski. Niezależny pomiar zgodności sylwetek normalizuje
położenie, skalę i obrót. Wynik może wesprzeć konserwatywną odmowę nowej
propozycji, pozostaje jednak obserwacją badawczą i nie identyfikuje obiektu
ani nie rejestruje kamer fizycznych.
