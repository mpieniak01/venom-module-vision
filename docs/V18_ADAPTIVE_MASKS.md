# V18 adaptive mask recovery

The experimental CPU mask estimator addresses unavailable masks in the V17
bounded handoff. See [V17](V17_BUDGETED_HANDOFF.md) for the baseline, the
candidate proposal, and its selective full contextual veto.

## Estimator

`estimate_adaptive_mask(rgb, bbox, cheap_result=None)` in
`venom_module_vision.adaptive_masks` takes the same RGB image, native xyxy
ROI and optional cheap estimate as `estimate_budgeted_mask`. A supplied
cheap estimate must be computed for that same image and ROI. It evaluates
the V17 baseline first. Accepted V17 masks and explicit ambiguity are
preserved. One further search is eligible only for a V17 unavailable mask
due to heterogeneous border colour, unavailable colour region, unreliable
region area or no significant colour component.

The adaptive stage uses a native or downsampled crop with maximum side
384 pixels and minimum working side 16 pixels. The baseline requires at least
32 pixels per native side, and its existing native area limit still applies. The stage searches up to 16 edge projection
peaks on each axis (at most 14,400 rectangle combinations) using the existing
edge strength, support, area and ambiguity rules. A unique closed rectangle
can provide a binary mask. Multiple competing boundaries end the search.

If no rectangle can be estimated and the boundary search is unambiguous,
the estimator models background colour in Lab independently from the top and
bottom and from the left and right sides. It estimates the side-dependent
median colour and local 90th percentile variation from narrow border strips.
These two interpolations allow a heterogeneous background and a gradual
illumination change. Each pixel's residual is the minimum distance to the
two interpolations after subtracting their respective local variation.

Two fixed residual thresholds, 14 and 20 in OpenCV Lab units, must produce
single significant closed components with IoU of at least 0.72. Each
component must have visible boundary colour contrast averaging at least
6 and at least 1.5 times its interior contrast. At least 40% of boundary
edges must reach contrast 10. The common component is returned. Multiple
components or threshold disagreement remain ambiguous.

The adaptive stage uses no GrabCut, upscaling for estimation, downloaded
models or object annotations. An estimated crop-local mask is returned at
native resolution using nearest-neighbour mapping and is read-only. This
mask is evidence of a plausible spatial region. Identity proposals still
require repeatable visual features, unique geometric agreement and the full
contextual veto where requested.

## Work accounting

The frozen `AdaptiveMask` extends the V17 `BudgetedMask` result.

- `fallback_attempted` and `fallback_work_pixels` describe V17 only.
- `adaptive_attempted` and `adaptive_work_pixels` describe the extra V18
  work. The latter counts work-image pixels once (at most 147,456), and is
  zero when skipping the adaptive stage. A processing failure after
  starting the adaptive search retains its attempted-work accounting.
- `elapsed_ms` measures the entire estimator including V17. When callers
  supply a precomputed cheap estimate, this excludes its calculation.
- New accepted strategies are `expanded_boundary` and `spatial_color`.
  Reason and status expose unsuccessful or ambiguous estimates separately.

The estimated masks can be supplied to the unchanged
`inspect_budgeted_candidates` for context-free or selective full-veto
candidate comparisons. This preserves the V17 candidate schema and V15
negative-context rules.

## Research validation

Measure the baseline and the adaptive stage on paired samples. Assess
native ROI mask overlap (IoU >= 0.5), recovered-mask precision, recovery
coverage, reliable candidate proposals, false selections and abstention.
Report the V17 and V18 work and elapsed times separately. Keep the
development and held-out comparisons distinct. Only independent synthetic
truth masks or independent annotations can establish recovery or identity
accuracy. Archived physical camera windows without identity and mask
annotations support diagnostic comparisons.

## Podsumowanie po polsku

V18 próbuje odzyskać brakującą maskę po V17 w ograniczonym obszarze obrazu
o maksymalnym boku 384 px. Zachowuje wcześniej zaakceptowane maski i jawną
wieloznaczność. Poszerza przeszukiwanie domkniętych prostokątów, a w razie
braku jednoznacznego konturu wykorzystuje przestrzenny model koloru tła.
Obszar odzyskany z modelu musi być domknięty, mieć widoczną krawędź i
pozostać zgodny przy dwóch progach. Koszt dodatkowej próby raportowany jest
oddzielnie od V17. Dopasowanie obiektów nadal korzysta z tych samych
mechanizmów geometrii i weta kontekstu. Weryfikacja obejmuje oddzielnie
jakość masek, trafność propozycji, odmowy identyfikacji i koszt obliczeń.
