# V17 bounded mask and selective full negative context

The experimental functions in `venom_module_vision.budgeted_handoff` are
CPU research tools for cross-camera appearance comparisons. They preserve the
V15 geometry thresholds and the V16 closed-colour hypothesis while reducing
descriptor and mask work and restoring the background-to-background veto.
See [V15](V15_CONTRASTIVE_HANDOFF.md) and [V16](V16_SELECTIVE_RECOVERY.md).

## Mask estimation

`estimate_budgeted_mask(rgb, bbox, cheap_result=None)` accepts a uint8 RGB
image, a native xyxy integer rectangle and, optionally, the precomputed V14
cheap result for that exact ROI. Without a result it first calls the existing
cheap estimator. It never uses the refinement path or GrabCut.

- A valid estimated cheap mask is retained with the original pixels and
  strategy, and returned read-only. Explicit ambiguity remains ambiguous.
- A closed-colour fallback can be attempted after the cheap estimator reports
  no_closed_boundary or rejects a native short side between 32 and 47 pixels.
  The latter size range already meets the V15 descriptor minimum. Crops
  smaller than 32 pixels, larger than one million native pixels or with an
  unsupported downscaled shape are unavailable. Image features are not
  upscaled.
- The fallback applies the V16 Lab border-colour estimate on a work image
  with maximum side 384 pixels. It requires border spread ≤30, two thresholds
  separated by 6 with minimum threshold max(12, spread + 8), a closed and
  single component at each threshold with visible boundary contrast, and
  region agreement IoU ≥0.72. When both agree, their common component is
  returned. Multiple or discordant regions remain ambiguous.
- No known ambiguity, invalid input, invalid semantic hint or work-limit
  result is eligible for fallback. The output remains a spatial hypothesis.
  A valid mask does not establish texture, enough repeatable features, or
  object identity.

The frozen `BudgetedMask` has the crop-local binary `mask` or null, status,
reason, strategy, `elapsed_ms`, `fallback_attempted` and
`fallback_work_pixels`. Record only aggregate metadata outside memory.
Work pixels count the colour fallback processing resolution (zero if skipped).
The existing V14 cheap estimator retains its own limits. The fallback runs
once per unavailable eligible ROI, with two bounded threshold components.

## Candidate proposal

`inspect_budgeted_candidates(reference_rgb, reference_bbox, candidate_rgb,
candidates, reference_mask=None, candidate_masks=None, *,
use_context_veto=True)` preserves the V15 candidate and result schema,
including missing-mask, invalid-input and bounded candidate handling.

All target descriptors and local geometric comparisons are computed once.
With veto disabled, the result is the same local selection as V15 for the
same masks, ignoring elapsed time. With veto enabled, a unique proposal
and a completely evaluated competitor cohort are required before additional
context work. For a selected candidate, target descriptors are reused and
only its source and candidate context regions are described. The full V15
negative-evidence check compares context/context and both cross-channel
directions. A dominating shared background, repeated target in context,
unavailable context or failed context computation removes the proposal.
No veto can choose a replacement candidate.

For at most four candidates, there are at most seven feature descriptions
and seven geometric comparisons: up to five target descriptions and four
local comparisons, then two context descriptions and three context
comparisons. The context-free path needs at most five descriptions and four
geometric comparisons. These are execution-work limits, not fixed latency
guarantees.

The frozen `BudgetedHandoff` adds `context_evaluated` to the V15 result,
indicating an attempted context stage including unavailable or failed
evaluations. Only the local winner has context diagnostics populated.
The function returns scalar evidence and candidate IDs.

## Research acceptance

A paired study separates the V15 cheap local and full-veto controls from
the V17 mask-enhanced local result and the V17 final selective-veto result.
Synthetic masks available from a generator may support an oracle control.
Truth masks are excluded from estimation and candidate selection. Measure
false selections, recovery, absence and ambiguity abstention, context calls,
mask fallback calls and elapsed wall time. Compare independent heldout
synthetic scenes and unchanged archived camera windows. Recorded camera
windows without independent identity annotations support diagnostics only.

This research does not alter production detection, live camera options,
calibration, device commands or handoff policy.

## Podsumowanie po polsku

V17 ogranicza koszt odzysku masek do jednego wariantu kolorystycznego, bez
GrabCut i sztucznego powiększania obrazu. Dopuszcza natywny bok ROI od 32 px,
z zachowaniem wcześniejszych masek i jawnej wieloznaczności. Wariant lokalny
korzysta z geometrii V15. Wariant końcowy sprawdza pełne weto kontekstu
dopiero dla jednoznacznego kandydata, wykorzystując już obliczone deskryptory.
Wynik porównania pozostaje dowodem podobieństwa optycznego. Eksperyment
ocenia oddzielnie błędne wskazania, trafne propozycje, odmowy identyfikacji,
koszt i dostępność materiału obserwacyjnego.
