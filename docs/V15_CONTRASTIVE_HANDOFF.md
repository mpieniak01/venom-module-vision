# V15 offline contrastive handoff

The experimental entry point is
`venom_module_vision.contrastive_handoff.inspect_contrastive_candidates`.
It compares a reference RGB uint8 frame and xyxy integer rectangle with a
second frame and a complete cohort of up to four (candidate ID, xyxy rectangle)
pairs. Optional binary masks (bool, uint8 0/1 or uint8 0/255) are local to
each supplied rectangle. A missing mask is measured using a central bbox
proxy, with unavailable proposal status. Invalid/empty masks and work limits
also make a candidate unavailable. The result contains scalar diagnostics,
candidate IDs, status, reason and wall-clock elapsed time. It holds no pixels,
masks, keypoints, descriptors or estimated transformations.

## Frozen V15 method

- No artificial upsampling. Native ROI side ≥32 pixels, input crop ≤2,073,600
  pixels, described side ≤512 pixels (minimum 16 after scaling), at most 640
  detected keypoints per description. SIFT ties above the cap are rejected.
- Raw masked grayscale standard deviation ≥8, then CLAHE (clip 2.0, 8 × 8 grid)
  and SIFT (contrast threshold 0.025). Keypoint centres must be inside the mask
  with boundary distance ≥2 × keypoint scale + 1 pixel. This is a relaxed spatial
  prior allowing partial descriptor contamination. RootSIFT transforms each
  descriptor by L1 normalisation followed by element-wise square root.
- Reuse the V10 geometric validator: reciprocal 0.75 ratio matches,
  location de-duplication, deterministic alternating fit and holdout,
  at least eight inliers with ≥65% inlier support per partition, bounded
  reprojection error, spatial coverage and competing mapping checks.
  A candidate with inadequate support cannot be promoted by context. An
  unmeasurable competitor or more than one supported candidate prevents selection.
- Context comprises mask exclusions and an expanded rectangle (half the
  original width and height in every direction), clipped to the image.
  Compare context/context and target/context in both directions. Veto a
  unique local proposal if target evidence recurs in context, or if valid
  context geometry has at least 80% as many combined fit/holdout inliers as
  target geometry. A competing geometric mapping is also context evidence.
  If either context descriptor is unavailable or context geometry raises an
  execution error, abstain conservatively. A completed context geometry
  comparison without supported correspondences does not itself veto target
  support. Target geometry is computed identically with or without context
  and any veto can only discard the local winner.

The paired `use_context_veto=False` ablation keeps the exact same target
descriptor and geometry checks, candidate ordering and selection. Its context
fields are null. Context diagnostics may be populated even when the target
fails. Multiple supported candidates remain ambiguous regardless of vetoes.

At most ten feature descriptions and sixteen target/context geometry comparisons
are attempted in one call. Context-free evaluation describes at most five ROIs
and compares at most four candidate pairs. This is a CPU research path. It
provides local planar feature hypotheses requiring independent identity,
freshness and safety checks. It is not a camera calibration, confidence of
identity or authorisation for physical actuation. V15 does not modify any
production handoff or robot control route.
