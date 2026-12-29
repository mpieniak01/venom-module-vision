# Planar spatial registration

Use this offline command against a local Vision map catalog.

```bash
python -m venom_module_vision.spatial_registration request.json --catalog /path/to/catalog
```

The request follows RegistrationRequest v1. The source and target each name a map ID, revision, frame ID, SHA-256, unit and metric verification state. The CLI resolves both distinct revisions and checks their identity, frame and compatible declared building and level. A claimed metric basis requires a validated right-handed map. Coordinates must already be projected into corresponding planar right-handed coordinate bases by the operator.

Supply at least four distinct fitting controls and three independent held-out controls. Each control carries a stable point ID, source_xy and target_xy. Set maximum fitting and held-out residuals in metres using the study protocol before fitting. Both sets must span the plane.

The rigid SE(2) fit returns rotation and translation, plus residuals for both partitions. Cell-based source coordinates use a diagnostic similarity transform with scale; the result remains pending until the metric basis is established. Degeneracy, reflection and excessive residual produce an invalid result. The request SHA-256 and map digests allow the measurement to be reproduced. The command leaves the active map pointer untouched.
