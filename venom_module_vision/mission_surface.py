"""Image-space candidates for offline review. Neither class implies clearance."""

import cv2
import numpy as np

from . import inference, quality
from .mission_floor import Segmentation, _evidence


def surface_masks(
    rgb: np.ndarray, segmentation: Segmentation | None = None
) -> dict[str, np.ndarray]:
    """Separate floor and rug candidates from one aligned RGB exposure.

    Apply the same neighbourhood and original-luma checks as assess_floor to
    each class independently. These boolean masks contain no travel approval.
    """
    prepared, diagnostics = quality.prepare(rgb)
    if segmentation is None:
        if not inference._available("segformer"):
            raise ValueError("local_segformer_unavailable")
        segmentation = inference._predict(prepared, "segformer", (512, 512), "cpu")

    classes, scores, names = segmentation
    luma = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    usable = (luma > 8) & (luma < 247)
    if diagnostics["limited_view"] or diagnostics["state"] == "low_contrast":
        usable.fill(False)

    result = {}
    for surface in ("floor", "rug"):
        # _evidence selects the single class named floor. Remap its label
        # only for this pass, preserving the original taxonomy and scores.
        labels = {
            index: "floor" if label.strip() == surface else "other"
            for index, label in names.items()
        }
        if list(labels.values()).count("floor") != 1:
            raise ValueError(f"missing_or_ambiguous_{surface}_class")
        _, interior = _evidence((classes, scores, labels))
        mask = cv2.resize(interior, luma.shape[::-1], interpolation=cv2.INTER_NEAREST)
        result[surface] = usable & (mask != 0)
    return result
