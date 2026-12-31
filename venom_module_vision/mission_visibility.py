"""Bounded exposure correction for offline segmentation of low-light RGB."""

import cv2
import numpy as np

from . import quality

# One fixed curve avoids per-frame exposure jumps. Preserve both clipped
# tails and limit the steepest slope to (135 - 8) / (64 - 8) < 2.27.
_CURVE = np.rint(
    np.interp(
        np.arange(256),
        [0, 8, 64, 96, 160, 247, 255],
        [0, 8, 135, 180, 215, 247, 255],
    )
).astype(np.uint8)


def improve_visibility(rgb: np.ndarray) -> tuple[np.ndarray, dict]:
    """Return a separate model input and the original exposure diagnostics.

    Use this image only for inference. Supply the original RGB to surface_masks
    alongside the prediction so clipping and quality vetoes remain in force.
    """
    _, diagnostics = quality.prepare(rgb)
    apply = diagnostics["state"] == "low_light" and not diagnostics["limited_view"]
    output = rgb.copy()
    median = diagnostics["luma_median"]
    if apply:
        # Filter nearby, similar colours before lifting dark tones. Never
        # reconstruct clipped shadows or alter saturated highlights.
        clean = cv2.bilateralFilter(rgb, d=7, sigmaColor=28, sigmaSpace=3)
        corrected = cv2.LUT(clean, _CURVE)
        luma = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        usable = (luma > 8) & (rgb.max(axis=2) < 247)
        output[usable] = np.minimum(corrected[usable], 246)
        gray = cv2.cvtColor(output, cv2.COLOR_RGB2GRAY)
        median = int(
            np.partition(gray.ravel(), (gray.size - 1) // 2)[(gray.size - 1) // 2]
        )
    return output, {
        **diagnostics,
        "applied": apply,
        "method": "bilateral_tone_curve" if apply else "identity",
        "output_luma_median": median,
    }
