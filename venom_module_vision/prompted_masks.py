"""Offline, bounded box-prompted mask estimates from a local SAM snapshot."""

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Protocol

import numpy as np

from .cross_view_calibration import MIN_NATIVE_SIDE
from .handoff_geometry import _crop
from .instance_masks import MAX_INSTANCE_INPUT_PIXELS, MaskStatus, _component

MAX_CONTEXT_SIDE = 1152
MAX_CONTEXT_PIXELS = MAX_CONTEXT_SIDE**2
MAX_PROPOSALS = 3
MIN_PREDICTED_IOU = 0.70
MIN_STABILITY = 0.75
QUALITY_TIE = 0.05
MAX_DISAGREEMENT = 0.50


@dataclass(frozen=True)
class PromptedMaskResult:
    mask: np.ndarray | None
    status: MaskStatus
    reason: str
    elapsed_ms: float
    predicted_iou: float | None = None
    stability: float | None = None
    proposal_disagreement: float | None = None
    area_fraction: float | None = None
    model_calls: int = 0
    proposals_evaluated: int = 0
    work_pixels: int = 0


class MaskBackend(Protocol):
    def __call__(
        self, rgb: np.ndarray, box: tuple[int, int, int, int]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return context-local mask logits (N,H,W) and predicted IoUs (N,)."""
        ...


class _SamBackend:
    def __init__(self, path: Path, device: str):
        import torch
        from transformers import SamModel, SamProcessor

        self.torch = torch
        self.device = torch.device(device)
        self.processor = SamProcessor.from_pretrained(path, local_files_only=True)
        self.model = (
            SamModel.from_pretrained(path, local_files_only=True, use_safetensors=True)
            .to(self.device)
            .eval()
        )

    def __call__(self, rgb, box):
        inputs = self.processor(
            images=rgb, input_boxes=[[list(box)]], return_tensors="pt"
        )
        with self.torch.inference_mode():
            outputs = self.model(
                pixel_values=inputs["pixel_values"].to(self.device),
                input_boxes=inputs["input_boxes"].to(self.device),
                multimask_output=True,
            )
            logits = self.processor.image_processor.post_process_masks(
                outputs.pred_masks.float().cpu(),
                inputs["original_sizes"],
                inputs["reshaped_input_sizes"],
                binarize=False,
            )[0][0]
            return logits.numpy(), outputs.iou_scores[0, 0].float().cpu().numpy()


@dataclass(frozen=True)
class _Candidate:
    mask: np.ndarray
    quality: float
    stability: float


def _context(rgb, bbox):
    left, top, right, bottom = map(int, bbox)
    margin = min(64, max(4, round(0.10 * max(right - left, bottom - top))))
    height, width = rgb.shape[:2]
    x, y = max(0, left - margin), max(0, top - margin)
    view = rgb[y : min(height, bottom + margin), x : min(width, right + margin)]
    return view, (left - x, top - y, right - x, bottom - y)


def _valid_prediction(logits, scores, shape):
    return (
        isinstance(logits, np.ndarray)
        and logits.ndim == 3
        and 1 <= logits.shape[0] <= MAX_PROPOSALS
        and logits.shape[1:] == shape
        and np.issubdtype(logits.dtype, np.floating)
        and np.isfinite(logits).all()
        and isinstance(scores, np.ndarray)
        and scores.shape == (logits.shape[0],)
        and np.issubdtype(scores.dtype, np.floating)
        and np.isfinite(scores).all()
    )


def _candidate(logits, score):
    if score < MIN_PREDICTED_IOU or score > 1:
        return None, "predicted_quality_unreliable"
    union = np.count_nonzero(logits > -1)
    stability = np.count_nonzero(logits > 1) / max(1, union)
    if stability < MIN_STABILITY:
        return None, "mask_unstable"
    mask, reason = _component((logits > 0).astype(np.uint8))
    if mask is None:
        return None, reason
    return _Candidate(mask, float(score), stability), "candidate_accepted"


def _disagreement(best, others):
    values = [
        1
        - np.count_nonzero(best.mask & other.mask)
        / np.count_nonzero(best.mask | other.mask)
        for other in others
        if best.quality - other.quality <= QUALITY_TIE
    ]
    return max(values) if values else None


class PromptedMaskEstimator:
    """Estimate one instance inside a supplied detector box without identity truth."""

    def __init__(self, backend: MaskBackend):
        self._backend = backend

    @classmethod
    def from_snapshot(cls, path: str | Path, *, device: str = "cpu"):
        """Load a caller-provided local SAM-family safetensors snapshot explicitly."""
        snapshot = Path(path).expanduser().resolve()
        required = ("config.json", "preprocessor_config.json", "model.safetensors")
        if not snapshot.is_dir() or not all((snapshot / f).is_file() for f in required):
            raise ValueError("a local SAM safetensors snapshot is required")
        if device not in ("cpu", "cuda"):
            raise ValueError("device must be cpu or cuda")
        return cls(_SamBackend(snapshot, device))

    def estimate(self, rgb: np.ndarray, bbox) -> PromptedMaskResult:
        start = perf_counter()

        def result(status, reason, mask=None, **diagnostics):
            return PromptedMaskResult(
                mask, status, reason, (perf_counter() - start) * 1000, **diagnostics
            )

        try:
            crop = _crop(rgb, bbox, min_side=MIN_NATIVE_SIDE)
        except (TypeError, ValueError):
            return result("unavailable", "invalid_candidate")
        if crop.shape[0] * crop.shape[1] > MAX_INSTANCE_INPUT_PIXELS:
            return result("unavailable", "input_work_limit")
        view, box = _context(rgb, bbox)
        work_pixels = view.shape[0] * view.shape[1]
        if max(view.shape[:2]) > MAX_CONTEXT_SIDE or work_pixels > MAX_CONTEXT_PIXELS:
            return result("unavailable", "input_work_limit")
        metrics = {"model_calls": 1, "work_pixels": work_pixels}
        try:
            logits, scores = self._backend(np.ascontiguousarray(view), box)
        except (RuntimeError, ValueError, TypeError, OSError):
            return result("unavailable", "model_backend_failed", **metrics)
        if not _valid_prediction(logits, scores, view.shape[:2]):
            return result("unavailable", "invalid_model_prediction", **metrics)
        metrics["proposals_evaluated"] = len(scores)
        left, top, right, bottom = box
        candidates = []
        reason = "no_reliable_proposal"
        for index in np.argsort(-scores, kind="stable"):
            candidate, rejected_reason = _candidate(
                logits[index, top:bottom, left:right], scores[index]
            )
            if candidate is not None:
                candidates.append(candidate)
            elif reason == "no_reliable_proposal":
                reason = rejected_reason
        if not candidates:
            return result("unavailable", reason, **metrics)
        best, *others = candidates
        disagreement = _disagreement(best, others)
        metrics.update(
            predicted_iou=best.quality,
            stability=best.stability,
            area_fraction=float(best.mask.mean()),
            proposal_disagreement=disagreement,
        )
        if disagreement is not None and disagreement > MAX_DISAGREEMENT:
            return result("ambiguous", "competing_proposals", **metrics)
        best.mask.flags.writeable = False
        return result("estimated", "single_supported_proposal", best.mask, **metrics)
