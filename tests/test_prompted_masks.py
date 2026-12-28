import sys
from types import SimpleNamespace

import numpy as np
import pytest

from venom_module_vision import prompted_masks as prompted
from venom_module_vision.prompted_masks import PromptedMaskEstimator

RGB = np.full((220, 280, 3), 195, np.uint8)
BOX = (60, 35, 220, 185)


def _logits(rgb, box, regions):
    left, top, _, _ = box
    logits = np.full((len(regions), *rgb.shape[:2]), -3, np.float32)
    for mask, (x, y, right, bottom) in zip(logits, regions, strict=True):
        mask[top + y : top + bottom, left + x : left + right] = 3
    return logits


def _backend(regions, scores):
    def backend(rgb, box):
        return _logits(rgb, box, regions), np.array(scores, np.float32)

    return backend


def test_estimate_uses_one_context_call_and_returns_native_readonly_mask():
    calls = []
    rgb = RGB.copy()
    regions = [(20, 20, 100, 130), (22, 21, 100, 130)]
    backend = _backend(regions, [0.94, 0.92])

    def spy(view, box):
        calls.append((view.shape, box))
        return backend(view, box)

    result = PromptedMaskEstimator(spy).estimate(rgb, BOX)
    assert calls == [((182, 192, 3), (16, 16, 176, 166))]
    assert result.status == "estimated"
    assert result.mask.shape == (150, 160)
    assert result.mask.dtype == np.uint8
    assert not result.mask.flags.writeable
    expected = np.zeros((150, 160), np.uint8)
    expected[20:130, 20:100] = 1
    assert np.array_equal(expected, result.mask)
    assert np.array_equal(rgb, RGB)
    assert result.predicted_iou == pytest.approx(0.94)
    assert result.stability == 1
    assert result.proposal_disagreement < 0.05
    assert result.area_fraction == pytest.approx(expected.mean())
    assert result.model_calls == 1
    assert result.proposals_evaluated == 2
    assert result.work_pixels == 182 * 192
    assert result.elapsed_ms >= 0


def test_distinct_near_quality_proposals_abstain():
    result = PromptedMaskEstimator(
        _backend([(5, 15, 70, 130), (85, 15, 155, 130)], [0.86, 0.88])
    ).estimate(RGB, BOX)
    assert result.status == "ambiguous"
    assert result.reason == "competing_proposals"
    assert result.mask is None
    assert result.proposal_disagreement == 1
    assert result.model_calls == 1


def test_clear_quality_lead_and_clipped_context_at_image_border():
    estimator = PromptedMaskEstimator(
        _backend([(5, 15, 70, 130), (85, 15, 155, 130)], [0.95, 0.82])
    )
    result = estimator.estimate(RGB, (0, 0, 160, 150))
    assert result.status == "estimated"
    assert result.mask[40, 20] == 1
    assert result.mask[40, 140] == 0
    assert result.work_pixels == 176 * 166
    assert result.proposal_disagreement is None


@pytest.mark.parametrize(
    ("region", "score", "reason"),
    [
        ((20, 20, 100, 130), 0.6, "predicted_quality_unreliable"),
        ((20, 20, 100, 130), 1.1, "predicted_quality_unreliable"),
        ((0, 0, 160, 150), 0.99, "region_area_unreliable"),
        ((20, 20, 22, 22), 0.99, "region_area_unreliable"),
    ],
)
def test_reject_unreliable_proposal(region, score, reason):
    result = PromptedMaskEstimator(_backend([region], [score])).estimate(RGB, BOX)
    assert result.status == "unavailable"
    assert result.reason == reason
    assert result.mask is None
    assert result.model_calls == 1


def test_unstable_and_disconnected_proposals():
    def unstable(rgb, box):
        logits = _logits(rgb, box, [(20, 20, 100, 130)]) / 5
        return logits, np.array([0.98])

    def disconnected(rgb, box):
        masks = _logits(rgb, box, [(5, 15, 70, 130), (85, 15, 155, 130)])
        return np.maximum(masks[0], masks[1])[None], np.array([0.98])

    for backend, reason in (
        (unstable, "mask_unstable"),
        (disconnected, "multiple_components"),
    ):
        result = PromptedMaskEstimator(backend).estimate(RGB, BOX)
        assert result.status == "unavailable"
        assert result.reason == reason
        assert result.mask is None


@pytest.mark.parametrize(
    ("rgb", "box", "reason"),
    [
        (RGB.astype(np.float32), BOX, "invalid_candidate"),
        (RGB, (0, 0, 20, 20), "invalid_candidate"),
        (RGB, (-1, 0, 160, 150), "invalid_candidate"),
        (RGB, None, "invalid_candidate"),
        (RGB, (True, 0, 160, 150), "invalid_candidate"),
        (np.empty((1100, 1100, 3), np.uint8), (0, 0, 1100, 1100), "input_work_limit"),
        (np.empty((100, 1500, 3), np.uint8), (0, 0, 1500, 100), "input_work_limit"),
    ],
)
def test_invalid_or_unbounded_input_skips_model(rgb, box, reason):
    result = PromptedMaskEstimator(lambda *_: pytest.fail("model called")).estimate(
        rgb, box
    )
    assert result.reason == reason
    assert result.mask is None
    assert result.model_calls == 0


@pytest.mark.parametrize(
    "problem", ["shape", "nan", "too_many", "score_shape", "score_type"]
)
def test_reject_invalid_backend_predictions(problem):
    def backend(rgb, box):
        logits = _logits(rgb, box, [(20, 20, 100, 130)])
        scores = np.array([0.98])
        if problem == "shape":
            logits = logits[:, :-1]
        elif problem == "nan":
            logits[0, 0, 0] = np.nan
        elif problem == "too_many":
            logits = np.repeat(logits, 4, axis=0)
        elif problem == "score_shape":
            scores = scores[None]
        else:
            scores = scores.astype(int)
        return logits, scores

    result = PromptedMaskEstimator(backend).estimate(RGB, BOX)
    assert result.status == "unavailable"
    assert result.reason == "invalid_model_prediction"
    assert result.mask is None
    assert result.model_calls == 1


def test_backend_runtime_failure_closes_estimate():
    def backend(*_):
        raise RuntimeError("device unavailable")

    result = PromptedMaskEstimator(backend).estimate(RGB, BOX)
    assert result.status == "unavailable"
    assert result.reason == "model_backend_failed"
    assert result.mask is None
    assert result.model_calls == 1


def test_snapshot_validation_is_explicit(tmp_path, monkeypatch):
    monkeypatch.setattr(prompted, "_SamBackend", lambda *_: pytest.fail("loaded model"))
    with pytest.raises(ValueError, match="local SAM safetensors"):
        PromptedMaskEstimator.from_snapshot(tmp_path)
    for file in ("config.json", "preprocessor_config.json", "model.safetensors"):
        (tmp_path / file).touch()
    with pytest.raises(ValueError, match="device must be"):
        PromptedMaskEstimator.from_snapshot(tmp_path, device="auto")


def test_snapshot_loader_uses_local_safetensors_and_one_prompt(tmp_path, monkeypatch):
    for name in ("config.json", "preprocessor_config.json", "model.safetensors"):
        (tmp_path / name).touch()
    calls = []

    class Tensor:
        def __init__(self, value=None):
            self.value = value

        def to(self, device):
            assert device == "cpu"
            return self

        def cpu(self):
            return self

        def float(self):
            return self

        def __getitem__(self, key):
            assert key == (0, 0)
            return self

        def numpy(self):
            return self.value

    class Model:
        def __call__(self, **kwargs):
            assert kwargs["multimask_output"] is True
            assert set(kwargs) == {"pixel_values", "input_boxes", "multimask_output"}
            calls.append("one_forward")
            return SimpleNamespace(
                pred_masks=Tensor(), iou_scores=Tensor(np.array([0.95]))
            )

        def to(self, device):
            assert device == "cpu"
            return self

        def eval(self):
            return self

    class Processor:
        def __init__(self):
            self.image_processor = self

        def __call__(self, *, images, input_boxes, return_tensors):
            assert input_boxes == [[[16, 16, 176, 166]]]
            assert return_tensors == "pt"
            self.logits = _logits(images, input_boxes[0][0], [(20, 20, 100, 130)])
            return {
                key: Tensor()
                for key in (
                    "pixel_values",
                    "input_boxes",
                    "original_sizes",
                    "reshaped_input_sizes",
                )
            }

        def post_process_masks(self, logits, sizes, reshaped_sizes, *, binarize):
            assert not binarize
            return [[Tensor(self.logits)]]

    def model_loader(path, **kwargs):
        assert path == tmp_path
        assert kwargs == {"local_files_only": True, "use_safetensors": True}
        return Model()

    def processor_loader(path, **kwargs):
        assert path == tmp_path
        assert kwargs == {"local_files_only": True}
        return Processor()

    from contextlib import nullcontext

    monkeypatch.setitem(
        sys.modules, "torch", SimpleNamespace(device=str, inference_mode=nullcontext)
    )
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            SamModel=SimpleNamespace(from_pretrained=model_loader),
            SamProcessor=SimpleNamespace(from_pretrained=processor_loader),
        ),
    )
    estimator = PromptedMaskEstimator.from_snapshot(tmp_path)
    result = estimator.estimate(RGB, BOX)
    assert calls == ["one_forward"]
    assert result.status == "estimated"
    assert result.model_calls == 1
