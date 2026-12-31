"""Offline synthetic DEV identity diagnostics for independent detector masks."""

import json
from pathlib import Path

import numpy as np

from scripts import i09_baselines as baseline
from scripts.i09_campaign import _read

ARMS = ("v21", "rgb444")


def _native(mask, shape):
    from venom_module_cooperation_lab.perception.representation_study import Mask

    if mask is None:
        return None
    if (
        not isinstance(mask, np.ndarray)
        or mask.shape != shape
        or not ((mask == 0) | (mask == 1)).all()
        or not mask.any()
    ):
        raise ValueError("expected nonempty binary mask at frame resolution")
    return Mask(width=shape[1], height=shape[0], pixels=np.flatnonzero(mask).tolist())


def _predict(root, masks):
    from venom_module_cooperation_lab.perception import voyager_gallery as gallery
    from venom_module_cooperation_lab.perception.geometry_study import (
        _load_rows,
        _verify_digest,
    )
    from venom_module_cooperation_lab.perception.representation_study import (
        index_trials,
    )

    plan = baseline._plan(_read(root, "draft.json"), None)
    trials = _read(root, "trials.jsonl", 32)
    queries = _read(root, "queries.jsonl")
    _verify_digest(trials, plan.trials_sha256)
    _verify_digest(queries, plan.queries_sha256)
    frozen = plan.freeze()
    pending = index_trials(frozen, trials)
    if (
        not pending
        or pending.keys() != masks.keys()
        or len(frozen.gallery) != len(plan.views)
        or len(pending) * len(plan.views) > 100_000
    ):
        raise ValueError("incomplete or oversized DEV campaign")

    seen = set()
    catalog, _ = baseline._enroll(plan, seen)
    multi = gallery._enroll(plan, set())
    predictions = {}
    for q in _load_rows(queries, gallery.Query):
        if q.origin_id not in pending.pop(q.episode_id, set()):
            raise ValueError("unpaired query")
        # Only the frame dimensions come from the reference at prediction time.
        rgb = baseline._rgb(q, q.verified_mask, seen)
        native = _native(masks[q.episode_id], rgb.shape[:2])
        available = native is not None
        decisions = {
            "v21": baseline._decision(rgb, native, available, catalog),
            "rgb444": gallery._decide(
                plan, multi, rgb.tobytes(), native, available
            ).model_dump(),
        }
        predictions[q.episode_id] = (q, native, decisions)
    if pending:
        raise ValueError("missing query")
    return plan, set(catalog), predictions


def _counts():
    return dict.fromkeys(("correct", "wrong", "refusal", "miss", "lost_track"), 0)


def _summary(rows, arm, archived=False):
    totals, unknown, swaps = _counts(), _counts(), _counts()
    pairs = {}
    times = []
    for row in rows:
        result = row[arm]["outcome"]
        if result != "miss":
            if archived and not row["archived_track"]:
                result = "lost_track"
            else:
                times.append(row[arm]["latency_ms"])
        totals[result] += 1
        if row["unknown"]:
            unknown[result] += 1
        if row["after_swap"] is not None:
            swaps[result] += 1
            pair = pairs.setdefault(row["after_swap"], {})
            if row["side"] in pair or row["side"] not in (0, 1):
                raise ValueError("invalid swap side")
            pair[row["side"]] = result
    if any(len(pair) != 2 for pair in pairs.values()):
        raise ValueError("incomplete swap pair")
    return {
        **totals,
        "unknown": unknown,
        "after_swap": swaps,
        "pairs_recovered": sum(
            all(r == "correct" for r in pair.values()) for pair in pairs.values()
        ),
        "pairs": len(pairs),
        "latency_median_ms": float(np.median(times)) if times else None,
        "latency_p95_ms": float(np.percentile(times, 95)) if times else None,
    }


def _outcome(identity, detected, expected):
    if not detected:
        return "miss"
    if identity is None:
        return "refusal"
    return "correct" if identity == expected else "wrong"


def evaluate(root: Path, masks: dict[str, np.ndarray | None]) -> dict:
    """Compare native regions using the original I09 gallery and frozen thresholds.

    The primary arm is per-frame. Reapplying the original track flag is only a
    paired sensitivity analysis, not a measurement of a new tracker.
    """
    from venom_module_cooperation_lab.perception.geometry_study import (
        _load_rows,
        _verify_digest,
    )
    from venom_module_cooperation_lab.perception.representation_study import Label

    plan, enrolled, predictions = _predict(root, masks)
    truth = _read(root, "labels.jsonl", 32)
    _verify_digest(truth, plan.labels_sha256)
    cases = [json.loads(line) for line in _read(root, "cases.jsonl").splitlines()]
    index = {case["episode_id"]: case for case in cases}
    if len(cases) != len(index) or index.keys() != predictions.keys():
        raise ValueError("unpaired cases")
    rows, ious = [], []
    for label in _load_rows(truth, Label):
        key = label.episode_id
        case = index.get(key)
        prediction = predictions.pop(key, None)
        if not case or prediction is None:
            raise ValueError("unexpected label")
        q, native, decisions = prediction
        if (
            q.origin_id != label.origin_id
            or q.origin_id != case["origin_id"]
            or q.verified_mask != label.verified_mask
        ):
            raise ValueError("inconsistent evidence")
        iou = None
        if native is not None:
            a, b = set(native.pixels), set(label.verified_mask.pixels)
            iou = len(a & b) / len(a | b)
            ious.append(iou)
        swap = case["swap"] or {}
        for result in decisions.values():
            result["outcome"] = _outcome(
                result["instance_id"], native is not None, label.instance_id
            )
            # Mask availability for a single frame is not temporal tracking.
            del result["tracked"]
        rows.append(
            dict(
                episode_id=key,
                origin_id=q.origin_id,
                iou=iou,
                unknown=label.instance_id not in enrolled,
                archived_track=q.tracked,
                side=case["side"],
                case=case["case"],
                after_swap=swap["repeat"] if swap.get("phase") == "after" else None,
                **decisions,
            )
        )
    if predictions:
        raise ValueError("missing labels")
    return {
        "episodes": len(rows),
        "masks": len(ious),
        "mean_iou": float(np.mean(ious)) if ious else None,
        **{arm: _summary(rows, arm) for arm in ARMS},
        "archived_track": {arm: _summary(rows, arm, True) for arm in ARMS},
        "rows": rows,
    }
