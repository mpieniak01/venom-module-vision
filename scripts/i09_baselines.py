"""Generate DEV-only V21 receipts from independent masked RGB inputs for I09."""

import argparse
import hashlib
import json
import resource
import sys
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np

from venom_module_vision.instance_masks import (
    MAX_INSTANCE_INPUT_PIXELS,
    estimate_instance_mask,
)
from venom_module_vision.spatial_evidence import compare_spatial_evidence

LIMIT = 64 * 1024**2
ARMS = ("segformer_v21", "instance")


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _binary(mask):
    pixels = np.zeros(mask.width * mask.height, np.uint8)
    pixels[mask.pixels] = 1
    return pixels.reshape(mask.height, mask.width)


def _estimate(rgb, semantic):
    # Use a padded proposal, not the reference mask, to find closed boundaries.
    y, x = np.nonzero(semantic)
    pad = max(int(np.ptp(x)), int(np.ptp(y))) // 4
    left, top = max(0, int(x.min()) - pad), max(0, int(y.min()) - pad)
    right = min(rgb.shape[1], int(x.max()) + 1 + pad)
    bottom = min(rgb.shape[0], int(y.max()) + 1 + pad)
    result = estimate_instance_mask(rgb, (left, top, right, bottom))
    if result.mask is None:
        return None
    mask = np.zeros_like(semantic)
    mask[top:bottom, left:right] = result.mask
    return mask


def _match(rgb, mask, catalog):
    """Require one consistent reference and positive conflicts with all rivals."""
    winner = None
    for identity, (image, region) in catalog.items():
        evidence = compare_spatial_evidence(rgb, mask, image, region)
        if evidence.status == "unavailable":
            return None
        if evidence.status == "consistent":
            if winner is not None:
                return None
            winner = identity
    return winner


def _decision(rgb, mask, tracked, catalog):
    start = perf_counter_ns()
    result = _match(rgb, _binary(mask), catalog) if tracked else None
    return dict(
        tracked=tracked,
        instance_id=result,
        latency_ms=(perf_counter_ns() - start) / 1e6,
        peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
    )


def check_v21_size(mask):
    if mask.width * mask.height > MAX_INSTANCE_INPUT_PIXELS:
        raise ValueError("image exceeds V21 pixel limit")


def _rgb(source, mask, seen):
    check_v21_size(mask)
    from venom_module_cooperation_lab.perception.voyager_gallery import _image

    data = _image(source.rgb_hex, mask, seen)
    return np.frombuffer(data, np.uint8).reshape(mask.height, mask.width, 3)


def _enroll(plan, seen):
    catalog = {}
    origins = []
    counts = {}
    for view in plan.views:
        rgb = _rgb(view, view.mask, seen)
        key = view.instance_id
        counts[key] = counts.get(key, 0) + 1
        if key not in catalog:
            origins.append(view.origin_id)
            catalog[key] = (rgb, _binary(view.mask))
    if len(catalog) < 2 or min(counts.values()) < 2:
        raise ValueError("insufficient gallery")
    return catalog, origins


def _sidecar(data):
    from venom_module_cooperation_lab.perception import V1, Id
    from venom_module_cooperation_lab.perception.geometry_study import (
        Digest,
        _load_rows,
    )
    from venom_module_cooperation_lab.perception.representation_study import Mask

    class Masks(V1):
        episode_id: Id
        origin_id: Digest
        segformer_v21: Mask | None
        instance: Mask | None

    result = {}
    for row in _load_rows(data, Masks):
        if row.episode_id in result:
            raise ValueError("duplicate mask row")
        result[row.episode_id] = row
    return result


def _masks(q, rgb, sidecar):
    semantic = q.detected_mask
    if semantic is None and q.tracked:
        raise ValueError("track without detection")
    instance = None
    if sidecar is not None:
        row = sidecar.pop(q.episode_id, None)
        if row is None or row.origin_id != q.origin_id or row.segformer_v21 != semantic:
            raise ValueError("unpaired masks")
        instance = row.instance
    for mask in (semantic, instance):
        if mask is not None and (mask.height, mask.width) != rgb.shape[:2]:
            raise ValueError("mismatched mask dimensions")
    if sidecar is None and semantic is not None:
        estimated = _estimate(rgb, _binary(semantic))
        if estimated is not None:
            instance = type(semantic)(
                width=semantic.width,
                height=semantic.height,
                pixels=np.flatnonzero(estimated).tolist(),
            )
    return {"segformer_v21": semantic, "instance": instance}


def _plan(draft, masks):
    from venom_module_cooperation_lab.perception.voyager_gallery import Plan

    raw = json.loads(draft)
    if not isinstance(raw, dict) or set(raw).intersection((*ARMS, "baselines_sha256")):
        raise ValueError("expected an unfinished plan")
    profile = dict(
        matcher="v21-first-unique-with-conflicts-v1",
        gallery=raw.get("views"),
        numpy=np.__version__,
        opencv=cv2.__version__,
    )
    profiles = {}
    for arm in ARMS:
        source = (
            "external-semantic"
            if arm == "segformer_v21"
            else (_digest(masks) if masks is not None else "v13-closed-boundary-pad25")
        )
        profiles[arm] = _digest(
            json.dumps(dict(profile, arm=arm, source=source), sort_keys=True).encode()
        )
    return Plan.model_validate(dict(raw, **profiles, baselines_sha256="0" * 64))


def generate(draft, trials, queries, masks=None):
    """Validate DEV membership and pair each prediction before any truth scoring."""
    from venom_module_cooperation_lab.perception.geometry_study import (
        _load_rows,
        _verify_digest,
    )
    from venom_module_cooperation_lab.perception.representation_study import (
        Output,
        index_trials,
    )
    from venom_module_cooperation_lab.perception.voyager_gallery import Query

    plan = _plan(draft, masks)
    _verify_digest(trials, plan.trials_sha256)
    _verify_digest(queries, plan.queries_sha256)
    manifest = plan.freeze()
    pending = index_trials(manifest, trials)
    if (
        len(manifest.gallery) != len(plan.views)
        or len(pending) * len(plan.views) > 100_000
    ):
        raise ValueError("duplicate view origin or oversized study")
    sidecar = _sidecar(masks) if masks is not None else None
    seen = set()
    catalog, origins = _enroll(plan, seen)
    lines = []
    size = 0
    for q in _load_rows(queries, Query):
        if q.origin_id not in pending.pop(q.episode_id, set()):
            raise ValueError("unexpected query")
        rgb = _rgb(q, q.verified_mask, seen)
        for arm, mask in _masks(q, rgb, sidecar).items():
            output = Output(
                version=1,
                episode_id=q.episode_id,
                origin_id=q.origin_id,
                variant=arm,
                profile_sha256=manifest.profiles[arm],
                gallery_origins=origins,
                detected_mask=mask,
                automatic=_decision(rgb, mask, q.tracked and mask is not None, catalog),
                verified_mask_sha256=q.verified_mask.digest(),
                verified=_decision(rgb, q.verified_mask, True, catalog),
            )
            line = output.model_dump_json() + "\n"
            size += len(line.encode())
            if size > LIMIT:
                raise ValueError("oversized baselines")
            lines.append(line)
    if pending or sidecar:
        raise ValueError("unpaired episodes")
    data = "".join(lines)
    return plan.model_copy(update={"baselines_sha256": _digest(data.encode())}), data


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "draft", "queries", "baselines", "plan"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--trials", type=Path)
    parser.add_argument("--masks", type=Path)
    args = parser.parse_args(argv)
    try:
        from venom_module_cooperation_lab.language.research_cli import (
            limited,
            write_new_report,
        )

        plan, data = generate(
            limited(args.draft, LIMIT, args.root),
            limited(
                args.trials or args.draft.with_name("trials.jsonl"),
                LIMIT // 2,
                args.root,
            ),
            limited(args.queries, LIMIT, args.root),
            limited(args.masks, LIMIT, args.root) if args.masks else None,
        )
        serialized = plan.model_dump_json() + "\n"
        if len(serialized.encode()) > LIMIT:
            raise ValueError("oversized plan")
        write_new_report(args.baselines, data, args.root)
        write_new_report(args.plan, serialized, args.root)
    except ImportError:
        print("The I09 CLI needs Cooperation Lab with voyager_gallery", file=sys.stderr)
        return 2
    except (OSError, ValueError, RecursionError, cv2.error):
        print("Invalid offline I09 study or unavailable output path", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
