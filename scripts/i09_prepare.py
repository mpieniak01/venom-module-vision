"""Pack approved DEV images and separate region annotations without reading query identities."""

import hashlib
import json
from pathlib import Path

from scripts.i09_baselines import _plan, _sidecar, check_v21_size
from scripts.i09_masks import Request, read_rgb


def _rgb(folder: Path, request, mask):
    check_v21_size(mask)
    rgb = read_rgb(folder.resolve(), request)
    if rgb.shape[:2] != (mask.height, mask.width):
        raise ValueError("use original pixel coordinates")
    return rgb.tobytes().hex()


def _gallery(folder, study, trials):
    from venom_module_cooperation_lab.perception.representation_study import (
        index_trials,
    )
    from venom_module_cooperation_lab.perception.geometry_study import _verify_digest

    _verify_digest(trials, study["trials_sha256"])
    views = []
    sources = {}
    for view in study["views"]:
        request = Request.model_validate(view["request"])
        if request.origin_id in sources:
            raise ValueError("duplicate view origin")
        sources[request.origin_id] = request
        views.append(
            dict(
                session_id=view["session_id"],
                instance_id=view["instance_id"],
                origin_id=request.origin_id,
                mask=view["mask"],
                rgb_hex="000000",
            )
        )
    # Validate session separation and trial provenance before opening any images.
    draft = dict(study, views=views, queries_sha256="0" * 64)
    plan = _plan(json.dumps(draft), None)
    pending = index_trials(plan.freeze(), trials)
    if sum(v.mask.width * v.mask.height * 6 for v in plan.views) > 64 * 1024**2:
        raise ValueError("gallery exceeds input limit")
    for record, v in zip(views, plan.views, strict=True):
        record["rgb_hex"] = _rgb(folder, sources[v.origin_id], v.mask)
    return draft, pending


def pack(folder, study, trials, requests, masks, regions):
    from venom_module_cooperation_lab.perception.voyager_gallery import Query
    from venom_module_cooperation_lab.perception.representation_study import Mask

    draft, pending = _gallery(folder, study, trials)
    sidecar = _sidecar(masks)
    annotations = {}
    for line in regions.splitlines():
        row = json.loads(line)
        if (
            set(row) != {"episode_id", "origin_id", "verified_mask", "tracked"}
            or row["episode_id"] in annotations
        ):
            raise ValueError("invalid or duplicate region")
        annotations[row["episode_id"]] = row
    output = []
    total = 0
    for line in requests.splitlines():
        req = Request.model_validate_json(line)
        row = annotations.pop(req.episode_id)
        pair = sidecar.pop(req.episode_id)
        if (
            req.origin_id not in pending.pop(req.episode_id)
            or row["origin_id"] != req.origin_id
            or pair.origin_id != req.origin_id
        ):
            raise ValueError("unpaired region")
        mask = Mask.model_validate(row["verified_mask"])
        query = Query(
            version=1,
            **row,
            detected_mask=pair.segformer_v21,
            rgb_hex=_rgb(folder, req, mask),
        )
        if query.tracked and query.detected_mask is None:
            raise ValueError("tracked without a proposal")
        if any(
            m and (m.height, m.width) != (mask.height, mask.width)
            for m in (pair.segformer_v21, pair.instance)
        ):
            raise ValueError("inconsistent image size")
        data = query.model_dump_json() + "\n"
        total += len(data)
        if total > 64 * 1024**2:
            raise ValueError("split the DEV campaign")
        output.append(data)
    if pending or sidecar or annotations:
        raise ValueError("unpaired inputs")
    queries = "".join(output)
    draft["queries_sha256"] = hashlib.sha256(queries.encode()).hexdigest()
    return draft, queries
