"""Run a two-stage offline I09 DEV comparison with the optional Cooperation Lab."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def _read(root, name, mib=64):
    from venom_module_cooperation_lab.language.research_cli import limited

    return limited(root / name, mib * 1024**2, root)


def _write(root, name, data):
    from venom_module_cooperation_lab.language.research_cli import write_new_report

    write_new_report(root / name, json.dumps(data, indent=2) + "\n", root)


def _inputs(root, masks):
    names = ["draft.json", "queries.jsonl", "trials.jsonl"]
    if masks:
        names.append("masks.jsonl")
    return {name: hashlib.sha256(_read(root, name)).hexdigest() for name in names}


def prepare(root, images):
    from scripts.i09_prepare import pack
    from venom_module_cooperation_lab.language.research_cli import write_new_report

    draft, queries = pack(
        images,
        json.loads(_read(root, "study.json")),
        _read(root, "trials.jsonl", 32),
        _read(root, "requests.jsonl"),
        _read(root, "masks.jsonl"),
        _read(root, "regions.jsonl"),
    )
    text = json.dumps(draft, separators=(",", ":")) + "\n"
    if len(text.encode()) > 64 * 1024**2:
        raise ValueError("gallery exceeds input limit")
    write_new_report(root / "draft.json", text, root)
    write_new_report(root / "queries.jsonl", queries, root)


def predict(root, kind, masks):
    from venom_module_cooperation_lab.perception import voyager_gallery
    from scripts import i09_baselines

    inputs = _inputs(root, masks)
    args = ["--root", str(root)]
    for key in ("queries", "baselines", "trials"):
        args.extend(["--" + key, str(root / (key + ".jsonl"))])
    args.extend(["--plan", str(root / "plan.json")])
    extra = ["--masks", str(root / "masks.jsonl")] if masks else []
    if i09_baselines.main(args + ["--draft", str(root / "draft.json")] + extra):
        raise ValueError("baseline generation failed")
    if voyager_gallery.main(
        args
        + [
            "--outputs",
            str(root / "outputs.jsonl"),
            "--manifest",
            str(root / "manifest.json"),
        ]
    ):
        raise ValueError("gallery generation failed")
    if inputs != _inputs(root, masks):
        raise ValueError("inputs changed during prediction")
    _write(
        root,
        "prediction.json",
        dict(
            kind=kind,
            masks=masks,
            inputs=inputs,
            manifest=hashlib.sha256(_read(root, "manifest.json", 1)).hexdigest(),
        ),
    )


def _audit(labels, outputs, views):
    from venom_module_cooperation_lab.perception.representation_study import outcome

    enrolled = {v.origin_id: v.instance_id for v in views}
    transitions = {}
    episodes = {}
    for row in outputs:
        label = labels[row.episode_id]
        owners = {enrolled[key] for key in row.gallery_origins}
        if any(
            d.instance_id is not None and d.instance_id not in owners
            for d in (row.automatic, row.verified)
        ):
            raise ValueError("prediction lacks evidence for its identity")
        auto = "miss" if row.detected_mask is None else outcome(label, row.automatic)
        verified = outcome(label, row.verified)
        group = "known" if label.instance_id in enrolled.values() else "unseen"
        buckets = transitions.setdefault(
            row.variant, {"known": Counter(), "unseen": Counter()}
        )
        buckets[group][auto + " -> " + verified] += 1
        episodes.setdefault(row.episode_id, {})[row.variant] = [auto, verified]
    return {"automatic_to_verified": transitions, "episodes": episodes}


def score(root):
    from venom_module_cooperation_lab.perception import representation_study as study
    from venom_module_cooperation_lab.perception.voyager_gallery import Plan
    from venom_module_cooperation_lab.perception.geometry_study import (
        _load_rows,
        _verify_digest,
    )

    receipt = json.loads(_read(root, "prediction.json", 1))
    kind = receipt["kind"]
    if kind not in ("control", "observational") or receipt["inputs"] != _inputs(
        root, receipt["masks"]
    ):
        raise ValueError("invalid or changed DEV inputs")
    raw = _read(root, "manifest.json", 1)
    _verify_digest(raw, receipt["manifest"])
    manifest = study.Manifest.model_validate_json(raw)
    plan = Plan.model_validate_json(_read(root, "plan.json"))
    if (
        plan.freeze().model_copy(update={"outputs_sha256": manifest.outputs_sha256})
        != manifest
    ):
        raise ValueError("plan and manifest disagree")
    _verify_digest(_read(root, "queries.jsonl"), plan.queries_sha256)
    _verify_digest(_read(root, "baselines.jsonl"), plan.baselines_sha256)
    truth = _read(root, "labels.jsonl", 32)
    outputs = _read(root, "outputs.jsonl")
    result = study.evaluate(manifest, _read(root, "trials.jsonl", 32), truth, outputs)
    labels = {x.episode_id: x for x in _load_rows(truth, study.Label)}
    if kind == "observational":
        reviews = _load_rows(_read(root, "review.jsonl", 32), study.Label)
        if len(reviews) != len(labels) or {x.episode_id: x for x in reviews} != labels:
            raise ValueError("resolve annotation disagreements before scoring")
    result["kind"] = kind
    result.update(_audit(labels, _load_rows(outputs, study.Output), plan.views))
    _write(root, "paired.json", result)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("prepare").add_argument("--images", type=Path, required=True)
    stage = actions.add_parser("predict")
    stage.add_argument("--kind", choices=("control", "observational"), required=True)
    stage.add_argument("--masks", action="store_true")
    actions.add_parser("score")
    args = parser.parse_args(argv)
    try:
        if args.action == "prepare":
            prepare(args.root, args.images)
        elif args.action == "predict":
            predict(args.root, args.kind, args.masks)
        else:
            score(args.root)
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        RecursionError,
        ImportError,
    ) as exc:
        parser.error(
            f"I09 {args.action} failed ({type(exc).__name__}). Check Lab, inputs and output paths."
        )


if __name__ == "__main__":
    main()
