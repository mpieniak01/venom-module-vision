"""Validate I09 DEV data and stream only RGB, episode and optional archive category."""

import argparse
import json
import sys
import hashlib
from pathlib import Path
import numpy as np
from scripts.i09_masks import Request, read_rgb
from scripts.i09_baselines import _plan


def requests(path, archive):
    seen = set()
    with path.open("rb") as stream:
        for line in stream:
            req = Request.model_validate_json(line)
            if req.origin_id in seen or req.episode_id in seen:
                raise ValueError("duplicate request")
            seen.update((req.origin_id, req.episode_id))
            yield req.episode_id, req.target, read_rgb(archive.resolve(), req)
    if not seen:
        raise ValueError("empty archive")


def inputs(root, archive):
    yield from requests(root / "masks/requests.jsonl", archive)
    seen = set()
    controls = root / "controls"
    plan = _plan((controls / "draft.json").read_bytes(), None)
    queries = (controls / "queries.jsonl").read_bytes()
    if hashlib.sha256(queries).hexdigest() != plan.queries_sha256:
        raise ValueError("unapproved controls")
    for line in queries.splitlines():
        q = json.loads(line)
        raw = bytes.fromhex(q["rgb_hex"])
        if (
            not q["episode_id"].startswith("synth-")
            or hashlib.sha256(raw).hexdigest() != q["origin_id"]
            or q["episode_id"] in seen
            or q["origin_id"] in seen
        ):
            raise ValueError("invalid control")
        seen.update((q["episode_id"], q["origin_id"]))
        yield q["episode_id"], None, np.frombuffer(raw, np.uint8).reshape(136, 208, 3)


def write(source, stream):
    for key, target, rgb in source:
        stream.write((json.dumps([key, target, list(rgb.shape)]) + "\n").encode())
        stream.write(rgb.tobytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument(
        "--requests-only",
        action="store_true",
        help="root is a DEV request JSONL instead of the I09 campaign folder",
    )
    args = parser.parse_args()
    write(
        (requests if args.requests_only else inputs)(args.root, args.archive),
        sys.stdout.buffer,
    )
