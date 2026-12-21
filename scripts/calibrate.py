"""Fit calibration profiles or turn an offline pair into a Vision JSON record."""

import argparse
from base64 import b64encode
from pathlib import Path

import cv2

from venom_module_vision.adapters import Capture
from venom_module_vision.calibration import Rig, fit
from venom_module_vision.frames import decode
from venom_module_vision.sources import MAX_BODY


def _read(path, kind="rgb"):
    if not path.is_file() or path.stat().st_size > MAX_BODY:
        raise ValueError("invalid_local_image_file")
    return decode(b64encode(path.read_bytes()).decode("ascii"), kind)


def _gray(path):
    return cv2.cvtColor(_read(path), cv2.COLOR_RGB2GRAY)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action", required=True)
    profile = commands.add_parser("fit")
    profile.add_argument("kind", choices=("rgbd", "stereo"))
    profile.add_argument("--grid", nargs=2, type=int, required=True)
    profile.add_argument("--square-m", type=float, required=True)
    profile.add_argument("--pair", action="append", type=Path, nargs=2, required=True)
    apply = commands.add_parser("apply")
    apply.add_argument("rig", type=Path)
    apply.add_argument("first", type=Path)
    apply.add_argument("second", type=Path)
    apply.add_argument("--session", required=True)
    apply.add_argument("--sequence", type=int, required=True)
    apply.add_argument("--first-ms", type=float, required=True)
    apply.add_argument("--second-ms", type=float, required=True)
    apply.add_argument("--profile", default="demo")
    for cmd in (profile, apply):
        cmd.add_argument("--out", type=Path, required=True)
    args = cli.parse_args(argv)
    if args.action == "fit":
        pairs = ((_gray(a), _gray(b)) for a, b in args.pair)
        result = fit(args.kind, pairs, grid=tuple(args.grid), square_m=args.square_m)
    else:
        rig = Rig.model_validate_json(args.rig.read_bytes())
        capture = Capture(args.session, args.sequence, args.first_ms, args.profile)
        second = _read(args.second, "right" if rig.kind == "stereo" else "depth")
        result = rig.packet(
            capture, _read(args.first), second, second_ms=args.second_ms
        )
    data = result.model_dump_json() + "\n"
    if len(data.encode()) > MAX_BODY:
        raise ValueError("record_too_large")
    with args.out.open("x", encoding="utf-8") as file:
        file.write(data)


if __name__ == "__main__":
    main()
