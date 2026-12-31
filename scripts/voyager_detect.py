"""Run offline Voyager instance detection in a trusted local model environment."""

import argparse
import os
import sys
from pathlib import Path

from venom_module_vision.instance_policy import (
    BOX,
    OPEN,
    RF,
    YOLO,
    default_profile,
)

WEIGHTS = {
    RF: "rf-detr-seg-nano.pt",
    YOLO: YOLO + ".pt",
    OPEN: OPEN + ".pt",
    BOX: "hub",
}


def command(
    runtime: Path, output: Path, device: str, profile: str = "auto", target=None
):
    if profile == "auto":
        profile = default_profile(device, target)
    filename = WEIGHTS[profile]
    root = runtime.resolve(strict=True)
    base = root / "checkpoints" / profile
    weights = base / filename
    python = root / profile / "bin" / "python"
    if not python.is_file() or not weights.exists():
        raise FileNotFoundError(f"Incomplete local runtime for {profile}")
    return base, [
        str(python),
        "-m",
        "scripts.i09b_detect",
        profile,
        device,
        str(weights),
        str(output.absolute()),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--profile", choices=("auto", *WEIGHTS), default="auto")
    parser.add_argument("--target", help="Routing hint for a homogeneous input stream")
    args = parser.parse_args()
    base, argv = command(
        args.runtime, args.output, args.device, args.profile, args.target
    )
    env = dict(
        os.environ,
        PYTHONPATH=str(Path(__file__).resolve().parents[1]),
        YOLO_CONFIG_DIR=str(base / "yolo_config"),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        YOLO_OFFLINE="true",
    )
    print(f"Voyager detector {argv[3]} on {args.device}", file=sys.stderr)
    os.chdir(base)
    os.execve(argv[0], argv, env)


if __name__ == "__main__":
    main()
