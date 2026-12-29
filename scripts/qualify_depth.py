"""Measure a local RGB-D Packet against a planar target. No acquisition or network."""

import argparse
import json
from pathlib import Path

from pydantic import ValidationError

from venom_module_vision.depth_qualification import (
    DepthCalibration,
    DepthReference,
    qualify_packet,
)
from venom_module_vision.sources import MAX_BODY, Packet


def _read(path: Path, limit: int) -> bytes:
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("input_too_large")
    return raw


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "packet", type=Path, help="Local Vision Packet JSON/one JSONL line"
    )
    cli.add_argument(
        "--calibration",
        type=Path,
        required=True,
        help="Expected local RGB-D calibration JSON",
    )
    cli.add_argument(
        "--reference-m",
        type=float,
        required=True,
        help="Independent measured optical z in metres",
    )
    cli.add_argument(
        "--roi",
        type=int,
        nargs=4,
        metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"),
        required=True,
        help="Half-open RGB rectangle containing only the flat target",
    )
    args = cli.parse_args(argv)
    try:
        packet = Packet.model_validate_json(_read(args.packet, MAX_BODY))
        calibration = DepthCalibration.model_validate_json(
            _read(args.calibration, 65536)
        )
        reference = DepthReference(reference_m=args.reference_m, roi=tuple(args.roi))
        report = qualify_packet(packet, calibration, reference)
    except ValidationError as error:
        # A validation exception may include the raw image or calibration input.
        fields = []
        for issue in error.errors(
            include_input=False, include_url=False, include_context=False
        )[:20]:
            # Extra-field locations may contain private, caller-supplied property names.
            location = issue["loc"]
            if issue["type"] == "extra_forbidden":
                location = (*location[:-1], "<unexpected>")
            elif (
                len(location) >= 2
                and location[0] == "timestamps"
                and location[1] not in {"ir", "right", "depth", "pose"}
            ):
                location = ("timestamps", "<unexpected>")
            fields.append(".".join(map(str, location)) or "document")
        fields = ", ".join(fields)
        cli.exit(2, f"Invalid qualification input: {fields}\n")
    except OSError:
        cli.exit(2, "Could not read local packet or calibration file\n")
    except ValueError as error:
        cli.exit(2, f"Qualification unavailable: {error}\n")

    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["status"] == "measured" else 1


if __name__ == "__main__":
    raise SystemExit(main())
