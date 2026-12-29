"""Run an opt-in, local WinRT RGB + IR pair from the Windows host of Venom WSL."""

import argparse
import json
import secrets
import time
from contextlib import contextmanager
from http.client import HTTPException
from pathlib import Path
from threading import Event

import cv2
from PIL import Image, ImageDraw

from scripts.provider import _headers, _post
from venom_module_vision.usb_ir import POSES, Alignment, BoardSession
from venom_module_vision.usb_provider import BridgeError, StartUsb, open_bridge


def board(path: Path, square_mm: int):
    """Printable A4 target. The outer margin is part of the target."""
    if not 10 <= square_mm <= 23:
        raise ValueError("use_10_to_23_mm_squares")
    image = Image.new("1", (2100, 2970), 1)
    draw = ImageDraw.Draw(image)
    side = square_mm * 10
    for y in range(7):
        for x in range(8):
            if (x + y) % 2 == 0:
                u, v = 1050 - 4 * side + x * side, 1485 - 7 * side // 2 + y * side
                draw.rectangle((u, v, u + side - 1, v + side - 1), fill=0)
    with path.open("xb") as file:
        image.save(file, format="PDF", resolution=254.0)


@contextmanager
def camera(mode="shared"):
    with open_bridge(StartUsb(mode=mode, ttl_seconds=300), Event()) as (_, capture):

        def sample():
            for _ in range(10):
                item = capture()
                if item.pair is not None:
                    return item.pair
                print(item.report.status, flush=True)
            raise BridgeError("No synchronized RGB/IR pair")

        yield sample


def probe(args):
    with open_bridge(
        StartUsb(mode=args.mode, profile=args.capture_profile), Event()
    ) as (info, capture):
        print(info.model_dump_json(), flush=True)
        for _ in range(args.frames):
            item = capture()
            print(json.dumps(item.report.model_dump()), flush=True)
            time.sleep(0.1)


def calibrate(args):
    if args.out.exists():
        raise FileExistsError("output_exists")
    session = BoardSession()
    print(
        "Pokaż wzorzec obu kamerom. Przy każdej pozycji trzymaj go nieruchomo.",
        flush=True,
    )
    with camera() if args.mode == "shared" else camera(args.mode) as sample:
        end = time.monotonic() + args.seconds
        while len(session.samples) < POSES and time.monotonic() < end:
            before = len(session.samples)
            print(session.add(sample()), flush=True)
            if len(session.samples) < POSES:
                time.sleep(2 if len(session.samples) > before else 0.4)
    profile = session.solve(args.square_mm)
    with args.out.open("x", encoding="utf-8") as file:
        file.write(profile.model_dump_json(indent=2))
    print(f"Kalibracja gotowa. RMS {profile.rig.rms_px:.3f} px.")


def live(args):
    args.source = "usb"
    headers = _headers(args)
    alignment = (
        Alignment.model_validate_json(args.rig.read_bytes()) if args.rig else None
    )
    print(
        "RGB + IR • "
        + ("rektyfikacja" if alignment else "bez kalibracji")
        + " • bez głębi",
        flush=True,
    )
    sid = secrets.token_hex(16)
    count = sent = 0
    with camera() if args.mode == "shared" else camera(args.mode) as sample:
        while not args.frames or count < args.frames:
            start = time.monotonic()
            pair = sample()
            count += 1
            packet = pair.packet(sid, count, args.profile, alignment)
            sent += int(_post(packet, headers))
            if count == 1 or count % 10 == 0 or count == args.frames:
                skew = abs(pair.color_ms - pair.ir_ms)
                print(f"Vision {sent}/{count} • RGB/IR Δ {skew:.1f} ms", flush=True)
            if count != args.frames:
                time.sleep(max(0, 1 / args.fps - (time.monotonic() - start)))
    if not sent:
        raise RuntimeError("Vision accepted no pairs")


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    target = commands.add_parser("board")
    fit = commands.add_parser("calibrate")
    for cmd in (target, fit):
        cmd.add_argument("--square-mm", type=int, default=22, choices=range(10, 24))
        cmd.add_argument("--out", type=Path, required=True)
    fit.add_argument("--seconds", type=int, default=180)
    run = commands.add_parser("live")
    run.add_argument("--rig", type=Path)
    run.add_argument(
        "--profile", choices=("auto", "hog", "segformer", "scene"), default="auto"
    )
    run.add_argument("--fps", type=float, default=10)
    run.add_argument("--frames", type=int, default=0)
    run.add_argument("--remote", action="store_true")
    run.add_argument("--automation", action="store_true")
    check = commands.add_parser("probe")
    check.add_argument("--frames", type=int, default=10)
    check.add_argument(
        "--capture-profile", choices=("preview", "native"), default="preview"
    )
    for cmd in (fit, run, check):
        cmd.add_argument("--mode", choices=("shared", "exclusive"), default="shared")
    args = cli.parse_args(argv)
    try:
        if args.command == "board":
            board(args.out, args.square_mm)
        elif args.command == "calibrate":
            if not 1 <= args.seconds <= 300:
                cli.error("Use a duration of 1-300 seconds")
            calibrate(args)
        elif args.command == "probe":
            if not 1 <= args.frames <= 100:
                cli.error("Use 1-100 samples")
            probe(args)
        else:
            if args.frames < 0 or not 0.1 <= args.fps <= 10:
                cli.error("Invalid frame count or rate")
            live(args)
    except KeyboardInterrupt:
        return
    except FileExistsError:
        cli.exit(1, "Choose a new output file. Existing file preserved.\n")
    except RuntimeError as err:
        cli.exit(1, f"{err}\n")
    except (OSError, ValueError, HTTPException, cv2.error) as err:
        reason = (
            str(err)
            if type(err) is ValueError
            else "Check input, USB pair, profile and local API"
        )
        messages = {
            "not_enough_board_poses": "Za mało ujęć wzorca. Profil nie został zapisany.",
            "excessive_reprojection_error": "Błąd dopasowania powyżej 1 px. Powtórz próbę przy lepszym oświetleniu.",
            "usb_device_or_resolution_changed": "Zmieniła się kamera lub rozdzielczość. Potrzebny jest nowy profil.",
        }
        cli.exit(1, messages.get(reason, reason) + "\n")


if __name__ == "__main__":
    main()
