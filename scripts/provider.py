"""Operator-started USB, Xiaomi, RTSP or calibrated packet producer for local Venom."""

import argparse
import os
import re
import secrets
import sys
import time
from base64 import b64encode
from contextlib import closing
from http.client import HTTPConnection, HTTPException
from threading import Condition, Event, Thread
from urllib.parse import urlsplit

import cv2

from venom_module_vision.frames import check_size, decode, encoded
from venom_module_vision.sources import MAX_BODY, SOURCES, Packet


def _headers(args):
    headers = {"Content-Type": "application/json"}
    if args.automation:
        token = os.getenv("VISION_AUTOMATION_TOKEN", "")
        if (
            args.source == "packets"
            or len(token) < 32
            or not token.isascii()
            or not token.isprintable()
            or token.strip() != token
        ):
            raise ValueError("invalid_automation_configuration")
        headers["X-Vision-Automation"] = token
    if args.remote:
        if not sys.stderr.isatty():
            raise ValueError("terminal_required_for_view_key")
        headers["X-Vision-View"] = secrets.token_hex(16)
        print("Vision view key:", headers["X-Vision-View"], file=sys.stderr, flush=True)
    return headers


def _post(packet, headers, *, timeout=30):
    body = packet.model_dump_json(exclude_none=True).encode()
    if len(body) > MAX_BODY:
        raise ValueError("packet_too_large")
    # Direct connection, fixed path. Never use proxy settings or follow a redirect.
    with closing(HTTPConnection("127.0.0.1", 8800, timeout=timeout)) as conn:
        conn.request("POST", "/api/vision/v1/live", body=body, headers=headers)
        status = conn.getresponse().status
    if status == 429:
        return False
    if not 200 <= status < 300:
        raise RuntimeError(f"Vision HTTP {status}")
    return True


def _packets(session, profile):
    previous = None
    while line := sys.stdin.buffer.readline(MAX_BODY + 1):
        if len(line) > MAX_BODY:
            raise ValueError("packet_too_large")
        frame = Packet.model_validate_json(line)
        frame.validate_source(SOURCES)
        if not frame.rgb or frame.source_id not in ("rgbd", "quest"):
            raise ValueError("expected_rgbd_or_quest_packet")
        if previous and (
            (frame.source_id, frame.session_id)
            != (previous.source_id, previous.session_id)
            or frame.sequence <= previous.sequence
            or frame.captured_ms <= previous.captured_ms
        ):
            raise ValueError("input_discontinuity")
        previous = frame
        yield frame.model_copy(update={"session_id": session, "profile": profile})


class SmartLifeCamera:
    """Read the fixed Smart Life JPEG stream without forwarding trusted headers."""

    def __init__(self, entity):
        if not re.fullmatch(r"(?:camera|switch)\.[a-z0-9_]{1,100}", entity or ""):
            raise ValueError("invalid_smart_life_camera")
        self.conn = HTTPConnection("127.0.0.1", 8800, timeout=5)
        try:
            self.conn.request(
                "GET", f"/api/v1/smart-home/devices/{entity}/camera-analysis/live"
            )
            self.stream = self.conn.getresponse()
        except BaseException:
            self.conn.close()
            raise

    def isOpened(self):
        return self.stream.status == 200 and self.stream.getheader(
            "Content-Type", ""
        ).startswith("multipart/x-mixed-replace")

    def read(self):
        stream = self.stream
        if (
            stream.readline(64) != b"--frame\r\n"
            or stream.readline(64) != b"Content-Type: image/jpeg\r\n"
        ):
            return False, None
        match = re.fullmatch(rb"Content-Length: (\d{1,8})\r\n", stream.readline(64))
        if not match or stream.readline(4) != b"\r\n":
            return False, None
        size = int(match[1])
        if not 0 < size <= MAX_BODY:
            return False, None
        data = stream.read(size)
        if len(data) != size or stream.read(2) != b"\r\n":
            return False, None
        rgb = decode(b64encode(data).decode("ascii"), "rgb")
        return True, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    def release(self):
        self.stream.close()
        self.conn.close()


def _open(args):
    if args.source == "xiaomi":
        return SmartLifeCamera(args.entity)
    if args.source == "usb":
        return cv2.VideoCapture(args.index)
    url = os.getenv("VISION_RTSP_URL", "")
    parts = urlsplit(url)
    if parts.scheme not in ("rtsp", "rtsps") or not parts.hostname or parts.fragment:
        raise ValueError("expected_rtsp_url")
    return cv2.VideoCapture(
        url,
        cv2.CAP_FFMPEG,
        [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000],
    )


def _camera(args, session):
    """Keep a single latest image while inference runs, without backlogging frames."""
    capture = _open(args)
    ready = Condition()
    stop = Event()
    latest = None
    ended = False

    def read():
        nonlocal latest, ended
        try:
            while not stop.is_set():
                ok, frame = capture.read()
                if not ok:
                    break
                with ready:
                    latest = (time.monotonic(), frame)
                    ready.notify()
        except (cv2.error, ValueError, HTTPException, OSError):
            pass
        finally:
            capture.release()
            with ready:
                ended = True
                ready.notify()

    def frame_ready():
        return latest is not None or ended

    if not capture.isOpened():
        capture.release()
        raise RuntimeError("Cannot open input")
    thread = Thread(target=read, daemon=True)
    thread.start()
    try:
        seq = 0
        while True:
            with ready:
                ready.wait_for(frame_ready, timeout=8)
                if latest is None:
                    raise RuntimeError("Input stopped")
                timestamp, bgr = latest
                latest = None
            if time.monotonic() - timestamp > 2:
                continue
            check_size(bgr.shape[1], bgr.shape[0])
            seq += 1
            yield Packet(
                source_id=args.source,
                session_id=session,
                profile=args.profile,
                sequence=seq,
                captured_ms=timestamp * 1000,
                rgb=encoded(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), jpeg=True),
            )
    finally:
        stop.set()
        thread.join(timeout=6)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", choices=("usb", "rtsp", "xiaomi", "packets"))
    cli.add_argument("--entity", help="Smart Life camera entity for xiaomi")
    cli.add_argument("--index", type=int, default=0, help="USB camera index")
    cli.add_argument(
        "--profile", choices=("auto", "hog", "segformer", "scene"), default="auto"
    )
    cli.add_argument(
        "--fps", type=float, default=2, help="Maximum submission rate, 0.1 to 30 FPS"
    )
    cli.add_argument(
        "--frames", type=int, default=0, help="Limit input packets, 0 for unlimited"
    )
    cli.add_argument(
        "--remote", action="store_true", help="Print a private view key to the terminal"
    )
    cli.add_argument(
        "--automation",
        action="store_true",
        help="Enable trusted local events for USB, Xiaomi or RTSP",
    )
    args = cli.parse_args(argv)
    if args.frames < 0 or args.index < 0 or not 0.1 <= args.fps <= 30:
        cli.error("Invalid frame count, index or rate")
    session = secrets.token_hex(16)
    try:
        headers = _headers(args)
        frames = (
            _packets(session, args.profile)
            if args.source == "packets"
            else _camera(args, session)
        )
        sent = 0
        with closing(frames):
            for count, frame in enumerate(frames, 1):
                started = time.monotonic()
                sent += int(_post(frame, headers))
                if count == args.frames:
                    break
                time.sleep(max(0, 1 / args.fps - (time.monotonic() - started)))
        print(f"Vision accepted {sent} packets")
    except KeyboardInterrupt:
        return
    except RuntimeError as err:
        cli.exit(1, f"{err}\n")
    except (ValueError, HTTPException, OSError, cv2.error):
        # Validation and decoder exceptions can contain frame contents or credentials.
        cli.exit(
            1,
            "Check local source, terminal, packet format, automation settings and Vision API.\n",
        )


if __name__ == "__main__":
    main()
