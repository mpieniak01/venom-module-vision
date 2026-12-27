"""One bounded tracker per input. The API never owns a camera or a motor."""

from dataclasses import dataclass, field
from itertools import count
from threading import Lock
from time import monotonic, perf_counter

from . import camera2, depth
from .frames import preview, unpack
from .inference import Engine
from .motion import Tracker
from .object_memory import ObjectMemory
from .sources import SOURCES, Packet, Source

MAX_SESSIONS = 24
IDLE_SECONDS = 60


class StaleFrame(ValueError):
    pass


@dataclass
class Session:
    sequence: int = 0
    captured_ms: float = -1
    used: float = field(default_factory=monotonic)
    tracker: Tracker = field(default_factory=Tracker)
    memory: ObjectMemory | None = None


class Pipeline:
    def __init__(
        self,
        sources: dict[str, Source] | None = None,
        *,
        device: str | None = None,
        object_memory: bool = False,
    ):
        self.sources = SOURCES if sources is None else sources
        self.engine = Engine(device)
        self._lock = Lock()
        self._object_memory = object_memory
        self._epochs = count(1)
        self._sessions: dict[tuple, Session] = {}

    def status(self):
        return {
            "module_id": "vision",
            "mode": "offline",
            "sources": [s.model_dump(mode="json") for s in self.sources.values()],
            "models": self.engine.catalog(),
            "compute": self.engine.diagnostics(),
        }

    def _session(self, key, packet):
        now = monotonic()
        self._sessions = {
            k: v for k, v in self._sessions.items() if now - v.used < IDLE_SECONDS
        }
        current = self._sessions.get(key)
        if current is None:
            return Session()
        if (
            packet.sequence <= current.sequence
            or packet.captured_ms <= current.captured_ms
        ):
            raise StaleFrame("stale_frame")
        return current

    @staticmethod
    def _key(packet, channel):
        origin = "demo" if packet.rgb is None else "upload"
        return (packet.source_id, packet.session_id, packet.profile, origin, channel)

    def object_states(
        self, packet: Packet, *, at_ms: float, channel: str = "offline"
    ) -> list[dict]:
        """Read without advancing the stream or keeping an idle session alive."""
        with self._lock:
            session = self._sessions.get(self._key(packet, channel))
            if (
                session is None
                or session.memory is None
                or monotonic() - session.used >= IDLE_SECONDS
            ):
                return []
            return session.memory.snapshot(at_ms=at_ms)

    def _remember(self, session, packet, result, tracks):
        if not self._object_memory or packet.profile in ("raw", "depth"):
            return {}
        if session.memory is None:
            session.memory = ObjectMemory(
                source_id=packet.source_id,
                session_id=packet.session_id,
                profile=packet.profile,
                epoch=str(next(self._epochs)),
            )
        quality = result.get("quality", {})
        state = quality.get("state", "demo" if packet.profile == "demo" else "unknown")
        states = session.memory.update(
            sequence=packet.sequence,
            captured_ms=packet.captured_ms,
            objects=tracks["objects"],
            quality="limited_view" if quality.get("limited_view") else state,
            camera_state=tracks["camera"]["state"],
        )
        return {"object_states": states}

    def analyze(self, packet: Packet, channel: str = "offline") -> dict:
        start = perf_counter()
        source = packet.validate_source(self.sources)
        key = self._key(packet, channel)
        origin = key[3]
        with self._lock:
            session = self._session(key, packet)
            frame = unpack(packet, source)
            h, w = frame.rgb.shape[:2]
            raw = channel == "panel" and packet.profile == "raw"
            if raw:
                result = {"segmentation": None}
                tracks = {
                    "objects": [],
                    "camera": {"state": "unknown", "dx_px": 0, "dy_px": 0},
                }
                kind, values, stereo, inference_ms = "none", None, {}, 0
            else:
                result, tracks, kind, values, stereo, inference_ms = self._process(
                    frame, packet, session
                )
            metric = kind in ("sensor", "stereo")
            images = {"rgb": preview(frame.rgb, jpeg=True)}
            if values is not None:
                images["depth"] = preview(depth.colorize(values, metric))
            for name, array in (
                ("right", frame.right),
                ("ir", frame.ir),
                ("segmentation", result["segmentation"]),
            ):
                if array is not None:
                    images[name] = preview(array, jpeg=name == "right")
            memory = self._remember(session, packet, result, tracks)
            session.sequence, session.captured_ms, session.used = (
                packet.sequence,
                packet.captured_ms,
                monotonic(),
            )
            self._sessions.pop(key, None)
            if len(self._sessions) >= MAX_SESSIONS:
                self._sessions.pop(next(iter(self._sessions)))
            self._sessions[key] = session
            times = [packet.captured_ms, *packet.timestamps.values()]
            return {
                "source_id": packet.source_id,
                "session_id": packet.session_id,
                "sequence": packet.sequence,
                "captured_ms": packet.captured_ms,
                "origin": origin,
                **({"quality": result["quality"]} if "quality" in result else {}),
                "profile": packet.profile,
                "width": w,
                "height": h,
                "images": images,
                "depth_kind": kind,
                "pose": frame.pose,
                "camera": tracks["camera"],
                "objects": tracks["objects"],
                "diagnostics": {
                    "elapsed_ms": round((perf_counter() - start) * 1000, 3),
                    "inference_ms": round(inference_ms, 3),
                    "skew_ms": round(max(times) - min(times), 3),
                    **({"device": "none"} if raw else self.engine.diagnostics()),
                    **stereo,
                    **memory,
                    "source_motion": source.motion,
                },
            }

    def _process(self, frame, packet, session):
        h, w = frame.rgb.shape[:2]
        stereo = {}
        if packet.camera2:
            skew = abs(packet.timestamps["right"] - packet.captured_ms)
            stereo = camera2.rectify(frame, packet.camera2, skew)
        before_inference = perf_counter()
        result = self.engine.analyze(frame.rgb, packet.profile)
        inference_ms = (perf_counter() - before_inference) * 1000
        kind, values = depth.resolve(frame, result["depth"])
        metric = kind in ("sensor", "stereo")
        if stereo:
            stereo["center_distance_m"] = (
                depth.distance(
                    values, [w * 4 // 10, h * 4 // 10, w * 6 // 10, h * 6 // 10]
                )
                if metric
                else None
            )
        lens = frame.calibration.intrinsics
        tracks = session.tracker.update(
            frame.rgb,
            result["objects"],
            sequence=packet.sequence,
            captured_ms=packet.captured_ms,
            pose=frame.pose,
            intrinsics=lens.model_dump() if lens else None,
        )
        for obj in tracks["objects"]:
            obj["distance_m"] = depth.distance(values, obj["bbox"]) if metric else None
        return result, tracks, kind, values, stereo, inference_ms
