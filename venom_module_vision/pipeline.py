"""One bounded tracker per input. The API never owns a camera or a motor."""

from dataclasses import dataclass, field, replace
from itertools import count
from secrets import compare_digest, token_hex
from threading import Lock
from time import monotonic, perf_counter

from . import camera2, depth
from .cuda_stereo import StereoBackend, StereoSettings
from .frames import preview, unpack
from .inference import Engine
from .motion import Tracker
from .object_memory import EXPIRE_MS, FRESH_MS, MAX_OBJECTS, ObjectMemory
from .object_taxonomy import annotate_detection, resolve_label
from .sources import SOURCES, Packet, Source


def _state_categories(profile: str, states: list[dict]) -> list[dict]:
    return [
        {
            **state,
            "category_id": mapping.category_id
            if (mapping := resolve_label("vision", profile, state["label"]))
            else "unknown",
        }
        for state in states
    ]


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
    memory_key: str | None = None
    observation_epoch: str = field(default_factory=lambda: token_hex(16))


class Pipeline:
    def __init__(
        self,
        sources: dict[str, Source] | None = None,
        *,
        device: str | None = None,
        stereo_settings: StereoSettings | None = None,
        object_memory: bool = False,
        memory_readback: bool = False,
    ):
        self.sources = SOURCES if sources is None else sources
        self.engine = Engine(device)
        self.stereo = StereoBackend(stereo_settings or StereoSettings.from_env())
        self._lock = Lock()
        # Inference is serialized separately from short, atomic state access.
        self._state_lock = Lock()
        self._object_memory = object_memory
        self._memory_readback = object_memory and memory_readback
        self._epochs = count(1)
        self._sessions: dict[tuple, Session] = {}

    def status(self):
        return {
            "module_id": "vision",
            "mode": "offline",
            "sources": [s.model_dump(mode="json") for s in self.sources.values()],
            "models": self.engine.catalog(),
            "compute": self.engine.diagnostics(),
            "stereo": self.stereo.status(),
            "object_memory": {
                "enabled": self._object_memory,
                "readback": self._memory_readback,
                "fresh_ms": FRESH_MS,
                "expire_ms": EXPIRE_MS,
                "max_objects": MAX_OBJECTS,
                "max_sessions": MAX_SESSIONS,
                "idle_seconds": IDLE_SECONDS,
            },
        }

    def configure_stereo(self, backend, disparities, paths):
        with self._lock:
            settings = replace(
                self.stereo.settings,
                backend=backend,
                disparities=disparities,
                paths=paths,
            )
            if settings != self.stereo.settings:
                self.stereo.close()
                self.stereo = StereoBackend(settings)
            return self.stereo.status()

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
        return (
            packet.source_id,
            packet.session_id,
            packet.profile,
            origin,
            channel,
            packet.device_id,
            packet.transport_epoch,
        )

    def object_states(
        self, packet: Packet, *, at_ms: float, channel: str = "offline"
    ) -> list[dict]:
        """Read without advancing the stream or keeping an idle session alive."""
        with self._state_lock:
            session = self._sessions.get(self._key(packet, channel))
            if (
                session is None
                or session.memory is None
                or monotonic() - session.used >= IDLE_SECONDS
            ):
                return []
            return _state_categories(
                packet.profile, session.memory.snapshot(at_ms=at_ms)
            )

    def memory_snapshot(self, memory_key: str, *, trusted: bool = False) -> dict | None:
        """Read one live capability without renewing a session or running inference."""
        if len(memory_key) != 32 or not memory_key.isascii():
            return None
        with self._state_lock:
            now = monotonic()
            for key, session in self._sessions.items():
                source, stream, profile, origin, channel, _, _ = key
                if (
                    (channel == "trusted") == trusted
                    and session.memory_key is not None
                    and compare_digest(memory_key, session.memory_key)
                    and session.memory is not None
                    and now - session.used < IDLE_SECONDS
                ):
                    elapsed = (now - session.used) * 1000
                    return {
                        "source_id": source,
                        "session_id": stream,
                        "profile": profile,
                        "origin": origin,
                        "sequence": session.sequence,
                        "captured_ms": session.captured_ms,
                        "elapsed_since_frame_ms": elapsed,
                        "object_states": _state_categories(
                            profile, session.memory.snapshot_after(elapsed)
                        ),
                    }
            return None

    def _reset_other_profiles(self, key):
        for other, session in self._sessions.items():
            if other != key and other[:2] == key[:2] and other[3:] == key[3:]:
                # Keep the existing overlay tracker but end W1's identity epoch.
                if session.memory is not None:
                    session.observation_epoch = token_hex(16)
                session.memory = None
                session.memory_key = None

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
        memory = {"object_states": _state_categories(packet.profile, states)}
        if self._memory_readback:
            if session.memory_key is None:
                session.memory_key = token_hex(16)
            memory["object_memory_key"] = session.memory_key
        return memory

    def _commit(self, key, session, packet, result, tracks):
        with self._state_lock:
            memory = (
                {}
                if key[4] in ("quest-local", "quest-private")
                else self._remember(session, packet, result, tracks)
            )
            if self._object_memory:
                self._reset_other_profiles(key)
            session.sequence, session.captured_ms, session.used = (
                packet.sequence,
                packet.captured_ms,
                monotonic(),
            )
            self._sessions.pop(key, None)
            if len(self._sessions) >= MAX_SESSIONS:
                self._sessions.pop(next(iter(self._sessions)))
            self._sessions[key] = session
            return memory

    def analyze(
        self, packet: Packet, channel: str = "offline", quest_profile: str | None = None
    ) -> dict:
        start = perf_counter()
        source = packet.validate_source(self.sources)
        key = self._key(packet, channel)
        origin = key[3]
        with self._lock:
            with self._state_lock:
                session = self._session(key, packet)
            frame = unpack(packet, source)
            h, w = frame.rgb.shape[:2]
            if quest_profile is not None:
                camera2.validate_profile(packet, frame, quest_profile)
            raw = (
                channel in ("panel", "quest-local", "quest-private")
                and packet.profile == "raw"
            )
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
            memory = self._commit(key, session, packet, result, tracks)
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
                **(
                    {"_observation_epoch": session.observation_epoch}
                    if channel == "panel"
                    and packet.rgb
                    and packet.device_id
                    and packet.source_id != "recording"
                    else {}
                ),
                "depth_kind": kind,
                "pose": frame.pose,
                "camera": tracks["camera"],
                "objects": [
                    annotate_detection(packet.profile, item)
                    for item in tracks["objects"]
                ],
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

    def analyze_environment_rgb(self, rgb, profile):
        """Per-frame 2D analysis without tracking or metric projection."""
        start = perf_counter()
        with self._lock:
            before_inference = perf_counter()
            result = self.engine.analyze(rgb, profile)
            inference_ms = round((perf_counter() - before_inference) * 1000, 3)
            images = {}
            if result["segmentation"] is not None:
                images["segmentation"] = preview(result["segmentation"])
            if result["depth"] is not None:
                images["depth"] = preview(depth.colorize(result["depth"], False))
            objects = [
                annotate_detection(
                    profile,
                    {
                        **item,
                        "track_id": index,
                        "motion": "unknown",
                        "distance_m": None,
                    },
                )
                for index, item in enumerate(result["objects"], 1)
            ]
            elapsed = round((perf_counter() - start) * 1000, 3)
            return {
                "profile": profile,
                "quality": result["quality"],
                "objects": objects,
                "images": images,
                "depth_kind": "estimated" if "depth" in images else "none",
                "diagnostics": {
                    "elapsed_ms": elapsed,
                    "inference_ms": inference_ms,
                    "skew_ms": None,
                    **self.engine.diagnostics(),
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
        kind, values = depth.resolve(frame, result["depth"], self.stereo, stereo)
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
