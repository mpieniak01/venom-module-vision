"""Optional libSGM adapter, loaded only for a configured CUDA stereo backend."""

import ctypes
from dataclasses import asdict, dataclass
from multiprocessing import get_context
from os import environ
from pathlib import Path
from runpy import run_path
from time import monotonic
from typing import Literal

import numpy as np


@dataclass(frozen=True)
class StereoSettings:
    backend: Literal["auto", "cpu", "cuda"] = "cpu"
    library: str = ""
    disparities: int = 0  # 0 chooses the nearest supported range for the image width.
    paths: int = 4
    p1: int = 10
    p2: int = 120
    uniqueness: float = 0.95
    lr_diff: int = 1
    timeout_seconds: float = 6.0

    def __post_init__(self):
        if self.backend not in ("auto", "cpu", "cuda"):
            raise ValueError("invalid stereo backend")
        if self.disparities not in (0, 64, 128, 256) or self.paths not in (4, 8):
            raise ValueError("invalid CUDA stereo range or path count")
        if not (0 < self.p1 < self.p2 <= 255 and 0 < self.uniqueness <= 1):
            raise ValueError("invalid CUDA stereo cost settings")
        if not 0.1 <= self.timeout_seconds <= 30:
            raise ValueError("invalid CUDA stereo timeout")
        if not -1 <= self.lr_diff <= 16:
            raise ValueError("invalid CUDA stereo consistency setting")

    @classmethod
    def from_env(cls):
        return cls(
            backend=environ.get("VISION_STEREO_BACKEND", "cpu").lower(),
            library=environ.get("VISION_STEREO_LIBSGM_LIBRARY", ""),
            disparities=int(environ.get("VISION_STEREO_CUDA_DISPARITIES", "0")),
            paths=int(environ.get("VISION_STEREO_CUDA_PATHS", "4")),
            p1=int(environ.get("VISION_STEREO_CUDA_P1", "10")),
            p2=int(environ.get("VISION_STEREO_CUDA_P2", "120")),
            uniqueness=float(environ.get("VISION_STEREO_CUDA_UNIQUENESS", "0.95")),
            lr_diff=int(environ.get("VISION_STEREO_CUDA_LR_DIFF", "1")),
            timeout_seconds=float(
                environ.get("VISION_STEREO_CUDA_TIMEOUT_SECONDS", "6")
            ),
        )

    def range_for(self, width):
        if self.disparities:
            return self.disparities
        target = max(16, min(192, (width // 64) * 16))
        return min((64, 128, 256), key=lambda d: (abs(d - target), -d))


class NativeSGM:
    def __init__(self, path):
        self.lib = ctypes.CDLL(path)
        self.lib.vision_sgm_abi.argtypes = []
        self.lib.vision_sgm_abi.restype = ctypes.c_int
        if self.lib.vision_sgm_abi() != 1:
            raise RuntimeError("unsupported_libsgm_abi")
        pointer = ctypes.c_void_p
        integer = ctypes.c_int
        self.lib.vision_sgm_create.argtypes = [integer] * 6 + [ctypes.c_float, integer]
        self.lib.vision_sgm_create.restype = pointer
        self.lib.vision_sgm_compute.argtypes = [pointer] * 4
        self.lib.vision_sgm_compute.restype = integer
        self.lib.vision_sgm_invalid.argtypes = [pointer]
        self.lib.vision_sgm_invalid.restype = integer
        self.lib.vision_sgm_destroy.argtypes = [pointer]
        self.lib.vision_sgm_destroy.restype = None
        self.handle = None
        self.key = None

    def close(self):
        if self.handle:
            self.lib.vision_sgm_destroy(self.handle)
            self.handle = None
            self.key = None

    def compute(self, left, right, settings):
        height, width = left.shape
        disparities = settings.range_for(width)
        key = (height, width, settings)
        if key != self.key:
            self.close()
            self.handle = self.lib.vision_sgm_create(
                width,
                height,
                disparities,
                settings.paths,
                settings.p1,
                settings.p2,
                settings.uniqueness,
                settings.lr_diff,
            )
            if not self.handle:
                raise RuntimeError("libsgm_create_failed")
            self.key = key
        left = np.ascontiguousarray(left, dtype=np.uint8)
        right = np.ascontiguousarray(right, dtype=np.uint8)
        output = np.empty(left.shape, dtype=np.uint16)
        if self.lib.vision_sgm_compute(
            self.handle, left.ctypes.data, right.ctypes.data, output.ctypes.data
        ):
            raise RuntimeError("libsgm_compute_failed")
        invalid = self.lib.vision_sgm_invalid(self.handle) % 65536
        return np.where(output == invalid, 0, output.astype(np.float32) / 16)


def _worker(connection, settings):
    native = None
    try:
        native = NativeSGM(settings.library)
        connection.send(True)
        while True:
            left, right = connection.recv()
            connection.send(native.compute(left, right, settings))
    except (EOFError, OSError, AttributeError, RuntimeError):
        pass
    finally:
        if native is not None:
            native.close()
        connection.close()


class CudaWorker:
    """Contain native crashes and CUDA context errors outside the API process."""

    def __init__(self, settings):
        context = get_context("spawn")
        self.connection, child = context.Pipe()
        # Optional modules may be imported through a temporary sys.path entry.
        # Bootstrap from an absolute file path so spawn can load the worker
        # without requiring the module package on the child's import path.
        self.process = context.Process(
            target=run_path,
            args=(str(Path(__file__).resolve()),),
            kwargs={
                "run_name": "__vision_libsgm_worker__",
                "init_globals": {
                    "_worker_connection": child,
                    "_worker_settings": asdict(settings),
                },
            },
            daemon=True,
            name="vision-libsgm",
        )
        self.timeout = settings.timeout_seconds
        self.ready = False
        try:
            self.process.start()
        except BaseException:
            self.connection.close()
            raise
        finally:
            child.close()

    def compute(self, left, right, settings):
        if not self.ready:
            if (
                not self.connection.poll(self.timeout)
                or self.connection.recv() is not True
            ):
                raise RuntimeError("libsgm_start_failed")
            self.ready = True
        self.connection.send((left, right))
        if not self.connection.poll(self.timeout):
            raise RuntimeError("libsgm_timeout")
        result = self.connection.recv()
        if not isinstance(result, np.ndarray) or result.shape != left.shape:
            raise RuntimeError("libsgm_invalid_result")
        return result

    def close(self):
        self.connection.close()
        self.process.join(0.2)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(0.5)
        if self.process.is_alive():
            self.process.kill()
            self.process.join()
        self.process.close()


class StereoBackend:
    """One matcher per serialized pipeline, with a cooldown after a GPU failure."""

    def __init__(self, settings):
        self.settings = settings
        self.native = None
        self.retry_after = 0.0
        self.failure = None

    def close(self):
        if self.native is not None:
            self.native.close()
            self.native = None

    def status(self):
        return {
            "requested": self.settings.backend,
            "library_configured": bool(self.settings.library),
            "cuda_disparities": self.settings.disparities or "auto",
            "cuda_paths": self.settings.paths,
            "cuda_p1": self.settings.p1,
            "cuda_p2": self.settings.p2,
            "cuda_uniqueness": self.settings.uniqueness,
            "cuda_lr_diff": self.settings.lr_diff,
            "cuda_timeout_seconds": self.settings.timeout_seconds,
            "fallback_reason": self.failure,
        }

    def try_cuda(self, left, right):
        if self.settings.backend == "cpu":
            return None
        if not self.settings.library:
            self.failure = "libsgm_not_configured"
            return None
        if monotonic() < self.retry_after:
            return None
        try:
            if self.native is None:
                self.native = CudaWorker(self.settings)
            result = self.native.compute(left, right, self.settings)
            self.failure = None
            return result
        except (EOFError, OSError, AttributeError, RuntimeError):
            self.close()
            self.failure = "libsgm_unavailable"
            self.retry_after = monotonic() + 30
            return None


if __name__ == "__vision_libsgm_worker__":
    _worker(
        globals()["_worker_connection"], StereoSettings(**globals()["_worker_settings"])
    )
