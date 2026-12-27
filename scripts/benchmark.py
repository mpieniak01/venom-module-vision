"""Measure the CPU/CUDA pipeline on synthetic packets only. Run as python -m scripts.benchmark."""

import argparse
import json
import resource
import sys
import time

import cv2
import numpy as np

from venom_module_vision.inference import Engine
from venom_module_vision.pipeline import Pipeline
from venom_module_vision.sources import SOURCES, Packet


def benchmark(
    count: int,
    frames: int,
    profile: str = "demo",
    warmup: int = 1,
    device: str | None = None,
    object_memory: bool = False,
) -> dict:
    """Serialize round-robin packets, without sleeping or acquiring any devices."""
    if not 1 <= count <= len(SOURCES) or frames < 1 or warmup < 0:
        raise ValueError("Invalid source count or frame count")
    pipe = Pipeline(device=device, object_memory=object_memory)
    source_ids = list(SOURCES)[:count]

    def process(i: int, source_id: str) -> float:
        packet = Packet(
            source_id=source_id,
            session_id="bench",
            sequence=i + 1,
            captured_ms=i * 100,
            profile=profile,
        )
        return pipe.analyze(packet)["diagnostics"]["inference_ms"]

    for i in range(warmup):
        for source_id in source_ids:
            process(i, source_id)
    if pipe.engine.device == "cuda":
        import torch

        torch.cuda.reset_peak_memory_stats()
    samples = []
    inference = []
    cpu_start = time.process_time()
    start = time.perf_counter()
    for i in range(warmup, warmup + frames):
        for source_id in source_ids:
            tick = time.perf_counter()
            inference.append(process(i, source_id))
            samples.append(1000 * (time.perf_counter() - tick))
    elapsed = time.perf_counter() - start
    cpu_seconds = time.process_time() - cpu_start
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    p50, p95 = np.percentile(samples, (50, 95))
    inference_p50, inference_p95 = np.percentile(inference, (50, 95))
    gpu = {}
    if pipe.engine.device == "cuda":
        import torch

        gpu = {
            "gpu_name": torch.cuda.get_device_name(),
            "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 1024**2, 1),
        }
    return {
        **pipe.engine.diagnostics(),
        **gpu,
        "profile": profile,
        "object_memory": object_memory,
        "inference_p50_ms": round(float(inference_p50), 3),
        "inference_p95_ms": round(float(inference_p95), 3),
        "sources": count,
        "frames": len(samples),
        "warmup_per_source": warmup,
        "elapsed_s": round(elapsed, 4),
        "fps": round(len(samples) / elapsed, 2),
        "fps_per_source": round(frames / elapsed, 2),
        "p50_ms": round(float(p50), 3),
        "p95_ms": round(float(p95), 3),
        "cpu_percent": round(100 * cpu_seconds / elapsed, 1),
        "process_peak_rss_mib": round(
            peak_rss / (1024**2 if sys.platform == "darwin" else 1024), 1
        ),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sources",
        type=int,
        nargs="+",
        choices=range(1, len(SOURCES) + 1),
        default=[1, 4, 8],
    )
    parser.add_argument(
        "--frames", type=int, default=30, help="measured frames per source"
    )
    parser.add_argument(
        "--warmup", type=int, default=1, help="excluded frames per source"
    )
    profiles = [entry["id"] for entry in Engine().catalog() if entry["available"]]
    parser.add_argument("--profile", default="demo", choices=profiles)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--object-memory", action="store_true")
    args = parser.parse_args(argv)
    if args.frames < 1 or args.warmup < 0:
        parser.error("Use --frames >= 1 and --warmup >= 0")
    cv2.setNumThreads(2)
    results = [
        benchmark(
            count,
            args.frames,
            args.profile,
            args.warmup,
            args.device,
            args.object_memory,
        )
        for count in args.sources
    ]
    print(
        json.dumps(
            {
                "input": "synthetic",
                "device": results[0]["device"]
                if len({r["device"] for r in results}) == 1
                else "mixed",
                "results": results,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
