# Local inference benchmark

On this workstation the combined SegFormer and Depth Anything profile processed **20.61 frames/s on CUDA and 1.89 frames/s on CPU** for one synthetic PTZ stream after warmup. For an interactive preview, keep rendering independent from inference and sample the newest frame. Use 1 Hz as an initial experiment for `scene` on this CPU. Measure end-to-end delay on the intended hardware before choosing a production frequency.

## Reproduce

Run from the module root in the active Venom Python environment on Linux or WSL. The second command needs both local [model snapshots](models.md).

```sh
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python -m scripts.benchmark --profile demo --sources 1 4 8 --frames 30
python -m scripts.benchmark --profile scene --sources 1 --frames 20
```

The runner accepts any available `--profile`, counts between 1 and 8 in `--sources`, positive `--frames` per source and nonnegative `--warmup` per source. A default warmup of one frame per source excludes initial model loading. Set `--warmup 0` in a fresh process for a cold run.

Repeat the same command with `--object-memory` to measure the cost of retaining
object state on a detection profile. Compare `p50_ms` and `p95_ms` for the whole
pipeline and `inference_p50_ms` and `inference_p95_ms` for the engine alone.

## Results

Intel Core i5-14400F, Ubuntu-Venom under WSL, OpenCV set to two threads. The engine used CPU only. These are the initial CPU baselines.

| Profile | Sources | Frames | Total FPS | FPS/source | p50 ms | p95 ms | CPU % | Peak RSS MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| demo | 1 | 30 | 136.98 | 136.98 | 7.137 | 8.091 | 153.2 | 75.4 |
| demo | 4 | 120 | 74.37 | 18.59 | 10.710 | 27.050 | 132.4 | 79.5 |
| demo | 8 | 240 | 89.56 | 11.19 | 8.097 | 25.732 | 137.6 | 80.7 |
| scene | 1 | 20 | 1.88 | 1.88 | 530.803 | 549.106 | 205.2 | 1388.3 |

The runner sends synthetic 480 × 270 packets to one pipeline, cycling through the first N source types in registry order. The first four represent PTZ, fixed RGB, RGB-D with IR, and stereo. Eight also cover the robot, IP and recording profiles. Each source generates its own combination of channels. These workloads differ, so aggregate throughput can rise when adding simpler inputs.

Timers include packet construction, scene generation, inference, depth resolution, tracking and preview encoding. Packet timestamps advance by 100 ms for motion analysis. The runner does not sleep between frames. Throughput derives from actual elapsed time. Latencies cover individual pipeline calls with packet construction and exclude queueing, camera capture, transport and browser rendering.

CPU time includes all process threads, with 100% equivalent to one core. Peak RSS is the process high-water mark including warmup and any preceding source counts in that invocation. These short runs establish a local baseline. They do not measure behavior under sustained live traffic.

## CUDA comparison

WSL, NVIDIA GeForce RTX 3060, PyTorch 2.15.0+cu132. Use a fresh shell with the GPU visible. The same models process each synthetic frame in both runs. Two warmup frames per source precede each measurement.

```sh
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python -m scripts.benchmark --device cpu --profile scene --sources 1 --frames 20 --warmup 2
python -m scripts.benchmark --device cuda --profile scene --sources 1 4 8 --frames 20 --warmup 2
```

| Device | Sources | Frames | Total FPS | FPS/source | p50 ms | p95 ms | Peak allocated CUDA MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU FP32 | 1 | 20 | 1.89 | 1.89 | 519.02 | 582.54 | — |
| CUDA mixed FP16 | 1 | 20 | 20.61 | 20.61 | 46.51 | 63.14 | 285.3 |
| CUDA mixed FP16 | 4 | 80 | 20.47 | 5.12 | 47.65 | 62.03 | 285.3 |
| CUDA mixed FP16 | 8 | 160 | 20.36 | 2.55 | 47.97 | 62.79 | 285.3 |

The one-source run was about 10.9× faster on CUDA. Every prediction returns CPU arrays before the timer stops. Peak allocation is the PyTorch CUDA tensor allocator high-water mark, excluding driver memory. Check `device` and `fallback` in each row before interpreting a CUDA request as GPU execution. These short throughput runs do not establish numerical equivalence, model accuracy or sustainable camera rates.
