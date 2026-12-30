# Reproducibility Guide

## Scope and Version Boundary

This release uses the paper-era anonymous core-source snapshot, not the
later embedded-hardware experiments. It preserves native module names and
the `src.fps_batch` interface. Changes for release are portable packaging,
input validation, a seeded benchmark, method-family organization, tests,
documentation, and a 3D demo.
Compiler flags no longer force AVX2/native architecture on all machines.
The native code now corrects Morton expansion and Skilling transforms,
and preserves selected-point exclusion in CUDA CurveExit v2 at zero
remaining radius, including partially filled buckets. Rebuild the extensions
before testing. No precompiled objects or private Git history are distributed.

Do not use older native builds as a reference for current ordering or pruning counts.
The current CPU/CUDA helpers and Python implementation are checked on
identical integer coordinates, not assumed to quantize every float input
identically. The alternate R/C/S rule is a Python reference only.

The bundled benchmark is an operator smoke/measurement harness, **not a
claim that all paper experiments have been reproduced**. Full downstream
network training/evaluation, model weights, private experiment paths,
dataset copies, and historical profiler infrastructure are not included.
The appendix preserves the reported research results and their protocol.

## Method Layout And Entry Points

The [method catalog](../methods/README.md) maps method IDs to owned
implementation directories and requirements. QuickFPS, FractalCloud and
FlashFPS each have a dedicated package and run guide. The shared native
curve engine remains in `csrc/`; no native kernels were rewritten for this
reorganization. `src.fps_batch` and historical `src.fps_*` imports remain
compatible. Per-family examples use the common `python -m methods`
entry point so seeds, input validation and device selection are consistent.

The 3D browser lab uses offline native traces, not browser-side native
kernels. Three.js and OrbitControls are local, versioned assets. Reproduce
the UI regression with `python scripts/check_3d_browser.py --url URL`
after installing `requirements-browser.txt` and Playwright Chromium.
The tests cover WebGL pixel output, camera synchronization, orbit/pan/zoom,
automatic rotation, playback and narrow mobile viewports.

## CPU Environment

Reference configuration: Python 3.11, PyTorch 2.7.1, NumPy 2.2.6,
pybind11 3.0.4, C++17 and OpenMP on Linux. Requirements pin direct
dependencies; transitive dependency resolution and container base tags are
not cryptographic environment locks. Record `pip freeze`, compiler version,
OS/container digest, and CPU model for an archival run.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-cpu.txt
python scripts/bootstrap.py --cpu-only
OMP_NUM_THREADS=1 python -m pytest -q
OMP_NUM_THREADS=1 python bench/benchmark.py --n 512 --m 64 --output results/cpu.json
```

Do not run from another research checkout with an existing `src` package or
extension on `PYTHONPATH`. The project builds into this checkout and does
not search private machine locations. `FPSBENCH_NATIVE=1` enables optional
machine-specific tuning; record it and do not redistribute that binary as
a portable build.

The CPU Dockerfile contains the same build/test/benchmark flow:

```bash
docker build -t fpsbench:cpu .
docker run --rm -e OMP_NUM_THREADS=1 fpsbench:cpu
```

## CUDA Environment

CUDA is optional. Install PyTorch with its matching CUDA wheel and a local
CUDA toolkit with `nvcc`. The locally checked configuration is PyTorch
2.7.1+cu118, CUDA toolkit 11.8, and A100 (SM80). The CI template's CPU runners do
not validate GPU performance.

```bash
python -m pip install -r requirements-dev.txt
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118
TORCH_CUDA_ARCH_LIST="8.0" MAX_JOBS=2 python scripts/bootstrap.py
python -m pytest -q tests/test_gpu.py
python bench/benchmark.py --device cuda --n 512 --m 64 --output results/cuda.json
```

Set `TORCH_CUDA_ARCH_LIST` to the actual device, not always `8.0`. The build
does not silently install a toolkit or fetch baseline source code.

## API and Method Semantics

| Family | CPU method | CUDA method | Coordinate domain |
| --- | --- | --- | --- |
| Vanilla reference | `vanilla` | optional external `vanilla_cuda` | floating point |
| HSFC-FPS | `hilbert_cpp` | `hilbert_cuda` | floating point, curve-ordered traversal |
| R/C/S reference | `hilbert_rcs_py` | not implemented | floating point, alternate traversal |
| Morton-FPS | `morton_cpp` | `morton_cuda` | floating point, curve-ordered traversal |
| BitExit-FPS | `bitexit_v2_FPS_cpu` | `bitexit_v2_FPS_cuda` | integer quantized grid |
| CurveExit | `bitexit_v2_hilbert_cpp` | `bitexit_v2_hilbert_cuda` | integer quantized grid |
| Morton + BitExit | `bitexit_v2_morton_cpp` | `bitexit_v2_morton_cuda` | integer quantized grid |
| Random baseline | `random` | not benchmarked here | index selection |

All examples use start index 0. Quantized operators use shared isotropic
scaling with `bitexit_bits=20`; their quantized reference is
`vanilla_quant_cpu` with **`quant_bits=20`**, not that method's 8-bit default.
`bits=10`/`curve_bits=10` describe curve depth and are separate parameters.
Same-domain conservative pruning is distinct from agreement with the
floating-point vanilla trajectory. Ties, quantization and floating-point
rounding can change point identities or ordering; never infer universal
bitwise equivalence from a high overlap on one dataset.

Python `hilbert_py` and `morton_py` are readable reference paths, not the
native performance implementation. Optional algorithm adapters retain their
historical names but are not all buildable in this source-only core release.
See [third-party status](../THIRD_PARTY.md). An unavailable backend is an
error, not a substituted benchmark result.

## Measurement Protocol

The harness creates one float32 `(N,3)` input with NumPy `default_rng(seed)`
and shares it across methods. It records its SHA-256, all measured times,
median latency, warmup/repeat count, settings, runtime versions, thread
count, and GPU name when applicable. Default synthetic settings are N=512,
M=64, seed=42, one warmup, three repeats; these are deliberately small
smoke settings, not the paper's large-scene workload.

Timing surrounds the public API including sorting, metadata construction,
allocation and public input validation. CUDA is synchronized before and
after every timed invocation. Host-to-device transfer and fidelity analysis
are outside the timed region. The new finite-input validation can add a
device synchronization and must not be compared directly with historical
kernel-only timings. No automatic speedup claim is made against the Python
vanilla reference. Measure apples-to-apples implementations and boundaries.

Fidelity reports set overlap, set IoU, position-wise sequence match, and
3D covering radius in the original coordinate domain. These are not a
substitute for the paper's full RankDev/downstream evaluation.

For private/local real scenes, provide a finite `(N,3)` NumPy array:

```bash
python bench/benchmark.py --input data/scene.npy --n 65536 --m 4096 \
  --warmup 2 --repeats 20 --output results/scene.json
```

Acquire ModelNet40, ScanObjectNN, ShapeNetPart, S3DIS, and ScanNet through
their official providers under their terms. Neither data nor checkpoints
are redistributed. The benchmark does not upload inputs and the JSON omits
the input filename, home directory, username, hostname, and environment
variables. Store result provenance privately if those identifiers are needed.

## Demo and Appendix

`python scripts/export_demo_traces.py` recreates all static demo sequences,
per-point update masks and native work counters from this checkout. Each
instrumented prefix is checked against the public API. There are no measured timings in these
static traces. See [demo provenance](demo/README.md).

See the [experimental highlights](../paper/README.md) and [full appendix](../paper/appendix.pdf).
Appendix A2 documents the corrected encoders. Historical paper tables,
figures and speedups have not been remeasured with these corrections.
