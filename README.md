# CurveExit and FPSBench

**Hilbert-guided curve-to-bit pruning for fast and faithful farthest point sampling.**

[Online 3D sampling lab](https://DingdongD.github.io/CurveExit_AAAI27/demo/) ·
[Experimental highlights](paper/README.md) ·
[Supplementary appendix](paper/appendix.pdf) ·
[Reproducibility guide](docs/REPRODUCIBILITY.md)

FPSBench provides a shared Python interface for FPS operators, CPU/CUDA
CurveExit kernels, deterministic sampling/fidelity checks, and a reproducible
operator benchmark. The online lab animates real CPU sampling sequences
and compares the distance work removed by region and bit-level exits.

The demo uses the current encoders; the [appendix figures](paper/README.md) report the original
experiments. See [Appendix A2](paper/appendix.pdf) for the encoding details.

## Quick Start: CPU

Linux, Python 3.10 or 3.11, and a C++17 compiler are the supported initial
build targets. A GPU is not required.

```bash
git clone https://github.com/DingdongD/CurveExit_AAAI27.git
cd CurveExit_AAAI27
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-cpu.txt
python scripts/bootstrap.py --cpu-only
python -m pytest -q
python bench/benchmark.py --n 512 --m 64 --output results/cpu.json
```

```python
import numpy as np
from src import fps_batch

points = np.random.default_rng(42).random((1024, 3), dtype=np.float32)
indices = fps_batch(points, 256, method="bitexit_v2_hilbert_cpp",
                    start_idx=0, curve_bits=10, bucket_size=64,
                    bitexit_bits=20)
sampled_points = points[indices.numpy()]
```

Input: `(N,3)` or `(B,N,3)`, NumPy or PyTorch. Output: corresponding int64
indices. Start from finite points and `1 <= M <= N`. CUDA method IDs
require a CUDA tensor; no hidden host/device fallback is used for the
core strict paths.

## Core Methods

| Method | CPU ID | CUDA ID |
| --- | --- | --- |
| Vanilla reference | `vanilla` | external baseline, not bundled |
| HSFC-FPS | `hilbert_cpp` | `hilbert_cuda` |
| Morton-FPS | `morton_cpp` | `morton_cuda` |
| BitExit-FPS | `bitexit_v2_FPS_cpu` | `bitexit_v2_FPS_cuda` |
| CurveExit (HSFC + BitExit) | `bitexit_v2_hilbert_cpp` | `bitexit_v2_hilbert_cuda` |
| Morton + BitExit | `bitexit_v2_morton_cpp` | `bitexit_v2_morton_cuda` |

HSFC/Morton organize contiguous curve-ordered regions for conservative
region skipping. BitExit adds conservative integer lower bounds to avoid
full-distance evaluation among visited candidates. Quantized operators
preserve their encoded-domain semantics; this is not a blanket guarantee
of identical floating-point vanilla indices. See the appendix and
[method/metric definitions](docs/REPRODUCIBILITY.md#api-and-method-semantics).

## Method-Owned Code And Run Guides

Implementations live under `methods/`, not in a flat adapter directory.
Each family owns its Python source, a run guide and optional dependency
notes. `src/` retains compatible legacy imports and the common dispatcher.

| Family | Implementation and guide |
| --- | --- |
| QuickFPS | [methods/QuickFPS](methods/QuickFPS/README.md) |
| FractalCloud | [methods/FractalCloud](methods/FractalCloud/README.md) |
| FlashFPS | [methods/FlashFPS](methods/FlashFPS/README.md) |
| Hilbert / Morton / CurveExit fusion | [methods/CurveExit](methods/CurveExit/README.md) |
| BitExit | [methods/BitExit](methods/BitExit/README.md) |
| Vanilla and quantized reference | [methods/Vanilla](methods/Vanilla/README.md) |
| NS-FPS | [methods/NSFPS](methods/NSFPS/README.md) |
| PNNPU | [methods/PNNPU](methods/PNNPU/README.md) |
| Octree | [methods/Octree](methods/Octree/README.md) |
| BitNN | [methods/BitNN](methods/BitNN/README.md) |
| Random | [methods/Random](methods/Random/README.md) |

See the [method catalog](methods/README.md) for exact method IDs and
implementation boundaries. The shared curve CPU/CUDA native engine remains
in `csrc/`; FractalCloud's partition sources live with that method.

```bash
python -m methods list
python -m methods --method quickfps_cpu --n 512 --k 64
python -m methods --method fractal_cpu --n 512 --k 64
python -m methods --method flashfps_cpu --n 512 --k 64
```

These are operator smoke runs, not pretrained full-network pipelines.
Optional official kernels are not relabeled as our research implementations.

## CUDA

Install a matching PyTorch CUDA wheel and CUDA toolkit (`nvcc`), then:

```bash
python -m pip install -r requirements-dev.txt
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118
TORCH_CUDA_ARCH_LIST="8.0" MAX_JOBS=2 python scripts/bootstrap.py
python -m pytest -q tests/test_gpu.py
python bench/benchmark.py --device cuda --n 512 --m 64
```

`8.0` targets A100; select the actual architecture of your hardware.
The default portable CPU build does not force AVX2 or `-march=native`.

## Reproducibility and Scope

- Pinned direct dependencies, a CPU Dockerfile, a CPU CI template, optional GPU tests,
  explicit seeds/settings, raw timing repeats, and input hashes are included.
- The operator harness includes preprocessing in timing and reports the
  boundary. It does not claim to reproduce every full-network paper result.
- Raw datasets, model weights, private experiment logs, profiling dumps,
  binaries, user paths and credentials are excluded.
- Some external baseline kernels are withheld pending exact license
  verification. They are documented, not silently replaced:
  [third-party status](THIRD_PARTY.md).

## 3D Sampling Lab

The static demo compares six methods on three deterministic synthetic
clouds. Candidates mode shows retained bucket bounds, bit exits and
full distance evaluations for each centroid. Three.js scenes support synchronized orbit/pan/zoom,
automatic rotation, axis camera presets, centroid paths, paired playback and step/scrub,
nearest-distance coloring and comparison export. Native prefix counters
are generated offline; **animation speed is not algorithm latency**.

```bash
python scripts/export_demo_traces.py
node --test docs/demo/tests/core.test.mjs
python -m http.server 8000 --directory docs
```

Open `http://localhost:8000/demo/`. No third-party scripts, remote APIs,
dataset uploads or analytics are used. See [trace provenance](docs/demo/README.md).

## Layout

```text
methods/             Method-owned implementations and individual run guides
src/                 Shared dispatch and backwards-compatible imports
csrc/                Native CPU/CUDA operator source
bench/               Seeded latency and fidelity harness
scripts/             Builds, trace export, privacy/release checks
tests/               CPU contracts, quantized semantics, optional GPU tests
docs/demo/           Three.js 3D lab, local assets and native traces
paper/               Supplementary PDF, selected results and visualizations
```

## License and Contribution

Original software is [MIT licensed](LICENSE). Paper assets and external
packages retain their own terms and are not relicensed.
Please read [CONTRIBUTING.md](CONTRIBUTING.md) and
[SECURITY.md](SECURITY.md) before submitting artifacts or results.

Project accounts and commit metadata on this public repository are visible
to GitHub visitors; anonymized file contents do not make account ownership
anonymous.
