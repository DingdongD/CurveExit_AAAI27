# CurveExit

## Ownership And Principle

Hilbert/HSFC and Morton baselines plus curve-to-bit fusion are grouped together because they share curve encoding and the native bucket engine. Curve sorting forms contiguous regions; conservative region bounds skip updates. Fusion also uses integer bit-level bounds.

Actual implementation files: `encoding.py`, `fps_hilbert.py`, `fps_cpp.py`, `fps_cuda.py`, `fps_bitexit_curve.py`.
Historical `src` modules are compatibility aliases, not duplicate implementations.

## Encoding Conventions

Curve depth ranges from 1 to 10, separate from the 20-bit distance grid.
See [Appendix A2](../../paper/appendix.pdf) for the algorithms and worked example.

| Order | FPS entry points |
| --- | --- |
| Hilbert (default) | `hilbert_py`, `hilbert_cpp`, `hilbert_cuda`, native Hilbert fusion |
| Hilbert reference (Python CPU only) | `hilbert_rcs_py` |
| Morton | `morton_py`, `morton_cpp`, `morton_cuda`, native Morton fusion |

## CPU Run

Run from the repository root with Python 3.10 or 3.11 on Linux:

```bash
python -m pip install -r requirements-cpu.txt
python scripts/bootstrap.py --cpu-only
python -m methods --method hilbert_py --n 512 --k 64
python -m methods --method hilbert_rcs_py --n 512 --k 64
python -m methods --method morton_py --n 512 --k 64
python -m methods --method hilbert_py --n 512 --k 64 --options '{"bucket_size": 64, "bits": 10}'
```

The CLI emits selected indices, seed, device, parameters and one-call
diagnostic latency as JSON. That latency is not a benchmark.
For your own finite float32 `(N,3)` point cloud:

```bash
python -m methods --method hilbert_py --input points.npy --k 64
```

Only the sampling operator is run; no dataset download, pretrained weights
or full-network training/evaluation is implied.

## Native Curve And Fusion Runs

After the CPU build above:

```bash
python -m methods --method hilbert_cpp --n 4096 --k 512 --options '{"bits":10,"bucket_size":64}'
python -m methods --method morton_cpp --n 4096 --k 512 --options '{"bits":10,"bucket_size":64}'
python -m methods --method bitexit_v2_hilbert_cpp --n 4096 --k 512 --options '{"curve_bits":10,"bucket_size":64,"bitexit_bits":20}'
python -m methods --method bitexit_v2_morton_cpp --n 4096 --k 512 --options '{"curve_bits":10,"bucket_size":64,"bitexit_bits":20}'
```

`bits` sets the spatial curve resolution for the floating operators.
Fusion separates `curve_bits` from integer coordinate `bitexit_bits`.
`bucket_size` controls contiguous curve-ordered region size. These are
not interchangeable numerical settings. Use the benchmark harness for
timing repeats and fidelity rather than comparing single-call CLI times.

## Backends And Dependencies

Build the shared CPU engine for `hilbert_cpp`, `morton_cpp`, `bitexit_v2_hilbert_cpp` and `bitexit_v2_morton_cpp`. Build the shared CUDA engine for corresponding CUDA methods. Quantized fusion is faithful to its encoded domain, not universally equal to floating-point Vanilla.

CUDA invocation after installing the documented matching PyTorch wheel
and toolkit, building required project kernels, and resolving any external
extension named above:

```bash
python -m methods --method bitexit_v2_hilbert_cuda --device cuda --n 512 --k 64
```

This command is not a claim that every optional backend is installed.

## Configuration And Validation

`--n`: synthetic input size; `--k`: selected count; `--seed`: default 42.
`--start-idx` is allowed only for IDs whose contract supports it.
`--options` is a JSON object of method-specific keyword arguments.
List exact IDs, quality contracts and requirements with:

```bash
python -m methods list
python -m pytest -q tests/test_method_layout.py tests/test_method_sequences.py
OMP_NUM_THREADS=1 python -m pytest -q tests/test_curve_encoders.py
```

The shared curve/bit/QuickFPS/FlashFPS CPU engine is maintained in
`csrc/fps_curve.cpp` at the repository root; the shared CUDA engine is
`csrc/fps_curve_cuda.cu`. These kernels are not copied per method.

See [environment and timing boundaries](../../docs/REPRODUCIBILITY.md)
and [third-party licensing/status](../../THIRD_PARTY.md).
