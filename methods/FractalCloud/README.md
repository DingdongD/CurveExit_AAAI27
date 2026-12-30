# FractalCloud

## Ownership And Principle

Recursive spatial partitioning and grouped FPS leaf sampling. This is the packaged research adapter/implementation, not a full FractalCloud network training pipeline. Partition thresholds affect accuracy and work.

Actual implementation files: `fps_fractal.py`, `_fractalcloud.py`, `csrc/`.
Historical `src` modules are compatibility aliases, not duplicate implementations.

## CPU Run

Run from the repository root with Python 3.10 or 3.11 on Linux:

```bash
python -m pip install -r requirements-cpu.txt
python scripts/bootstrap.py --cpu-only
python -m methods --method fractal_cpu --n 512 --k 64
python -m methods --method fractal_cpu --n 512 --k 64 --options '{"fps_th": 64}'
```

The CLI emits selected indices, seed, device, parameters and one-call
diagnostic latency as JSON. That latency is not a benchmark.
For your own finite float32 `(N,3)` point cloud:

```bash
python -m methods --method fractal_cpu --input points.npy --k 64
```

Only the sampling operator is run; no dataset download, pretrained weights
or full-network training/evaluation is implied.

## Backends And Dependencies

CPU runs with Python partition fallback. Optional partition native sources belong to `csrc/` in this directory, but core setup does not build those modules. CUDA needs the project CUDA leaf kernel or a separately licensed PointNet2 extension.

CUDA invocation after installing the documented matching PyTorch wheel
and toolkit, building required project kernels, and resolving any external
extension named above:

```bash
python -m methods --method fractal_cuda --device cuda --n 512 --k 64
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
```

The shared curve/bit/QuickFPS/FlashFPS CPU engine is maintained in
`csrc/fps_curve.cpp` at the repository root; the shared CUDA engine is
`csrc/fps_curve_cuda.cu`. These kernels are not copied per method.

See [environment and timing boundaries](../../docs/REPRODUCIBILITY.md)
and [third-party licensing/status](../../THIRD_PARTY.md).
