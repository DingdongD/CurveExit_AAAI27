# NSFPS

## Ownership And Principle

Independent Python NS-FPS-style Morton-block reference with multilevel maximum caches. It is not the official external native extension.

Actual implementation files: `fps_nsfps.py`.
Historical `src` modules are compatibility aliases, not duplicate implementations.

## CPU Run

Run from the repository root with Python 3.10 or 3.11 on Linux:

```bash
python -m pip install -r requirements-cpu.txt
python scripts/bootstrap.py --cpu-only
python -m methods --method nsfps_python --n 512 --k 64
python -m methods --method nsfps_python --n 512 --k 64 --options '{"x_blocks": 8, "y_blocks": 8, "z_blocks": 8}'
```

The CLI emits selected indices, seed, device, parameters and one-call
diagnostic latency as JSON. That latency is not a benchmark.
For your own finite float32 `(N,3)` point cloud:

```bash
python -m methods --method nsfps_python --input points.npy --k 64
```

Only the sampling operator is run; no dataset download, pretrained weights
or full-network training/evaluation is implied.

## Backends And Dependencies

`nsfps_cpu`, `nsfps_cpu_uniform` and `nsfps_cpu_lidar` require separately licensed `vd4fps_nsfps_cpp`, which is not shipped. `nsfps_python` is deliberately a distinct reference ID, never a silent substitute. Degenerate inputs may return fewer than K unique points; the runner reports this rather than padding.

No CUDA entry point is advertised for this family in the release.

The historical unified dispatcher has explicit Vanilla fallback guards for
degenerate/near-planar clouds and native `vector::reserve` errors. Such
guarded calls must not be reported as official NS-FPS native performance.
The CLI's `nsfps_python` ID calls the Python reference directly.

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
