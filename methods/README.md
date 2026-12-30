# Method Catalog

Each family owns its actual Python implementation, backend loader, and run
guide. The legacy `src` modules alias these implementations so existing
API imports still work. The common `src.fps_batch` dispatcher preserves
method IDs and device contracts.

| Family | CPU smoke method | Run guide |
| --- | --- | --- |
| QuickFPS | `quickfps_cpu` | [QuickFPS](QuickFPS/README.md) |
| FractalCloud | `fractal_cpu` | [FractalCloud](FractalCloud/README.md) |
| FlashFPS | `flashfps_cpu` | [FlashFPS](FlashFPS/README.md) |
| CurveExit | `hilbert_py` | [CurveExit](CurveExit/README.md) |
| BitExit | `bitexit_v2_FPS_cpu` | [BitExit](BitExit/README.md) |
| Vanilla | `vanilla` | [Vanilla](Vanilla/README.md) |
| Random | `random` | [Random](Random/README.md) |
| NSFPS | `nsfps_python` | [NSFPS](NSFPS/README.md) |
| PNNPU | `pnnpu_hfps_cpu` | [PNNPU](PNNPU/README.md) |
| Octree | `octree_cpu` | [Octree](Octree/README.md) |
| BitNN | `bitnn_FPS_cpu` | [BitNN](BitNN/README.md) |

```bash
python -m pip install -r requirements-cpu.txt
python scripts/bootstrap.py --cpu-only
python -m methods list
python -m methods --method quickfps_cpu --n 512 --k 64
python -m methods --method fractal_cpu --n 512 --k 64
python -m methods --method flashfps_cpu --n 512 --k 64
```

The JSON catalog lists contracts and requirements, **not detected runtime
availability**. Missing official extensions on the normal native path are
reported as errors. The historical NS-FPS dispatcher retains Vanilla guards
for degenerate clouds/native reserve errors; see its guide before benchmarking. Native official QuickFPS CUDA, NS-FPS and
PointNet2 sources remain withheld pending exact redistribution licenses.

Hilbert-FPS, Morton-FPS and their BitExit fusion variants share the
[CurveExit family](CurveExit/README.md). This is intentional ownership of
the common curve encoding/bucket engine, not a claim these are identical
algorithms. Shared project-native kernels remain in the root `csrc/` to
avoid duplicating templates and changing kernel semantics. FractalCloud's
method-specific partition sources live in `FractalCloud/csrc/`.

All examples are operator runs, not full-network benchmark reproduction.
See [reproducibility](../docs/REPRODUCIBILITY.md) for measurement boundaries.
