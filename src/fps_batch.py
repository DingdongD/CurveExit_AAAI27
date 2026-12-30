from __future__ import annotations
import os
import sys
import time
import numpy as np
import torch
from dataclasses import dataclass
from typing import Union
from ._pointnet2_batch import get_pointnet2_batch_cuda

def _try_import(module: str):
    try:
        return __import__(module)
    except ImportError:
        return None
_fpsample = _try_import('fpsample')
_vd4fps_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _vd4fps_root not in sys.path:
    sys.path.insert(0, _vd4fps_root)
from .fps_vanilla import fps_vanilla
from .fps_hilbert import HilbertBucketFPS
from .fps_random import fps_random_np
from .fps_quickfps import quickfps
from ._quickfps_cuda_strict import get_quickfps_cuda_strict
from .fps_flashfps import flashfps, flashfps_batch
from .fps_fractal import fractalfps, fractalfps_batch
from .fps_nsfps import nsfps
from .fps_quantized import fps_vanilla_quantized, fps_vanilla_quantized_cuda
from .fps_bitexit import bitexit_FPS_cpu, bitexit_FPS_cuda, bitexit_FPS_cuda_batch, bitexit_v2_FPS_cpu, bitexit_v2_FPS_cuda
from .fps_bitexit_curve import bitexit_curve_FPS_cpp, bitexit_curve_FPS_cuda, bitexit_v2_curve_FPS_cpp, bitexit_v2_curve_FPS_cuda
from .fps_bitnn import bitnn_FPS_cpu, bitnn_FPS_cuda, bitnn_FPS_cuda_batch
from .fps_octree import fps_octree, fps_octree_cpp
from .fps_pnnpu import pnnpu_hfps_cpu, pnnpu_hfps_cuda
try:
    from .fps_cpp import bucket_fps_cpp
    _CPP_AVAILABLE = True
except Exception:
    _CPP_AVAILABLE = False
try:
    from .fps_cuda import bucket_fps_cuda, bucket_fps_cuda_batch, bucket_fps_cuda_tensor, bucket_fps_cuda_hybrid, bucket_fps_cuda_persistent, octree_fps_cuda
    _CUDA_EXT_AVAILABLE = True
except Exception:
    _CUDA_EXT_AVAILABLE = False
_pn2_cuda = None

def _get_pn2_cuda():
    global _pn2_cuda
    if _pn2_cuda is None:
        try:
            _pn2_cuda = get_pointnet2_batch_cuda()
        except Exception:
            pass
    return _pn2_cuda

def _run_random(pc: np.ndarray, k: int, **kw) -> np.ndarray:
    return fps_random_np(pc, k, seed=kw.get('seed', 0))

def _random_cuda_batch(pts: torch.Tensor, n_samples: int, *, seed: int | None=42) -> torch.Tensor:
    if not pts.is_cuda:
        pts = pts.cuda()
    B, N, _ = pts.shape
    if seed is None or int(seed) == 0:
        scores = torch.rand((B, N), device=pts.device)
    else:
        generator = torch.Generator(device=pts.device)
        generator.manual_seed(int(seed))
        scores = torch.rand((B, N), device=pts.device, generator=generator)
    return torch.topk(scores, int(n_samples), dim=1, largest=False, sorted=False).indices.long()

def _run_vanilla(pc: np.ndarray, k: int, **kw) -> np.ndarray:
    pts = torch.from_numpy(pc)
    return fps_vanilla(pts, k, start_idx=kw.get('start_idx', 0)).numpy()

def _run_vanilla_cpu(pc: np.ndarray, k: int, **kw) -> np.ndarray:
    if _fpsample is None:
        raise ImportError('fpsample not installed')
    return _fpsample.fps_sampling(pc, k, start_idx=kw.get('start_idx', 0))

def _run_quickfps_cpu(pc: np.ndarray, k: int, **kw) -> np.ndarray:
    return quickfps(pc, k, backend='cpu', variant=kw.get('variant', 'kdline'), split_rule=kw.get('split_rule', 'mean'), bucket_param=kw.get('height', kw.get('h', 6)), start_idx=kw.get('start_idx', 0))

def _run_quickfps_cpu_median(pc: np.ndarray, k: int, **kw) -> np.ndarray:
    return quickfps(pc, k, backend='cpu', variant=kw.get('variant', 'kdline'), split_rule='median', bucket_param=kw.get('height', kw.get('h', 6)), start_idx=kw.get('start_idx', 0))
_NSFPS_UNIFORM_GRID = (16, 16, 16)
_NSFPS_LIDAR_GRID = (128, 128, 2)

def _run_nsfps_exact_fallback(pc: np.ndarray, k: int) -> np.ndarray:
    if _fpsample is not None:
        return _run_vanilla_cpu(pc, k, start_idx=0)
    return _run_vanilla(pc, k, start_idx=0)

def _nsfps_is_degenerate_cloud(pc: np.ndarray, **kw) -> bool:
    min_extent = float(np.min(np.ptp(pc, axis=0)))
    threshold = float(kw.get('nsfps_min_extent', 1e-05))
    return min_extent <= threshold

def _nsfps_auto_grid(pc: np.ndarray, **kw) -> tuple[int, int, int]:
    extents = np.ptp(pc, axis=0).astype(np.float64, copy=False)
    safe_extents = np.maximum(extents, 1e-12)
    planar_ratio = float(max(safe_extents[0], safe_extents[1]) / safe_extents[2])
    threshold = float(kw.get('nsfps_auto_planar_ratio', 8.0))
    if planar_ratio >= threshold:
        return _NSFPS_LIDAR_GRID
    return _NSFPS_UNIFORM_GRID

def _resolve_nsfps_grid(pc: np.ndarray, preset: str, **kw) -> tuple[int, int, int]:
    x_blocks = kw.get('x_blocks', kw.get('nsfps_x_blocks'))
    y_blocks = kw.get('y_blocks', kw.get('nsfps_y_blocks'))
    z_blocks = kw.get('z_blocks', kw.get('nsfps_z_blocks'))
    if x_blocks is not None or y_blocks is not None or z_blocks is not None:
        return (int(_NSFPS_UNIFORM_GRID[0] if x_blocks is None else x_blocks), int(_NSFPS_UNIFORM_GRID[1] if y_blocks is None else y_blocks), int(_NSFPS_UNIFORM_GRID[2] if z_blocks is None else z_blocks))
    if preset == 'uniform':
        return _NSFPS_UNIFORM_GRID
    if preset == 'lidar':
        return _NSFPS_LIDAR_GRID
    if preset == 'auto':
        return _nsfps_auto_grid(pc, **kw)
    raise ValueError(f"Unknown nsfps preset '{preset}'")

def _run_nsfps_cpu_with_preset(pc: np.ndarray, k: int, *, preset: str, **kw) -> np.ndarray:
    if _nsfps_is_degenerate_cloud(pc, **kw):
        return _run_nsfps_exact_fallback(pc, k)
    x_blocks, y_blocks, z_blocks = _resolve_nsfps_grid(pc, preset, **kw)
    try:
        return nsfps(pc, k, x_blocks=x_blocks, y_blocks=y_blocks, z_blocks=z_blocks)
    except ValueError as exc:
        if 'vector::reserve' not in str(exc):
            raise
        return _run_nsfps_exact_fallback(pc, k)

def _run_nsfps_cpu(pc: np.ndarray, k: int, **kw) -> np.ndarray:
    return _run_nsfps_cpu_with_preset(pc, k, preset='auto', **kw)

def _run_nsfps_cpu_uniform(pc: np.ndarray, k: int, **kw) -> np.ndarray:
    return _run_nsfps_cpu_with_preset(pc, k, preset='uniform', **kw)

def _run_nsfps_cpu_lidar(pc: np.ndarray, k: int, **kw) -> np.ndarray:
    return _run_nsfps_cpu_with_preset(pc, k, preset='lidar', **kw)

def _run_quickfps_cuda(pc: np.ndarray, k: int, **kw) -> np.ndarray:
    return quickfps(pc, k, backend='cuda', bucket_param=kw.get('kd_high', 8), start_idx=kw.get('start_idx', 0))

def _quickfps_cuda_tensor_single(pts: torch.Tensor, n_samples: int, *, kd_high: int=8, start_idx: int=0) -> torch.Tensor:
    if not 1 <= int(kd_high) <= 10:
        raise ValueError('QuickFPS CUDA kd_high must be in [1, 10]')
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f'Expected points with shape (N, 3), got {tuple(pts.shape)}')
    if not pts.is_cuda:
        raise ValueError('_quickfps_cuda_tensor_single expects a CUDA tensor')
    n = int(pts.shape[0])
    if not 0 <= int(start_idx) < n:
        raise ValueError(f'start_idx must be in [0, {n}), got {start_idx}')
    mod = get_quickfps_cuda_strict()
    sampled_idx = torch.empty((int(n_samples),), dtype=torch.int32, device=pts.device)
    mod.quickfps_indices_wrapper(n, int(n_samples), int(kd_high), int(start_idx), pts.float().contiguous(), sampled_idx)
    return sampled_idx.to(dtype=torch.int64)

def _run_hilbert_py(pc: np.ndarray, k: int, **kw) -> np.ndarray:
    pts = torch.from_numpy(pc)
    sampler = HilbertBucketFPS(pts, bucket_size=kw.get('bucket_size', 64), curve='hilbert', bits=kw.get('bits', 10))
    return sampler.sample(k, start_idx=kw.get('start_idx', 0)).indices.numpy()

def _run_hilbert_rcs_py(pc: np.ndarray, k: int, **kw) -> np.ndarray:
    sampler = HilbertBucketFPS(torch.from_numpy(pc), bucket_size=kw.get('bucket_size', 64),
                               curve='hilbert_rcs', bits=kw.get('bits', 10))
    return sampler.sample(k, start_idx=kw.get('start_idx', 0)).indices.numpy()

def _run_morton_py(pc: np.ndarray, k: int, **kw) -> np.ndarray:
    pts = torch.from_numpy(pc)
    sampler = HilbertBucketFPS(pts, bucket_size=kw.get('bucket_size', 64), curve='morton', bits=kw.get('bits', 10))
    return sampler.sample(k, start_idx=kw.get('start_idx', 0)).indices.numpy()

def _run_hilbert_cpp(pc: np.ndarray, k: int, **kw) -> np.ndarray:
    if not _CPP_AVAILABLE:
        raise ImportError('_fps_curve_cpp not built. Run: python setup.py build_ext --inplace')
    return bucket_fps_cpp(pc, k, curve='hilbert', bucket_size=kw.get('bucket_size', 64), start_idx=kw.get('start_idx', 0), bits=kw.get('bits', 10))

def _run_morton_cpp(pc: np.ndarray, k: int, **kw) -> np.ndarray:
    if not _CPP_AVAILABLE:
        raise ImportError('_fps_curve_cpp not built. Run: python setup.py build_ext --inplace')
    return bucket_fps_cpp(pc, k, curve='morton', bucket_size=kw.get('bucket_size', 64), start_idx=kw.get('start_idx', 0), bits=kw.get('bits', 10))

def _curve_bucket_kwargs(kw: dict, *, quantized: bool=False, cuda: bool=False) -> dict:
    if 'bucket_size' in kw:
        bucket_size = kw['bucket_size']
    elif quantized and cuda:
        bucket_size = None
    else:
        bucket_size = 32 if quantized else 64
    return {'bucket_size': bucket_size, 'start_idx': kw.get('start_idx', 0), 'curve_bits': kw.get('curve_bits', kw.get('bits', 10)), 'bitexit_bits': kw.get('bitexit_bits', 20 if quantized else 12)}

def _load_bucket_cuda_runner():
    if not _CUDA_EXT_AVAILABLE:
        raise ImportError('_fps_curve_cuda not built. Run: python setup_cuda.py build_ext --inplace')

def _bucket_cuda_kwargs(kw: dict) -> dict:
    return {'bucket_size': kw.get('bucket_size', 64), 'start_idx': kw.get('start_idx', 0), 'bits': kw.get('bits', 10)}

def _run_bitexit_curve_cpp(pc: np.ndarray, k: int, *, curve: str, quantized: bool, **kw) -> np.ndarray:
    if not _CPP_AVAILABLE:
        raise ImportError('_fps_curve_cpp not built. Run: python setup.py build_ext --inplace')
    runner = bitexit_v2_curve_FPS_cpp if quantized else bitexit_curve_FPS_cpp
    return runner(pc, k, curve=curve, **_curve_bucket_kwargs(kw, quantized=quantized))

def _run_bitexit_curve_cuda(pc: np.ndarray, k: int, *, curve: str, quantized: bool, **kw) -> np.ndarray:
    if not _CUDA_EXT_AVAILABLE:
        raise ImportError('_fps_curve_cuda not built. Run: python setup_cuda.py build_ext --inplace')
    runner = bitexit_v2_curve_FPS_cuda if quantized else bitexit_curve_FPS_cuda
    return runner(pc, k, curve=curve, **_curve_bucket_kwargs(kw, quantized=quantized, cuda=True))

def _run_bucket_curve_cuda(pc: np.ndarray, k: int, *, curve: str, runner, **kw) -> np.ndarray:
    _load_bucket_cuda_runner()
    return runner(pc, k, curve=curve, **_bucket_cuda_kwargs(kw))

def _run_bitexit_hilbert_cpp(pc: np.ndarray, k: int, **kw) -> np.ndarray:
    return _run_bitexit_curve_cpp(pc, k, curve='hilbert', quantized=False, **kw)

def _run_bitexit_morton_cpp(pc: np.ndarray, k: int, **kw) -> np.ndarray:
    return _run_bitexit_curve_cpp(pc, k, curve='morton', quantized=False, **kw)

def _run_bitexit_v2_hilbert_cpp(pc: np.ndarray, k: int, **kw) -> np.ndarray:
    return _run_bitexit_curve_cpp(pc, k, curve='hilbert', quantized=True, **kw)

def _run_bitexit_v2_morton_cpp(pc: np.ndarray, k: int, **kw) -> np.ndarray:
    return _run_bitexit_curve_cpp(pc, k, curve='morton', quantized=True, **kw)

def _run_hilbert_cuda(pc: np.ndarray, k: int, **kw) -> np.ndarray:
    return _run_bucket_curve_cuda(pc, k, curve='hilbert', runner=bucket_fps_cuda, **kw)

def _run_morton_cuda(pc: np.ndarray, k: int, **kw) -> np.ndarray:
    return _run_bucket_curve_cuda(pc, k, curve='morton', runner=bucket_fps_cuda, **kw)

def _run_hilbert_cuda_persistent(pc: np.ndarray, k: int, **kw) -> np.ndarray:
    return _run_bucket_curve_cuda(pc, k, curve='hilbert', runner=bucket_fps_cuda_persistent, **kw)

def _run_morton_cuda_persistent(pc: np.ndarray, k: int, **kw) -> np.ndarray:
    return _run_bucket_curve_cuda(pc, k, curve='morton', runner=bucket_fps_cuda_persistent, **kw)

def _run_hilbert_cuda_hybrid(pc: np.ndarray, k: int, **kw) -> np.ndarray:
    return _run_bucket_curve_cuda(pc, k, curve='hilbert', runner=bucket_fps_cuda_hybrid, **kw)

def _run_morton_cuda_hybrid(pc: np.ndarray, k: int, **kw) -> np.ndarray:
    return _run_bucket_curve_cuda(pc, k, curve='morton', runner=bucket_fps_cuda_hybrid, **kw)

def _run_bitexit_hilbert_cuda(pc: np.ndarray, k: int, **kw) -> np.ndarray:
    return _run_bitexit_curve_cuda(pc, k, curve='hilbert', quantized=False, **kw)

def _run_bitexit_morton_cuda(pc: np.ndarray, k: int, **kw) -> np.ndarray:
    return _run_bitexit_curve_cuda(pc, k, curve='morton', quantized=False, **kw)

def _run_bitexit_v2_hilbert_cuda(pc: np.ndarray, k: int, **kw) -> np.ndarray:
    return _run_bitexit_curve_cuda(pc, k, curve='hilbert', quantized=True, **kw)

def _run_bitexit_v2_morton_cuda(pc: np.ndarray, k: int, **kw) -> np.ndarray:
    return _run_bitexit_curve_cuda(pc, k, curve='morton', quantized=True, **kw)

def _run_vanilla_quant_cpu(pc: np.ndarray, k: int, **kw) -> np.ndarray:
    return fps_vanilla_quantized(pc, k, bits=kw.get('quant_bits', kw.get('bits', 8)), start_idx=kw.get('start_idx', 0))

def _run_vanilla_quant_cuda(pc: np.ndarray, k: int, **kw) -> np.ndarray:
    return fps_vanilla_quantized_cuda(pc, k, bits=kw.get('quant_bits', kw.get('bits', 8)), storage=kw.get('quant_storage', 'auto'))

def _run_bitexit_cpu(pc: np.ndarray, k: int, **kw) -> np.ndarray:
    return bitexit_FPS_cpu(pc, k, bits=kw.get('bitexit_bits', kw.get('bits', 12)), start_idx=kw.get('start_idx', 0))

def _run_bitexit_cuda(pc: np.ndarray, k: int, **kw) -> np.ndarray:
    if not _CUDA_EXT_AVAILABLE:
        raise ImportError('_fps_curve_cuda not built. Run: python setup_cuda.py build_ext --inplace')
    return bitexit_FPS_cuda(pc, k, bits=kw.get('bitexit_bits', kw.get('bits', 12)), start_idx=kw.get('start_idx', 0))

def _run_bitnn_cpu(pc: np.ndarray, k: int, **kw) -> np.ndarray:
    return bitnn_FPS_cpu(pc, k, bits=kw.get('bitnn_bits', kw.get('bits', 12)), start_idx=kw.get('start_idx', 0))

def _run_bitnn_cuda(pc: np.ndarray, k: int, **kw) -> np.ndarray:
    if not _CUDA_EXT_AVAILABLE:
        raise ImportError('_fps_curve_cuda not built. Run: python setup_cuda.py build_ext --inplace')
    return bitnn_FPS_cuda(pc, k, bits=kw.get('bitnn_bits', kw.get('bits', 12)), start_idx=kw.get('start_idx', 0))

def _run_bitexit_v2_cpu(pc: np.ndarray, k: int, **kw) -> np.ndarray:
    return bitexit_v2_FPS_cpu(pc, k, bits=kw.get('bitexit_bits', kw.get('bits', 20)), start_idx=kw.get('start_idx', 0))

def _run_bitexit_v2_cuda(pc: np.ndarray, k: int, **kw) -> np.ndarray:
    if not _CUDA_EXT_AVAILABLE:
        raise ImportError('_fps_curve_cuda not built. Run: python setup_cuda.py build_ext --inplace')
    return bitexit_v2_FPS_cuda(pc, k, bits=kw.get('bitexit_bits', kw.get('bits', 20)), start_idx=kw.get('start_idx', 0))

def _run_pnnpu_hfps_cpu(pc: np.ndarray, k: int, **kw) -> np.ndarray:
    return pnnpu_hfps_cpu(pc, k, grid_size=kw.get('grid_size', (4, 4, 4)), sparse_factor=kw.get('sparse_factor', 2), start_idx=kw.get('start_idx', 0), xyz_min=kw.get('xyz_min'), xyz_max=kw.get('xyz_max'))

def _run_pnnpu_hfps_cuda(pc: np.ndarray, k: int, **kw) -> np.ndarray:
    return pnnpu_hfps_cuda(pc, k, grid_size=kw.get('grid_size', (4, 4, 4)), sparse_factor=kw.get('sparse_factor', 2), start_idx=kw.get('start_idx', 0), xyz_min=kw.get('xyz_min'), xyz_max=kw.get('xyz_max'))

def _run_octree_cpu(pc: np.ndarray, k: int, **kw) -> np.ndarray:
    return fps_octree(pc, k, start_idx=kw.get('start_idx', 0), leaf_size=kw.get('octree_leaf_size', 32), max_depth=kw.get('octree_max_depth', 10))

def _run_octree_cpp(pc: np.ndarray, k: int, **kw) -> np.ndarray:
    return fps_octree_cpp(pc, k, start_idx=kw.get('start_idx', 0), leaf_size=kw.get('octree_leaf_size', 32), max_depth=kw.get('octree_max_depth', 10))

def _run_octree_cuda(pc: np.ndarray, k: int, **kw) -> np.ndarray:
    if not _CUDA_EXT_AVAILABLE:
        raise ImportError('_fps_curve_cuda not built. Run: python setup_cuda.py build_ext --inplace')
    return octree_fps_cuda(pc, k, start_idx=kw.get('start_idx', 0), leaf_size=kw.get('octree_leaf_size', 32), max_depth=kw.get('octree_max_depth', 10))

def _cuda_fps_batch(xyz_gpu: torch.Tensor, k: int) -> torch.Tensor:
    m = _get_pn2_cuda()
    if m is None:
        raise ImportError('External vd4fps_pointnet2_batch_cuda is not shipped; see THIRD_PARTY.md and methods/Vanilla/README.md')
    B, N, _ = xyz_gpu.size()
    out = torch.empty((B, k), dtype=torch.int32, device=xyz_gpu.device)
    temp = torch.full((B, N), 10000000000.0, dtype=torch.float32, device=xyz_gpu.device)
    m.furthest_point_sampling_wrapper(B, N, k, xyz_gpu, temp, out)
    return out

def _should_use_exact_cuda_auto(n_points: int, n_samples: int) -> bool:
    return int(n_points) >= 32768 and int(n_samples) >= 4096

def _run_flashfps_cpu(pc: np.ndarray, k: int, **kw) -> np.ndarray:
    return flashfps(pc, k, backend='cpu', prune_ratio=kw.get('prune_ratio', 0.25), leaf_sampler=kw.get('leaf_sampler', 'vanilla_cpu'))

def _run_flashfps_cuda(pc: np.ndarray, k: int, **kw) -> np.ndarray:
    return flashfps(pc, k, backend='cuda', prune_ratio=kw.get('prune_ratio', 0.25))

def _run_flashfps_keep50_cuda(pc: np.ndarray, k: int, **kw) -> np.ndarray:
    return flashfps(pc, k, backend='cuda', prune_ratio=0.5)

def _run_fractal_cpu(pc: np.ndarray, k: int, **kw) -> np.ndarray:
    return fractalfps(pc, k, backend='cpu', bucket_param=kw.get('fps_th', 128))

def _run_fractal_cuda(pc: np.ndarray, k: int, **kw) -> np.ndarray:
    return fractalfps(pc, k, backend='cuda', bucket_param=kw.get('fps_th', 64))
_SINGLE_SAMPLE_METHODS = {'random': _run_random, 'vanilla': _run_vanilla, 'vanilla_cpu': _run_vanilla_cpu, 'vanilla_quant_cpu': _run_vanilla_quant_cpu, 'vanilla_quant_cuda': _run_vanilla_quant_cuda, 'bitexit_FPS_cpu': _run_bitexit_cpu, 'bitexit_FPS_cuda': _run_bitexit_cuda, 'bitexit_v2_FPS_cpu': _run_bitexit_v2_cpu, 'bitexit_v2_FPS_cuda': _run_bitexit_v2_cuda, 'bitnn_FPS_cpu': _run_bitnn_cpu, 'bitnn_FPS_cuda': _run_bitnn_cuda, 'pnnpu_hfps_cpu': _run_pnnpu_hfps_cpu, 'pnnpu_hfps_cuda': _run_pnnpu_hfps_cuda, 'octree_cpu': _run_octree_cpu, 'octree_cpp': _run_octree_cpp, 'octree_cuda': _run_octree_cuda, 'quickfps_cpu': _run_quickfps_cpu, 'quickfps_cpu_median': _run_quickfps_cpu_median, 'nsfps_cpu': _run_nsfps_cpu, 'nsfps_cpu_uniform': _run_nsfps_cpu_uniform, 'nsfps_cpu_lidar': _run_nsfps_cpu_lidar, 'hilbert_py': _run_hilbert_py, 'morton_py': _run_morton_py, 'hilbert_cpp': _run_hilbert_cpp, 'morton_cpp': _run_morton_cpp, 'bitexit_hilbert_cpp': _run_bitexit_hilbert_cpp, 'bitexit_morton_cpp': _run_bitexit_morton_cpp, 'bitexit_v2_hilbert_cpp': _run_bitexit_v2_hilbert_cpp, 'bitexit_v2_morton_cpp': _run_bitexit_v2_morton_cpp, 'hilbert_cuda': _run_hilbert_cuda, 'morton_cuda': _run_morton_cuda, 'exact_cuda_auto': _run_bitexit_cuda, 'hilbert_cuda_persistent': _run_hilbert_cuda_persistent, 'morton_cuda_persistent': _run_morton_cuda_persistent, 'hilbert_cuda_hybrid': _run_hilbert_cuda_hybrid, 'morton_cuda_hybrid': _run_morton_cuda_hybrid, 'bitexit_hilbert_cuda': _run_bitexit_hilbert_cuda, 'bitexit_morton_cuda': _run_bitexit_morton_cuda, 'bitexit_v2_hilbert_cuda': _run_bitexit_v2_hilbert_cuda, 'bitexit_v2_morton_cuda': _run_bitexit_v2_morton_cuda, 'quickfps_cuda': _run_quickfps_cuda, 'fractal_cpu': _run_fractal_cpu, 'fractal_cuda': _run_fractal_cuda, 'flashfps_cpu': _run_flashfps_cpu, 'flashfps_cuda': _run_flashfps_cuda, 'flashfps_keep50_cuda': _run_flashfps_keep50_cuda}
_STRICT_CUDA_TENSOR_METHODS = {'vanilla_cuda', 'hilbert_cuda', 'morton_cuda', 'bitexit_FPS_cuda', 'bitexit_v2_FPS_cuda', 'bitexit_hilbert_cuda', 'bitexit_morton_cuda', 'bitexit_v2_hilbert_cuda', 'bitexit_v2_morton_cuda'}
_HOST_WRAPPER_ONLY_CUDA_METHODS = {'bitexit_hilbert_cuda', 'bitexit_morton_cuda'}
_STRICT_CPU_TENSOR_METHODS = {'vanilla_cpu', 'hilbert_cpp', 'morton_cpp', 'bitexit_FPS_cpu', 'bitexit_v2_FPS_cpu', 'bitexit_hilbert_cpp', 'bitexit_morton_cpp', 'bitexit_v2_hilbert_cpp', 'bitexit_v2_morton_cpp'}

@dataclass(frozen=True)
class FPSMethodSpec:
    name: str
    device: str
    quality: str
    batch_native: bool
    supports_start_idx: bool
    description: str
_METHOD_SPECS = {'random': FPSMethodSpec('random', 'cpu', 'approx', False, False, 'Random sampling without replacement'), 'vanilla': FPSMethodSpec('vanilla', 'cpu', 'exact', False, True, 'PyTorch CPU vanilla FPS'), 'vanilla_cpu': FPSMethodSpec('vanilla_cpu', 'cpu', 'exact', False, True, 'fpsample CPU vanilla FPS'), 'vanilla_quant_cpu': FPSMethodSpec('vanilla_quant_cpu', 'cpu', 'quantized', False, True, 'CPU vanilla FPS on quantized xyz coordinates'), 'vanilla_quant_cuda': FPSMethodSpec('vanilla_quant_cuda', 'cuda', 'quantized', False, False, 'CUDA vanilla FPS on quantized xyz coordinates'), 'bitexit_FPS_cpu': FPSMethodSpec('bitexit_FPS_cpu', 'cpu', 'exact', False, True, 'Float-exact FPS with quantized-bit early-exit distance skips'), 'bitexit_FPS_cuda': FPSMethodSpec('bitexit_FPS_cuda', 'cuda', 'exact', False, True, 'CUDA float-exact FPS with quantized-bit early-exit skips'), 'bitexit_v2_FPS_cpu': FPSMethodSpec('bitexit_v2_FPS_cpu', 'cpu', 'quantized', False, True, 'CPU strict quantized-distance BitExit v2 without float fallback'), 'bitexit_v2_FPS_cuda': FPSMethodSpec('bitexit_v2_FPS_cuda', 'cuda', 'quantized', False, True, 'CUDA strict quantized-distance BitExit v2 without float fallback'), 'bitnn_FPS_cpu': FPSMethodSpec('bitnn_FPS_cpu', 'cpu', 'quantized', False, True, 'CPU quantized bit-serial FPS with early-exit distance update'), 'bitnn_FPS_cuda': FPSMethodSpec('bitnn_FPS_cuda', 'cuda', 'quantized', False, True, 'CUDA quantized bit-serial FPS with early-exit distance update'), 'pnnpu_hfps_cpu': FPSMethodSpec('pnnpu_hfps_cpu', 'cpu', 'approx', False, True, 'Strict two-level PNNPU HFPS on CPU'), 'pnnpu_hfps_cuda': FPSMethodSpec('pnnpu_hfps_cuda', 'cuda', 'approx', False, True, 'Strict two-level PNNPU HFPS on CUDA'), 'octree_cpu': FPSMethodSpec('octree_cpu', 'cpu', 'exact', False, True, 'Octree bbox-pruned exact CPU FPS'), 'octree_cpp': FPSMethodSpec('octree_cpp', 'cpu', 'exact', False, True, 'C++ octree bbox-pruned exact FPS'), 'octree_cuda': FPSMethodSpec('octree_cuda', 'cuda', 'exact', False, True, 'CUDA octree leaf bbox-pruned exact FPS'), 'quickfps_cpu': FPSMethodSpec('quickfps_cpu', 'cpu', 'exact', False, True, 'fpsample QuickFPS kdline CPU'), 'quickfps_cpu_median': FPSMethodSpec('quickfps_cpu_median', 'cpu', 'exact', False, True, 'fpsample QuickFPS kdline median CPU'), 'nsfps_cpu': FPSMethodSpec('nsfps_cpu', 'cpu', 'exact', False, False, 'NS-FPS CPU with auto grid selection'), 'nsfps_cpu_uniform': FPSMethodSpec('nsfps_cpu_uniform', 'cpu', 'exact', False, False, 'NS-FPS CPU with uniform 16x16x16 grid'), 'nsfps_cpu_lidar': FPSMethodSpec('nsfps_cpu_lidar', 'cpu', 'exact', False, False, 'NS-FPS CPU with README-aligned 128x128x2 LiDAR grid'), 'hilbert_py': FPSMethodSpec('hilbert_py', 'cpu', 'exact', False, True, 'Python Hilbert bucket FPS'), 'morton_py': FPSMethodSpec('morton_py', 'cpu', 'exact', False, True, 'Python Morton bucket FPS'), 'hilbert_cpp': FPSMethodSpec('hilbert_cpp', 'cpu', 'exact', False, True, 'C++ Hilbert bucket FPS'), 'morton_cpp': FPSMethodSpec('morton_cpp', 'cpu', 'exact', False, True, 'C++ Morton bucket FPS'), 'bitexit_hilbert_cpp': FPSMethodSpec('bitexit_hilbert_cpp', 'cpu', 'exact', False, True, 'C++ Hilbert bucket FPS fused with bit-exit distance skips'), 'bitexit_morton_cpp': FPSMethodSpec('bitexit_morton_cpp', 'cpu', 'exact', False, True, 'C++ Morton bucket FPS fused with bit-exit distance skips'), 'bitexit_v2_hilbert_cpp': FPSMethodSpec('bitexit_v2_hilbert_cpp', 'cpu', 'quantized', False, True, 'C++ Hilbert bucket FPS fused with BitExit v2 quantized-distance updates'), 'bitexit_v2_morton_cpp': FPSMethodSpec('bitexit_v2_morton_cpp', 'cpu', 'quantized', False, True, 'C++ Morton bucket FPS fused with BitExit v2 quantized-distance updates'), 'hilbert_cuda': FPSMethodSpec('hilbert_cuda', 'cuda', 'exact', False, True, 'CUDA Hilbert bucket FPS'), 'morton_cuda': FPSMethodSpec('morton_cuda', 'cuda', 'exact', False, True, 'CUDA Morton bucket FPS'), 'exact_cuda_auto': FPSMethodSpec('exact_cuda_auto', 'cuda', 'exact', True, True, 'Exact CUDA selector: vanilla for smaller clouds, bit-exit for larger clouds'), 'random_stage1_cuda': FPSMethodSpec('random_stage1_cuda', 'cuda', 'approx', True, False, 'CUDA random sampling ablation for model stage-1 with optional prefix reuse'), 'hilbert_cuda_persistent': FPSMethodSpec('hilbert_cuda_persistent', 'cuda', 'exact', False, True, 'Cooperative persistent CUDA Hilbert bucket FPS'), 'morton_cuda_persistent': FPSMethodSpec('morton_cuda_persistent', 'cuda', 'exact', False, True, 'Cooperative persistent CUDA Morton bucket FPS'), 'hilbert_cuda_hybrid': FPSMethodSpec('hilbert_cuda_hybrid', 'cuda', 'exact', False, True, 'High-throughput CUDA Hilbert bucket FPS selector'), 'morton_cuda_hybrid': FPSMethodSpec('morton_cuda_hybrid', 'cuda', 'exact', False, True, 'High-throughput CUDA Morton bucket FPS selector'), 'bitexit_hilbert_cuda': FPSMethodSpec('bitexit_hilbert_cuda', 'cuda', 'exact', False, True, 'CUDA Hilbert bucket FPS fused with bit-exit distance skips'), 'bitexit_morton_cuda': FPSMethodSpec('bitexit_morton_cuda', 'cuda', 'exact', False, True, 'CUDA Morton bucket FPS fused with bit-exit distance skips'), 'bitexit_v2_hilbert_cuda': FPSMethodSpec('bitexit_v2_hilbert_cuda', 'cuda', 'quantized', False, True, 'CUDA Hilbert bucket FPS fused with BitExit v2 quantized-distance updates'), 'bitexit_v2_morton_cuda': FPSMethodSpec('bitexit_v2_morton_cuda', 'cuda', 'quantized', False, True, 'CUDA Morton bucket FPS fused with BitExit v2 quantized-distance updates'), 'vanilla_cuda': FPSMethodSpec('vanilla_cuda', 'cuda', 'exact', True, False, 'PointNet2 CUDA vanilla FPS, fixed start index 0'), 'quickfps_cuda': FPSMethodSpec('quickfps_cuda', 'cuda', 'exact', False, True, 'Official QuickFPS CUDA with explicit start_idx'), 'fractal_cpu': FPSMethodSpec('fractal_cpu', 'cpu', 'approx', True, False, 'FractalCloud CPU'), 'fractal_cuda': FPSMethodSpec('fractal_cuda', 'cuda', 'approx', True, False, 'FractalCloud CUDA'), 'flashfps_cpu': FPSMethodSpec('flashfps_cpu', 'cpu', 'approx', True, False, 'FlashFPS CPU with compiled leaf sampler'), 'flashfps_cuda': FPSMethodSpec('flashfps_cuda', 'cuda', 'approx', True, False, 'FlashFPS CUDA, keep_ratio=0.75'), 'flashfps_keep50_cuda': FPSMethodSpec('flashfps_keep50_cuda', 'cuda', 'approx', True, False, 'FlashFPS CUDA, keep_ratio=0.50')}

_SINGLE_SAMPLE_METHODS['hilbert_rcs_py'] = _run_hilbert_rcs_py
_STRICT_CPU_TENSOR_METHODS.add('hilbert_rcs_py')
_METHOD_SPECS['hilbert_rcs_py'] = FPSMethodSpec(
    'hilbert_rcs_py', 'cpu', 'exact', False, True, 'Python R/C/S reference Hilbert bucket FPS')

def fps_method_specs() -> dict[str, FPSMethodSpec]:
    return dict(_METHOD_SPECS)

def get_fps_method_spec(method: str) -> FPSMethodSpec:
    try:
        return _METHOD_SPECS[method]
    except KeyError as exc:
        raise ValueError(f"Unknown method '{method}'. Choose from: " + ', '.join(sorted(_METHOD_SPECS))) from exc

def fps_batch(pts: Union[torch.Tensor, np.ndarray], n_samples: int, method: str='hilbert_cpp', start_idx: int=0, prune_ratio: float=0.25, **method_kwargs) -> torch.Tensor:
    squeeze = False
    if isinstance(pts, np.ndarray):
        pts = torch.from_numpy(pts)
    if not isinstance(pts, torch.Tensor) or pts.ndim not in (2, 3) or pts.shape[-1] != 3:
        raise ValueError('points must have shape (N,3) or (B,N,3)')
    if pts.numel() == 0 or not torch.isfinite(pts).all():
        raise ValueError('points must be nonempty and finite')
    if not isinstance(n_samples, (int, np.integer)) or not 1 <= n_samples <= pts.shape[-2]:
        raise ValueError('require integer 1 <= n_samples <= N')
    if not isinstance(start_idx, (int, np.integer)) or not 0 <= start_idx < pts.shape[-2]:
        raise ValueError('start_idx must be an integer in [0,N)')
    input_was_cuda = bool(pts.is_cuda)
    if method in _STRICT_CUDA_TENSOR_METHODS and (not input_was_cuda):
        raise ValueError(f"method '{method}' requires a CUDA tensor input; use the corresponding CPU/CPP method for CPU execution")
    if method in _STRICT_CPU_TENSOR_METHODS and input_was_cuda:
        raise ValueError(f"method '{method}' requires a CPU tensor or NumPy input; use the corresponding CUDA method for GPU execution")
    if pts.ndim == 2:
        pts = pts.unsqueeze(0)
        squeeze = True
    B, N, D = pts.shape
    spec = get_fps_method_spec(method)
    if start_idx != 0 and (not spec.supports_start_idx):
        raise ValueError(f"method '{method}' does not support custom start_idx")
    if method in _HOST_WRAPPER_ONLY_CUDA_METHODS:
        raise ValueError(f"method '{method}' does not provide a strict tensor-native CUDA dispatch; call bitexit_curve_FPS_cuda explicitly for the CUDA host-wrapper path")
    if method == 'vanilla_cuda':
        xyz_gpu = pts.float().cuda()
        torch.cuda.synchronize()
        out = _cuda_fps_batch(xyz_gpu.contiguous(), n_samples).long()
        torch.cuda.synchronize()
        if not input_was_cuda:
            out = out.cpu()
        return out.squeeze(0) if squeeze else out
    if method == 'random_stage1_cuda':
        xyz_gpu = pts.float().cuda()
        out = _random_cuda_batch(xyz_gpu.contiguous(), n_samples, seed=method_kwargs.get('seed', 42))
        if not input_was_cuda:
            out = out.cpu()
        return out.squeeze(0) if squeeze else out
    if method == 'exact_cuda_auto':
        if start_idx != 0 or _should_use_exact_cuda_auto(N, n_samples):
            if not _CUDA_EXT_AVAILABLE:
                raise ImportError('_fps_curve_cuda not built. Run: python setup_cuda.py build_ext --inplace')
            pts_np = np.ascontiguousarray(pts.float().cpu().numpy(), dtype=np.float32)
            out = bitexit_FPS_cuda_batch(pts_np, n_samples, bits=method_kwargs.get('bitexit_bits', method_kwargs.get('bits', 12)), start_idx=start_idx)
            out = torch.as_tensor(out, dtype=torch.int64)
            return out.squeeze(0) if squeeze else out
        xyz_gpu = pts.float().cuda()
        torch.cuda.synchronize()
        out = _cuda_fps_batch(xyz_gpu.contiguous(), n_samples).long()
        torch.cuda.synchronize()
        if not input_was_cuda:
            out = out.cpu()
        return out.squeeze(0) if squeeze else out
    if method == 'quickfps_cuda':
        kd_high = method_kwargs.get('kd_high', method_kwargs.get('quickfps_kd_high', 8))
        if pts.is_cuda:
            results = [_quickfps_cuda_tensor_single(pts[b], n_samples, kd_high=kd_high, start_idx=start_idx) for b in range(B)]
        else:
            results = []
            for b in range(B):
                idx = quickfps(pts[b], n_samples, backend='cuda', bucket_param=kd_high, start_idx=start_idx)
                results.append(torch.from_numpy(np.asarray(idx, dtype=np.int64)))
        out = torch.stack(results, dim=0)
        return out.squeeze(0) if squeeze else out
    if method in ('flashfps_cpu', 'flashfps_cuda', 'flashfps_keep50_cuda'):
        if method == 'flashfps_keep50_cuda':
            prune_ratio = 0.5
        out = flashfps_batch(pts, n_samples, backend='cpu' if method == 'flashfps_cpu' else 'cuda', prune_ratio=prune_ratio, leaf_sampler=method_kwargs.get('leaf_sampler'))
        out = torch.as_tensor(out, dtype=torch.int64)
        return out.squeeze(0) if squeeze else out
    if method in ('fractal_cpu', 'fractal_cuda'):
        out = fractalfps_batch(pts, n_samples, backend='cpu' if method == 'fractal_cpu' else 'cuda', fps_th=method_kwargs.get('fps_th'))
        out = torch.as_tensor(out, dtype=torch.int64)
        return out.squeeze(0) if squeeze else out
    if method in ('hilbert_cuda', 'morton_cuda') and pts.is_cuda:
        curve = 'hilbert' if method == 'hilbert_cuda' else 'morton'
        results = [bucket_fps_cuda_tensor(pts[b], n_samples, curve=curve, bucket_size=method_kwargs.get('bucket_size', 64), start_idx=start_idx, bits=method_kwargs.get('bits', 10)) for b in range(B)]
        out = torch.stack(results, dim=0).to(torch.int64)
        return out.squeeze(0) if squeeze else out
    if method == 'vanilla_quant_cuda':
        results = [fps_vanilla_quantized_cuda(pts[b], n_samples, bits=method_kwargs.get('quant_bits', method_kwargs.get('bits', 8)), storage=method_kwargs.get('quant_storage', 'auto'), return_tensor=True) for b in range(B)]
        out = torch.stack(results, dim=0).to(torch.int64)
        if not input_was_cuda:
            out = out.cpu()
        return out.squeeze(0) if squeeze else out
    if method == 'bitexit_FPS_cuda' and pts.is_cuda:
        results = [bitexit_FPS_cuda(pts[b], n_samples, bits=method_kwargs.get('bitexit_bits', method_kwargs.get('bits', 12)), start_idx=start_idx, return_tensor=True) for b in range(B)]
        out = torch.stack(results, dim=0).to(torch.int64)
        return out.squeeze(0) if squeeze else out
    if method == 'bitexit_v2_FPS_cuda' and pts.is_cuda:
        results = [bitexit_v2_FPS_cuda(pts[b], n_samples, bits=method_kwargs.get('bitexit_bits', method_kwargs.get('bits', 20)), start_idx=start_idx, return_tensor=True) for b in range(B)]
        out = torch.stack(results, dim=0).to(torch.int64)
        return out.squeeze(0) if squeeze else out
    if method in ('bitexit_v2_hilbert_cuda', 'bitexit_v2_morton_cuda') and pts.is_cuda:
        curve = 'hilbert' if method == 'bitexit_v2_hilbert_cuda' else 'morton'
        results = [bitexit_v2_curve_FPS_cuda(pts[b], n_samples, curve=curve, bucket_size=method_kwargs.get('bucket_size'), start_idx=start_idx, curve_bits=method_kwargs.get('curve_bits', method_kwargs.get('bits', 10)), bitexit_bits=method_kwargs.get('bitexit_bits', method_kwargs.get('bits', 20)), return_tensor=True) for b in range(B)]
        out = torch.stack(results, dim=0).to(torch.int64)
        return out.squeeze(0) if squeeze else out
    if method == 'pnnpu_hfps_cuda' and pts.is_cuda:
        results = [pnnpu_hfps_cuda(pts[b], n_samples, grid_size=method_kwargs.get('grid_size', (4, 4, 4)), sparse_factor=method_kwargs.get('sparse_factor', 2), start_idx=start_idx, xyz_min=method_kwargs.get('xyz_min'), xyz_max=method_kwargs.get('xyz_max'), return_tensor=True) for b in range(B)]
        out = torch.stack(results, dim=0).to(torch.int64)
        return out.squeeze(0) if squeeze else out
    if method == 'octree_cuda' and pts.is_cuda:
        results = [octree_fps_cuda(pts[b], n_samples, start_idx=start_idx, leaf_size=method_kwargs.get('octree_leaf_size', 32), max_depth=method_kwargs.get('octree_max_depth', 10), return_tensor=True) for b in range(B)]
        out = torch.stack(results, dim=0).to(torch.int64)
        return out.squeeze(0) if squeeze else out
    if method == 'bitnn_FPS_cuda' and pts.is_cuda:
        results = [bitnn_FPS_cuda(pts[b], n_samples, bits=method_kwargs.get('bitnn_bits', method_kwargs.get('bits', 12)), start_idx=start_idx, return_tensor=True) for b in range(B)]
        out = torch.stack(results, dim=0).to(torch.int64)
        return out.squeeze(0) if squeeze else out
    if method == 'bitnn_FPS_cuda' and int(method_kwargs.get('bitnn_bits', method_kwargs.get('bits', 12))) == 16:
        if not _CUDA_EXT_AVAILABLE:
            raise ImportError('_fps_curve_cuda not built. Run: python setup_cuda.py build_ext --inplace')
        pts_np = np.ascontiguousarray(pts.float().cpu().numpy(), dtype=np.float32)
        out = bitnn_FPS_cuda_batch(pts_np, n_samples, bits=16, start_idx=start_idx)
        out = torch.as_tensor(out, dtype=torch.int64)
        return out.squeeze(0) if squeeze else out
    if method == 'bitexit_FPS_cuda':
        if not _CUDA_EXT_AVAILABLE:
            raise ImportError('_fps_curve_cuda not built. Run: python setup_cuda.py build_ext --inplace')
        pts_np = np.ascontiguousarray(pts.float().cpu().numpy(), dtype=np.float32)
        out = bitexit_FPS_cuda_batch(pts_np, n_samples, bits=method_kwargs.get('bitexit_bits', method_kwargs.get('bits', 12)), start_idx=start_idx)
        out = torch.as_tensor(out, dtype=torch.int64)
        return out.squeeze(0) if squeeze else out
    if method in ('hilbert_cuda', 'morton_cuda') and B > 1:
        if not _CUDA_EXT_AVAILABLE:
            raise ImportError('_fps_curve_cuda not built. Run: python setup_cuda.py build_ext --inplace')
        pts_np = np.ascontiguousarray(pts.float().cpu().numpy(), dtype=np.float32)
        out = bucket_fps_cuda_batch(pts_np, n_samples, curve='hilbert' if method == 'hilbert_cuda' else 'morton', bucket_size=method_kwargs.get('bucket_size', 64), start_idx=start_idx, bits=method_kwargs.get('bits', 10))
        out = torch.as_tensor(out, dtype=torch.int64)
        return out.squeeze(0) if squeeze else out
    if method not in _SINGLE_SAMPLE_METHODS:
        raise ValueError(f"Unknown method '{method}'. Choose from: " + ', '.join(sorted(_SINGLE_SAMPLE_METHODS)) + ', vanilla_cuda')
    fn = _SINGLE_SAMPLE_METHODS[method]
    kw = dict(start_idx=start_idx, prune_ratio=prune_ratio, **method_kwargs)
    results = []
    for b in range(B):
        pc = pts[b].float().cpu().numpy()
        pc = np.ascontiguousarray(pc, dtype=np.float32)
        idx = fn(pc, n_samples, **kw)
        results.append(torch.from_numpy(np.asarray(idx, dtype=np.int64)))
    out = torch.stack(results, dim=0)
    return out.squeeze(0) if squeeze else out

class BatchFPS(torch.nn.Module):

    def __init__(self, method: str='hilbert_cpp', start_idx: int=0, prune_ratio: float=0.25, **method_kwargs):
        super().__init__()
        self.method = method
        self.start_idx = start_idx
        self.prune_ratio = prune_ratio
        self.method_kwargs = method_kwargs

    def forward(self, pts: torch.Tensor, n_samples: int) -> torch.Tensor:
        return fps_batch(pts, n_samples, method=self.method, start_idx=self.start_idx, prune_ratio=self.prune_ratio, **self.method_kwargs)

    def extra_repr(self) -> str:
        return f'method={self.method!r}, start_idx={self.start_idx}'

def fps_batch_timed(pts: Union[torch.Tensor, np.ndarray], n_samples: int, method: str='hilbert_cpp', warmup: int=2, repeats: int=5, **kwargs):
    for _ in range(warmup):
        fps_batch(pts, n_samples, method=method, **kwargs)
    elapsed = []
    result = None
    for _ in range(repeats):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        result = fps_batch(pts, n_samples, method=method, **kwargs)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed.append((time.perf_counter() - t0) * 1000.0)
    mean_ms = float(sum(elapsed) / len(elapsed))
    B = pts.shape[0] if pts.ndim == 3 else 1
    return (result, mean_ms, mean_ms / B)
