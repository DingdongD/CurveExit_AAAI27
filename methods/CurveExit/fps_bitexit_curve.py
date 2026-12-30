from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import torch
_CPU_EXT_ERR = 'Build _fps_curve_cpp first: python setup.py build_ext --inplace'
_CUDA_EXT_ERR = 'Build _fps_curve_cuda first: python setup_cuda.py build_ext --inplace'

@dataclass(frozen=True)
class BitExitCurveFPSStats:
    distance_evals: int
    full_distance_evals: int
    candidate_points: int
    updated_buckets: int
    pruned_super_buckets: int
    pruned_buckets: int
    bucket_pruned_points: int
    bucket_prune_ratio: float
    bitexit_skips: int
    bitexit_skip_ratio: float
    total_prune_ratio: float
    total_ms: float
    curve_bits: int
    bitexit_bits: int
    kernel_mode: str = ''

@dataclass(frozen=True)
class BitExitCurveFPSResult:
    indices: np.ndarray
    stats: BitExitCurveFPSStats

def _as_points_numpy(pts) -> np.ndarray:
    if hasattr(pts, 'detach'):
        pts = pts.detach().cpu().numpy()
    pts = np.ascontiguousarray(pts, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f'Expected points with shape (N, 3), got {pts.shape}')
    return pts

def _stats_from_dict(result: dict) -> BitExitCurveFPSStats:
    return BitExitCurveFPSStats(distance_evals=int(result['distance_evals']), full_distance_evals=int(result['full_distance_evals']), candidate_points=int(result['candidate_points']), updated_buckets=int(result['updated_buckets']), pruned_super_buckets=int(result['pruned_super_buckets']), pruned_buckets=int(result['pruned_buckets']), bucket_pruned_points=int(result['bucket_pruned_points']), bucket_prune_ratio=float(result['bucket_prune_ratio']), bitexit_skips=int(result['bitexit_skips']), bitexit_skip_ratio=float(result['bitexit_skip_ratio']), total_prune_ratio=float(result['total_prune_ratio']), total_ms=float(result['total_ms']), curve_bits=int(result['curve_bits']), bitexit_bits=int(result['bitexit_bits']), kernel_mode=str(result.get('kernel_mode', '')))

def _load_curve_cpu_ext():
    try:
        import _fps_curve_cpp as _ext
    except ImportError as exc:
        raise ImportError(_CPU_EXT_ERR) from exc
    return _ext

def _load_curve_cuda_ext():
    try:
        import _fps_curve_cuda as _ext
    except ImportError as exc:
        raise ImportError(_CUDA_EXT_ERR) from exc
    return _ext

def _finalize_curve_result(result: dict, *, return_stats: bool):
    raw_indices = result['indices']
    if isinstance(raw_indices, torch.Tensor):
        indices = raw_indices.to(dtype=torch.int64)
    else:
        indices = np.asarray(raw_indices, dtype=np.int64)
    if not return_stats:
        return indices
    return BitExitCurveFPSResult(indices=indices, stats=_stats_from_dict(result))

def bitexit_curve_FPS_cpp(pts, n_samples: int, curve: str='hilbert', bucket_size: int=64, start_idx: int=0, curve_bits: int=10, bitexit_bits: int=12, return_stats: bool=False):
    _ext = _load_curve_cpu_ext()
    result = _ext.bucket_bitexit_fps_cpp(_as_points_numpy(pts), int(n_samples), str(curve), int(bucket_size), int(start_idx), int(curve_bits), int(bitexit_bits))
    return _finalize_curve_result(result, return_stats=return_stats)

def bitexit_v2_curve_FPS_cpp(pts, n_samples: int, curve: str='hilbert', bucket_size: int=32, start_idx: int=0, curve_bits: int=10, bitexit_bits: int=20, return_stats: bool=False):
    _ext = _load_curve_cpu_ext()
    result = _ext.bucket_bitexit_v2_fps_cpp(_as_points_numpy(pts), int(n_samples), str(curve), int(bucket_size), int(start_idx), int(curve_bits), int(bitexit_bits))
    return _finalize_curve_result(result, return_stats=return_stats)

def bitexit_curve_FPS_cuda(pts, n_samples: int, curve: str='hilbert', bucket_size: int=64, start_idx: int=0, curve_bits: int=10, bitexit_bits: int=12, return_stats: bool=False):
    _ext = _load_curve_cuda_ext()
    result = _ext.bitexit_curve_fps_cuda(_as_points_numpy(pts), int(n_samples), str(curve), int(bucket_size), int(start_idx), int(curve_bits), int(bitexit_bits), bool(return_stats))
    return _finalize_curve_result(result, return_stats=return_stats)

def bitexit_v2_curve_FPS_cuda(pts, n_samples: int, curve: str='hilbert', bucket_size: int | None=None, start_idx: int=0, curve_bits: int=10, bitexit_bits: int=20, return_stats: bool=False, return_tensor: bool=False):
    _ext = _load_curve_cuda_ext()
    n_points = int(pts.shape[0])
    if bucket_size is None or int(bucket_size) <= 0:
        if n_points <= 4096:
            bucket_size = 64
        elif n_points <= 16384:
            bucket_size = 128
        else:
            bucket_size = 256
    if isinstance(pts, torch.Tensor) and pts.is_cuda:
        if return_stats:
            raise ValueError('return_stats=True is not supported for CUDA tensor-native bitexit_v2_curve_FPS_cuda')
        out = _ext.bitexit_v2_curve_fps_cuda_tensor(pts, int(n_samples), str(curve), int(bucket_size), int(start_idx), int(curve_bits), int(bitexit_bits))
        if return_tensor:
            return out.to(dtype=torch.int64)
        return out.detach().cpu().numpy().astype(np.int64, copy=False)
    result = _ext.bitexit_v2_curve_fps_cuda(_as_points_numpy(pts), int(n_samples), str(curve), int(bucket_size), int(start_idx), int(curve_bits), int(bitexit_bits), bool(return_stats))
    return _finalize_curve_result(result, return_stats=return_stats)

def bitexit_hilbert_cpp(pts, n_samples: int, **kwargs):
    return bitexit_curve_FPS_cpp(pts, n_samples, curve='hilbert', **kwargs)

def bitexit_morton_cpp(pts, n_samples: int, **kwargs):
    return bitexit_curve_FPS_cpp(pts, n_samples, curve='morton', **kwargs)

def bitexit_v2_hilbert_cpp(pts, n_samples: int, **kwargs):
    return bitexit_v2_curve_FPS_cpp(pts, n_samples, curve='hilbert', **kwargs)

def bitexit_v2_morton_cpp(pts, n_samples: int, **kwargs):
    return bitexit_v2_curve_FPS_cpp(pts, n_samples, curve='morton', **kwargs)

def bitexit_hilbert_cuda(pts, n_samples: int, **kwargs):
    return bitexit_curve_FPS_cuda(pts, n_samples, curve='hilbert', **kwargs)

def bitexit_morton_cuda(pts, n_samples: int, **kwargs):
    return bitexit_curve_FPS_cuda(pts, n_samples, curve='morton', **kwargs)

def bitexit_v2_hilbert_cuda(pts, n_samples: int, **kwargs):
    return bitexit_v2_curve_FPS_cuda(pts, n_samples, curve='hilbert', **kwargs)

def bitexit_v2_morton_cuda(pts, n_samples: int, **kwargs):
    return bitexit_v2_curve_FPS_cuda(pts, n_samples, curve='morton', **kwargs)
