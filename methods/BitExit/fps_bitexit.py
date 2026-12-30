from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import torch
from methods.Vanilla.fps_quantized import quantize_xyz_torch
_CPU_EXT_ERR = 'Build _fps_curve_cpp first: python setup.py build_ext --inplace'
_CUDA_EXT_ERR = 'Build _fps_curve_cuda first: python setup_cuda.py build_ext --inplace'

@dataclass(frozen=True)
class BitExitFPSStats:
    distance_evals: int
    full_distance_evals: int
    bitexit_skips: int
    skip_ratio: float
    preprocess_ms: float
    fps_ms: float
    bits: int
    kernel_mode: str = ''
    cooperative_used: bool = False
    n_blocks: int = 0
    resident_blocks_limit: int = 0

@dataclass(frozen=True)
class BitExitFPSResult:
    indices: np.ndarray
    stats: BitExitFPSStats

def _as_points_numpy(pts) -> np.ndarray:
    if hasattr(pts, 'detach'):
        pts = pts.detach().cpu().numpy()
    pts = np.ascontiguousarray(pts, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f'Expected points with shape (N, 3), got {pts.shape}')
    return pts

def _as_points_numpy_batch(pts) -> np.ndarray:
    if hasattr(pts, 'detach'):
        pts = pts.detach().cpu().numpy()
    pts = np.ascontiguousarray(pts, dtype=np.float32)
    if pts.ndim != 3 or pts.shape[2] != 3:
        raise ValueError(f'Expected batched points with shape (B, N, 3), got {pts.shape}')
    return pts

def _as_qpoints_numpy(qpts) -> np.ndarray:
    if isinstance(qpts, torch.Tensor):
        qpts = qpts.detach().cpu().numpy()
    qpts = np.ascontiguousarray(qpts, dtype=np.int32)
    if qpts.ndim != 2 or qpts.shape[1] != 3:
        raise ValueError(f'Expected quantized points with shape (N, 3), got {qpts.shape}')
    if np.any(qpts < 0):
        raise ValueError('Expected non-negative quantized coordinates')
    return qpts

def _stats_from_dict(result: dict) -> BitExitFPSStats:
    return BitExitFPSStats(distance_evals=int(result['distance_evals']), full_distance_evals=int(result['full_distance_evals']), bitexit_skips=int(result['bitexit_skips']), skip_ratio=float(result['skip_ratio']), preprocess_ms=float(result['preprocess_ms']), fps_ms=float(result['fps_ms']), bits=int(result['bits']), kernel_mode=str(result.get('kernel_mode', '')), cooperative_used=bool(result.get('cooperative_used', False)), n_blocks=int(result.get('n_blocks', 0)), resident_blocks_limit=int(result.get('resident_blocks_limit', 0)))

def _load_bitexit_cpu_ext():
    try:
        import _fps_curve_cpp as _ext
    except ImportError as exc:
        raise ImportError(_CPU_EXT_ERR) from exc
    return _ext

def _load_bitexit_cuda_ext():
    try:
        import _fps_curve_cuda as _ext
    except ImportError as exc:
        raise ImportError(_CUDA_EXT_ERR) from exc
    return _ext

def _finalize_bitexit_result(result: dict, *, return_stats: bool):
    raw_indices = result['indices']
    if isinstance(raw_indices, torch.Tensor):
        indices = raw_indices.to(dtype=torch.int64)
    else:
        indices = np.asarray(raw_indices, dtype=np.int64)
    if not return_stats:
        return indices
    return BitExitFPSResult(indices=indices, stats=_stats_from_dict(result))

def _normalize_bits_hint(bits: int | None) -> int:
    return -1 if bits is None else int(bits)

def bitexit_FPS_cpu(pts, n_samples: int, bits: int=12, start_idx: int=0, return_stats: bool=False):
    _ext = _load_bitexit_cpu_ext()
    result = _ext.bitexit_fps_cpp(_as_points_numpy(pts), int(n_samples), int(bits), int(start_idx))
    return _finalize_bitexit_result(result, return_stats=return_stats)

def bitexit_FPS_cuda(pts, n_samples: int, bits: int=12, start_idx: int=0, return_stats: bool=False, return_tensor: bool=False):
    _ext = _load_bitexit_cuda_ext()
    if isinstance(pts, torch.Tensor) and pts.is_cuda:
        result = _ext.bitexit_fps_cuda_tensor(pts.detach().contiguous().float(), int(n_samples), int(bits), int(start_idx))
    else:
        result = _ext.bitexit_fps_cuda(_as_points_numpy(pts), int(n_samples), int(bits), int(start_idx))
    out = _finalize_bitexit_result(result, return_stats=return_stats)
    if return_tensor and isinstance(out, np.ndarray):
        return torch.as_tensor(out, dtype=torch.int64, device='cuda')
    return out

def bitexit_FPS_cuda_batch(pts, n_samples: int, bits: int=12, start_idx: int=0, return_stats: bool=False):
    _ext = _load_bitexit_cuda_ext()
    result = _ext.bitexit_fps_cuda_batch(_as_points_numpy_batch(pts), int(n_samples), int(bits), int(start_idx))
    return _finalize_bitexit_result(result, return_stats=return_stats)

def bitexit_v2_FPS_cpu(pts, n_samples: int, bits: int=20, start_idx: int=0, return_stats: bool=False):
    _ext = _load_bitexit_cpu_ext()
    result = _ext.bitexit_v2_fps_cpp(_as_points_numpy(pts), int(n_samples), int(bits), int(start_idx))
    return _finalize_bitexit_result(result, return_stats=return_stats)

def bitexit_v2_FPS_cuda(pts, n_samples: int, bits: int=20, start_idx: int=0, return_stats: bool=False, return_tensor: bool=False):
    if isinstance(pts, torch.Tensor) and pts.is_cuda:
        qpts = quantize_xyz_torch(pts.detach(), bits=int(bits))
        return bitexit_v2_qfps_cuda(qpts, n_samples, bits=bits, start_idx=start_idx, return_stats=return_stats, return_tensor=return_tensor)
    _ext = _load_bitexit_cuda_ext()
    result = _ext.bitexit_v2_fps_cuda(_as_points_numpy(pts), int(n_samples), int(bits), int(start_idx))
    return _finalize_bitexit_result(result, return_stats=return_stats)

def bitexit_v2_qfps_cpu(qpts, n_samples: int, bits: int | None=None, start_idx: int=0, return_stats: bool=False):
    _ext = _load_bitexit_cpu_ext()
    _ = bits
    result = _ext.bitexit_v2_qfps_cpp(_as_qpoints_numpy(qpts), int(n_samples), int(start_idx))
    return _finalize_bitexit_result(result, return_stats=return_stats)

def bitexit_v2_qfps_cuda(qpts, n_samples: int, bits: int | None=None, start_idx: int=0, return_stats: bool=False, return_tensor: bool=False):
    _ext = _load_bitexit_cuda_ext()
    if isinstance(qpts, torch.Tensor) and qpts.is_cuda:
        q = qpts.detach()
        if q.dtype != torch.int32:
            raise ValueError(f'Expected CUDA quantized tensor with dtype int32, got {q.dtype}')
        if q.ndim != 2 or q.shape[1] != 3:
            raise ValueError(f'Expected CUDA quantized tensor with shape (N, 3), got {tuple(q.shape)}')
        bits_hint = _normalize_bits_hint(bits)
        result = _ext.bitexit_v2_qfps_cuda_tensor(q.contiguous(), int(n_samples), bits_hint, int(start_idx))
    else:
        bits_hint = _normalize_bits_hint(bits)
        result = _ext.bitexit_v2_qfps_cuda(_as_qpoints_numpy(qpts), int(n_samples), bits_hint, int(start_idx))
    out = _finalize_bitexit_result(result, return_stats=return_stats)
    if return_tensor and isinstance(out, np.ndarray):
        return torch.as_tensor(out, dtype=torch.int64, device='cuda')
    return out
