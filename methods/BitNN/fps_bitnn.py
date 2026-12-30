from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import torch

@dataclass(frozen=True)
class BitNNFPSStats:
    full_distance_evals: int
    bit_steps: int
    full_bit_steps: int
    early_exits: int
    saved_bits: int
    bit_skip_ratio: float
    preprocess_ms: float
    fps_ms: float
    bits: int
    kernel_mode: str = ''
    cooperative_used: bool = False
    n_blocks: int = 0
    resident_blocks_limit: int = 0

@dataclass(frozen=True)
class BitNNFPSResult:
    indices: np.ndarray
    stats: BitNNFPSStats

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

def _stats_from_dict(result: dict) -> BitNNFPSStats:
    return BitNNFPSStats(full_distance_evals=int(result['full_distance_evals']), bit_steps=int(result['bit_steps']), full_bit_steps=int(result['full_bit_steps']), early_exits=int(result['early_exits']), saved_bits=int(result['saved_bits']), bit_skip_ratio=float(result['bit_skip_ratio']), preprocess_ms=float(result['preprocess_ms']), fps_ms=float(result['fps_ms']), bits=int(result['bits']), kernel_mode=str(result.get('kernel_mode', '')), cooperative_used=bool(result.get('cooperative_used', False)), n_blocks=int(result.get('n_blocks', 0)), resident_blocks_limit=int(result.get('resident_blocks_limit', 0)))

def bitnn_FPS_cpu(pts, n_samples: int, bits: int=12, start_idx: int=0, return_stats: bool=False):
    try:
        import _fps_curve_cpp as _ext
    except ImportError as exc:
        raise ImportError('Build _fps_curve_cpp first: python setup.py build_ext --inplace') from exc
    result = _ext.bitnn_fps_cpp(_as_points_numpy(pts), int(n_samples), int(bits), int(start_idx))
    indices = np.asarray(result['indices'], dtype=np.int64)
    if not return_stats:
        return indices
    return BitNNFPSResult(indices=indices, stats=_stats_from_dict(result))

def bitnn_FPS_cuda(pts, n_samples: int, bits: int=12, start_idx: int=0, return_stats: bool=False, return_tensor: bool=False):
    try:
        import _fps_curve_cuda as _ext
    except ImportError as exc:
        raise ImportError('Build _fps_curve_cuda first: python setup_cuda.py build_ext --inplace') from exc
    if isinstance(pts, torch.Tensor) and pts.is_cuda:
        result = _ext.bitnn_fps_cuda_tensor(pts, int(n_samples), int(bits), int(start_idx))
        indices = result['indices'].to(dtype=torch.int64)
        if not return_stats:
            return indices if return_tensor else indices.detach().cpu().numpy().astype(np.int64, copy=False)
        return BitNNFPSResult(indices=indices, stats=_stats_from_dict(result))
    result = _ext.bitnn_fps_cuda(_as_points_numpy(pts), int(n_samples), int(bits), int(start_idx))
    indices = np.asarray(result['indices'], dtype=np.int64)
    if not return_stats:
        return indices
    return BitNNFPSResult(indices=indices, stats=_stats_from_dict(result))

def bitnn_FPS_cuda_batch(pts, n_samples: int, bits: int=16, start_idx: int=0, return_stats: bool=False):
    try:
        import _fps_curve_cuda as _ext
    except ImportError as exc:
        raise ImportError('Build _fps_curve_cuda first: python setup_cuda.py build_ext --inplace') from exc
    result = _ext.bitnn_fps_cuda_batch(_as_points_numpy_batch(pts), int(n_samples), int(bits), int(start_idx))
    indices = np.asarray(result['indices'], dtype=np.int64)
    if not return_stats:
        return indices
    return BitNNFPSResult(indices=indices, stats=_stats_from_dict(result))
