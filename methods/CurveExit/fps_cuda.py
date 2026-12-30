import os, sys
from dataclasses import dataclass
import numpy as np
import torch
_this_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _this_dir not in sys.path:
    sys.path.insert(0, _this_dir)
try:
    import _fps_curve_cuda as _ext
    _AVAILABLE = True
except ImportError:
    _AVAILABLE = False

@dataclass(frozen=True)
class OctreeCudaStats:
    distance_evals: int
    full_distance_evals: int
    visited_nodes: int
    pruned_nodes: int
    leaf_updates: int
    prune_ratio: float
    preprocess_ms: float
    fps_ms: float

@dataclass(frozen=True)
class OctreeCudaResult:
    indices: np.ndarray
    stats: OctreeCudaStats

def bucket_fps_cuda(pts, n_samples: int, curve: str='hilbert', bucket_size: int=64, start_idx: int=0, bits: int=10):
    if not _AVAILABLE:
        raise ImportError('_fps_curve_cuda not found. Build it first:\n  python setup_cuda.py build_ext --inplace')
    if hasattr(pts, 'numpy'):
        pts = pts.numpy()
    pts = np.ascontiguousarray(pts, dtype=np.float32)
    return _ext.bucket_fps_cuda(pts, n_samples, curve, bucket_size, start_idx, bits)

def bucket_fps_cuda_tensor(pts, n_samples: int, curve: str='hilbert', bucket_size: int=64, start_idx: int=0, bits: int=10):
    if not _AVAILABLE or not hasattr(_ext, 'bucket_fps_cuda_tensor'):
        raise ImportError('_fps_curve_cuda.bucket_fps_cuda_tensor not found. Build it first:\n  python setup_cuda.py build_ext --inplace')
    if not isinstance(pts, torch.Tensor):
        pts = torch.as_tensor(np.ascontiguousarray(pts, dtype=np.float32), device='cuda')
    if not pts.is_cuda:
        pts = pts.cuda()
    pts = pts.detach().contiguous().float()
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f'Expected points with shape (N, 3), got {tuple(pts.shape)}')
    return _ext.bucket_fps_cuda_tensor(pts, n_samples, curve, bucket_size, start_idx, bits)

def bucket_fps_cuda_batch(pts, n_samples: int, curve: str='hilbert', bucket_size: int=64, start_idx: int=0, bits: int=10):
    if not _AVAILABLE or not hasattr(_ext, 'bucket_fps_cuda_batch'):
        raise ImportError('_fps_curve_cuda.bucket_fps_cuda_batch not found. Build it first:\n  python setup_cuda.py build_ext --inplace')
    if hasattr(pts, 'detach'):
        pts = pts.detach().cpu().numpy()
    elif hasattr(pts, 'numpy'):
        pts = pts.numpy()
    pts = np.ascontiguousarray(pts, dtype=np.float32)
    if pts.ndim != 3 or pts.shape[2] != 3:
        raise ValueError(f'Expected points with shape (B, N, 3), got {pts.shape}')
    return _ext.bucket_fps_cuda_batch(pts, n_samples, curve, bucket_size, start_idx, bits)

def bucket_fps_cuda_persistent(pts, n_samples: int, curve: str='hilbert', bucket_size: int=64, start_idx: int=0, bits: int=10):
    if not _AVAILABLE or not hasattr(_ext, 'bucket_fps_cuda_persistent'):
        raise ImportError('_fps_curve_cuda.bucket_fps_cuda_persistent not found. Build it first:\n  python setup_cuda.py build_ext --inplace')
    if hasattr(pts, 'detach'):
        pts = pts.detach().cpu().numpy()
    elif hasattr(pts, 'numpy'):
        pts = pts.numpy()
    pts = np.ascontiguousarray(pts, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f'Expected points with shape (N, 3), got {pts.shape}')
    return _ext.bucket_fps_cuda_persistent(pts, n_samples, curve, bucket_size, start_idx, bits)

def should_use_bucket_persistent(n_points: int, n_samples: int, bucket_size: int=64) -> bool:
    n_buckets = (int(n_points) + int(bucket_size) - 1) // int(bucket_size)
    return n_buckets <= 256 and int(n_samples) >= 768

def bucket_fps_cuda_hybrid(pts, n_samples: int, curve: str='hilbert', bucket_size: int=64, start_idx: int=0, bits: int=10):
    if hasattr(pts, 'detach'):
        arr = pts.detach().cpu().numpy()
    elif hasattr(pts, 'numpy'):
        arr = pts.numpy()
    else:
        arr = pts
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f'Expected points with shape (N, 3), got {arr.shape}')
    if should_use_bucket_persistent(arr.shape[0], n_samples, bucket_size):
        return bucket_fps_cuda_persistent(arr, n_samples, curve=curve, bucket_size=bucket_size, start_idx=start_idx, bits=bits)
    return bucket_fps_cuda(arr, n_samples, curve=curve, bucket_size=bucket_size, start_idx=start_idx, bits=bits)

def octree_fps_cuda(pts, n_samples: int, leaf_size: int=32, max_depth: int=10, start_idx: int=0, return_stats: bool=False, return_tensor: bool=False):
    if not _AVAILABLE or not hasattr(_ext, 'octree_fps_cuda'):
        raise ImportError('_fps_curve_cuda.octree_fps_cuda not found. Build it first:\n  python setup_cuda.py build_ext --inplace')
    if isinstance(pts, torch.Tensor) and pts.is_cuda:
        tensor_entry = _ext.octree_fps_cuda_strict_tensor if hasattr(_ext, 'octree_fps_cuda_strict_tensor') else getattr(_ext, 'octree_fps_cuda_tensor', None)
        if tensor_entry is None:
            raise ImportError('_fps_curve_cuda.octree_fps_cuda_strict_tensor not found. Build it first:\n  python setup_cuda.py build_ext --inplace')
        result = tensor_entry(pts.detach().contiguous().float(), n_samples, leaf_size, max_depth, start_idx)
        indices = result['indices'].to(dtype=torch.int64)
        if not return_stats:
            return indices if return_tensor else indices.detach().cpu().numpy().astype(np.int64, copy=False)
        stats = OctreeCudaStats(distance_evals=int(result['distance_evals']), full_distance_evals=int(result['full_distance_evals']), visited_nodes=int(result['visited_nodes']), pruned_nodes=int(result['pruned_nodes']), leaf_updates=int(result['leaf_updates']), prune_ratio=float(result['prune_ratio']), preprocess_ms=float(result['preprocess_ms']), fps_ms=float(result['fps_ms']))
        return OctreeCudaResult(indices=indices, stats=stats)
    if hasattr(pts, 'numpy'):
        pts = pts.numpy()
    pts = np.ascontiguousarray(pts, dtype=np.float32)
    result = _ext.octree_fps_cuda(pts, n_samples, leaf_size, max_depth, start_idx)
    indices = np.asarray(result['indices'], dtype=np.int64)
    if not return_stats:
        return indices
    stats = OctreeCudaStats(distance_evals=int(result['distance_evals']), full_distance_evals=int(result['full_distance_evals']), visited_nodes=int(result['visited_nodes']), pruned_nodes=int(result['pruned_nodes']), leaf_updates=int(result['leaf_updates']), prune_ratio=float(result['prune_ratio']), preprocess_ms=float(result['preprocess_ms']), fps_ms=float(result['fps_ms']))
    return OctreeCudaResult(indices=indices, stats=stats)
