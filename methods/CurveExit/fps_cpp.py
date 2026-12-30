import os, sys
from dataclasses import dataclass
import numpy as np
_this_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _this_dir not in sys.path:
    sys.path.insert(0, _this_dir)
try:
    import _fps_curve_cpp as _ext
    _AVAILABLE = True
except ImportError:
    _AVAILABLE = False

@dataclass(frozen=True)
class BucketFPSStats:
    distance_evals: int
    full_distance_evals: int
    updated_buckets: int
    pruned_super_buckets: int
    pruned_buckets: int
    prune_ratio: float
    total_ms: float

@dataclass(frozen=True)
class BucketFPSResult:
    indices: np.ndarray
    stats: BucketFPSStats

def bucket_fps_cpp(pts, n_samples: int, curve: str='hilbert', bucket_size: int=64, start_idx: int=0, bits: int=10):
    if not _AVAILABLE:
        raise ImportError('_fps_curve_cpp not found. Build it first:\n  python setup.py build_ext --inplace')
    if hasattr(pts, 'numpy'):
        pts = pts.numpy()
    pts = np.ascontiguousarray(pts, dtype=np.float32)
    return _ext.bucket_fps_cpp(pts, n_samples, curve, bucket_size, start_idx, bits)

def bucket_fps_cpp_with_stats(pts, n_samples: int, curve: str='hilbert', bucket_size: int=64, start_idx: int=0, bits: int=10) -> BucketFPSResult:
    if not _AVAILABLE or not hasattr(_ext, 'bucket_fps_cpp_stats'):
        raise ImportError('_fps_curve_cpp.bucket_fps_cpp_stats not found. Build it first:\n  python setup.py build_ext --inplace')
    if hasattr(pts, 'numpy'):
        pts = pts.numpy()
    pts = np.ascontiguousarray(pts, dtype=np.float32)
    result = _ext.bucket_fps_cpp_stats(pts, n_samples, curve, bucket_size, start_idx, bits)
    indices = np.asarray(result['indices'], dtype=np.int64)
    stats = BucketFPSStats(distance_evals=int(result['distance_evals']), full_distance_evals=int(result['full_distance_evals']), updated_buckets=int(result['updated_buckets']), pruned_super_buckets=int(result['pruned_super_buckets']), pruned_buckets=int(result['pruned_buckets']), prune_ratio=float(result['prune_ratio']), total_ms=float(result['total_ms']))
    return BucketFPSResult(indices=indices, stats=stats)
