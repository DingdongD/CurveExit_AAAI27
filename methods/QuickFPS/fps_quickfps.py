from __future__ import annotations
import os
import time
from dataclasses import dataclass
import numpy as np
import torch
from ._quickfps_cuda_strict import get_quickfps_cuda_strict
try:
    import fpsample as _fpsample
except ImportError:
    _fpsample = None
try:
    import _fps_curve_cpp as _curve_cpp
except ImportError:
    _curve_cpp = None

@dataclass(frozen=True)
class QuickFPSPruningStats:
    distance_evals: int
    full_distance_evals: int
    bucket_updates: int
    skipped_bucket_updates: int
    prune_ratio: float
    preprocess_ms: float
    fps_ms: float
    memory_ops: int = 0
    mult_ops: int = 0
    visited_ratio: float = 0.0

@dataclass(frozen=True)
class QuickFPSPruningResult:
    indices: np.ndarray
    stats: QuickFPSPruningStats

def _map_points_to_input_indices(pts_np: np.ndarray, sampled_points: np.ndarray) -> np.ndarray:
    sampled_points = np.atleast_2d(np.asarray(sampled_points, dtype=np.float32))
    try:
        from scipy.spatial import cKDTree
        _dist, idx = cKDTree(pts_np).query(sampled_points, k=1)
        return np.asarray(idx, dtype=np.int64)
    except ImportError:
        pass
    out = np.empty((sampled_points.shape[0],), dtype=np.int64)
    chunk = max(1, min(sampled_points.shape[0], 4096))
    for start in range(0, sampled_points.shape[0], chunk):
        stop = min(start + chunk, sampled_points.shape[0])
        diff = sampled_points[start:stop, None, :] - pts_np[None, :, :]
        out[start:stop] = np.argmin(np.sum(diff * diff, axis=2), axis=1)
    return out

@dataclass(frozen=True)
class _QuickFPSBackendSpec:
    name: str
    default_variant: str
    default_bucket_param: int
    param_name: str
    supports_start_idx: bool
    approximate: bool = True
_BACKEND_SPECS = {'cpu': _QuickFPSBackendSpec(name='cpu', default_variant='kdline', default_bucket_param=6, param_name='h', supports_start_idx=True, approximate=False), 'cuda': _QuickFPSBackendSpec(name='cuda', default_variant='kdline', default_bucket_param=8, param_name='kd_high', supports_start_idx=True, approximate=False)}

def _as_points_numpy(pts) -> np.ndarray:
    if isinstance(pts, torch.Tensor):
        pts = pts.detach().cpu().numpy()
    pts = np.ascontiguousarray(pts, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f'Expected points with shape (N, 3), got {pts.shape}')
    return pts

def _as_points_cuda_tensor(pts) -> torch.Tensor:
    if isinstance(pts, torch.Tensor):
        tensor = pts.detach()
        if tensor.ndim != 2 or tensor.shape[1] != 3:
            raise ValueError(f'Expected points with shape (N, 3), got {tuple(tensor.shape)}')
        if tensor.dtype != torch.float32:
            tensor = tensor.float()
        if not tensor.is_cuda:
            tensor = tensor.cuda()
        return tensor.contiguous()
    pts_np = _as_points_numpy(pts)
    return torch.from_numpy(pts_np).cuda().contiguous()

def _select_split_dim_from_points(pts_np: np.ndarray, idx: np.ndarray) -> int:
    subset = pts_np[idx]
    ranges = subset.max(axis=0) - subset.min(axis=0)
    return int(np.argmax(ranges))

def _partition_bucket_mean(pts_np: np.ndarray, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if len(idx) <= 1:
        return (idx.copy(), np.empty((0,), dtype=np.int64))
    split_dim = _select_split_dim_from_points(pts_np, idx)
    coords = pts_np[idx, split_dim]
    split_value = float(coords.mean())
    left_mask = coords <= split_value
    left = idx[left_mask]
    right = idx[~left_mask]
    if len(left) == 0 or len(right) == 0:
        order = np.argsort(coords, kind='stable')
        ordered = idx[order]
        split_at = max(1, min(len(ordered) - 1, len(ordered) // 2))
        left = ordered[:split_at]
        right = ordered[split_at:]
    return (np.asarray(left, dtype=np.int64), np.asarray(right, dtype=np.int64))

def _build_bucket_tree_mean(pts_np: np.ndarray, h: int) -> list[np.ndarray]:
    buckets = [np.arange(pts_np.shape[0], dtype=np.int64)]
    for _level in range(h):
        next_level = []
        for idx in buckets:
            if len(idx) <= 1:
                next_level.append(idx.copy())
                continue
            left, right = _partition_bucket_mean(pts_np, idx)
            if len(left) > 0:
                next_level.append(left)
            if len(right) > 0:
                next_level.append(right)
        buckets = next_level
    return buckets

def _aabb_lower_bound_sq(point: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    return float(np.square(np.maximum(point, upper) - upper).sum() + np.square(lower - np.minimum(point, lower)).sum())

def _quickfps_cpu_pruned_impl(pts, k: int, h: int=6, start_idx: int=0, return_stats: bool=False) -> np.ndarray:
    pts_np = _as_points_numpy(pts)
    n_points = pts_np.shape[0]
    if not 0 <= start_idx < n_points:
        raise ValueError(f'start_idx must be in [0, {n_points}), got {start_idx}')
    t0 = time.perf_counter()
    buckets = _build_bucket_tree_mean(pts_np, h=h)
    if not buckets:
        empty = np.empty((0,), dtype=np.int64)
        if return_stats:
            return QuickFPSPruningResult(empty, QuickFPSPruningStats(0, 0, 0, 0, 0.0, 0.0, 0.0))
        return empty
    bucket_up = np.stack([pts_np[idx].max(axis=0) for idx in buckets], axis=0)
    bucket_down = np.stack([pts_np[idx].min(axis=0) for idx in buckets], axis=0)
    preprocess_ms = (time.perf_counter() - t0) * 1000.0
    dist_temp = np.full((n_points,), 1e+20, dtype=np.float64)
    bucket_best_idx = np.full((len(buckets),), -1, dtype=np.int64)
    bucket_best_dist = np.full((len(buckets),), 1e+20, dtype=np.float64)
    selected = np.empty((k,), dtype=np.int64)
    selected[0] = start_idx
    distance_evals = 0
    bucket_updates = 0
    skipped_bucket_updates = 0

    def _refresh_bucket(bucket_id: int, origin: np.ndarray) -> None:
        nonlocal distance_evals, bucket_updates
        idx = buckets[bucket_id]
        d = np.square(pts_np[idx] - origin).sum(axis=1)
        distance_evals += int(idx.size)
        bucket_updates += 1
        dist_temp[idx] = np.minimum(dist_temp[idx], d)
        local = int(np.argmax(dist_temp[idx]))
        bucket_best_idx[bucket_id] = int(idx[local])
        bucket_best_dist[bucket_id] = float(dist_temp[idx[local]])
    seed = pts_np[start_idx]
    t1 = time.perf_counter()
    for bucket_id in range(len(buckets)):
        _refresh_bucket(bucket_id, seed)
    for out_idx in range(1, k):
        winner_bucket = int(np.argmax(bucket_best_dist))
        winner_idx = int(bucket_best_idx[winner_bucket])
        selected[out_idx] = winner_idx
        origin = pts_np[winner_idx]
        for bucket_id in range(len(buckets)):
            last_dist = bucket_best_dist[bucket_id]
            best_idx = bucket_best_idx[bucket_id]
            best_point = pts_np[best_idx]
            cur_dist = float(np.square(origin - best_point).sum())
            bound_dist = _aabb_lower_bound_sq(origin, bucket_down[bucket_id], bucket_up[bucket_id])
            if cur_dist <= last_dist or bound_dist < last_dist:
                _refresh_bucket(bucket_id, origin)
            else:
                skipped_bucket_updates += 1
    fps_ms = (time.perf_counter() - t1) * 1000.0
    if return_stats:
        full = int(n_points * k)
        return QuickFPSPruningResult(selected, QuickFPSPruningStats(distance_evals=int(distance_evals), full_distance_evals=full, bucket_updates=int(bucket_updates), skipped_bucket_updates=int(skipped_bucket_updates), prune_ratio=1.0 - distance_evals / full if full > 0 else 0.0, preprocess_ms=float(preprocess_ms), fps_ms=float(fps_ms)))
    return selected

def quickfps_cpu_pruned_with_stats(pts, k: int, h: int=6, start_idx: int=0) -> QuickFPSPruningResult:
    return _quickfps_cpu_pruned_impl(pts, k, h=h, start_idx=start_idx, return_stats=True)

def quickfps_cpu_cpp_with_stats(pts, k: int, h: int=6, start_idx: int=0) -> QuickFPSPruningResult:
    if _curve_cpp is None or not hasattr(_curve_cpp, 'quickfps_kdline_cpp'):
        raise ImportError('_fps_curve_cpp.quickfps_kdline_cpp not found. Run: python setup.py build_ext --inplace')
    pts_np = _as_points_numpy(pts)
    result = _curve_cpp.quickfps_kdline_cpp(pts_np, int(k), int(h), int(start_idx))
    indices = np.asarray(result['indices'], dtype=np.int64)
    stats = QuickFPSPruningStats(distance_evals=int(result['distance_evals']), full_distance_evals=int(result['full_distance_evals']), bucket_updates=int(result['bucket_updates']), skipped_bucket_updates=int(result['skipped_bucket_updates']), prune_ratio=float(result['prune_ratio']), preprocess_ms=float(result['preprocess_ms']), fps_ms=float(result['fps_ms']), memory_ops=int(result['memory_ops']), mult_ops=int(result['mult_ops']), visited_ratio=float(result['visited_ratio']))
    return QuickFPSPruningResult(indices, stats)

def get_quickfps_backend(backend: str) -> dict:
    spec = _BACKEND_SPECS.get(backend.lower())
    if spec is None:
        raise ValueError(f"Unknown QuickFPS backend '{backend}'. Choose from: " + ', '.join(sorted(_BACKEND_SPECS)))
    return {'backend': spec.name, 'default_variant': spec.default_variant, 'default_bucket_param': spec.default_bucket_param, 'param_name': spec.param_name, 'supports_start_idx': spec.supports_start_idx, 'approximate': spec.approximate}

def _quickfps_cpu_impl(pts, k: int, variant: str='kdline', split_rule: str='mean', h: int=6, start_idx: int=0, aggressive_pruning: bool | None=None) -> np.ndarray:
    pts_np = _as_points_numpy(pts)
    variant = variant.lower()
    split_rule = split_rule.lower()
    if aggressive_pruning:
        if variant != 'kdline':
            raise ValueError("QuickFPS CPU aggressive pruning is only supported for variant='kdline'")
        if split_rule != 'mean':
            raise ValueError("QuickFPS CPU aggressive pruning currently supports split_rule='mean' only")
        return _quickfps_cpu_pruned_impl(pts_np, k, h=h, start_idx=start_idx)
    if variant == 'kdline' and split_rule == 'mean':
        return quickfps_cpu_cpp_with_stats(pts_np, k, h=h, start_idx=start_idx).indices
    if _fpsample is None:
        raise ImportError('fpsample not installed; only mean-split kdline is available through FPSBench C++')
    if split_rule not in {'mean', 'median'}:
        raise ValueError(f"Unknown QuickFPS CPU split_rule '{split_rule}'. Choose from: mean, median")
    if variant == 'kdtree':
        fn_name = 'bucket_fps_kdtree_sampling' if split_rule == 'mean' else 'bucket_fps_kdtree_sampling_median'
        if not hasattr(_fpsample, fn_name):
            raise ImportError(f"fpsample missing '{fn_name}'; rebuild/install median split variant")
        fn = getattr(_fpsample, fn_name)
        return np.asarray(fn(pts_np, k, start_idx=start_idx), dtype=np.int64)
    if variant == 'kdline':
        fn_name = 'bucket_fps_kdline_sampling' if split_rule == 'mean' else 'bucket_fps_kdline_sampling_median'
        if not hasattr(_fpsample, fn_name):
            raise ImportError(f"fpsample missing '{fn_name}'; rebuild/install median split variant")
        fn = getattr(_fpsample, fn_name)
        return np.asarray(fn(pts_np, k, h, start_idx=start_idx), dtype=np.int64)
    raise ValueError(f"Unknown QuickFPS CPU variant '{variant}'. Choose from: kdtree, kdline")

def _quickfps_cuda_impl(pts, k: int, kd_high: int=8, start_idx: int=0) -> np.ndarray:
    if not 1 <= int(kd_high) <= 10:
        raise ValueError('QuickFPS CUDA kd_high must be in [1, 10]')
    pts_gpu = _as_points_cuda_tensor(pts)
    if pts_gpu.ndim != 2:
        raise ValueError(f'Expected points with shape (N, 3), got {tuple(pts_gpu.shape)}')
    mod = get_quickfps_cuda_strict()
    n = int(pts_gpu.shape[0])
    if not 0 <= int(start_idx) < n:
        raise ValueError(f'start_idx must be in [0, {n}), got {start_idx}')
    if hasattr(mod, 'quickfps_indices_wrapper'):
        sampled_idx = torch.empty((int(k),), dtype=torch.int32, device=pts_gpu.device)
        mod.quickfps_indices_wrapper(n, int(k), int(kd_high), int(start_idx), pts_gpu, sampled_idx)
        return sampled_idx.detach().cpu().numpy().astype(np.int64)
    sampled = torch.empty((int(k), 3), dtype=torch.float32, device=pts_gpu.device)
    mod.quickfps_points_wrapper(n, int(k), int(kd_high), int(start_idx), pts_gpu, sampled)
    sampled_np = sampled.detach().cpu().numpy()
    return _map_points_to_input_indices(_as_points_numpy(pts), sampled_np)

def quickfps(pts, k: int, backend: str='cuda', variant: str | None=None, split_rule: str='mean', bucket_param: int | None=None, start_idx: int=0, aggressive_pruning: bool | None=None, return_meta: bool=False):
    info = get_quickfps_backend(backend)
    backend = info['backend']
    variant = (variant or info['default_variant']).lower()
    split_rule = split_rule.lower()
    bucket_param = info['default_bucket_param'] if bucket_param is None else int(bucket_param)
    if backend == 'cuda' and split_rule != 'mean':
        raise ValueError("QuickFPS backend 'cuda' only supports split_rule='mean'")
    pruning_stats = None
    implementation = None
    if backend == 'cpu':
        if variant == 'kdline' and split_rule == 'mean' and (not aggressive_pruning):
            pruned = quickfps_cpu_cpp_with_stats(pts, k, h=bucket_param, start_idx=start_idx)
            result = pruned.indices
            pruning_stats = pruned.stats
            implementation = 'vd4fps_cpp_mean_kdline'
        elif aggressive_pruning:
            pruned = quickfps_cpu_pruned_with_stats(pts, k, h=bucket_param, start_idx=start_idx)
            result = pruned.indices
            pruning_stats = pruned.stats
            implementation = 'vd4fps_python_mean_kdline'
        else:
            result = _quickfps_cpu_impl(pts, k, variant=variant, split_rule=split_rule, h=bucket_param, start_idx=start_idx, aggressive_pruning=aggressive_pruning)
            implementation = 'fpsample'
    elif backend == 'cuda':
        result = _quickfps_cuda_impl(pts, k, kd_high=bucket_param, start_idx=start_idx)
        implementation = 'official_cuda'
    meta = {'backend': backend, 'variant': variant, 'split_rule': split_rule, 'bucket_param': bucket_param, 'param_name': info['param_name'], 'supports_start_idx': info['supports_start_idx'], 'approximate': info['approximate'], 'implementation': implementation, 'aggressive_pruning': bool(backend == 'cpu' and split_rule == 'mean' and bool(aggressive_pruning)), 'distance_evals': pruning_stats.distance_evals if pruning_stats is not None else None, 'full_distance_evals': pruning_stats.full_distance_evals if pruning_stats is not None else None, 'bucket_updates': pruning_stats.bucket_updates if pruning_stats is not None else None, 'skipped_bucket_updates': pruning_stats.skipped_bucket_updates if pruning_stats is not None else None, 'prune_ratio': pruning_stats.prune_ratio if pruning_stats is not None else None, 'memory_ops': pruning_stats.memory_ops if pruning_stats is not None else None, 'mult_ops': pruning_stats.mult_ops if pruning_stats is not None else None, 'visited_ratio': pruning_stats.visited_ratio if pruning_stats is not None else None}
    return (result, meta) if return_meta else result

def quickfps_batch(pts: torch.Tensor, k: int, backend: str='cuda', variant: str='kdline', split_rule: str='mean', kd_high: int=8, h: int=6, start_idx: int=0, aggressive_pruning: bool | None=None) -> torch.Tensor:
    if isinstance(pts, np.ndarray):
        pts = torch.from_numpy(pts)
    squeeze = False
    if pts.ndim == 2:
        pts = pts.unsqueeze(0)
        squeeze = True
    results = []
    backend = backend.lower()
    bucket_param = h if backend == 'cpu' else kd_high
    for b in range(pts.shape[0]):
        pc = pts[b].contiguous()
        if backend == 'cpu':
            pc = pc.float().cpu().numpy()
        idx = quickfps(pc, k, backend=backend, variant=variant, split_rule=split_rule, bucket_param=bucket_param, start_idx=start_idx, aggressive_pruning=aggressive_pruning if backend == 'cpu' else False)
        results.append(torch.from_numpy(np.asarray(idx, dtype=np.int64)))
    out = torch.stack(results, dim=0)
    return out.squeeze(0) if squeeze else out

def quickfps_timed(pts_np: np.ndarray, k: int, backend: str='cuda', variant: str='kdline', split_rule: str='mean', kd_high: int=8, h: int=6, start_idx: int=0, aggressive_pruning: bool | None=None, warmup: int=2, repeats: int=5):
    backend = backend.lower()
    bucket_param = h if backend == 'cpu' else kd_high
    runner = lambda pc, kk: quickfps(pc, kk, backend=backend, variant=variant, split_rule=split_rule, bucket_param=bucket_param, start_idx=start_idx, aggressive_pruning=aggressive_pruning if backend == 'cpu' else False)
    for _ in range(warmup):
        runner(pts_np, k)
    elapsed = []
    result = None
    for _ in range(repeats):
        if backend == 'cuda':
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        result = runner(pts_np, k)
        if backend == 'cuda':
            torch.cuda.synchronize()
        elapsed.append((time.perf_counter() - t0) * 1000.0)
    return (result, float(sum(elapsed) / len(elapsed)))
