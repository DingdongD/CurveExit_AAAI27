from __future__ import annotations
import time
from dataclasses import dataclass
import numpy as np
try:
    import _fps_curve_cpp as _cpp_ext
    _CPP_AVAILABLE = True
except ImportError:
    _cpp_ext = None
    _CPP_AVAILABLE = False

@dataclass(frozen=True)
class OctreePruningStats:
    distance_evals: int
    full_distance_evals: int
    visited_nodes: int
    pruned_nodes: int
    leaf_updates: int
    prune_ratio: float
    preprocess_ms: float
    fps_ms: float

@dataclass(frozen=True)
class OctreeFPSResult:
    indices: np.ndarray
    stats: OctreePruningStats

@dataclass
class _Node:
    indices: np.ndarray
    bbox_min: np.ndarray
    bbox_max: np.ndarray
    children: list['_Node']
    max_dist: np.float32

    @property
    def is_leaf(self) -> bool:
        return not self.children

def _validate_points(pts) -> np.ndarray:
    pts_np = np.ascontiguousarray(pts, dtype=np.float32)
    if pts_np.ndim != 2 or pts_np.shape[1] != 3:
        raise ValueError(f'Expected points with shape (N, 3), got {pts_np.shape}')
    return pts_np

def _bbox_lower_sq(ref: np.ndarray, bbox_min: np.ndarray, bbox_max: np.ndarray) -> np.float32:
    hi = np.maximum(ref - bbox_max, 0.0)
    lo = np.maximum(bbox_min - ref, 0.0)
    return np.float32(np.dot(hi, hi) + np.dot(lo, lo))

def _build_octree(pts: np.ndarray, indices: np.ndarray, leaf_size: int, max_depth: int, depth: int) -> _Node:
    node_pts = pts[indices]
    bbox_min = node_pts.min(axis=0)
    bbox_max = node_pts.max(axis=0)
    if indices.size <= leaf_size or depth >= max_depth:
        return _Node(indices=indices, bbox_min=bbox_min, bbox_max=bbox_max, children=[], max_dist=np.float32(np.inf))
    center = (bbox_min + bbox_max) * np.float32(0.5)
    codes = (node_pts[:, 0] >= center[0]).astype(np.int32) | (node_pts[:, 1] >= center[1]).astype(np.int32) << 1 | (node_pts[:, 2] >= center[2]).astype(np.int32) << 2
    children = []
    for code in range(8):
        child_indices = indices[codes == code]
        if child_indices.size == 0:
            continue
        if child_indices.size == indices.size:
            return _Node(indices=indices, bbox_min=bbox_min, bbox_max=bbox_max, children=[], max_dist=np.float32(np.inf))
        children.append(_build_octree(pts, child_indices, leaf_size, max_depth, depth + 1))
    return _Node(indices=indices, bbox_min=bbox_min, bbox_max=bbox_max, children=children, max_dist=np.float32(np.inf))

def _update_node(node: _Node, pts: np.ndarray, ref: np.ndarray, dist_min: np.ndarray, counters: dict[str, int]) -> np.float32:
    counters['visited_nodes'] += 1
    lower_sq = _bbox_lower_sq(ref, node.bbox_min, node.bbox_max)
    if lower_sq >= node.max_dist:
        counters['pruned_nodes'] += 1
        return node.max_dist
    if node.is_leaf:
        idx = node.indices
        delta = pts[idx] - ref
        d = np.einsum('ij,ij->i', delta, delta, dtype=np.float32)
        dist_min[idx] = np.minimum(dist_min[idx], d)
        counters['distance_evals'] += int(idx.size)
        counters['leaf_updates'] += 1
        node.max_dist = np.max(dist_min[idx]).astype(np.float32)
        return node.max_dist
    max_dist = np.float32(-1.0)
    for child in node.children:
        child_max = _update_node(child, pts, ref, dist_min, counters)
        if child_max > max_dist:
            max_dist = child_max
    node.max_dist = max_dist
    return node.max_dist

def octree_fps_with_stats(pts, n_samples: int, start_idx: int=0, leaf_size: int=32, max_depth: int=10) -> OctreeFPSResult:
    pts_np = _validate_points(pts)
    n_points = int(pts_np.shape[0])
    n_samples = int(n_samples)
    start_idx = int(start_idx)
    leaf_size = int(leaf_size)
    max_depth = int(max_depth)
    if not 1 <= n_samples <= n_points:
        raise ValueError(f'Expected 1 <= n_samples <= N, got {n_samples}, N={n_points}')
    if not 0 <= start_idx < n_points:
        raise ValueError(f'start_idx must be in [0, {n_points}), got {start_idx}')
    if leaf_size < 1:
        raise ValueError(f'leaf_size must be >= 1, got {leaf_size}')
    if max_depth < 0:
        raise ValueError(f'max_depth must be >= 0, got {max_depth}')
    t0 = time.perf_counter()
    root = _build_octree(pts_np, np.arange(n_points, dtype=np.int64), leaf_size, max_depth, 0)
    preprocess_ms = (time.perf_counter() - t0) * 1000.0
    counters = {'distance_evals': 0, 'visited_nodes': 0, 'pruned_nodes': 0, 'leaf_updates': 0}
    dist_min = np.full((n_points,), np.inf, dtype=np.float32)
    selected = np.empty((n_samples,), dtype=np.int64)
    current = start_idx
    t1 = time.perf_counter()
    for i in range(n_samples):
        selected[i] = current
        _update_node(root, pts_np, pts_np[current], dist_min, counters)
        dist_min[current] = np.float32(-1.0)
        current = int(np.argmax(dist_min))
    fps_ms = (time.perf_counter() - t1) * 1000.0
    full = int(n_points * n_samples)
    distance_evals = int(counters['distance_evals'])
    stats = OctreePruningStats(distance_evals=distance_evals, full_distance_evals=full, visited_nodes=int(counters['visited_nodes']), pruned_nodes=int(counters['pruned_nodes']), leaf_updates=int(counters['leaf_updates']), prune_ratio=1.0 - distance_evals / full if full > 0 else 0.0, preprocess_ms=float(preprocess_ms), fps_ms=float(fps_ms))
    return OctreeFPSResult(indices=selected, stats=stats)

def fps_octree(pts, n_samples: int, start_idx: int=0, leaf_size: int=32, max_depth: int=10) -> np.ndarray:
    return octree_fps_with_stats(pts, n_samples, start_idx=start_idx, leaf_size=leaf_size, max_depth=max_depth).indices

def fps_octree_cpp(pts, n_samples: int, start_idx: int=0, leaf_size: int=32, max_depth: int=10, return_stats: bool=False):
    if not _CPP_AVAILABLE:
        raise ImportError('_fps_curve_cpp not found. Run: python setup.py build_ext --inplace')
    pts_np = _validate_points(pts)
    result = _cpp_ext.octree_fps_cpp(pts_np, int(n_samples), int(leaf_size), int(start_idx), int(max_depth))
    indices = np.asarray(result['indices'], dtype=np.int64)
    if not return_stats:
        return indices
    stats = OctreePruningStats(distance_evals=int(result['distance_evals']), full_distance_evals=int(result['full_distance_evals']), visited_nodes=int(result['visited_nodes']), pruned_nodes=int(result['pruned_nodes']), leaf_updates=int(result['leaf_updates']), prune_ratio=float(result['prune_ratio']), preprocess_ms=float(result['preprocess_ms']), fps_ms=float(result['fps_ms']))
    return OctreeFPSResult(indices=indices, stats=stats)
