from __future__ import annotations
import os
import sys
import time
from dataclasses import dataclass
import numpy as np
import torch
from methods.Vanilla._pointnet2_batch import get_pointnet2_batch_cuda

@dataclass(frozen=True)
class _FlashFPSBackendSpec:
    name: str
    leaf_samplers: tuple[str, ...]
    has_dedicated_kernel: bool = False
_BACKEND_SPECS = {'cpu': _FlashFPSBackendSpec(name='cpu', leaf_samplers=('vanilla_cpu',), has_dedicated_kernel=True), 'cuda': _FlashFPSBackendSpec(name='cuda', leaf_samplers=('vanilla_cuda',), has_dedicated_kernel=True)}
_pn2_cuda = None
_fps_curve_cuda = None
_fps_curve_cpp = None

def _as_points_numpy(pts) -> np.ndarray:
    if isinstance(pts, torch.Tensor):
        pts = pts.detach().cpu().numpy()
    pts = np.ascontiguousarray(pts, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f'Expected points with shape (N, 3), got {pts.shape}')
    return pts

def _get_pn2_cuda():
    global _pn2_cuda
    if _pn2_cuda is None:
        try:
            _pn2_cuda = get_pointnet2_batch_cuda()
        except Exception as exc:
            raise ImportError('vd4fps_pointnet2_batch_cuda not available for FlashFPS CUDA backend') from exc
    return _pn2_cuda

def _get_fps_curve_cuda():
    global _fps_curve_cuda
    if _fps_curve_cuda is not None:
        return _fps_curve_cuda
    try:
        import _fps_curve_cuda as _ext
    except ImportError:
        _ext = None
    _fps_curve_cuda = _ext
    return _ext

def _get_fps_curve_cpp():
    global _fps_curve_cpp
    if _fps_curve_cpp is not None:
        return _fps_curve_cpp
    try:
        import _fps_curve_cpp as _ext
    except ImportError:
        _ext = None
    _fps_curve_cpp = _ext
    return _ext

def get_flashfps_backend(backend: str) -> dict:
    spec = _BACKEND_SPECS.get(backend.lower())
    if spec is None:
        raise ValueError(f"Unknown FlashFPS backend '{backend}'. Choose from: " + ', '.join(sorted(_BACKEND_SPECS)))
    return {'backend': spec.name, 'leaf_samplers': spec.leaf_samplers, 'has_dedicated_kernel': spec.has_dedicated_kernel}

def _validate_prune_ratio(prune_ratio: float) -> float:
    prune_ratio = float(prune_ratio)
    if not 0.0 <= prune_ratio <= 1.0:
        raise ValueError(f'prune_ratio must be within [0, 1], got {prune_ratio}')
    return prune_ratio

def _plan_flashfps(n_points: int, k: int, keep_ratio: float) -> tuple[int, int, int]:
    if not 1 <= k <= n_points:
        raise ValueError(f'Expected 1 <= k <= N, got k={k}, N={n_points}')
    prefix_size = int(n_points * keep_ratio)
    sample_rate = max(1, n_points // k)
    leaf_k = int(prefix_size / sample_rate)
    actual_k = n_points // sample_rate
    return (prefix_size, leaf_k, actual_k)

def _compose_flashfps_indices(total_points: int, prefix_size: int, target_k: int, leaf_idx: np.ndarray) -> np.ndarray:
    leaf_idx = np.asarray(leaf_idx, dtype=np.int64).reshape(-1)
    selected = set(leaf_idx.tolist())
    remaining = [i for i in range(prefix_size) if i not in selected]
    combined = np.concatenate((leaf_idx, np.asarray(remaining, dtype=np.int64)))
    if combined.shape[0] < target_k:
        tail = np.arange(prefix_size, min(total_points, prefix_size + (target_k - combined.shape[0])), dtype=np.int64)
        combined = np.concatenate((combined, tail))
    return combined[:target_k]

def _compose_flashfps_indices_tensor(total_points: int, prefix_size: int, target_k: int, leaf_idx: torch.Tensor) -> torch.Tensor:
    leaf_idx = leaf_idx.to(dtype=torch.int64).reshape(-1)
    device = leaf_idx.device
    if target_k <= 0:
        return torch.empty((0,), dtype=torch.int64, device=device)
    prefix = torch.arange(prefix_size, dtype=torch.int64, device=device)
    if leaf_idx.numel() > 0:
        remaining_mask = torch.ones((prefix_size,), dtype=torch.bool, device=device)
        remaining_mask[leaf_idx.clamp_(0, max(prefix_size - 1, 0))] = False
        remaining = prefix[remaining_mask]
    else:
        remaining = prefix
    combined = torch.cat((leaf_idx, remaining), dim=0)
    if combined.numel() < target_k:
        tail_end = min(total_points, prefix_size + (target_k - int(combined.numel())))
        tail = torch.arange(prefix_size, tail_end, dtype=torch.int64, device=device)
        combined = torch.cat((combined, tail), dim=0)
    return combined[:target_k]

def _run_cpu_leaf_sampler(pts_np: np.ndarray, leaf_k: int, leaf_sampler: str) -> np.ndarray:
    if leaf_k <= 0:
        return np.empty((0,), dtype=np.int64)
    if leaf_sampler == 'vanilla_cpu':
        pts_np = np.ascontiguousarray(pts_np, dtype=np.float32)
        out = np.empty((int(leaf_k),), dtype=np.int64)
        min_dist = np.full((pts_np.shape[0],), np.inf, dtype=np.float32)
        current = 0
        for step in range(int(leaf_k)):
            out[step] = current
            diff = pts_np - pts_np[current]
            dist = np.sum(diff * diff, axis=1, dtype=np.float32)
            np.minimum(min_dist, dist, out=min_dist)
            min_dist[current] = -1.0
            if step + 1 < int(leaf_k):
                current = int(np.argmax(min_dist))
        return out
    raise ValueError(f"Unknown FlashFPS CPU leaf_sampler '{leaf_sampler}'. Choose from: " + ', '.join(_BACKEND_SPECS['cpu'].leaf_samplers))

def _flashfps_cpu_impl(pts, k: int, keep_ratio: float=0.75, leaf_sampler: str='vanilla_cpu') -> np.ndarray:
    pts_np = _as_points_numpy(pts)
    ext = _get_fps_curve_cpp()
    if ext is not None and hasattr(ext, 'flashfps_cpp') and (leaf_sampler == 'vanilla_cpu'):
        prune_ratio = 1.0 - float(keep_ratio)
        return np.asarray(ext.flashfps_cpp(pts_np, int(k), prune_ratio, 0), dtype=np.int64)
    n_points = pts_np.shape[0]
    prefix_size, leaf_k, actual_k = _plan_flashfps(n_points, k, keep_ratio)
    prefix = np.ascontiguousarray(pts_np[:prefix_size], dtype=np.float32)
    leaf_idx = _run_cpu_leaf_sampler(prefix, leaf_k, leaf_sampler)
    return _compose_flashfps_indices(n_points, prefix_size, min(k, actual_k), leaf_idx)

def _cuda_fps_raw(xyz_gpu: torch.Tensor, npoint: int) -> torch.Tensor:
    m = _get_pn2_cuda()
    batch_size, n_points, _ = xyz_gpu.size()
    output = torch.empty((batch_size, npoint), dtype=torch.int32, device=xyz_gpu.device)
    temp = torch.full((batch_size, n_points), 10000000000.0, dtype=torch.float32, device=xyz_gpu.device)
    m.furthest_point_sampling_wrapper(batch_size, n_points, npoint, xyz_gpu, temp, output)
    return output

def _flashfps_cuda_impl(pts, k: int, keep_ratio: float=0.75) -> np.ndarray:
    pts_np = _as_points_numpy(pts)
    n_points = pts_np.shape[0]
    prune_ratio = 1.0 - float(keep_ratio)
    ext = _get_fps_curve_cuda()
    if ext is not None:
        out = ext.flashfps_cuda_tensor(torch.from_numpy(pts_np).cuda(), int(k), prune_ratio)
        torch.cuda.synchronize(out.device)
        return out.detach().cpu().numpy().astype(np.int64)
    prefix_size, leaf_k, actual_k = _plan_flashfps(n_points, k, keep_ratio)
    if leaf_k > 0 and prefix_size >= leaf_k:
        xyz = torch.from_numpy(pts_np[:prefix_size]).unsqueeze(0).cuda()
        leaf_idx = _cuda_fps_raw(xyz.contiguous(), leaf_k).squeeze(0).cpu().numpy().astype(np.int64)
    else:
        leaf_idx = np.empty((0,), dtype=np.int64)
    return _compose_flashfps_indices(n_points, prefix_size, min(k, actual_k), leaf_idx)

def _flashfps_cuda_tensor_impl(pts, k: int, keep_ratio: float=0.75) -> torch.Tensor:
    if isinstance(pts, np.ndarray):
        pts = torch.from_numpy(np.ascontiguousarray(pts, dtype=np.float32))
    if not isinstance(pts, torch.Tensor):
        raise TypeError(f'Unsupported points type: {type(pts)!r}')
    squeeze = False
    pts_tensor = pts.detach().contiguous().float()
    if pts_tensor.ndim == 2:
        pts_tensor = pts_tensor.unsqueeze(0)
        squeeze = True
    if pts_tensor.ndim != 3 or pts_tensor.shape[-1] != 3:
        raise ValueError(f'Expected points with shape (N, 3) or (B, N, 3), got {tuple(pts_tensor.shape)}')
    if not pts_tensor.is_cuda:
        pts_tensor = pts_tensor.cuda()
    ext = _get_fps_curve_cuda()
    if ext is not None and hasattr(ext, 'flashfps_cuda_tensor'):
        prune_ratio = 1.0 - float(keep_ratio)
        results = [ext.flashfps_cuda_tensor(pts_tensor[batch_idx].contiguous(), int(k), prune_ratio) for batch_idx in range(int(pts_tensor.shape[0]))]
        out = torch.stack(results, dim=0).to(torch.int64)
        return out.squeeze(0) if squeeze else out
    batch_size, n_points, _ = pts_tensor.shape
    prefix_size, leaf_k, actual_k = _plan_flashfps(n_points, k, keep_ratio)
    target_k = min(k, actual_k)
    results = []
    for batch_idx in range(batch_size):
        if leaf_k > 0 and prefix_size >= leaf_k:
            prefix = pts_tensor[batch_idx, :prefix_size, :].unsqueeze(0).contiguous()
            leaf_idx = _cuda_fps_raw(prefix, leaf_k).squeeze(0)
        else:
            leaf_idx = torch.empty((0,), dtype=torch.int64, device=pts_tensor.device)
        results.append(_compose_flashfps_indices_tensor(n_points, prefix_size, target_k, leaf_idx))
    out = torch.stack(results, dim=0).to(torch.int64)
    return out.squeeze(0) if squeeze else out

def flashfps(pts, k: int, backend: str='cuda', prune_ratio: float=0.25, leaf_sampler: str | None=None, return_meta: bool=False):
    info = get_flashfps_backend(backend)
    backend = info['backend']
    prune_ratio = _validate_prune_ratio(prune_ratio)
    keep_ratio = 1.0 - prune_ratio
    if backend == 'cuda':
        leaf_sampler = 'vanilla_cuda'
        result = _flashfps_cuda_impl(pts, k, keep_ratio=keep_ratio)
    else:
        leaf_sampler = leaf_sampler or 'vanilla_cpu'
        result = _flashfps_cpu_impl(pts, k, keep_ratio=keep_ratio, leaf_sampler=leaf_sampler)
    meta = {'backend': backend, 'prune_ratio': prune_ratio, 'keep_ratio': keep_ratio, 'leaf_sampler': leaf_sampler, 'has_dedicated_kernel': info['has_dedicated_kernel']}
    return (result, meta) if return_meta else result

def flashfps_batch(pts: torch.Tensor | np.ndarray, k: int, backend: str='cuda', prune_ratio: float=0.25, leaf_sampler: str | None=None) -> torch.Tensor:
    if isinstance(pts, np.ndarray):
        pts = torch.from_numpy(pts)
    squeeze = False
    if pts.ndim == 2:
        pts = pts.unsqueeze(0)
        squeeze = True
    batch_size, _, dims = pts.shape
    if dims != 3:
        raise ValueError(f'Expected points with shape (B, N, 3), got {tuple(pts.shape)}')
    if backend.lower() == 'cuda':
        input_was_cuda = bool(pts.is_cuda)
        keep_ratio = 1.0 - _validate_prune_ratio(prune_ratio)
        out = _flashfps_cuda_tensor_impl(pts, k, keep_ratio=keep_ratio)
        if not input_was_cuda:
            out = out.cpu()
        return out.squeeze(0) if squeeze else out
    results = []
    for batch_idx in range(batch_size):
        pc = np.ascontiguousarray(pts[batch_idx].detach().cpu().numpy(), dtype=np.float32)
        idx = flashfps(pc, k, backend=backend, prune_ratio=prune_ratio, leaf_sampler=leaf_sampler)
        results.append(torch.from_numpy(np.asarray(idx, dtype=np.int64)))
    out = torch.stack(results, dim=0)
    return out.squeeze(0) if squeeze else out

def flashfps_timed(pts, k: int, backend: str='cuda', prune_ratio: float=0.25, leaf_sampler: str | None=None, warmup: int=2, repeats: int=5):
    for _ in range(warmup):
        flashfps_batch(pts, k, backend=backend, prune_ratio=prune_ratio, leaf_sampler=leaf_sampler)
    elapsed = []
    result = None
    for _ in range(repeats):
        if backend.lower() == 'cuda':
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        result = flashfps_batch(pts, k, backend=backend, prune_ratio=prune_ratio, leaf_sampler=leaf_sampler)
        if backend.lower() == 'cuda':
            torch.cuda.synchronize()
        elapsed.append((time.perf_counter() - t0) * 1000.0)
    mean_ms = float(sum(elapsed) / len(elapsed))
    batch_size = pts.shape[0] if getattr(pts, 'ndim', None) == 3 else 1
    return (result, mean_ms, mean_ms / batch_size)
