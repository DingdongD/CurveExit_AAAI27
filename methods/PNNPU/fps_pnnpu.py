from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np
import torch
import time
from methods.BitExit.fps_bitexit import bitexit_FPS_cpu, bitexit_FPS_cuda
from methods.Vanilla._pointnet2_batch import get_pointnet2_batch_cuda
_FPS_CURVE_CUDA = None

def _get_fps_curve_cuda():
    global _FPS_CURVE_CUDA
    if _FPS_CURVE_CUDA is None:
        try:
            import _fps_curve_cuda as ext
        except ImportError:
            ext = False
        _FPS_CURVE_CUDA = ext
    return None if _FPS_CURVE_CUDA is False else _FPS_CURVE_CUDA

@dataclass(frozen=True)
class PNNPUHFPSStats:
    coarse_calls: int
    local_calls: int
    coarse_preprocess_ms: float
    coarse_fps_ms: float
    local_preprocess_ms: float
    local_fps_ms: float
    total_preprocess_ms: float
    total_fps_ms: float
    wrapper_ms: float
    total_ms: float

@dataclass(frozen=True)
class PNNPUHFPSResult:
    indices: np.ndarray
    stats: PNNPUHFPSStats

def _as_xyz_tensor(pts, device: torch.device) -> torch.Tensor:
    if isinstance(pts, np.ndarray):
        xyz = torch.from_numpy(np.ascontiguousarray(pts, dtype=np.float32))
    elif torch.is_tensor(pts):
        xyz = pts.detach()
    else:
        xyz = torch.as_tensor(pts, dtype=torch.float32)
    xyz = xyz.to(device=device, dtype=torch.float32)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError(f'Expected points with shape (N, 3), got {tuple(xyz.shape)}')
    return xyz.contiguous()

def _as_optional_bound(bound, device: torch.device) -> Optional[torch.Tensor]:
    if bound is None:
        return None
    if torch.is_tensor(bound):
        out = bound.detach().to(device=device, dtype=torch.float32)
    else:
        out = torch.as_tensor(bound, device=device, dtype=torch.float32)
    if out.shape != (3,):
        raise ValueError(f'Expected bound with shape (3,), got {tuple(out.shape)}')
    return out

def _full_sample_indices(n_points: int, *, device: torch.device | None=None, return_tensor: bool=False):
    device = torch.device('cpu') if device is None else device
    out = torch.arange(int(n_points), dtype=torch.long, device=device)
    if return_tensor:
        return out
    return out.detach().cpu().numpy().astype(np.int64, copy=False)

def fps_indices(xyz: torch.Tensor, npoint: int, start_idx: int=0) -> torch.Tensor:
    assert xyz.ndim == 2 and xyz.shape[1] == 3
    n_points = int(xyz.shape[0])
    device = xyz.device
    if npoint == 0:
        return torch.empty(0, dtype=torch.long, device=device)
    if npoint > n_points:
        raise ValueError(f'FPS asks for {npoint} points, but only {n_points} points exist.')
    selected = torch.empty(npoint, dtype=torch.long, device=device)
    min_dist = torch.full((n_points,), float('inf'), dtype=xyz.dtype, device=device)
    farthest = torch.tensor(int(start_idx) % n_points, dtype=torch.long, device=device)
    for i in range(npoint):
        selected[i] = farthest
        centroid = xyz[farthest].view(1, 3)
        dist = ((xyz - centroid) ** 2).sum(dim=1)
        min_dist = torch.minimum(min_dist, dist)
        min_dist[farthest] = -1.0
        farthest = torch.argmax(min_dist)
    return selected

def _fps_indices_cuda_exact(xyz: torch.Tensor, npoint: int, start_idx: int=0) -> torch.Tensor:
    if npoint == 0:
        return torch.empty(0, dtype=torch.long, device=xyz.device)
    return bitexit_FPS_cuda(xyz, int(npoint), bits=12, start_idx=int(start_idx), return_tensor=True).to(dtype=torch.long)

def _fps_indices_cuda_batch_start0(xyz: torch.Tensor, npoint: int) -> torch.Tensor:
    if npoint == 0:
        return torch.empty((xyz.shape[0], 0), dtype=torch.long, device=xyz.device)
    pointnet2_cuda = get_pointnet2_batch_cuda()
    batch_size, n_points, _ = xyz.shape
    output = torch.empty((batch_size, int(npoint)), dtype=torch.int32, device=xyz.device)
    temp = torch.full((batch_size, n_points), 10000000000.0, dtype=torch.float32, device=xyz.device)
    pointnet2_cuda.furthest_point_sampling_wrapper(batch_size, n_points, int(npoint), xyz.contiguous(), temp, output)
    return output.to(dtype=torch.long)

def _fps_indices_for_device(xyz: torch.Tensor, npoint: int, start_idx: int=0) -> torch.Tensor:
    if xyz.is_cuda:
        if int(start_idx) == 0:
            return _fps_indices_cuda_batch_start0(xyz.unsqueeze(0), npoint).squeeze(0)
        return _fps_indices_cuda_exact(xyz, npoint, start_idx=start_idx)
    return fps_indices(xyz, npoint, start_idx=start_idx)

def _pad_xyz_and_count_for_sparse(xyz: torch.Tensor, n_samples: int, sparse_factor: int) -> tuple[torch.Tensor, int, int, bool]:
    n_points = int(xyz.shape[0])
    n_samples = int(n_samples)
    sparse_factor = int(sparse_factor)
    if sparse_factor <= 0:
        raise ValueError(f'sparse_factor must be positive, got {sparse_factor}')
    if n_samples < 0 or n_samples > n_points:
        raise ValueError(f'Expected 0 <= n_samples <= N, got n_samples={n_samples}, N={n_points}')
    padded_n = (n_points + sparse_factor - 1) // sparse_factor * sparse_factor
    padded_k = (n_samples + sparse_factor - 1) // sparse_factor * sparse_factor
    padded_k = min(padded_k, padded_n)
    if padded_n == n_points and padded_k == n_samples:
        return (xyz, n_samples, n_points, False)
    if padded_n > n_points:
        pad_count = padded_n - n_points
        if n_points == 0:
            pad = torch.zeros((pad_count, 3), dtype=xyz.dtype, device=xyz.device)
        else:
            repeat_idx = torch.arange(pad_count, device=xyz.device, dtype=torch.long) % n_points
            pad = xyz[repeat_idx]
        xyz = torch.cat([xyz, pad], dim=0)
    return (xyz.contiguous(), int(padded_k), n_points, True)

def _unique_valid_indices(indices: torch.Tensor, original_n: int) -> torch.Tensor:
    indices = indices.to(dtype=torch.long).reshape(-1)
    valid = indices[(indices >= 0) & (indices < int(original_n))]
    if int(valid.numel()) == 0:
        return valid
    seen: set[int] = set()
    keep: list[int] = []
    for value in valid.detach().cpu().tolist():
        ivalue = int(value)
        if ivalue not in seen:
            seen.add(ivalue)
            keep.append(ivalue)
    return torch.as_tensor(keep, dtype=torch.long, device=indices.device)

def _fill_to_n_samples(xyz: torch.Tensor, indices: torch.Tensor, n_samples: int, start_idx: int=0) -> torch.Tensor:
    n_points = int(xyz.shape[0])
    n_samples = int(n_samples)
    if int(indices.numel()) >= n_samples:
        return indices[:n_samples].to(dtype=torch.long)
    if n_samples > n_points:
        raise ValueError(f'Expected n_samples <= N, got n_samples={n_samples}, N={n_points}')
    selected = _unique_valid_indices(indices, n_points)
    min_dist = torch.full((n_points,), float('inf'), dtype=xyz.dtype, device=xyz.device)
    if int(selected.numel()) > 0:
        for idx in selected:
            centroid = xyz[idx].view(1, 3)
            dist = ((xyz - centroid) ** 2).sum(dim=1)
            min_dist = torch.minimum(min_dist, dist)
        min_dist[selected] = -1.0
    else:
        first = int(start_idx) % max(1, n_points)
        selected = torch.tensor([first], dtype=torch.long, device=xyz.device)
        centroid = xyz[first].view(1, 3)
        min_dist = torch.minimum(min_dist, ((xyz - centroid) ** 2).sum(dim=1))
        min_dist[first] = -1.0
    while int(selected.numel()) < n_samples:
        farthest = torch.argmax(min_dist)
        selected = torch.cat([selected, farthest.view(1)])
        centroid = xyz[farthest].view(1, 3)
        dist = ((xyz - centroid) ** 2).sum(dim=1)
        min_dist = torch.minimum(min_dist, dist)
        min_dist[farthest] = -1.0
    return selected[:n_samples].to(dtype=torch.long)

def _is_quota_capacity_error(exc: Exception) -> bool:
    return 'quota exceeds block capacity' in str(exc)

def uniform_block_id(xyz: torch.Tensor, grid_size: Tuple[int, int, int], xyz_min: Optional[torch.Tensor]=None, xyz_max: Optional[torch.Tensor]=None) -> torch.Tensor:
    assert xyz.ndim == 2 and xyz.shape[1] == 3
    bx, by, bz = map(int, grid_size)
    if bx <= 0 or by <= 0 or bz <= 0:
        raise ValueError(f'grid_size must be positive in every dimension, got {grid_size}')
    device = xyz.device
    grid = torch.tensor([bx, by, bz], dtype=torch.long, device=device)
    if xyz_min is None:
        xyz_min = xyz.min(dim=0).values
    if xyz_max is None:
        xyz_max = xyz.max(dim=0).values
    denom = (xyz_max - xyz_min).clamp_min(1e-12)
    coord = torch.floor((xyz - xyz_min) / denom * grid.to(xyz.dtype)).long()
    coord = torch.minimum(torch.maximum(coord, torch.zeros_like(coord)), grid - 1)
    return coord[:, 0] * (by * bz) + coord[:, 1] * bz + coord[:, 2]

def pnnpu_hfps_strict(xyz: torch.Tensor, npoint: int, grid_size: Tuple[int, int, int], sparse_factor: int, fps_start_idx: int=0, xyz_min: Optional[torch.Tensor]=None, xyz_max: Optional[torch.Tensor]=None) -> torch.Tensor:
    assert xyz.ndim == 2 and xyz.shape[1] == 3
    n_points = int(xyz.shape[0])
    device = xyz.device
    sparse_factor = int(sparse_factor)
    npoint = int(npoint)
    if sparse_factor <= 0:
        raise ValueError(f'sparse_factor must be positive, got {sparse_factor}')
    if npoint < 0 or npoint > n_points:
        raise ValueError(f'Expected 0 <= npoint <= N, got npoint={npoint}, N={n_points}')
    if n_points % sparse_factor != 0:
        raise ValueError(f'Strict PNNPU-HFPS expects N divisible by S, got N={n_points}, S={sparse_factor}.')
    if npoint % sparse_factor != 0:
        raise ValueError(f'Strict PNNPU-HFPS expects npoint divisible by S, got npoint={npoint}, S={sparse_factor}.')
    bx, by, bz = map(int, grid_size)
    num_blocks = bx * by * bz
    block_id = uniform_block_id(xyz, grid_size, xyz_min=xyz_min, xyz_max=xyz_max)
    sparse_global_idx = torch.arange(0, n_points, sparse_factor, device=device, dtype=torch.long)
    sparse_xyz = xyz[sparse_global_idx]
    coarse_npoint = npoint // sparse_factor
    use_cuda_batched_local = bool(xyz.is_cuda and n_points <= 262144)
    if use_cuda_batched_local and int(fps_start_idx) == 0:
        coarse_local_idx = _fps_indices_cuda_batch_start0(sparse_xyz.unsqueeze(0), coarse_npoint).squeeze(0)
    elif xyz.is_cuda:
        coarse_local_idx = _fps_indices_cuda_exact(sparse_xyz, coarse_npoint, start_idx=fps_start_idx)
    else:
        coarse_local_idx = _fps_indices_for_device(sparse_xyz, coarse_npoint, start_idx=fps_start_idx)
    coarse_global_idx = sparse_global_idx[coarse_local_idx]
    coarse_block_id = block_id[coarse_global_idx]
    coarse_count = torch.bincount(coarse_block_id, minlength=num_blocks)
    quota = coarse_count * sparse_factor
    if int(quota.sum().item()) != npoint:
        raise RuntimeError('Internal PNNPU-HFPS quota mismatch')
    block_count = torch.bincount(block_id, minlength=num_blocks)
    overflow = quota > block_count
    if bool(overflow.any()):
        bad_blocks = torch.nonzero(overflow, as_tuple=False).flatten().tolist()
        raise ValueError(f'Strict PNNPU-HFPS quota exceeds block capacity. Bad blocks: {bad_blocks}. The chosen grid_size / sparse_factor / thinning order is not compatible.')
    if use_cuda_batched_local:
        block_tasks: list[tuple[int, torch.Tensor, int]] = []
        grouped: dict[tuple[int, int], list[int]] = {}
        for b in range(num_blocks):
            nb = int(quota[b].item())
            if nb == 0:
                continue
            idx_b = torch.nonzero(block_id == b, as_tuple=False).flatten()
            task_id = len(block_tasks)
            block_tasks.append((b, idx_b, nb))
            grouped.setdefault((int(idx_b.numel()), nb), []).append(task_id)
        selected_by_block: dict[int, torch.Tensor] = {}
        for (_block_count, nb), task_ids in grouped.items():
            if nb == 1:
                for task_id in task_ids:
                    b, idx_b, _ = block_tasks[task_id]
                    selected_by_block[b] = idx_b[:1]
                continue
            batch_points = torch.stack([xyz[block_tasks[task_id][1]] for task_id in task_ids], dim=0)
            batch_local_idx = _fps_indices_cuda_batch_start0(batch_points, nb)
            for row, task_id in enumerate(task_ids):
                b, idx_b, _ = block_tasks[task_id]
                selected_by_block[b] = idx_b[batch_local_idx[row]]
        selected = [selected_by_block[b] for b in sorted(selected_by_block)]
    else:
        selected = []
        for b in range(num_blocks):
            nb = int(quota[b].item())
            if nb == 0:
                continue
            idx_b = torch.nonzero(block_id == b, as_tuple=False).flatten()
            xyz_b = xyz[idx_b]
            local_idx = _fps_indices_cuda_exact(xyz_b, nb, start_idx=0) if xyz.is_cuda else _fps_indices_for_device(xyz_b, nb, start_idx=0)
            selected.append(idx_b[local_idx])
    if not selected:
        return torch.empty(0, dtype=torch.long, device=device)
    out = torch.cat(selected, dim=0)
    if int(out.numel()) != npoint:
        raise RuntimeError('Internal PNNPU-HFPS selection count mismatch')
    return out

def _instrumented_pnnpu_hfps(pts, n_samples: int, grid_size: Tuple[int, int, int], sparse_factor: int, start_idx: int, xyz_min, xyz_max, *, backend: str) -> PNNPUHFPSResult:
    use_cuda = backend == 'cuda'
    if use_cuda and (not torch.cuda.is_available()):
        raise RuntimeError('CUDA is not available for pnnpu_hfps_cuda')
    wall_t0 = time.perf_counter()
    xyz = _as_xyz_tensor(pts, device=torch.device('cuda' if use_cuda else 'cpu'))
    xyz_min_t = _as_optional_bound(xyz_min, xyz.device)
    xyz_max_t = _as_optional_bound(xyz_max, xyz.device)
    n_points = int(xyz.shape[0])
    sparse_factor = int(sparse_factor)
    n_samples = int(n_samples)
    bx, by, bz = map(int, grid_size)
    num_blocks = bx * by * bz
    block_id = uniform_block_id(xyz, grid_size, xyz_min=xyz_min_t, xyz_max=xyz_max_t)
    sparse_global_idx = torch.arange(0, n_points, sparse_factor, device=xyz.device, dtype=torch.long)
    sparse_xyz = xyz[sparse_global_idx]
    coarse_npoint = n_samples // sparse_factor
    coarse_runner = bitexit_FPS_cuda if use_cuda else bitexit_FPS_cpu
    coarse_result = coarse_runner(sparse_xyz.detach().cpu().numpy(), coarse_npoint, bits=12, start_idx=start_idx, return_stats=True)
    coarse_local_idx = torch.from_numpy(coarse_result.indices).to(device=xyz.device, dtype=torch.long)
    coarse_global_idx = sparse_global_idx[coarse_local_idx]
    coarse_block_id = block_id[coarse_global_idx]
    coarse_count = torch.bincount(coarse_block_id, minlength=num_blocks)
    quota = coarse_count * sparse_factor
    block_count = torch.bincount(block_id, minlength=num_blocks)
    overflow = quota > block_count
    if bool(overflow.any()):
        bad_blocks = torch.nonzero(overflow, as_tuple=False).flatten().tolist()
        raise ValueError(f'Strict PNNPU-HFPS quota exceeds block capacity. Bad blocks: {bad_blocks}. The chosen grid_size / sparse_factor / thinning order is not compatible.')
    selected = []
    local_calls = 0
    local_preprocess_ms = 0.0
    local_fps_ms = 0.0
    for b in range(num_blocks):
        nb = int(quota[b].item())
        if nb == 0:
            continue
        idx_b = torch.nonzero(block_id == b, as_tuple=False).flatten()
        xyz_b = xyz[idx_b]
        local_result = coarse_runner(xyz_b.detach().cpu().numpy(), nb, bits=12, start_idx=0, return_stats=True)
        local_idx = torch.from_numpy(local_result.indices).to(device=xyz.device, dtype=torch.long)
        selected.append(idx_b[local_idx])
        local_calls += 1
        local_preprocess_ms += local_result.stats.preprocess_ms
        local_fps_ms += local_result.stats.fps_ms
    if not selected:
        out = np.empty((0,), dtype=np.int64)
    else:
        cat = torch.cat(selected, dim=0)
        if use_cuda:
            torch.cuda.synchronize()
        out = cat.detach().cpu().numpy().astype(np.int64, copy=False)
    wall_ms = (time.perf_counter() - wall_t0) * 1000.0
    stats = PNNPUHFPSStats(coarse_calls=1, local_calls=local_calls, coarse_preprocess_ms=float(coarse_result.stats.preprocess_ms), coarse_fps_ms=float(coarse_result.stats.fps_ms), local_preprocess_ms=float(local_preprocess_ms), local_fps_ms=float(local_fps_ms), total_preprocess_ms=float(coarse_result.stats.preprocess_ms + local_preprocess_ms), total_fps_ms=float(coarse_result.stats.fps_ms + local_fps_ms), wrapper_ms=float(max(0.0, wall_ms - (coarse_result.stats.preprocess_ms + coarse_result.stats.fps_ms + local_preprocess_ms + local_fps_ms))), total_ms=float(wall_ms))
    return PNNPUHFPSResult(indices=out, stats=stats)

def pnnpu_hfps_cpu(pts, n_samples: int, grid_size: Tuple[int, int, int]=(4, 4, 4), sparse_factor: int=2, start_idx: int=0, xyz_min=None, xyz_max=None, return_stats: bool=False) -> np.ndarray:
    try:
        import _fps_curve_cpp as _ext
    except ImportError as exc:
        raise ImportError('Build _fps_curve_cpp first: python setup.py build_ext --inplace') from exc
    xyz = _as_xyz_tensor(pts, device=torch.device('cpu'))
    if int(n_samples) == int(xyz.shape[0]):
        indices = _full_sample_indices(int(xyz.shape[0]), return_tensor=False)
        if return_stats:
            zero = PNNPUHFPSStats(coarse_calls=0, local_calls=0, coarse_preprocess_ms=0.0, coarse_fps_ms=0.0, local_preprocess_ms=0.0, local_fps_ms=0.0, total_preprocess_ms=0.0, total_fps_ms=0.0, wrapper_ms=0.0, total_ms=0.0)
            return PNNPUHFPSResult(indices=indices, stats=zero)
        return indices
    original_xyz = xyz
    xyz_ext, n_samples_ext, original_n, was_padded = _pad_xyz_and_count_for_sparse(xyz, int(n_samples), int(sparse_factor))
    xyz_min_arr = None if xyz_min is None else _as_optional_bound(xyz_min, xyz.device).cpu().numpy()
    xyz_max_arr = None if xyz_max is None else _as_optional_bound(xyz_max, xyz.device).cpu().numpy()
    if return_stats:
        try:
            result = _ext.pnnpu_hfps_cpp_stats(np.ascontiguousarray(xyz_ext.cpu().numpy(), dtype=np.float32), int(n_samples_ext), tuple((int(v) for v in grid_size)), int(sparse_factor), int(start_idx), xyz_min_arr, xyz_max_arr, 12)
        except RuntimeError as exc:
            if int(sparse_factor) != 1 and _is_quota_capacity_error(exc):
                return pnnpu_hfps_cpu(pts, int(n_samples), grid_size=grid_size, sparse_factor=1, start_idx=start_idx, xyz_min=xyz_min, xyz_max=xyz_max, return_stats=True)
            raise
        raw = torch.as_tensor(np.asarray(result['indices'], dtype=np.int64), dtype=torch.long)
        indices_t = _unique_valid_indices(raw, original_n)
        indices_t = _fill_to_n_samples(original_xyz, indices_t, int(n_samples), start_idx=start_idx)
        indices = indices_t.cpu().numpy().astype(np.int64, copy=False)
        stats = PNNPUHFPSStats(coarse_calls=int(result['coarse_calls']), local_calls=int(result['local_calls']), coarse_preprocess_ms=float(result['coarse_preprocess_ms']), coarse_fps_ms=float(result['coarse_fps_ms']), local_preprocess_ms=float(result['local_preprocess_ms']), local_fps_ms=float(result['local_fps_ms']), total_preprocess_ms=float(result['total_preprocess_ms']), total_fps_ms=float(result['total_fps_ms']), wrapper_ms=float(result['wrapper_ms']), total_ms=float(result['total_ms']))
        return PNNPUHFPSResult(indices=indices, stats=stats)
    try:
        out = _ext.pnnpu_hfps_cpp(np.ascontiguousarray(xyz_ext.cpu().numpy(), dtype=np.float32), int(n_samples_ext), tuple((int(v) for v in grid_size)), int(sparse_factor), int(start_idx), xyz_min_arr, xyz_max_arr, 12)
    except RuntimeError as exc:
        if int(sparse_factor) != 1 and _is_quota_capacity_error(exc):
            return pnnpu_hfps_cpu(pts, int(n_samples), grid_size=grid_size, sparse_factor=1, start_idx=start_idx, xyz_min=xyz_min, xyz_max=xyz_max, return_stats=False)
        raise
    indices_t = _unique_valid_indices(torch.as_tensor(np.asarray(out, dtype=np.int64), dtype=torch.long), original_n)
    indices_t = _fill_to_n_samples(original_xyz, indices_t, int(n_samples), start_idx=start_idx)
    return indices_t.cpu().numpy().astype(np.int64, copy=False)

def pnnpu_hfps_cuda(pts, n_samples: int, grid_size: Tuple[int, int, int]=(4, 4, 4), sparse_factor: int=2, start_idx: int=0, xyz_min=None, xyz_max=None, return_stats: bool=False, return_tensor: bool=False) -> np.ndarray:
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is not available for pnnpu_hfps_cuda')
    if torch.is_tensor(pts) and pts.is_cuda and (not return_stats):
        xyz = _as_xyz_tensor(pts, device=pts.device)
        if int(n_samples) == int(xyz.shape[0]):
            return _full_sample_indices(int(xyz.shape[0]), device=xyz.device, return_tensor=return_tensor)
        original_xyz = xyz
        xyz_ext, n_samples_ext, original_n, was_padded = _pad_xyz_and_count_for_sparse(xyz, int(n_samples), int(sparse_factor))
        ext = _get_fps_curve_cuda()
        if ext is not None and hasattr(ext, 'pnnpu_hfps_cuda_tensor') and (xyz_min is None) and (xyz_max is None):
            try:
                out = ext.pnnpu_hfps_cuda_tensor(xyz_ext, int(n_samples_ext), tuple((int(v) for v in grid_size)), int(sparse_factor), int(start_idx)).to(torch.int64)
            except RuntimeError as exc:
                if int(sparse_factor) != 1 and _is_quota_capacity_error(exc):
                    return pnnpu_hfps_cuda(pts, int(n_samples), grid_size=grid_size, sparse_factor=1, start_idx=start_idx, xyz_min=xyz_min, xyz_max=xyz_max, return_stats=False, return_tensor=return_tensor)
                raise
            out = _unique_valid_indices(out, original_n)
            out = _fill_to_n_samples(original_xyz, out, int(n_samples), start_idx=start_idx)
            return out if return_tensor else out.detach().cpu().numpy().astype(np.int64, copy=False)
        xyz_min_t = _as_optional_bound(xyz_min, xyz.device)
        xyz_max_t = _as_optional_bound(xyz_max, xyz.device)
        try:
            out = pnnpu_hfps_strict(xyz_ext, int(n_samples_ext), tuple((int(v) for v in grid_size)), int(sparse_factor), fps_start_idx=int(start_idx), xyz_min=xyz_min_t, xyz_max=xyz_max_t).to(torch.int64)
        except RuntimeError as exc:
            if int(sparse_factor) != 1 and _is_quota_capacity_error(exc):
                return pnnpu_hfps_cuda(pts, int(n_samples), grid_size=grid_size, sparse_factor=1, start_idx=start_idx, xyz_min=xyz_min, xyz_max=xyz_max, return_stats=False, return_tensor=return_tensor)
            raise
        out = _unique_valid_indices(out, original_n)
        out = _fill_to_n_samples(original_xyz, out, int(n_samples), start_idx=start_idx)
        return out if return_tensor else out.detach().cpu().numpy().astype(np.int64, copy=False)
    try:
        import _fps_curve_cuda as _ext
    except ImportError as exc:
        raise ImportError('Build _fps_curve_cuda first: python setup_cuda.py build_ext --inplace') from exc
    xyz = _as_xyz_tensor(pts, device=torch.device('cpu'))
    if int(n_samples) == int(xyz.shape[0]):
        return _full_sample_indices(int(xyz.shape[0]), return_tensor=False)
    original_xyz = xyz
    xyz_ext, n_samples_ext, original_n, was_padded = _pad_xyz_and_count_for_sparse(xyz, int(n_samples), int(sparse_factor))
    xyz_min_arr = None if xyz_min is None else _as_optional_bound(xyz_min, torch.device('cpu')).cpu().numpy()
    xyz_max_arr = None if xyz_max is None else _as_optional_bound(xyz_max, torch.device('cpu')).cpu().numpy()
    if return_stats:
        try:
            result = _ext.pnnpu_hfps_cuda_stats(np.ascontiguousarray(xyz_ext.cpu().numpy(), dtype=np.float32), int(n_samples_ext), tuple((int(v) for v in grid_size)), int(sparse_factor), int(start_idx), xyz_min_arr, xyz_max_arr, 12)
        except RuntimeError as exc:
            if int(sparse_factor) != 1 and _is_quota_capacity_error(exc):
                return pnnpu_hfps_cuda(pts, int(n_samples), grid_size=grid_size, sparse_factor=1, start_idx=start_idx, xyz_min=xyz_min, xyz_max=xyz_max, return_stats=True, return_tensor=return_tensor)
            raise
        raw = torch.as_tensor(np.asarray(result['indices'], dtype=np.int64), dtype=torch.long)
        indices_t = _unique_valid_indices(raw, original_n)
        indices_t = _fill_to_n_samples(original_xyz, indices_t, int(n_samples), start_idx=start_idx)
        indices = indices_t.cpu().numpy().astype(np.int64, copy=False)
        stats = PNNPUHFPSStats(coarse_calls=int(result['coarse_calls']), local_calls=int(result['local_calls']), coarse_preprocess_ms=float(result['coarse_preprocess_ms']), coarse_fps_ms=float(result['coarse_fps_ms']), local_preprocess_ms=float(result['local_preprocess_ms']), local_fps_ms=float(result['local_fps_ms']), total_preprocess_ms=float(result['total_preprocess_ms']), total_fps_ms=float(result['total_fps_ms']), wrapper_ms=float(result['wrapper_ms']), total_ms=float(result['total_ms']))
        return PNNPUHFPSResult(indices=indices, stats=stats)
    try:
        out = _ext.pnnpu_hfps_cuda(np.ascontiguousarray(xyz_ext.cpu().numpy(), dtype=np.float32), int(n_samples_ext), tuple((int(v) for v in grid_size)), int(sparse_factor), int(start_idx), xyz_min_arr, xyz_max_arr, 12)
    except RuntimeError as exc:
        if int(sparse_factor) != 1 and _is_quota_capacity_error(exc):
            return pnnpu_hfps_cuda(pts, int(n_samples), grid_size=grid_size, sparse_factor=1, start_idx=start_idx, xyz_min=xyz_min, xyz_max=xyz_max, return_stats=False, return_tensor=return_tensor)
        raise
    indices_t = _unique_valid_indices(torch.as_tensor(np.asarray(out, dtype=np.int64), dtype=torch.long), original_n)
    indices_t = _fill_to_n_samples(original_xyz, indices_t, int(n_samples), start_idx=start_idx)
    return indices_t.cpu().numpy().astype(np.int64, copy=False)
