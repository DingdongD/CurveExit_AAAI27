from __future__ import annotations
import time
from dataclasses import dataclass
import numpy as np
import torch
from ._fractalcloud import Fractal_fps_recursive_config, Fractal_fps_recursive_indices_config, _expand_fractal_leaf_tasks_compiled, _solve_fractal_leaf_tasks_grouped_compact

@dataclass(frozen=True)
class _FractalFPSBackendSpec:
    name: str
    default_bucket_param: int | None
    param_name: str = 'fps_th'
    leaf_sampler: str = 'vanilla_cpu'
_BACKEND_SPECS = {'cpu': _FractalFPSBackendSpec(name='cpu', default_bucket_param=128, leaf_sampler='vanilla_cpu'), 'cuda': _FractalFPSBackendSpec(name='cuda', default_bucket_param=None, leaf_sampler='vanilla_cuda')}
_fractal_fn = None
_fractal_indices_fn = None

def _load_fractal():
    global _fractal_fn
    if _fractal_fn is not None:
        return _fractal_fn
    _fractal_fn = Fractal_fps_recursive_config
    return _fractal_fn

def _load_fractal_indices():
    global _fractal_indices_fn
    if _fractal_indices_fn is not None:
        return _fractal_indices_fn
    _fractal_indices_fn = Fractal_fps_recursive_indices_config
    return _fractal_indices_fn

def _move_fractal_leaf_tasks_compact(compact: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device=device, non_blocking=True) if torch.is_tensor(value) else value for key, value in compact.items()}

def _as_points_numpy(pts) -> np.ndarray:
    if isinstance(pts, torch.Tensor):
        pts = pts.detach().cpu().numpy()
    pts = np.ascontiguousarray(pts, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f'Expected points with shape (N, 3), got {pts.shape}')
    return pts

def _as_points_tensor(pts) -> torch.Tensor:
    if isinstance(pts, np.ndarray):
        pts = torch.from_numpy(np.ascontiguousarray(pts, dtype=np.float32))
    elif isinstance(pts, torch.Tensor):
        pts = pts.detach()
    else:
        raise TypeError(f'Unsupported points type: {type(pts)!r}')
    if pts.ndim not in (2, 3) or pts.shape[-1] != 3:
        raise ValueError(f'Expected points with shape (N, 3) or (B, N, 3), got {tuple(pts.shape)}')
    return pts.contiguous().float()

def _round_up_power_of_two(value: int) -> int:
    value = max(1, int(value))
    return 1 << (value - 1).bit_length()

def fractal_auto_fps_th(n_points: int, k: int, *, min_fps_th: int=1024, max_fps_th: int=16384) -> int:
    n_points = int(n_points)
    k = int(k)
    if n_points <= 0 or k <= 0:
        return int(min_fps_th)
    ratio = float(n_points) / float(k)
    if ratio <= 4.0:
        raw_threshold = max(int(min_fps_th), k // 4)
    elif ratio > 128.0:
        raw_threshold = 4 * k
    else:
        raw_threshold = 2 * k
    threshold = _round_up_power_of_two(raw_threshold)
    threshold = max(int(min_fps_th), min(int(max_fps_th), int(threshold)))
    return int(min(threshold, max(int(min_fps_th), n_points)))

def _default_cuda_fps_th(n_points: int, k: int) -> int:
    return fractal_auto_fps_th(n_points, k)

def get_fractalfps_backend(backend: str) -> dict:
    spec = _BACKEND_SPECS.get(backend.lower())
    if spec is None:
        raise ValueError(f"Unknown FractalFPS backend '{backend}'. Choose from: " + ', '.join(sorted(_BACKEND_SPECS)))
    return {'backend': spec.name, 'default_bucket_param': spec.default_bucket_param, 'param_name': spec.param_name, 'leaf_sampler': spec.leaf_sampler, 'approximate': True, 'matches_upstream_cuda': spec.name == 'cuda'}

def _cpu_leaf_fps(pts_np: np.ndarray, k: int) -> np.ndarray:
    pts_np = np.ascontiguousarray(pts_np, dtype=np.float32)
    n_points = int(pts_np.shape[0])
    if not 1 <= int(k) <= n_points:
        raise ValueError(f'Expected 1 <= k <= N, got k={k}, N={n_points}')
    out = np.empty((int(k),), dtype=np.int64)
    min_dist = np.full((n_points,), np.inf, dtype=np.float32)
    current = 0
    for step in range(int(k)):
        out[step] = current
        diff = pts_np - pts_np[current]
        dist = np.sum(diff * diff, axis=1, dtype=np.float32)
        np.minimum(min_dist, dist, out=min_dist)
        min_dist[current] = -1.0
        if step + 1 < int(k):
            current = int(np.argmax(min_dist))
    return out

def _adjust_pair_to_sum(values: list[int], target_sum: int) -> list[int]:
    values = list(values)
    current_sum = sum(values)
    if current_sum == target_sum:
        return values
    difference = target_sum - current_sum
    if values[0] < values[1]:
        values[1] += difference
    else:
        values[0] += difference
    return values

def _partition_two_way_indices(pts_np: np.ndarray, depth: int) -> tuple[np.ndarray, np.ndarray]:
    axis = depth % 3
    axis_vals = pts_np[:, axis]
    mid_val = (float(axis_vals.max()) + float(axis_vals.min())) / 2.0
    mask_lt = axis_vals < mid_val
    idx0 = np.nonzero(~mask_lt)[0].astype(np.int64)
    idx1 = np.nonzero(mask_lt)[0].astype(np.int64)
    return (idx0, idx1)

def _allocate_branch_samples(branch_sizes: tuple[int, int], k: int) -> tuple[int, int]:
    total = branch_sizes[0] + branch_sizes[1]
    if total == 0 or k <= 0:
        return (0, 0)
    raw = [round(k * branch_sizes[0] / total), round(k * branch_sizes[1] / total)]
    alloc = _adjust_pair_to_sum(raw, k)
    alloc = [min(alloc[0], branch_sizes[0]), min(alloc[1], branch_sizes[1])]
    deficit = k - sum(alloc)
    if deficit > 0:
        room0 = branch_sizes[0] - alloc[0]
        take0 = min(room0, deficit)
        alloc[0] += take0
        deficit -= take0
    if deficit > 0:
        room1 = branch_sizes[1] - alloc[1]
        take1 = min(room1, deficit)
        alloc[1] += take1
    return (int(alloc[0]), int(alloc[1]))

def _fractalfps_cpu_recursive(pts_np: np.ndarray, k: int, fps_th: int, depth: int, orig_idx: np.ndarray) -> np.ndarray:
    n_points = len(pts_np)
    if n_points == 0 or k <= 0:
        return np.empty((0,), dtype=np.int64)
    if n_points <= fps_th:
        local_idx = _cpu_leaf_fps(pts_np, min(k, n_points))
        return orig_idx[local_idx]
    idx0, idx1 = _partition_two_way_indices(pts_np, depth)
    k0, k1 = _allocate_branch_samples((len(idx0), len(idx1)), k)
    results = []
    for branch_idx, branch_k in ((idx0, k0), (idx1, k1)):
        if len(branch_idx) == 0 or branch_k <= 0:
            continue
        branch_pts = pts_np[branch_idx]
        branch_orig = orig_idx[branch_idx]
        branch_k = min(branch_k, len(branch_idx))
        if depth > 10 or len(branch_idx) <= fps_th:
            local_idx = _cpu_leaf_fps(branch_pts, branch_k)
            results.append(branch_orig[local_idx])
        else:
            results.append(_fractalfps_cpu_recursive(branch_pts, branch_k, fps_th, depth + 1, branch_orig))
    if not results:
        return np.empty((0,), dtype=np.int64)
    return np.concatenate(results, axis=0)

def _solve_fractal_leaf_tasks_compact_cpu(compact: dict[str, torch.Tensor]) -> np.ndarray:
    packed_points = compact['packed_points'].detach().cpu().numpy()
    packed_indices = compact['packed_indices'].detach().cpu().numpy().astype(np.int64, copy=False)
    leaf_offsets = compact['leaf_offsets'].detach().cpu().numpy().astype(np.int64, copy=False)
    leaf_sizes = compact['leaf_sizes'].detach().cpu().numpy().astype(np.int64, copy=False)
    leaf_samples = compact['leaf_samples'].detach().cpu().numpy().astype(np.int64, copy=False)
    leaf_restore_order = compact.get('leaf_restore_order')
    if leaf_restore_order is None:
        restore = np.arange(leaf_offsets.shape[0], dtype=np.int64)
    else:
        restore = leaf_restore_order.detach().cpu().numpy().astype(np.int64, copy=False)
    outputs: list[np.ndarray | None] = [None] * int(leaf_offsets.shape[0])
    for sorted_leaf in range(int(leaf_offsets.shape[0])):
        offset = int(leaf_offsets[sorted_leaf])
        size = int(leaf_sizes[sorted_leaf])
        sample_num = int(leaf_samples[sorted_leaf])
        orig_leaf = int(restore[sorted_leaf])
        local_idx = _cpu_leaf_fps(packed_points[offset:offset + size], sample_num)
        outputs[orig_leaf] = packed_indices[offset:offset + size][local_idx]
    return np.concatenate([out for out in outputs if out is not None], axis=0)

def _fractalfps_cpu_impl(pts, k: int, fps_th: int=128) -> np.ndarray:
    pts_np = _as_points_numpy(pts)
    if not 1 <= k <= pts_np.shape[0]:
        raise ValueError(f'Expected 1 <= k <= N, got k={k}, N={pts_np.shape[0]}')
    pts_tensor = torch.from_numpy(pts_np)
    current_index = torch.arange(pts_tensor.shape[0], dtype=torch.int64)
    compact = _expand_fractal_leaf_tasks_compiled(pts_tensor, current_index, k, int(fps_th), 0)
    result = _solve_fractal_leaf_tasks_compact_cpu(compact)
    if result.shape[0] < k:
        used = set(result.tolist())
        filler = np.asarray([i for i in range(len(pts_np)) if i not in used][:k - result.shape[0]], dtype=np.int64)
        result = np.concatenate((result, filler), axis=0)
    return result[:k]

def _fractalfps_cuda_impl(pts, k: int, fps_th: int | None=None) -> np.ndarray:
    out = _fractalfps_cuda_tensor_impl(pts, k, fps_th=fps_th)
    if out.ndim == 2 and out.shape[0] == 1:
        out = out.squeeze(0)
    return out.cpu().numpy().astype(np.int64)

def _fractalfps_cuda_tensor_impl(pts, k: int, fps_th: int | None=None) -> torch.Tensor:
    pts_tensor = _as_points_tensor(pts)
    if pts_tensor.ndim == 2:
        pts_tensor = pts_tensor.unsqueeze(0)
    if not 1 <= k <= pts_tensor.shape[1]:
        raise ValueError(f'Expected 1 <= k <= N, got k={k}, N={pts_tensor.shape[1]}')
    if fps_th is None:
        fps_th = _default_cuda_fps_th(int(pts_tensor.shape[1]), int(k))
    outputs = []
    gpu_device = pts_tensor.device if pts_tensor.is_cuda else torch.device('cuda')
    for batch_idx in range(pts_tensor.shape[0]):
        pc = pts_tensor[batch_idx].contiguous()
        current_index = torch.arange(pc.shape[0], dtype=torch.int64, device=pc.device)
        compact = _expand_fractal_leaf_tasks_compiled(pc, current_index, k, int(fps_th), 0)
        compact = _move_fractal_leaf_tasks_compact(compact, gpu_device)
        outputs.append(_solve_fractal_leaf_tasks_grouped_compact(compact, gpu_device))
    idx = torch.stack(outputs, dim=0)
    if idx.is_cuda:
        torch.cuda.synchronize(idx.device)
    return idx.to(torch.int64)

def fractalfps(pts, k: int, backend: str='cuda', bucket_param: int | None=None, return_meta: bool=False):
    info = get_fractalfps_backend(backend)
    backend = info['backend']
    if bucket_param is None and backend != 'cuda':
        bucket_param = info['default_bucket_param']
    elif bucket_param is not None:
        bucket_param = int(bucket_param)
    if backend == 'cpu':
        result = _fractalfps_cpu_impl(pts, k, fps_th=bucket_param)
    else:
        result = _fractalfps_cuda_impl(pts, k, fps_th=bucket_param)
    meta = {'backend': backend, 'bucket_param': bucket_param, 'param_name': info['param_name'], 'leaf_sampler': info['leaf_sampler'], 'approximate': info['approximate'], 'matches_upstream_cuda': info['matches_upstream_cuda']}
    return (result, meta) if return_meta else result

def fractalfps_batch(pts: torch.Tensor | np.ndarray, k: int, backend: str='cuda', fps_th: int | None=None) -> torch.Tensor:
    if isinstance(pts, np.ndarray):
        pts = torch.from_numpy(pts)
    squeeze = False
    if pts.ndim == 2:
        pts = pts.unsqueeze(0)
        squeeze = True
    if pts.ndim != 3 or pts.shape[-1] != 3:
        raise ValueError(f'Expected points with shape (B, N, 3), got {tuple(pts.shape)}')
    bucket_param = fps_th
    if backend.lower() == 'cuda':
        out = _fractalfps_cuda_tensor_impl(pts, k, fps_th=bucket_param)
        return out.squeeze(0) if squeeze else out
    results = []
    for batch_idx in range(pts.shape[0]):
        pc = np.ascontiguousarray(pts[batch_idx].detach().cpu().numpy(), dtype=np.float32)
        idx = fractalfps(pc, k, backend=backend, bucket_param=bucket_param)
        results.append(torch.from_numpy(np.asarray(idx, dtype=np.int64)))
    out = torch.stack(results, dim=0)
    return out.squeeze(0) if squeeze else out

def fractalfps_timed(pts, k: int, backend: str='cuda', fps_th: int | None=None, warmup: int=2, repeats: int=5):
    for _ in range(warmup):
        fractalfps_batch(pts, k, backend=backend, fps_th=fps_th)
    elapsed = []
    result = None
    use_cuda = backend.lower() == 'cuda'
    for _ in range(repeats):
        if use_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        result = fractalfps_batch(pts, k, backend=backend, fps_th=fps_th)
        if use_cuda:
            torch.cuda.synchronize()
        elapsed.append((time.perf_counter() - t0) * 1000.0)
    mean_ms = float(sum(elapsed) / len(elapsed))
    batch_size = pts.shape[0] if getattr(pts, 'ndim', None) == 3 else 1
    return (result, mean_ms, mean_ms / batch_size)

def fractal_fps_cpu(pts: np.ndarray, k: int, fps_th: int=128) -> np.ndarray:
    return fractalfps(pts, k, backend='cpu', bucket_param=fps_th)

def fractal_fps_cuda(pts: np.ndarray, k: int, fps_th: int | None=None) -> np.ndarray:
    return fractalfps(pts, k, backend='cuda', bucket_param=fps_th)

def fractal_fps_cpu_batch(pts: torch.Tensor | np.ndarray, k: int, fps_th: int=128) -> torch.Tensor:
    return fractalfps_batch(pts, k, backend='cpu', fps_th=fps_th)

def fractal_fps_cuda_batch(pts: torch.Tensor | np.ndarray, k: int, fps_th: int | None=None) -> torch.Tensor:
    return fractalfps_batch(pts, k, backend='cuda', fps_th=fps_th)

def fractal_cpu_timed(pts_np: np.ndarray, k: int, fps_th: int=128, warmup: int=2, repeats: int=5):
    result, mean_ms, _ = fractalfps_timed(pts_np, k, backend='cpu', fps_th=fps_th, warmup=warmup, repeats=repeats)
    if isinstance(result, torch.Tensor):
        result = result.cpu().numpy()
    return (result, mean_ms)

def fractal_cuda_timed(pts_np: np.ndarray, k: int, fps_th: int=64, warmup: int=2, repeats: int=5):
    result, mean_ms, _ = fractalfps_timed(pts_np, k, backend='cuda', fps_th=fps_th, warmup=warmup, repeats=repeats)
    if isinstance(result, torch.Tensor):
        result = result.cpu().numpy()
    return (result, mean_ms)
