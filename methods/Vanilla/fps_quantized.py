from __future__ import annotations
import time
import numpy as np
import torch
from ._pointnet2_batch import get_pointnet2_batch_cuda

def _validate_bits(bits: int) -> int:
    bits = int(bits)
    if not 1 <= bits <= 30:
        raise ValueError(f'quantization bits must be in [1, 30], got {bits}')
    return bits

def _isotropic_state_numpy(pts: np.ndarray, bits: int) -> tuple[np.ndarray, np.ndarray]:
    lo = pts.min(axis=0).astype(np.float32)
    hi = pts.max(axis=0).astype(np.float32)
    grid = float((1 << bits) - 1)
    span = float(max(np.max(hi - lo), 1e-09))
    scale = np.full((3,), span / grid, dtype=np.float32)
    return (lo, scale)

def _isotropic_state_torch(pts: torch.Tensor, bits: int) -> tuple[torch.Tensor, torch.Tensor]:
    p = pts.float()
    lo = p.amin(dim=0)
    hi = p.amax(dim=0)
    grid = float((1 << bits) - 1)
    span = torch.clamp((hi - lo).max(), min=1e-09)
    scale = torch.ones((3,), device=pts.device, dtype=torch.float32) * (span / grid)
    return (lo, scale)

def quantize_xyz_numpy(pts, bits: int=8) -> np.ndarray:
    bits = _validate_bits(bits)
    pts_np = np.ascontiguousarray(pts, dtype=np.float32)
    if pts_np.ndim != 2 or pts_np.shape[1] != 3:
        raise ValueError(f'Expected points with shape (N, 3), got {pts_np.shape}')
    grid = float((1 << bits) - 1)
    lo, scale = _isotropic_state_numpy(pts_np, bits)
    q = np.rint((pts_np - lo) / scale)
    return np.clip(q, 0, grid).astype(np.int32)

def quantize_xyz_torch(pts: torch.Tensor, bits: int=8) -> torch.Tensor:
    bits = _validate_bits(bits)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f'Expected points with shape (N, 3), got {tuple(pts.shape)}')
    p = pts.float()
    grid = float((1 << bits) - 1)
    lo, scale = _isotropic_state_torch(p, bits)
    q = torch.round((p - lo) / scale).clamp(0, grid)
    return q.to(torch.int32).contiguous()

def fps_vanilla_quantized(pts, n_samples: int, bits: int=8, start_idx: int=0) -> np.ndarray:
    q = quantize_xyz_numpy(pts, bits=bits)
    n_points = q.shape[0]
    if not 1 <= int(n_samples) <= n_points:
        raise ValueError(f'Expected 1 <= n_samples <= N, got {n_samples}, N={n_points}')
    if not 0 <= int(start_idx) < n_points:
        raise ValueError(f'start_idx must be in [0, {n_points}), got {start_idx}')
    q64 = q.astype(np.int64, copy=False)
    dist_min = np.full((n_points,), np.iinfo(np.int64).max, dtype=np.int64)
    selected = np.empty((int(n_samples),), dtype=np.int64)
    current = int(start_idx)
    for i in range(int(n_samples)):
        selected[i] = current
        delta = q64 - q64[current]
        d = np.sum(delta * delta, axis=1, dtype=np.int64)
        np.minimum(dist_min, d, out=dist_min)
        dist_min[current] = -1
        current = int(np.argmax(dist_min))
    return selected

def fps_vanilla_quantized_cuda(pts, n_samples: int, bits: int=8, storage: str='auto', *, return_tensor: bool=False) -> np.ndarray | torch.Tensor:
    bits = _validate_bits(bits)
    if isinstance(pts, torch.Tensor):
        xyz = pts.detach().float()
        if not xyz.is_cuda:
            xyz = xyz.cuda()
    else:
        xyz = torch.from_numpy(np.ascontiguousarray(pts, dtype=np.float32)).cuda()
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError(f'Expected points with shape (N, 3), got {tuple(xyz.shape)}')
    if not 1 <= int(n_samples) <= int(xyz.shape[0]):
        raise ValueError(f'Expected 1 <= n_samples <= N, got {n_samples}, N={int(xyz.shape[0])}')
    mod = get_pointnet2_batch_cuda()
    xyz_batch = xyz.contiguous().unsqueeze(0)
    b, n, _ = xyz_batch.shape
    out = torch.empty((b, int(n_samples)), dtype=torch.int32, device=xyz.device)
    storage = storage.lower()
    if storage == 'auto':
        storage = 'pack32' if bits <= 10 else 'pack64' if bits <= 14 else 'int64'
    elif storage == 'auto_fast':
        storage = 'fused_pack' if bits <= 14 else 'int64'
    if storage not in {'pack32', 'pack64', 'int32', 'int16', 'int64', 'fused_pack'}:
        raise ValueError(f'quantized CUDA storage must be auto, auto_fast, pack32, pack64, int16, int32, int64, or fused_pack, got {storage}')
    if storage == 'fused_pack':
        if bits <= 10:
            packed = torch.empty((b, n), dtype=torch.int32, device=xyz.device)
            mod.quantize_isotropic_pack32_wrapper(b, n, int(bits), xyz_batch, packed)
            temp = torch.full((b, n), 2147483647, dtype=torch.int32, device=xyz.device)
            mod.furthest_point_sampling_pack32_wrapper(b, n, int(n_samples), int(bits), packed, temp, out)
        elif bits <= 14:
            packed = torch.empty((b, n), dtype=torch.int64, device=xyz.device)
            mod.quantize_isotropic_pack64_wrapper(b, n, int(bits), xyz_batch, packed)
            temp = torch.full((b, n), 2147483647, dtype=torch.int32, device=xyz.device)
            mod.furthest_point_sampling_pack64_wrapper(b, n, int(n_samples), int(bits), packed, temp, out)
        else:
            raise ValueError('fused_pack quantized storage only supports bits <= 14')
        torch.cuda.synchronize()
        result = out.squeeze(0).to(torch.int64)
        return result if return_tensor else result.cpu().numpy().astype(np.int64)
    qxyz = quantize_xyz_torch(xyz, bits=bits).unsqueeze(0)
    if storage == 'pack32':
        if bits > 10:
            raise ValueError('pack32 quantized storage only supports bits <= 10')
        q = qxyz.squeeze(0)
        packed = q[:, 0] | q[:, 1] << int(bits) | q[:, 2] << int(bits * 2)
        packed = packed.to(torch.int32).contiguous().unsqueeze(0)
        temp = torch.full((b, n), 2147483647, dtype=torch.int32, device=xyz.device)
        mod.furthest_point_sampling_pack32_wrapper(b, n, int(n_samples), int(bits), packed, temp, out)
    elif storage == 'pack64':
        if bits > 14:
            raise ValueError('pack64 int32-distance path only supports bits <= 14')
        q = qxyz.squeeze(0).to(torch.int64)
        packed = q[:, 0] | q[:, 1] << int(bits) | q[:, 2] << int(bits * 2)
        packed = packed.to(torch.int64).contiguous().unsqueeze(0)
        temp = torch.full((b, n), 2147483647, dtype=torch.int32, device=xyz.device)
        mod.furthest_point_sampling_pack64_wrapper(b, n, int(n_samples), int(bits), packed, temp, out)
    elif storage == 'int16':
        if bits > 15:
            raise ValueError('int16 quantized storage only supports bits <= 15')
        temp = torch.full((b, n), 2147483647, dtype=torch.int32, device=xyz.device)
        mod.furthest_point_sampling_int16_wrapper(b, n, int(n_samples), qxyz.to(torch.int16).contiguous(), temp, out)
    elif storage == 'int32':
        if bits > 14:
            raise ValueError('int32 quantized distance path only supports bits <= 14')
        temp = torch.full((b, n), 2147483647, dtype=torch.int32, device=xyz.device)
        mod.furthest_point_sampling_int32_wrapper(b, n, int(n_samples), qxyz.contiguous(), temp, out)
    else:
        temp = torch.full((b, n), 9223372036854775807, dtype=torch.int64, device=xyz.device)
        mod.furthest_point_sampling_int_wrapper(b, n, int(n_samples), qxyz.contiguous(), temp, out)
    torch.cuda.synchronize()
    result = out.squeeze(0).to(torch.int64)
    return result if return_tensor else result.cpu().numpy().astype(np.int64)

def fps_vanilla_quantized_timed(pts_np: np.ndarray, n_samples: int, backend: str='cpu', bits: int=8, storage: str='auto', warmup: int=1, repeats: int=5):
    if backend == 'cuda':
        runner = lambda pts, k, bits: fps_vanilla_quantized_cuda(pts, k, bits=bits, storage=storage)
    else:
        runner = fps_vanilla_quantized
    for _ in range(warmup):
        runner(pts_np, n_samples, bits=bits)
    elapsed = []
    result = None
    for _ in range(repeats):
        if backend == 'cuda' and torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        result = runner(pts_np, n_samples, bits=bits)
        if backend == 'cuda' and torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed.append((time.perf_counter() - t0) * 1000.0)
    return (result, float(sum(elapsed) / len(elapsed)))
