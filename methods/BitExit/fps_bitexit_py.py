from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import torch

def mss_abs_lb(d: int) -> int:
    if d <= 0:
        return 0
    p = d.bit_length() - 1
    second = d >> p - 1 & 1 if p >= 1 else 0
    return 1 << p if second == 0 else 3 << p - 1

def lower_bound_units_sq(qrx: int, qry: int, qrz: int, qpx: int, qpy: int, qpz: int) -> int:
    lx = max(0, mss_abs_lb(abs(qrx - qpx)) - 1)
    ly = max(0, mss_abs_lb(abs(qry - qpy)) - 1)
    lz = max(0, mss_abs_lb(abs(qrz - qpz)) - 1)
    return lx * lx + ly * ly + lz * lz

def quantize_points(pts: np.ndarray, bits: int):
    lo = pts.min(axis=0)
    hi = pts.max(axis=0)
    grid = (1 << bits) - 1
    span = max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2])
    span = max(span, 1e-09)
    scale = span / grid
    qpts = np.rint((pts - lo) / scale).astype(np.int32)
    qpts = np.clip(qpts, 0, grid)
    bound_scale_sq = scale * scale * 0.99
    return (qpts, scale, bound_scale_sq)

@dataclass
class BitExitFPSResult:
    indices: np.ndarray
    exact_evals: int
    bitexit_skips: int
    total_pairs: int

@dataclass
class BitExitFPSV2Result:
    indices: np.ndarray
    quantized_evals: int
    bitexit_skips: int
    total_pairs: int
    distance_mode: str = 'quantized_exact'

def bitexit_fps_py(pts: np.ndarray, n_samples: int, bits: int=12, start_idx: int=0) -> BitExitFPSResult:
    pts = np.ascontiguousarray(pts, dtype=np.float32)
    N = pts.shape[0]
    assert pts.ndim == 2 and pts.shape[1] == 3
    assert 1 <= n_samples <= N
    assert 0 <= start_idx < N
    assert 1 <= bits <= 20
    qpts, scale, bound_scale_sq = quantize_points(pts, bits)
    dist_min = np.full(N, np.inf, dtype=np.float64)
    selected = np.empty(n_samples, dtype=np.int64)
    current = start_idx
    exact_evals = 0
    bitexit_skips = 0
    for step in range(n_samples):
        selected[step] = current
        rx, ry, rz = pts[current]
        qrx, qry, qrz = (int(qpts[current, 0]), int(qpts[current, 1]), int(qpts[current, 2]))
        for i in range(N):
            old = dist_min[i]
            if old < 0.0:
                continue
            if step > 0:
                lb_units = lower_bound_units_sq(qrx, qry, qrz, int(qpts[i, 0]), int(qpts[i, 1]), int(qpts[i, 2]))
                lb_float = lb_units * bound_scale_sq
                if lb_float >= old:
                    bitexit_skips += 1
                    continue
            dx = float(pts[i, 0]) - rx
            dy = float(pts[i, 1]) - ry
            dz = float(pts[i, 2]) - rz
            d2 = dx * dx + dy * dy + dz * dz
            if d2 < old:
                dist_min[i] = d2
            exact_evals += 1
        dist_min[current] = -1.0
        current = int(np.argmax(dist_min))
    return BitExitFPSResult(indices=selected, exact_evals=exact_evals, bitexit_skips=bitexit_skips, total_pairs=N * n_samples)

def bitexit_fps_py_vec(pts: np.ndarray, n_samples: int, bits: int=12, start_idx: int=0) -> BitExitFPSResult:
    pts = np.ascontiguousarray(pts, dtype=np.float32)
    N = pts.shape[0]
    assert pts.ndim == 2 and pts.shape[1] == 3
    qpts, scale, bound_scale_sq = quantize_points(pts, bits)
    dist_min = np.full(N, np.inf, dtype=np.float64)
    selected = np.empty(n_samples, dtype=np.int64)
    current = start_idx
    exact_evals = 0
    bitexit_skips = 0
    for step in range(n_samples):
        selected[step] = current
        ref = pts[current]
        qref = qpts[current].astype(np.int64)
        active = dist_min >= 0.0
        if step > 0 and active.any():
            dq = np.abs(qpts[active].astype(np.int64) - qref)
            lb_dq = np.where(dq > 0, dq & ~(dq >> 2), 0)
            lc = np.maximum(0, lb_dq - 1)
            lb_units = (lc * lc).sum(axis=1)
            lb_float = lb_units.astype(np.float64) * bound_scale_sq
            active_idx = np.where(active)[0]
            old_active = dist_min[active_idx]
            skip_mask = lb_float >= old_active
            bitexit_skips += int(skip_mask.sum())
            need_idx = active_idx[~skip_mask]
        else:
            need_idx = np.where(active)[0]
        if need_idx.size > 0:
            diff = pts[need_idx].astype(np.float64) - ref.astype(np.float64)
            d2 = (diff * diff).sum(axis=1)
            improved = d2 < dist_min[need_idx]
            dist_min[need_idx] = np.where(improved, d2, dist_min[need_idx])
            exact_evals += int(need_idx.size)
        dist_min[current] = -1.0
        current = int(np.argmax(dist_min))
    return BitExitFPSResult(indices=selected, exact_evals=exact_evals, bitexit_skips=bitexit_skips, total_pairs=N * n_samples)

def bitexit_fps_py_quantized(pts: np.ndarray, n_samples: int, bits: int=12, start_idx: int=0) -> BitExitFPSV2Result:
    pts = np.ascontiguousarray(pts, dtype=np.float32)
    N = pts.shape[0]
    assert pts.ndim == 2 and pts.shape[1] == 3
    assert 1 <= n_samples <= N
    assert 0 <= start_idx < N
    assert 1 <= bits <= 20
    qpts, _scale, _bound_scale_sq = quantize_points(pts, bits)
    q64 = qpts.astype(np.int64, copy=False)
    dist_min = np.full(N, np.iinfo(np.int64).max, dtype=np.int64)
    selected = np.empty(n_samples, dtype=np.int64)
    current = start_idx
    quantized_evals = 0
    bitexit_skips = 0
    for step in range(n_samples):
        selected[step] = current
        qref = q64[current]
        for i in range(N):
            old = dist_min[i]
            if old < 0:
                continue
            if step > 0:
                lb_units = lower_bound_units_sq(int(qref[0]), int(qref[1]), int(qref[2]), int(q64[i, 0]), int(q64[i, 1]), int(q64[i, 2]))
                if lb_units >= old:
                    bitexit_skips += 1
                    continue
            dq = q64[i] - qref
            d2 = int(dq[0] * dq[0] + dq[1] * dq[1] + dq[2] * dq[2])
            if d2 < old:
                dist_min[i] = d2
            quantized_evals += 1
        dist_min[current] = -1
        current = int(np.argmax(dist_min))
    return BitExitFPSV2Result(indices=selected, quantized_evals=quantized_evals, bitexit_skips=bitexit_skips, total_pairs=N * n_samples)

def analyze_bitexit_variants(pts: np.ndarray, n_samples: int, bits: int=12, start_idx: int=0) -> dict:
    pts = np.ascontiguousarray(pts, dtype=np.float32)
    vanilla = fps_vanilla_like_numpy(pts, n_samples, start_idx=start_idx)
    v1 = bitexit_fps_py(pts, n_samples, bits=bits, start_idx=start_idx)
    v2 = bitexit_fps_py_quantized(pts, n_samples, bits=bits, start_idx=start_idx)
    v1_set = set(map(int, v1.indices))
    v2_set = set(map(int, v2.indices))
    vanilla_set = set(map(int, vanilla))

    def _set_iou(a: set[int], b: set[int]) -> float:
        union = a | b
        return float(len(a & b) / len(union)) if union else 1.0
    return {'bits': int(bits), 'n_points': int(pts.shape[0]), 'n_samples': int(n_samples), 'start_idx': int(start_idx), 'v1_matches_vanilla': bool(np.array_equal(v1.indices, vanilla)), 'v2_matches_vanilla': bool(np.array_equal(v2.indices, vanilla)), 'v1_v2_seq_match': bool(np.array_equal(v1.indices, v2.indices)), 'v1_set_equal_vanilla': bool(v1_set == vanilla_set), 'v2_set_equal_vanilla': bool(v2_set == vanilla_set), 'v1_set_iou': _set_iou(v1_set, vanilla_set), 'v2_set_iou': _set_iou(v2_set, vanilla_set), 'v1_skip_ratio': float(v1.bitexit_skips / max(1, v1.total_pairs)), 'v2_skip_ratio': float(v2.bitexit_skips / max(1, v2.total_pairs)), 'v1_exact_evals': int(v1.exact_evals), 'v2_quantized_evals': int(v2.quantized_evals), 'v2_distance_mode': v2.distance_mode, 'vanilla_indices_head': vanilla[:min(16, len(vanilla))].astype(np.int64).tolist(), 'v1_indices_head': v1.indices[:min(16, len(v1.indices))].astype(np.int64).tolist(), 'v2_indices_head': v2.indices[:min(16, len(v2.indices))].astype(np.int64).tolist()}

def compare_index_sequences(reference: np.ndarray, candidate: np.ndarray, prefix: str) -> dict:
    ref = np.asarray(reference, dtype=np.int64)
    cand = np.asarray(candidate, dtype=np.int64)
    ref_set = set(map(int, ref))
    cand_set = set(map(int, cand))
    union = ref_set | cand_set
    set_iou = float(len(ref_set & cand_set) / len(union)) if union else 1.0
    return {f'{prefix}_seq_match': bool(np.array_equal(ref, cand)), f'{prefix}_set_equal': bool(ref_set == cand_set), f'{prefix}_set_iou': set_iou, f'{prefix}_indices_head': cand[:min(16, len(cand))].astype(np.int64).tolist()}

def analyze_quantized_family_variants(pts: np.ndarray, n_samples: int, bits: int=12, start_idx: int=0, include_bitnn: bool=True) -> dict:
    pts = np.ascontiguousarray(pts, dtype=np.float32)
    vanilla = fps_vanilla_like_numpy(pts, n_samples, start_idx=start_idx)
    pts_t = torch.from_numpy(pts)
    vanilla_t = torch.from_numpy(vanilla.astype(np.int64))
    from methods.Vanilla.fps_quantized import fps_vanilla_quantized
    from src.metrics import compute_all
    q = fps_vanilla_quantized(pts, n_samples, bits=bits, start_idx=start_idx)
    v2 = bitexit_fps_py_quantized(pts, n_samples, bits=bits, start_idx=start_idx)
    q_t = torch.from_numpy(q.astype(np.int64))
    v2_t = torch.from_numpy(v2.indices.astype(np.int64))
    q_metrics = compute_all(pts_t, vanilla_t, q_t)
    v2_metrics = compute_all(pts_t, vanilla_t, v2_t)
    out = {'bits': int(bits), 'n_points': int(pts.shape[0]), 'n_samples': int(n_samples), 'start_idx': int(start_idx), 'vanilla_indices_head': vanilla[:min(16, len(vanilla))].astype(np.int64).tolist(), 'bitexit_v2_distance_mode': v2.distance_mode, 'bitexit_v2_skip_ratio': float(v2.bitexit_skips / max(1, v2.total_pairs)), 'bitexit_v2_quantized_evals': int(v2.quantized_evals), 'vanilla_quantized_coverage_mean_ratio': float(q_metrics['coverage_mean_ratio']), 'vanilla_quantized_coverage_max_ratio': float(q_metrics['coverage_max_ratio']), 'vanilla_quantized_chamfer': float(q_metrics['chamfer']), 'bitexit_v2_coverage_mean_ratio': float(v2_metrics['coverage_mean_ratio']), 'bitexit_v2_coverage_max_ratio': float(v2_metrics['coverage_max_ratio']), 'bitexit_v2_chamfer': float(v2_metrics['chamfer'])}
    out.update(compare_index_sequences(vanilla, q, 'vanilla_quantized'))
    out.update(compare_index_sequences(vanilla, v2.indices, 'bitexit_v2'))
    out.update(compare_index_sequences(q, v2.indices, 'vanilla_quantized_vs_v2'))
    if include_bitnn:
        try:
            from methods.BitNN.fps_bitnn import bitnn_FPS_cpu
            bitnn = bitnn_FPS_cpu(pts, n_samples, bits=bits, start_idx=start_idx, return_stats=True)
            bitnn_t = torch.from_numpy(bitnn.indices.astype(np.int64))
            bitnn_metrics = compute_all(pts_t, vanilla_t, bitnn_t)
            out.update(compare_index_sequences(vanilla, bitnn.indices, 'bitnn'))
            out.update(compare_index_sequences(q, bitnn.indices, 'vanilla_quantized_vs_bitnn'))
            out.update(compare_index_sequences(v2.indices, bitnn.indices, 'bitexit_v2_vs_bitnn'))
            out['bitnn_available'] = True
            out['bitnn_bit_skip_ratio'] = float(bitnn.stats.bit_skip_ratio)
            out['bitnn_full_distance_evals'] = int(bitnn.stats.full_distance_evals)
            out['bitnn_bits'] = int(bitnn.stats.bits)
            out['bitnn_coverage_mean_ratio'] = float(bitnn_metrics['coverage_mean_ratio'])
            out['bitnn_coverage_max_ratio'] = float(bitnn_metrics['coverage_max_ratio'])
            out['bitnn_chamfer'] = float(bitnn_metrics['chamfer'])
        except Exception as exc:
            out['bitnn_available'] = False
            out['bitnn_error'] = str(exc)
    return out

def fps_vanilla_like_numpy(pts: np.ndarray, n_samples: int, start_idx: int=0) -> np.ndarray:
    pts = np.ascontiguousarray(pts, dtype=np.float32)
    N = pts.shape[0]
    assert 1 <= n_samples <= N
    assert 0 <= start_idx < N
    dist_min = np.full(N, np.inf, dtype=np.float64)
    selected = np.empty(n_samples, dtype=np.int64)
    current = start_idx
    for step in range(n_samples):
        selected[step] = current
        diff = pts.astype(np.float64) - pts[current].astype(np.float64)
        d2 = (diff * diff).sum(axis=1)
        dist_min = np.minimum(dist_min, d2)
        dist_min[current] = -1.0
        current = int(np.argmax(dist_min))
    return selected
if __name__ == '__main__':
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from methods.Vanilla.fps_vanilla import fps_vanilla
    import torch
    rng = np.random.default_rng(42)
    pts_np = rng.random((1024, 3), dtype=np.float32)
    pts_th = torch.from_numpy(pts_np)
    vanilla = fps_vanilla(pts_th, 256, start_idx=0).numpy()
    for bits in (8, 12, 16):
        r_scalar = bitexit_fps_py(pts_np, 256, bits=bits, start_idx=0)
        r_vec = bitexit_fps_py_vec(pts_np, 256, bits=bits, start_idx=0)
        r_v2 = bitexit_fps_py_quantized(pts_np, 256, bits=bits, start_idx=0)
        match_vanilla = (r_scalar.indices == vanilla).all()
        match_vec = (r_scalar.indices == r_vec.indices).all()
        match_v2 = (r_v2.indices == vanilla).all()
        skip_pct_scalar = 100 * r_scalar.bitexit_skips / r_scalar.total_pairs
        skip_pct_vec = 100 * r_vec.bitexit_skips / r_vec.total_pairs
        skip_pct_v2 = 100 * r_v2.bitexit_skips / r_v2.total_pairs
