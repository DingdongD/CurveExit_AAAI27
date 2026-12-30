import time
from dataclasses import dataclass, field
from typing import List, Optional
import torch
from .encoding import sort_by_curve

@dataclass
class _BucketMeta:
    start: int
    end: int
    bbox_min: torch.Tensor
    bbox_max: torch.Tensor

def _build_buckets(sorted_pts: torch.Tensor, bucket_size: int) -> List[_BucketMeta]:
    N = sorted_pts.shape[0]
    buckets = []
    start = 0
    while start < N:
        end = min(start + bucket_size, N)
        chunk = sorted_pts[start:end]
        buckets.append(_BucketMeta(start=start, end=end, bbox_min=chunk.min(0).values, bbox_max=chunk.max(0).values))
        start = end
    return buckets

@dataclass
class SamplingResult:
    indices: torch.Tensor
    prune_rates: List[float]
    preprocess_ms: float
    fps_ms: float
    distance_evals: int = 0
    full_distance_evals: int = 0
    distance_prune_ratio: float = 0.0

class HilbertBucketFPS:

    def __init__(self, pts: torch.Tensor, bucket_size: int=64, curve: str='hilbert', bits: int=10):
        t0 = time.perf_counter()
        self.pts_orig = pts.float()
        self.N = pts.shape[0]
        self.bucket_size = bucket_size
        self.curve = curve
        self._sorted_pts, self._sort_order, self._inv_order, self._codes = sort_by_curve(pts, curve=curve, bits=bits)
        self._sorted_pts = self._sorted_pts.float()
        self._buckets = _build_buckets(self._sorted_pts, bucket_size)
        self.B = len(self._buckets)
        self._bbox_min = torch.stack([b.bbox_min for b in self._buckets])
        self._bbox_max = torch.stack([b.bbox_max for b in self._buckets])
        self.preprocess_ms = (time.perf_counter() - t0) * 1000.0

    def sample(self, n_samples: int, start_idx: int=0) -> SamplingResult:
        assert 1 <= n_samples <= self.N
        assert 0 <= start_idx < self.N
        t0 = time.perf_counter()
        N = self.N
        B = self.B
        sp = self._sorted_pts
        device = sp.device
        dist_min = torch.full((N,), float('inf'), dtype=torch.float32, device=device)
        bucket_max = torch.full((B,), float('inf'), dtype=torch.float32, device=device)
        selected_sorted: List[int] = []
        prune_rates: List[float] = []
        distance_evals = 0
        current_sorted = int(self._inv_order[start_idx])
        for step in range(n_samples):
            selected_sorted.append(current_sorted)
            ref = sp[current_sorted]
            hi = torch.clamp(ref.unsqueeze(0) - self._bbox_max, min=0.0)
            lo = torch.clamp(self._bbox_min - ref.unsqueeze(0), min=0.0)
            d_lower_sq = (hi * hi + lo * lo).sum(dim=1)
            needs = d_lower_sq < bucket_max
            n_pruned = int((~needs).sum())
            prune_rates.append(n_pruned / B)
            for bi in torch.where(needs)[0].tolist():
                bk = self._buckets[bi]
                chunk = sp[bk.start:bk.end]
                d = ((chunk - ref) ** 2).sum(dim=1)
                distance_evals += int(bk.end - bk.start)
                sl = slice(bk.start, bk.end)
                improved = d < dist_min[sl]
                dist_min[sl] = torch.where(improved, d, dist_min[sl])
                bucket_max[bi] = dist_min[sl].max()
            dist_min[current_sorted] = -1.0
            bi_cur = current_sorted // self.bucket_size
            if bi_cur < B:
                sl = slice(self._buckets[bi_cur].start, self._buckets[bi_cur].end)
                bucket_max[bi_cur] = dist_min[sl].max()
            current_sorted = int(dist_min.argmax())
        sel_tensor = self._sort_order[torch.tensor(selected_sorted, dtype=torch.long)]
        fps_ms = (time.perf_counter() - t0) * 1000.0
        full_distance_evals = int(N * n_samples)
        return SamplingResult(indices=sel_tensor, prune_rates=prune_rates, preprocess_ms=self.preprocess_ms, fps_ms=fps_ms, distance_evals=distance_evals, full_distance_evals=full_distance_evals, distance_prune_ratio=1.0 - distance_evals / full_distance_evals if full_distance_evals > 0 else 0.0)

def fps_hilbert_bucket(pts: torch.Tensor, n_samples: int, bucket_size: int=64, start_idx: int=0, curve: str='hilbert', bits: int=10) -> torch.Tensor:
    sampler = HilbertBucketFPS(pts, bucket_size=bucket_size, curve=curve, bits=bits)
    return sampler.sample(n_samples, start_idx=start_idx).indices

def fps_bucket_timed(pts: torch.Tensor, n_samples: int, bucket_size: int=64, start_idx: int=0, curve: str='hilbert', bits: int=10, warmup: int=1, repeats: int=5):
    for _ in range(warmup):
        sampler = HilbertBucketFPS(pts, bucket_size=bucket_size, curve=curve, bits=bits)
        sampler.sample(n_samples, start_idx=start_idx)
    fps_times, total_times = ([], [])
    result = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        sampler = HilbertBucketFPS(pts, bucket_size=bucket_size, curve=curve, bits=bits)
        result = sampler.sample(n_samples, start_idx=start_idx)
        total_times.append((time.perf_counter() - t0) * 1000.0)
        fps_times.append(result.fps_ms)
    mean_fps = sum(fps_times) / len(fps_times)
    mean_total = sum(total_times) / len(total_times)
    return (result, mean_fps, mean_total)
