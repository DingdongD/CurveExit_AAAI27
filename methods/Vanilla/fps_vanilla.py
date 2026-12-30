import time
import torch

def fps_vanilla(pts: torch.Tensor, n_samples: int, start_idx: int=0) -> torch.Tensor:
    N = pts.shape[0]
    assert 1 <= n_samples <= N
    assert 0 <= start_idx < N
    dist_min = torch.full((N,), float('inf'), dtype=torch.float32, device=pts.device)
    selected = torch.empty(n_samples, dtype=torch.long, device=pts.device)
    current = start_idx
    for i in range(n_samples):
        selected[i] = current
        ref = pts[current]
        d = ((pts - ref) ** 2).sum(dim=1)
        torch.minimum(dist_min, d, out=dist_min)
        dist_min[current] = -1.0
        current = int(dist_min.argmax())
    return selected

def fps_vanilla_timed(pts: torch.Tensor, n_samples: int, start_idx: int=0, warmup: int=1, repeats: int=5):
    for _ in range(warmup):
        fps_vanilla(pts, n_samples, start_idx)
    elapsed = []
    result = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        result = fps_vanilla(pts, n_samples, start_idx)
        elapsed.append((time.perf_counter() - t0) * 1000.0)
    return (result, float(sum(elapsed) / len(elapsed)))
