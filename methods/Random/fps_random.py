import time
import numpy as np
import torch
from typing import Union

def fps_random(pts: Union[torch.Tensor, np.ndarray], n_samples: int, seed: int=0) -> torch.Tensor:
    if isinstance(pts, np.ndarray):
        N = pts.shape[0]
        device = None
    else:
        N = pts.shape[0]
        device = pts.device
    assert 1 <= n_samples <= N
    rng = np.random.default_rng(seed if seed != 0 else None)
    idx = rng.choice(N, size=n_samples, replace=False)
    idx_t = torch.from_numpy(idx.astype(np.int64))
    if device is not None:
        idx_t = idx_t.to(device)
    return idx_t

def fps_random_np(pts: np.ndarray, n_samples: int, seed: int=0) -> np.ndarray:
    N = pts.shape[0]
    assert 1 <= n_samples <= N
    rng = np.random.default_rng(seed if seed != 0 else None)
    return rng.choice(N, size=n_samples, replace=False).astype(np.int64)

def fps_random_timed(pts: Union[torch.Tensor, np.ndarray], n_samples: int, seed: int=0, warmup: int=1, repeats: int=5):
    for _ in range(warmup):
        fps_random(pts, n_samples, seed)
    elapsed = []
    result = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        result = fps_random(pts, n_samples, seed)
        elapsed.append((time.perf_counter() - t0) * 1000.0)
    return (result, float(sum(elapsed) / len(elapsed)))
