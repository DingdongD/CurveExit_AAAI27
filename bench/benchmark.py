"""Seeded operator latency and fidelity benchmark with explicit backend IDs."""
import argparse
import hashlib
import json
import platform
from pathlib import Path
import statistics
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import fps_batch

CPU_METHODS = ['vanilla', 'hilbert_cpp', 'morton_cpp', 'bitexit_v2_FPS_cpu', 'bitexit_v2_hilbert_cpp']
GPU_METHODS = ['hilbert_cuda', 'morton_cuda', 'bitexit_v2_FPS_cuda', 'bitexit_v2_hilbert_cuda']


def make_cloud(n, seed):
    if n < 1:
        raise ValueError('n must be positive')
    return np.random.default_rng(seed).random((n, 3), dtype=np.float32)


def fidelity(points, indices, reference):
    indices, reference = np.asarray(indices), np.asarray(reference)
    own, ref = set(indices.tolist()), set(reference.tolist())
    distances = np.full(len(points), np.inf)
    for index in indices:
        distances = np.minimum(distances, np.sum((points - points[index]) ** 2, axis=1))
    return dict(overlap=len(own & ref) / len(ref), set_iou=len(own & ref) / len(own | ref),
                sequence_match=float(np.mean(indices == reference)),
                coverage_radius=float(np.sqrt(distances.max())))


def run_benchmark(n=512, m=64, seed=42, warmup=1, repeats=3, device='cpu', methods=None, points=None):
    if n < 1 or not 1 <= m <= n or repeats < 1 or warmup < 0:
        raise ValueError('require N >= M >= 1, repeats >= 1, warmup >= 0')
    if device not in {'cpu', 'cuda'}:
        raise ValueError('device must be cpu or cuda')
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable; no CPU fallback is used')
    points = make_cloud(n, seed) if points is None else np.ascontiguousarray(points, dtype=np.float32)
    if points.shape != (n, 3) or not np.isfinite(points).all():
        raise ValueError('points must be finite with shape (N, 3)')
    methods = methods if methods is not None else (CPU_METHODS if device == 'cpu' else GPU_METHODS)
    # The floating-point reference remains independent of the encoded operators.
    reference = fps_batch(points, m, method='vanilla', start_idx=0).numpy()
    tensor = torch.from_numpy(points).to(device)
    config = dict(n=n, m=m, seed=seed, warmup=warmup, repeats=repeats, device=device,
                  start_idx=0, curve_bits=10, bits=10, bucket_size=64, bitexit_bits=20, quant_bits=20)
    results = []
    for method in methods:
        times = []
        for iteration in range(warmup + repeats):
            if device == 'cuda':
                torch.cuda.synchronize()
            start = time.perf_counter()
            indices = fps_batch(tensor, m, method=method, start_idx=0, seed=seed,
                                curve_bits=10, bits=10, bucket_size=64, bitexit_bits=20, quant_bits=20)
            if device == 'cuda':
                torch.cuda.synchronize()
            elapsed = (time.perf_counter() - start) * 1000
            if iteration >= warmup:
                times.append(elapsed)
        selected = indices.detach().cpu().numpy()
        if selected.shape != (m,) or len(np.unique(selected)) != m or selected.min() < 0 or selected.max() >= n:
            raise RuntimeError(f'{method} returned an invalid sequence')
        results.append(dict(method=method, times_ms=times, median_ms=statistics.median(times),
                            fidelity=fidelity(points, selected, reference)))
    return dict(schema_version=1, config=config,
                input_sha256=hashlib.sha256(points.tobytes()).hexdigest(),
                environment=dict(python=platform.python_version(), numpy=np.__version__, torch=torch.__version__,
                                 platform=platform.system(), machine=platform.machine(), cuda=torch.version.cuda,
                                 gpu=torch.cuda.get_device_name() if device == 'cuda' else None,
                                 torch_threads=torch.get_num_threads()),
                timing_scope='Public API call including sorting/metadata and allocation; excluding H2D transfer and fidelity evaluation',
                results=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key, default in [('n', 512), ('m', 64), ('seed', 42), ('warmup', 1), ('repeats', 3)]:
        parser.add_argument(f'--{key}', type=int, default=default)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--methods', nargs='+')
    parser.add_argument('--input', type=Path, help='User-provided (N,3) float32 .npy file; never uploaded')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    points = np.load(args.input, allow_pickle=False) if args.input else None
    result = run_benchmark(args.n, args.m, args.seed, args.warmup, args.repeats, args.device, args.methods, points)
    text = json.dumps(result, indent=2) + '\n'
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
