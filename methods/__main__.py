"""List method contracts or run an explicit method on a seeded/input point cloud."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from .catalog import method_catalog


def main(argv=None):
    entries = {entry['name']: entry for entry in method_catalog()['methods']}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', nargs='?', choices=['list'])
    parser.add_argument('--method', choices=sorted(entries))
    parser.add_argument('--n', type=int, default=128)
    parser.add_argument('--k', type=int, default=24)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--start-idx', type=int, default=0)
    parser.add_argument('--device', choices=['cpu', 'cuda'])
    parser.add_argument('--input', type=Path, help='Local finite (N,3) NumPy .npy array')
    parser.add_argument('--options', default='{}', help='JSON object of fps_batch keyword options')
    args = parser.parse_args(argv)
    if args.command == 'list':
        if args.method:
            parser.error('list cannot be combined with --method')
        print(json.dumps(method_catalog(), indent=2))
        return 0
    if not args.method:
        parser.error('supply --method or use list')
    entry = entries[args.method]
    device = args.device or entry['device']
    if device != entry['device']:
        parser.error(f"method {args.method!r} requires device {entry['device']!r}")
    try:
        options = json.loads(args.options)
    except json.JSONDecodeError as exc:
        parser.error(f'--options must be a JSON object: {exc.msg}')
    if not isinstance(options, dict):
        parser.error('--options must be a JSON object')
    if set(options) & {'method', 'start_idx', 'seed', 'n_samples', 'pts'}:
        parser.error('--options cannot override method, start_idx, seed, n_samples or pts')
    try:
        if args.input:
            points = np.asarray(np.load(args.input, allow_pickle=False), dtype=np.float32)
        else:
            if args.n < 1:
                raise ValueError('require N >= 1')
            points = np.random.default_rng(args.seed).random((args.n, 3), dtype=np.float32)
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError('points must be finite with shape (N,3)')
        if not 1 <= args.k <= len(points):
            raise ValueError('require 1 <= k <= N')
        if not 0 <= args.start_idx < len(points):
            raise ValueError('require 0 <= start_idx < N')
        if not entry['supports_start_idx'] and args.start_idx != 0:
            raise ValueError(f'method {args.method!r} does not support custom start_idx')
        if device == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but unavailable; no CPU fallback is used')
        tensor = torch.from_numpy(np.ascontiguousarray(points)).to(device)
        if device == 'cuda':
            torch.cuda.synchronize()
        start = time.perf_counter()
        if args.method == 'nsfps_python':
            from .NSFPS.fps_nsfps import nsfps_python_exact
            indices = nsfps_python_exact(points, args.k, start_idx=args.start_idx, **options)
        else:
            from src.fps_batch import fps_batch
            indices = fps_batch(tensor, args.k, method=args.method, start_idx=args.start_idx,
                                seed=args.seed, **options)
        if device == 'cuda':
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        if isinstance(indices, torch.Tensor):
            indices = indices.detach().cpu().numpy()
        indices = np.asarray(indices, dtype=np.int64)
        if (indices.shape != (args.k,) or len(np.unique(indices)) != args.k
                or indices.min() < 0 or indices.max() >= len(points)):
            raise RuntimeError('method returned fewer than k unique valid indices; result was not padded or replaced')
    except (ImportError, OSError, ValueError, TypeError, RuntimeError) as exc:
        print(f'{args.method}: {exc}\nRequirements: {entry["requirements"]}', file=sys.stderr)
        return 1
    print(json.dumps(dict(method=args.method, family=entry['family'], device=device,
                          n=len(points), k=args.k, seed=args.seed, start_idx=args.start_idx,
                          options=options, quality=entry['quality'], elapsed_ms=elapsed_ms,
                          timing_scope='Single API call, including allocation/preprocessing; not a benchmark',
                          indices=indices.tolist()), indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
