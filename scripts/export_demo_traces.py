"""Export deterministic real CPU sequences and native prefix-work counters."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import fps_batch
from src.fps_cpp import bucket_fps_cpp_with_stats
from src.fps_bitexit import bitexit_v2_FPS_cpu
from src.fps_bitexit_curve import bitexit_v2_curve_FPS_cpp
from _fps_curve_cpp import _demo_updates

BUCKET = 16
TRACE_METHODS = {'hilbert_cpp': 'hilbert', 'morton_cpp': 'morton',
                 'bitexit_v2_hilbert_cpp': 'curveexit', 'bitexit_v2_FPS_cpu': 'bitexit'}

METHODS = [('vanilla', 'Vanilla FPS'), ('hilbert_cpp', 'HSFC-FPS'),
           ('morton_cpp', 'Morton-FPS'), ('bitexit_v2_FPS_cpu', 'BitExit-FPS'),
           ('bitexit_v2_hilbert_cpp', 'CurveExit'), ('random', 'Random')]


def clouds(seed=42, n=512):
    rng = np.random.default_rng(seed)
    uniform = rng.random((n, 3), dtype=np.float32)
    centers = np.array([[.18,.2,.25], [.8,.25,.65], [.3,.8,.7], [.75,.8,.2]])
    clustered = np.clip(centers[np.arange(n) % 4] + rng.normal(0, .075, (n, 3)), 0, 1).astype(np.float32)
    u, v = rng.uniform(0, 2*np.pi, (2, n))
    surface = np.column_stack([.5 + (.32+.12*np.cos(v))*np.cos(u),
                               .5 + (.32+.12*np.cos(v))*np.sin(u), .5+.12*np.sin(v)]).astype(np.float32)
    return [('uniform', 'Uniform volume', uniform), ('clusters', 'Four clusters', clustered),
            ('surface', 'Torus surface', surface)]


def native_prefix(points, method, k):
    if method in {'hilbert_cpp', 'morton_cpp'}:
        out = bucket_fps_cpp_with_stats(points, k, curve='hilbert' if method == 'hilbert_cpp' else 'morton',
                                        bucket_size=BUCKET, bits=10)
    elif method == 'bitexit_v2_FPS_cpu':
        out = bitexit_v2_FPS_cpu(points, k, bits=20, return_stats=True)
    elif method == 'bitexit_v2_hilbert_cpp':
        out = bitexit_v2_curve_FPS_cpp(points, k, bucket_size=BUCKET, curve_bits=10,
                                      bitexit_bits=20, return_stats=True)
    else:
        return None
    stats = asdict(out.stats)
    stats = {key: value for key, value in stats.items() if not key.endswith('_ms')}
    return out.indices, stats


def export(seed=42, n=512, m=64):
    datasets = []
    for ident, label, points in clouds(seed, n):
        methods = []
        for method, name in METHODS:
            frames, order = ([], [])
            if method in TRACE_METHODS:
                frames, order = _demo_updates(points, TRACE_METHODS[method], m, BUCKET)
            # Curve kernels update with centroid k while selecting k+1.
            extra = int(bool(order))
            indices = fps_batch(points, m+extra, method=method, seed=seed, start_idx=0,
                                bits=10, curve_bits=10, bucket_size=BUCKET, bitexit_bits=20).tolist()
            steps = []
            for k in range(1, m+1):
                native = native_prefix(points, method, k+extra)
                if native is not None:
                    selected, stats = native
                    if list(selected) != indices[:k+extra]:
                        raise RuntimeError(f'{method}: native stats sequence differs from public API')
                    previous = steps[-1] if steps else {}
                    for symbol, key in [('e', 'distance_evals'), ('b', 'bitexit_skips'),
                                        ('r', 'bucket_pruned_points')]:
                        if key in stats and frames[k-1].count(symbol) != stats[key] - previous.get(key, 0):
                            raise RuntimeError(f'{method}: inconsistent {key} at step {k}')
                    # Compare k updates against k dense passes, excluding the initial seed.
                    stats = {key: value for key, value in stats.items() if not key.endswith('_ratio')}
                    stats['full_distance_evals'] = n*k
                elif method == 'vanilla':
                    stats = dict(full_distance_evals=n*k, distance_evals=n*k)
                else:
                    stats = None
                steps.append(stats)
            methods.append(dict(id=method, label=name, indices=indices[:m], steps=steps,
                                frames=frames, order=order))
        datasets.append(dict(id=ident, label=label, points=points.tolist(), sample_count=m,
                             input_sha256=hashlib.sha256(points.tobytes()).hexdigest(), methods=methods))
    return dict(schema_version=2,
                provenance=dict(engine='FPSBench CPU', seed=seed, start_idx=0, curve_bits=10,
                                hilbert='Skilling XYZ MSB-first', morton='XYZ bit interleave, x at 3i',
                                bucket_size=BUCKET, bitexit_bits=20,
                                decisions=dict(r='region exit', b='bit exit', e='full evaluation',
                                               s='selected point skipped'),
                                playback='Precomputed native sequences; not a browser latency benchmark'),
                datasets=datasets)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'docs/demo/traces.json')
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(export(), separators=(',', ':')) + '\n', encoding='utf-8')
    print('Exported 3 synthetic datasets, 6 methods, 64 sampling steps per trace')


if __name__ == '__main__':
    main()
