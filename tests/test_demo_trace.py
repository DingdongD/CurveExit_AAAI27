import numpy as np
import pytest

import _fps_curve_cpp as native


@pytest.mark.parametrize('method', ['curveexit', 'hilbert', 'morton', 'bitexit'])
def test_update_trace_matches_native_decisions(method):
    points = np.random.default_rng(42).random((259, 3), dtype=np.float32)
    frames, order = native._demo_updates(points, method, 24, 16)
    assert len(frames) == 24
    if method != 'bitexit':
        assert sorted(order) == list(range(len(points)))
    previous = {}
    for k, frame in enumerate(frames, 1):
        if method == 'curveexit':
            stats = native.bucket_bitexit_v2_fps_cpp(points, k+1, 'hilbert', 16, 0, 10, 20)
        elif method == 'bitexit':
            stats = native.bitexit_v2_fps_cpp(points, k, 20, 0)
        else:
            stats = native.bucket_fps_cpp_stats(points, k+1, method, 16, 0, 10)
        assert len(frame) == len(points)
        assert frame.count('e') == stats['distance_evals'] - previous.get('distance_evals', 0)
        assert frame.count('b') == stats.get('bitexit_skips', 0) - previous.get('bitexit_skips', 0)
        if method == 'curveexit':
            assert frame.count('r') == stats['bucket_pruned_points'] - previous.get('bucket_pruned_points', 0)
            assert all(frame[i] in 'rs' for i in stats['indices'][:k])
            assert frame.count('s') + frame.count('r') + frame.count('b') + frame.count('e') == len(points)
        previous = stats
