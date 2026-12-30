"""Sequences captured from the original layout before moving implementations."""
import importlib.util

import numpy as np
import pytest

from src import fps_batch


EXACT = [0, 21, 22, 16, 27, 60, 34, 35, 4, 46, 17, 38]
PYTHON_METHODS = ['vanilla', 'hilbert_py', 'morton_py', 'octree_cpu', 'fractal_cpu']
NATIVE_METHODS = [
    'bitexit_FPS_cpu', 'bitexit_v2_FPS_cpu', 'bitnn_FPS_cpu', 'octree_cpp',
    'quickfps_cpu', 'hilbert_cpp', 'morton_cpp', 'bitexit_hilbert_cpp',
    'bitexit_morton_cpp', 'bitexit_v2_hilbert_cpp', 'bitexit_v2_morton_cpp',
]


@pytest.mark.parametrize('method', PYTHON_METHODS + NATIVE_METHODS)
def test_original_exact_cpu_sequence(method):
    if method in NATIVE_METHODS and importlib.util.find_spec('_fps_curve_cpp') is None:
        pytest.skip('Optional shared CPU extension is not built')
    points = np.random.default_rng(7).random((64, 3), dtype=np.float32)
    assert fps_batch(points, 12, method=method).tolist() == EXACT


@pytest.mark.parametrize('method,expected', [
    ('random', [24, 5, 41, 33, 36, 49, 4, 56, 61, 59, 62, 12]),
    ('vanilla_quant_cpu', [0, 21, 22, 16, 27, 60, 34, 35, 4, 46, 38, 17]),
    ('pnnpu_hfps_cpu', [22, 30, 21, 16, 9, 27, 60, 34, 17, 2, 4, 0]),
    ('flashfps_cpu', [0, 21, 22, 16, 27, 4, 34, 35, 8, 1, 2, 3]),
])
def test_original_other_cpu_sequences(method, expected):
    if method == 'pnnpu_hfps_cpu' and importlib.util.find_spec('_fps_curve_cpp') is None:
        pytest.skip('Optional shared CPU extension is not built')
    points = np.random.default_rng(7).random((64, 3), dtype=np.float32)
    assert fps_batch(points, 12, method=method, seed=42).tolist() == expected
