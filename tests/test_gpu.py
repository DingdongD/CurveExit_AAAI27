import importlib.util

import numpy as np
import pytest
import torch

from src import fps_batch


@pytest.mark.skipif(not torch.cuda.is_available() or importlib.util.find_spec('_fps_curve_cuda') is None,
                    reason='Optional CUDA hardware/native extension is unavailable')
@pytest.mark.parametrize('method', ['hilbert_cuda', 'morton_cuda', 'bitexit_v2_FPS_cuda', 'bitexit_v2_hilbert_cuda'])
def test_cuda_native_contract(method):
    points = np.random.default_rng(42).random((128, 3), dtype=np.float32)
    cpu = fps_batch(points, 32, method='vanilla', start_idx=0)
    gpu = fps_batch(torch.from_numpy(points).cuda(), 32, method=method, start_idx=0, bitexit_bits=20)
    assert gpu.is_cuda
    assert gpu.shape == (32,)
    assert len(set(gpu.tolist())) == 32
    assert len(set(gpu.tolist()) & set(cpu.tolist())) / 32 >= .95
