import numpy as np
import pytest
import torch

from src import fps_batch


@pytest.mark.parametrize('method', ['vanilla', 'hilbert_py', 'morton_py', 'hilbert_cpp', 'morton_cpp',
                                   'bitexit_v2_FPS_cpu', 'bitexit_v2_hilbert_cpp'])
def test_real_operator_contract_and_determinism(method):
    points = np.random.default_rng(42).random((128, 3), dtype=np.float32)
    one = fps_batch(points, 24, method=method, start_idx=0, bitexit_bits=20)
    two = fps_batch(points, 24, method=method, start_idx=0, bitexit_bits=20)
    assert one.shape == (24,)
    assert one.dtype == torch.int64
    assert one[0] == 0
    assert one.unique().numel() == 24
    assert torch.equal(one, two)
    reference = fps_batch(points, 24, method='vanilla')
    assert len(set(one.tolist()) & set(reference.tolist())) / 24 >= .95


@pytest.mark.parametrize('points,k,start', [
    (np.zeros((5, 2)), 2, 0), (np.zeros((0, 3)), 1, 0),
    (np.zeros((5, 3)), 6, 0), (np.zeros((5, 3)), 2, -1),
    (np.full((5, 3), np.nan), 2, 0),
])
def test_reject_invalid_inputs_before_native_call(points, k, start):
    with pytest.raises(ValueError):
        fps_batch(points, k, method='hilbert_cpp', start_idx=start)


def test_quantized_fusion_preserves_quantized_sequence():
    points = np.random.default_rng(12).random((256, 3), dtype=np.float32)
    reference = fps_batch(points, 64, method='vanilla_quant_cpu', quant_bits=20)
    for method in ['bitexit_v2_FPS_cpu', 'bitexit_v2_hilbert_cpp', 'bitexit_v2_morton_cpp']:
        selected = fps_batch(points, 64, method=method, bitexit_bits=20, bucket_size=32)
        assert torch.equal(reference, selected), method
