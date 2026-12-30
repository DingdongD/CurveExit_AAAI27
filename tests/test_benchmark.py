import numpy as np
import pytest

from bench.benchmark import fidelity, make_cloud, run_benchmark


def test_seeded_cloud_and_fidelity():
    points = make_cloud(64, 42)
    np.testing.assert_array_equal(points, make_cloud(64, 42))
    assert not np.array_equal(points, make_cloud(64, 43))
    result = fidelity(points, [0, 1, 2], [0, 1, 2])
    assert result['overlap'] == result['set_iou'] == 1
    assert result['sequence_match'] == 1
    assert result['coverage_radius'] >= 0


def test_benchmark_records_raw_timings_and_shared_inputs():
    result = run_benchmark(n=64, m=16, methods=['vanilla', 'random'], repeats=2, warmup=0)
    assert result['config']['seed'] == 42
    assert len(result['input_sha256']) == 64
    assert len(result['results']) == 2
    for row in result['results']:
        assert len(row['times_ms']) == 2
        assert row['median_ms'] > 0
        assert row['fidelity']['coverage_radius'] >= 0


@pytest.mark.parametrize('kwargs', [{'n': 0}, {'n': 16, 'm': 17}, {'repeats': 0}, {'warmup': -1}])
def test_invalid_benchmark_configs(kwargs):
    with pytest.raises(ValueError):
        run_benchmark(**kwargs)
