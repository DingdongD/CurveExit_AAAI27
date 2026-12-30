"""Import, ownership and execution contracts for the method-family layout."""
import ast
import importlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from setuptools import find_packages


ROOT = Path(__file__).resolve().parents[1]
MODULES = {
    'fps_vanilla': 'Vanilla', 'fps_quantized': 'Vanilla',
    '_pointnet2_batch': 'Vanilla', 'fps_random': 'Random',
    'fps_quickfps': 'QuickFPS', '_quickfps_cuda_strict': 'QuickFPS',
    'fps_fractal': 'FractalCloud', '_fractalcloud': 'FractalCloud',
    'fps_flashfps': 'FlashFPS', 'fps_nsfps': 'NSFPS',
    'fps_pnnpu': 'PNNPU', 'fps_octree': 'Octree',
    'fps_hilbert': 'CurveExit', 'fps_cpp': 'CurveExit',
    'fps_cuda': 'CurveExit', 'fps_bitexit_curve': 'CurveExit',
    'encoding': 'CurveExit', 'fps_bitexit': 'BitExit',
    'fps_bitexit_py': 'BitExit', 'fps_bitnn': 'BitNN',
}
CPU_EXAMPLES = {
    'Vanilla': 'vanilla', 'Random': 'random', 'QuickFPS': 'quickfps_cpu',
    'FractalCloud': 'fractal_cpu', 'FlashFPS': 'flashfps_cpu',
    'NSFPS': 'nsfps_python', 'PNNPU': 'pnnpu_hfps_cpu',
    'Octree': 'octree_cpu', 'CurveExit': 'hilbert_py',
    'BitExit': 'bitexit_v2_FPS_cpu', 'BitNN': 'bitnn_FPS_cpu',
}
NATIVE_EXAMPLES = {'quickfps_cpu', 'pnnpu_hfps_cpu', 'bitexit_v2_FPS_cpu', 'bitnn_FPS_cpu'}


def run_python(*args):
    return subprocess.run([sys.executable, *args], cwd=ROOT, text=True,
                          capture_output=True, timeout=60)


@pytest.mark.parametrize('module,family', MODULES.items())
def test_legacy_module_aliases_actual_family_implementation(module, family):
    target = ROOT / 'methods' / family / f'{module}.py'
    assert target.is_file(), f'Implementation must live in {target.relative_to(ROOT)}'
    canonical = importlib.import_module(f'methods.{family}.{module}')
    legacy = importlib.import_module(f'src.{module}')
    assert legacy is canonical
    assert Path(canonical.__file__).resolve() == target
    assert any(isinstance(node, (ast.FunctionDef, ast.ClassDef))
               for node in ast.parse(target.read_text()).body)
    wrapper = ast.parse((ROOT / 'src' / f'{module}.py').read_text())
    assert not any(isinstance(node, (ast.FunctionDef, ast.ClassDef)) for node in ast.walk(wrapper))


@pytest.mark.parametrize('family', sorted(set(MODULES.values())))
def test_family_can_be_imported_before_legacy_package(family):
    modules = [name for name, owner in MODULES.items() if owner == family]
    code = (
        'import importlib; '
        f'[importlib.import_module("methods.{family}." + name) for name in {modules!r}]; '
        'from src import fps_batch, fps_vanilla, BatchFPS; '
        'import numpy as np; '
        'assert callable(fps_batch) and callable(fps_vanilla); '
        'assert fps_batch(np.eye(3, dtype=np.float32), 2, method="vanilla").shape == (2,)'
    )
    result = run_python('-c', code)
    assert result.returncode == 0, result.stderr


def test_private_loader_state_is_shared_with_legacy_module(monkeypatch):
    legacy = importlib.import_module('src._quickfps_cuda_strict')
    canonical = importlib.import_module('methods.QuickFPS._quickfps_cuda_strict')
    sentinel = object()
    monkeypatch.setattr(legacy, '_mod', sentinel)
    assert canonical.get_quickfps_cuda_strict() is sentinel


def test_fractal_partition_sources_are_owned_and_packaged_by_family():
    family = ROOT / 'methods' / 'FractalCloud'
    for name in ('fractal_partition_torch.cpp', 'fractal_partition_cuda.cu'):
        assert (family / 'csrc' / name).is_file()
        assert not (ROOT / 'csrc' / name).exists()
    assert (ROOT / 'csrc' / 'fps_curve.cpp').is_file()
    assert (ROOT / 'csrc' / 'fps_curve_cuda.cu').is_file()
    packages = find_packages(include=['methods', 'methods.*'])
    assert all(f'methods.{family}' in packages for family in CPU_EXAMPLES)
    tree = ast.parse((ROOT / 'setup.py').read_text())
    call = next(node for node in ast.walk(tree)
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == 'find_packages')
    include = ast.literal_eval(next(kw.value for kw in call.keywords if kw.arg == 'include'))
    assert 'methods' in include and 'methods.*' in include


def test_cli_lists_all_dispatch_methods_without_claiming_availability():
    from src.fps_batch import fps_method_specs
    result = run_python('-m', 'methods', 'list')
    assert result.returncode == 0, result.stderr
    catalog = json.loads(result.stdout)
    entries = {item['name']: item for item in catalog['methods']}
    assert set(fps_method_specs()) <= set(entries)
    assert set(CPU_EXAMPLES) == {item['family'] for item in entries.values()}
    assert catalog['requirements_checked'] is False
    assert 'not shipped' in entries['quickfps_cuda']['requirements']
    assert 'not shipped' in entries['nsfps_cpu']['requirements']
    assert 'not shipped' in entries['vanilla_cuda']['requirements']


@pytest.mark.parametrize('family,method', CPU_EXAMPLES.items())
def test_documented_cpu_entrypoint(family, method):
    guide = ROOT / 'methods' / family / 'README.md'
    assert guide.is_file()
    assert f'python -m methods --method {method}' in guide.read_text()
    if method in NATIVE_EXAMPLES and importlib.util.find_spec('_fps_curve_cpp') is None:
        pytest.skip('Optional shared CPU extension is not built')
    result = run_python('-m', 'methods', '--method', method, '--n', '64', '--k', '12')
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report['method'] == method
    assert report['family'] == family
    assert report['device'] == 'cpu'
    assert len(report['indices']) == len(set(report['indices'])) == 12
    assert all(0 <= value < 64 for value in report['indices'])


@pytest.mark.parametrize('args,message', [
    (['--method', 'not_a_method'], 'invalid choice'),
    (['--method', 'vanilla', '--n', '4', '--k', '5'], '1 <= k <= N'),
    (['--method', 'vanilla', '--device', 'cuda'], 'requires device'),
    (['--method', 'vanilla', '--options', '[]'], 'JSON object'),
    (['--method', 'vanilla', '--options', '{'], 'JSON'),
])
def test_cli_rejects_invalid_requests(args, message):
    result = run_python('-m', 'methods', *args)
    assert result.returncode != 0
    assert message in result.stderr


def test_cli_executes_input_file_without_replacing_points(tmp_path):
    from src import fps_batch
    points = np.random.default_rng(9).random((40, 3), dtype=np.float32)
    path = tmp_path / 'points.npy'
    np.save(path, points)
    result = run_python('-m', 'methods', '--method', 'vanilla', '--input', str(path),
                        '--k', '8', '--start-idx', '3')
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report['n'] == 40
    assert report['indices'] == fps_batch(points, 8, method='vanilla', start_idx=3).tolist()
