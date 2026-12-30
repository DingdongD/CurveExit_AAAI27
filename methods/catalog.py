"""Method ownership and dependency contracts, not runtime availability claims."""
from dataclasses import asdict


FAMILY_METHODS = {
    'Vanilla': ('vanilla', 'vanilla_cpu', 'vanilla_cuda', 'vanilla_quant_cpu', 'vanilla_quant_cuda'),
    'Random': ('random', 'random_stage1_cuda'),
    'QuickFPS': ('quickfps_cpu', 'quickfps_cpu_median', 'quickfps_cuda'),
    'FractalCloud': ('fractal_cpu', 'fractal_cuda'),
    'FlashFPS': ('flashfps_cpu', 'flashfps_cuda', 'flashfps_keep50_cuda'),
    'NSFPS': ('nsfps_cpu', 'nsfps_cpu_uniform', 'nsfps_cpu_lidar', 'nsfps_python'),
    'PNNPU': ('pnnpu_hfps_cpu', 'pnnpu_hfps_cuda'),
    'Octree': ('octree_cpu', 'octree_cpp', 'octree_cuda'),
    'BitExit': ('bitexit_FPS_cpu', 'bitexit_FPS_cuda', 'bitexit_v2_FPS_cpu',
                'bitexit_v2_FPS_cuda', 'exact_cuda_auto'),
    'BitNN': ('bitnn_FPS_cpu', 'bitnn_FPS_cuda'),
    'CurveExit': (
        'hilbert_py', 'hilbert_rcs_py', 'morton_py', 'hilbert_cpp', 'morton_cpp',
        'hilbert_cuda', 'morton_cuda', 'hilbert_cuda_persistent', 'morton_cuda_persistent',
        'hilbert_cuda_hybrid', 'morton_cuda_hybrid',
        'bitexit_hilbert_cpp', 'bitexit_morton_cpp',
        'bitexit_v2_hilbert_cpp', 'bitexit_v2_morton_cpp',
        'bitexit_hilbert_cuda', 'bitexit_morton_cuda',
        'bitexit_v2_hilbert_cuda', 'bitexit_v2_morton_cuda',
    ),
}
METHOD_FAMILIES = {method: family for family, methods in FAMILY_METHODS.items() for method in methods}


def requirements(method):
    if method == 'quickfps_cuda':
        return 'CUDA and separately licensed vd4fps_quickfps_cuda_strict; official sources not shipped'
    if method.startswith('nsfps_cpu'):
        return 'Separately licensed vd4fps_nsfps_cpp; external sources not shipped'
    if method in {'vanilla_cuda', 'vanilla_quant_cuda'}:
        return 'CUDA and separately licensed vd4fps_pointnet2_batch_cuda; external sources not shipped'
    if method == 'vanilla_cpu':
        return 'Optional fpsample.fps_sampling'
    if method == 'quickfps_cpu_median':
        return 'Optional fpsample with bucket_fps_kdline_sampling_median for the default kdline variant'
    if method == 'quickfps_cpu':
        return '_fps_curve_cpp.quickfps_kdline_cpp for default mean/kdline; other variants need fpsample'
    if method == 'fractal_cpu':
        return 'NumPy/PyTorch CPU; optional vd4fps_fractal_partition_cpp, otherwise Python partition fallback'
    if method == 'fractal_cuda':
        return ('CUDA; optional vd4fps_fractal_partition_cuda, otherwise tensor partition fallback; '
                '_fps_curve_cuda compact leaf kernel or separately licensed PointNet2 (not shipped)')
    if method == 'flashfps_cpu':
        return 'NumPy/PyTorch CPU; _fps_curve_cpp.flashfps_cpp optional, otherwise Python leaf fallback'
    if method in {'flashfps_cuda', 'flashfps_keep50_cuda'}:
        return ('CUDA and _fps_curve_cuda.flashfps_cuda_tensor or separately licensed '
                'vd4fps_pointnet2_batch_cuda (not shipped)')
    if method == 'exact_cuda_auto':
        return 'CUDA; selector needs _fps_curve_cuda or separately licensed PointNet2 (not shipped), depending on input'
    if method in {'bitexit_hilbert_cuda', 'bitexit_morton_cuda'}:
        return ('_fps_curve_cuda; host-wrapper-only: fps_batch rejects this ID; '
                'call methods.CurveExit.fps_bitexit_curve.bitexit_curve_FPS_cuda directly')
    if method.endswith('_cuda') or '_cuda_' in method:
        if method == 'random_stage1_cuda':
            return 'CUDA-enabled PyTorch and CUDA hardware'
        return 'CUDA-enabled PyTorch, CUDA hardware and _fps_curve_cuda (setup_cuda.py)'
    if method.endswith('_cpp') or method in {'bitexit_FPS_cpu', 'bitexit_v2_FPS_cpu',
                                           'bitnn_FPS_cpu', 'pnnpu_hfps_cpu'}:
        return '_fps_curve_cpp (python setup.py build_ext --inplace)'
    return 'NumPy and PyTorch CPU; no optional native extension required'


def method_catalog():
    from src.fps_batch import fps_method_specs

    specs = {name: asdict(spec) for name, spec in fps_method_specs().items()}
    # This existing Python reference has a distinct ID, never an official adapter fallback.
    specs['nsfps_python'] = dict(name='nsfps_python', device='cpu', quality='exact',
                                 batch_native=False, supports_start_idx=True,
                                 description='Independent NS-FPS Python reference; not the official extension')
    return {
        'requirements_checked': False,
        'methods': [dict(specs[name], family=METHOD_FAMILIES[name], requirements=requirements(name))
                    for name in sorted(specs)],
    }
