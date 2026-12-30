from __future__ import annotations
GPU_TENSOR_NATIVE_METHODS = frozenset({'fractal_cuda', 'flashfps_cuda', 'flashfps_keep50_cuda', 'hilbert_cuda', 'morton_cuda', 'bitexit_FPS_cuda', 'bitexit_v2_FPS_cuda', 'bitexit_v2_hilbert_cuda', 'bitexit_v2_morton_cuda', 'bitnn_FPS_cuda', 'pnnpu_hfps_cuda', 'random_stage1_cuda', 'octree_cuda', 'vanilla_quant_cuda', 'vanilla_cuda', 'quickfps_cuda'})
GPU_TENSOR_IO_HOST_PREPROCESS_CUDA_METHODS = frozenset({})
HOST_WRAPPER_CUDA_METHODS = frozenset({'hilbert_cuda_persistent', 'morton_cuda_persistent', 'hilbert_cuda_hybrid', 'morton_cuda_hybrid', 'bitexit_hilbert_cuda', 'bitexit_morton_cuda'})

def backend_implementation_path(method: str) -> str:
    if method in GPU_TENSOR_NATIVE_METHODS:
        return 'gpu_tensor_native'
    if method in GPU_TENSOR_IO_HOST_PREPROCESS_CUDA_METHODS:
        return 'gpu_tensor_io_host_preprocess_cuda'
    if method == 'exact_cuda_auto':
        return 'mixed_gpu_native_or_host_wrapper'
    if method in HOST_WRAPPER_CUDA_METHODS:
        return 'gpu_boundary_host_wrapper_cuda'
    if method.endswith('_cuda'):
        return 'cuda_unknown_path'
    return 'cpu_or_host_path'

def is_gpu_tensor_native(method: str) -> bool:
    return backend_implementation_path(method) == 'gpu_tensor_native'

def require_gpu_tensor_native(method: str) -> None:
    if is_gpu_tensor_native(method):
        return
    path = backend_implementation_path(method)
    raise ValueError(f"FPS backend '{method}' is not GPU tensor-native (implementation_path={path}). Use a tensor-native backend or pass the explicit host-wrapper allow flag for implementation-latency studies.")

def scope_columns(method: str, baseline_method: str='vanilla_cuda') -> dict:
    path = backend_implementation_path(method)
    base_path = backend_implementation_path(baseline_method)
    return {'implementation_path': path, 'latency_scope_detail': latency_scope_detail(method), 'baseline_implementation_path': base_path, 'scope_comparable_vs_baseline': bool(path == base_path)}

def latency_scope_detail(method: str) -> str:
    path = backend_implementation_path(method)
    if path == 'gpu_tensor_native':
        return 'CUDA tensor input and CUDA tensor indices; no intentional host round-trip in wrapper'
    if path == 'gpu_tensor_io_host_preprocess_cuda':
        return 'CUDA tensor input/output, with C++ host preprocessing for acceleration metadata'
    if path == 'gpu_boundary_host_wrapper_cuda':
        return 'Benchmark boundary is GPU input/output, but host wrapper may include D2H/H2D/numpy organization'
    if path == 'mixed_gpu_native_or_host_wrapper':
        return 'Selector path: vanilla branch is tensor-native; fallback branch may use host wrapper'
    return path

def memory_profile_scope(method: str) -> str:
    path = backend_implementation_path(method)
    if path == 'gpu_tensor_native':
        return 'ncu_full_fps_call_cuda_kernels_for_tensor_native_wrapper'
    if path == 'gpu_tensor_io_host_preprocess_cuda':
        return 'ncu_cuda_fps_kernels_with_host_preprocess_metadata_not_counted_as_gpu_memory'
    if path == 'gpu_boundary_host_wrapper_cuda':
        return 'ncu_full_fps_call_cuda_kernels_only_host_wrapper_cpu_copy_not_counted_as_gpu_memory'
    if path == 'mixed_gpu_native_or_host_wrapper':
        return 'ncu_full_fps_call_cuda_kernels_selector_path_dependent'
    return 'ncu_cuda_kernels_only'

def validate_gpu_tensor_native_methods(methods: list[str] | tuple[str, ...], *, allow_host_wrapper_cuda: bool=False) -> tuple[str, ...]:
    normalized = tuple(methods)
    if allow_host_wrapper_cuda:
        return normalized
    offenders = [m for m in normalized if m != 'vanilla_cuda' and (not is_gpu_tensor_native(m))]
    if offenders:
        details = ', '.join((f'{m}:{backend_implementation_path(m)}' for m in offenders))
        raise ValueError(f'The following FPS backends are not GPU tensor-native under the current interface policy: {details}. Pass --allow-host-wrapper-cuda only when you intentionally want implementation-latency results that include host-wrapper overhead.')
    return normalized
