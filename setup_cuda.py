"""Build the native CurveExit CUDA operator, without vendored baselines."""
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension
import pybind11

setup(
    name='fpsbench-cuda', version='0.1.0',
    ext_modules=[CUDAExtension('_fps_curve_cuda', ['csrc/fps_curve_cuda.cu'],
        include_dirs=[pybind11.get_include()],
        extra_compile_args={'cxx': ['-O3', '-std=c++17'],
                            'nvcc': ['-O3', '-std=c++17', '--use_fast_math']})],
    cmdclass={'build_ext': BuildExtension},
)
