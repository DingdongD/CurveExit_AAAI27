"""Portable CPU extension; set FPSBENCH_NATIVE=1 only for local tuning."""
import os
import sys

import pybind11
from setuptools import Extension, find_packages, setup

flags = ['-O3', '-std=c++17', '-fvisibility=hidden']
link = []
if sys.platform.startswith('linux'):
    flags.append('-fopenmp')
    link.append('-fopenmp')
if os.environ.get('FPSBENCH_NATIVE') == '1':
    flags.append('-march=native')

setup(
    name='fpsbench', version='0.1.0', description='CurveExit and FPSBench research operators',
    python_requires='>=3.10',
    packages=find_packages(include=['src', 'src.*', 'bench', 'bench.*', 'methods', 'methods.*']),
    package_data={'methods': ['README.md'],
                  **{f'methods.{family}': ['README.md'] for family in
                     ['Vanilla', 'Random', 'QuickFPS', 'FractalCloud', 'FlashFPS',
                      'NSFPS', 'PNNPU', 'Octree', 'CurveExit', 'BitExit', 'BitNN']},
                  'methods.FractalCloud': ['README.md', 'csrc/*.cpp', 'csrc/*.cu']},
    ext_modules=[Extension('_fps_curve_cpp', ['csrc/fps_curve.cpp'],
                           include_dirs=[pybind11.get_include()], language='c++',
                           extra_compile_args=flags, extra_link_args=link)],
)
