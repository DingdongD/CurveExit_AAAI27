"""Build native operators in the active Python environment."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpu-only', action='store_true')
    args = parser.parse_args()
    if not args.cpu_only and not shutil.which('nvcc'):
        parser.error('nvcc is missing; use --cpu-only or install a matching CUDA toolkit')
    env = dict(os.environ, MAX_JOBS=os.environ.get('MAX_JOBS', '2'))
    for setup in ['setup.py'] + ([] if args.cpu_only else ['setup_cuda.py']):
        subprocess.run([sys.executable, setup, 'build_ext', '--inplace'], cwd=ROOT, env=env, check=True)
    subprocess.run([sys.executable, '-c', 'import torch; import _fps_curve_cpp; from src import fps_batch; '
                    'assert fps_batch(torch.rand(1,64,3),16,method="hilbert_cpp").shape == (1,16)'],
                   cwd=ROOT, check=True)
    if not args.cpu_only:
        subprocess.run([sys.executable, '-c', 'import torch; import _fps_curve_cuda'], cwd=ROOT, check=True)


if __name__ == '__main__':
    main()
