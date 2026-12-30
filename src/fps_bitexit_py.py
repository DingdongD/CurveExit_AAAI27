"""Compatibility entrypoint for the BitExit Python reference."""
import importlib as _importlib
import sys as _sys

if __name__ == '__main__':
    import runpy as _runpy
    _runpy.run_module('methods.BitExit.fps_bitexit_py', run_name='__main__')
else:
    _sys.modules[__name__] = _importlib.import_module('methods.BitExit.fps_bitexit_py')
