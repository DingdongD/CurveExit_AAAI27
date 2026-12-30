"""Compatibility alias for :mod:`methods.PNNPU.fps_pnnpu`."""
import importlib as _importlib
import sys as _sys

_sys.modules[__name__] = _importlib.import_module('methods.PNNPU.fps_pnnpu')
