"""Compatibility alias for :mod:`methods.NSFPS.fps_nsfps`."""
import importlib as _importlib
import sys as _sys

_sys.modules[__name__] = _importlib.import_module('methods.NSFPS.fps_nsfps')
