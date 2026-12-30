"""Compatibility alias for :mod:`methods.QuickFPS.fps_quickfps`."""
import importlib as _importlib
import sys as _sys

_sys.modules[__name__] = _importlib.import_module('methods.QuickFPS.fps_quickfps')
