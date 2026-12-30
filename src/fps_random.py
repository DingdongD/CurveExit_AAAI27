"""Compatibility alias for :mod:`methods.Random.fps_random`."""
import importlib as _importlib
import sys as _sys

_sys.modules[__name__] = _importlib.import_module('methods.Random.fps_random')
