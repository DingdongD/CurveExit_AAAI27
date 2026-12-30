"""Compatibility alias for :mod:`methods.BitNN.fps_bitnn`."""
import importlib as _importlib
import sys as _sys

_sys.modules[__name__] = _importlib.import_module('methods.BitNN.fps_bitnn')
