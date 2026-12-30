"""Compatibility alias for :mod:`methods.Octree.fps_octree`."""
import importlib as _importlib
import sys as _sys

_sys.modules[__name__] = _importlib.import_module('methods.Octree.fps_octree')
