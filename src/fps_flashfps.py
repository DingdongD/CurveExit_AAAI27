"""Compatibility alias for :mod:`methods.FlashFPS.fps_flashfps`."""
import importlib as _importlib
import sys as _sys

_sys.modules[__name__] = _importlib.import_module('methods.FlashFPS.fps_flashfps')
