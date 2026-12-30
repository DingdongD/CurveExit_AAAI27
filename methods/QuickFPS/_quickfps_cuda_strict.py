from __future__ import annotations
import importlib
import torch
_QUICKFPS_CUDA_MODULE = 'vd4fps_quickfps_cuda_strict'
_mod = None

def get_quickfps_cuda_strict():
    global _mod
    if _mod is not None:
        return _mod
    try:
        _mod = importlib.import_module(_QUICKFPS_CUDA_MODULE)
    except ImportError as exc:
        raise ImportError("External CUDA extension 'vd4fps_quickfps_cuda_strict' is not bundled with FPSBench. See THIRD_PARTY.md.") from exc
    return _mod
