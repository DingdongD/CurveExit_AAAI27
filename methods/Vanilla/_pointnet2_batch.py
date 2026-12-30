from __future__ import annotations
import importlib
import torch
_POINTNET2_BATCH_MODULE = 'vd4fps_pointnet2_batch_cuda'
_mod = None

def get_pointnet2_batch_cuda():
    global _mod
    if _mod is not None:
        return _mod
    try:
        _mod = importlib.import_module(_POINTNET2_BATCH_MODULE)
    except ImportError as exc:
        raise ImportError("External CUDA extension 'vd4fps_pointnet2_batch_cuda' is not bundled with FPSBench. See THIRD_PARTY.md.") from exc
    return _mod
