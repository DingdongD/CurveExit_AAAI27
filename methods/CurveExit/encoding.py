import numpy as np
import torch
from typing import Tuple

def quantize_points(pts: torch.Tensor, bits: int=10) -> torch.Tensor:
    p = pts.float()
    lo = p.min(0).values
    hi = p.max(0).values
    span = (hi - lo).max().clamp(min=1e-09)
    grid = (1 << bits) - 1
    qcoords = ((p - lo) / span * grid).long().clamp(0, grid)
    return qcoords

def _spread_bits(x: torch.Tensor) -> torch.Tensor:
    x = x & 1023
    x = (x | x << 16) & 50331903
    x = (x | x << 8) & 50393103
    x = (x | x << 4) & 51130563
    x = (x | x << 2) & 153391689
    return x

def morton_encode(qcoords: torch.Tensor) -> torch.Tensor:
    """Interleave 10-bit x, y, z coordinates, x in the least significant lane."""
    _validate_grid(qcoords, 10)
    qcoords = qcoords.long()
    x, y, z = (qcoords[:, 0], qcoords[:, 1], qcoords[:, 2])
    return _spread_bits(x) | _spread_bits(y) << 1 | _spread_bits(z) << 2

def _peano_level_rank(dx: torch.Tensor, dy: torch.Tensor, dz: torch.Tensor) -> torch.Tensor:
    even_yz = dy * 3 + torch.where(dy & 1 == 0, dz, 2 - dz)
    yz_rank = torch.where(dx & 1 == 0, even_yz, 8 - even_yz)
    return dx * 9 + yz_rank

def peano_encode_3d(qcoords: torch.Tensor, levels: int=6) -> torch.Tensor:
    if qcoords.ndim != 2 or qcoords.shape[1] != 3:
        raise ValueError(f'Expected qcoords shaped (N, 3), got {tuple(qcoords.shape)}')
    if levels <= 0:
        raise ValueError('levels must be positive')
    q = qcoords.long()
    limit = 3 ** int(levels)
    if torch.any(q < 0) or torch.any(q >= limit):
        raise ValueError(f'qcoords must be in [0, {limit - 1}] for levels={levels}')
    codes = torch.zeros((q.shape[0],), dtype=torch.long, device=q.device)
    place = 27 ** (int(levels) - 1)
    for level in range(int(levels) - 1, -1, -1):
        div = 3 ** level
        dx = q[:, 0] // div % 3
        dy = q[:, 1] // div % 3
        dz = q[:, 2] // div % 3
        codes = codes + _peano_level_rank(dx, dy, dz) * place
        place //= 27
    return codes.cpu()

def _validate_grid(qcoords, order):
    if not isinstance(order, int) or not 1 <= order <= 10:
        raise ValueError('curve depth must be in [1, 10]')
    if qcoords.ndim != 2 or qcoords.shape[1] != 3 or qcoords.dtype not in (
            torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64):
        raise ValueError('expected an integer (N, 3) grid')
    q = qcoords.long()
    if torch.any(q < 0) or torch.any(q >= (1 << order)):
        raise ValueError('coordinates outside grid for requested depth')


def hilbert_rcs_encode(qcoords: torch.Tensor, order: int=10) -> torch.Tensor:
    """Reference-only R/C/S order reproducing the appendix example 494."""
    from .hilbert_rcs import encode
    _validate_grid(qcoords, order)
    return torch.tensor([encode(p, order) for p in qcoords.tolist()], dtype=torch.long)


def hilbert_encode(qcoords: torch.Tensor, order: int=10) -> torch.Tensor:
    """Skilling transpose, x/y/z MSB first, matching the native helpers."""
    _validate_grid(qcoords, order)
    X = qcoords.cpu().numpy().astype(np.int64).copy()
    N, n = X.shape
    Q = 1 << (order - 1)
    while Q > 1:
        P = Q - 1
        for i in range(n):
            mask = X[:, i] & Q != 0
            X[:, 0] ^= np.where(mask, P, 0)
            t = np.where(mask, 0, (X[:, 0] ^ X[:, i]) & P)
            X[:, 0] ^= t
            X[:, i] ^= t
        Q >>= 1
    for i in range(1, n):
        X[:, i] ^= X[:, i - 1]
    t = np.zeros(N, dtype=np.int64)
    Q = 1 << (order - 1)
    while Q > 1:
        t ^= np.where((X[:, -1] & Q) != 0, Q - 1, 0)
        Q >>= 1
    X ^= t[:, None]
    codes = np.zeros(N, dtype=np.int64)
    for bit in range(order):
        for dim in range(n):
            b = (X[:, dim] >> (order - 1 - bit)) & 1
            codes |= b << (n * order - 1 - (bit * n + dim))
    return torch.from_numpy(codes)

def sort_by_curve(pts: torch.Tensor, curve: str='hilbert', bits: int=10) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if not 1 <= bits <= 10:
        raise ValueError('curve depth must be in [1, 10]')
    qcoords = quantize_points(pts, bits)
    if curve == 'hilbert':
        codes = hilbert_encode(qcoords, order=bits)
    elif curve == 'hilbert_rcs':
        codes = hilbert_rcs_encode(qcoords, order=bits)
    elif curve == 'morton':
        codes = morton_encode(qcoords)
    else:
        raise ValueError(f"Unknown curve '{curve}'. Choose 'hilbert', 'hilbert_rcs' or 'morton'.")
    sort_order = torch.argsort(codes, stable=True)
    inv_order = torch.argsort(sort_order)
    sorted_pts = pts[sort_order]
    return (sorted_pts, sort_order, inv_order, codes)
