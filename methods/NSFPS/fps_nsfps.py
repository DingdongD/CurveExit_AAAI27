from __future__ import annotations
import math
from dataclasses import dataclass, field
import numpy as np
try:
    import vd4fps_nsfps_cpp as _nsfps_ext
except Exception as exc:
    _nsfps_ext = None
    _NSFPS_IMPORT_ERROR = exc
else:
    _NSFPS_IMPORT_ERROR = None
_BOUNDARY_EPS = 1e-06
_MORTON_BLOCK_SIZE = 32
_CACHE_BLOCK_SIZE = 16

def _validate_point_cloud(pc: np.ndarray, k: int) -> np.ndarray:
    pc = np.ascontiguousarray(pc, dtype=np.float32)
    if pc.ndim != 2 or pc.shape[1] != 3:
        raise ValueError(f'Expected pc shaped (N, 3), got {tuple(pc.shape)}')
    if not 1 <= int(k) <= int(pc.shape[0]):
        raise ValueError(f'Expected 1 <= k <= N, got k={k}, N={pc.shape[0]}')
    return pc

def nsfps(pc: np.ndarray, k: int, *, x_blocks: int=16, y_blocks: int=16, z_blocks: int=16) -> np.ndarray:
    if _nsfps_ext is None:
        raise ImportError('vd4fps_nsfps_cpp not built. Run: python setup.py build_ext --inplace') from _NSFPS_IMPORT_ERROR
    pc = _validate_point_cloud(pc, k)
    out = _nsfps_ext.fps_with_bbox(pc, int(k), int(x_blocks), int(y_blocks), int(z_blocks))
    return np.asarray(out, dtype=np.int64)

@dataclass(frozen=True)
class _SpaceRange:
    min_x: float
    max_x: float
    min_y: float
    max_y: float
    min_z: float
    max_z: float
    x_blocks: int
    y_blocks: int
    z_blocks: int
    inv_bs_x: float
    inv_bs_y: float
    inv_bs_z: float
    x_bits: int
    y_bits: int
    z_bits: int
    x_lut: np.ndarray
    y_lut: np.ndarray
    z_lut: np.ndarray

    def block_size_x(self) -> float:
        return (self.max_x - self.min_x) / float(self.x_blocks)

    def block_size_y(self) -> float:
        return (self.max_y - self.min_y) / float(self.y_blocks)

    def block_size_z(self) -> float:
        return (self.max_z - self.min_z) / float(self.z_blocks)

    def total_blocks(self) -> int:
        return int(self.x_blocks) * int(self.y_blocks) * int(self.z_blocks)

def _calc_bits(blocks: int) -> int:
    if blocks <= 1:
        return 1
    return int(blocks - 1).bit_length()

def _generate_morton_lut(bits: int, positions: list[int]) -> np.ndarray:
    count = 1 << bits
    lut = np.zeros(count, dtype=np.uint32)
    for value in range(count):
        code = 0
        for bit in range(bits):
            if value & 1 << bit:
                code |= 1 << positions[bit]
        lut[value] = np.uint32(code)
    return lut

def _compute_bit_positions(x_bits: int, y_bits: int, z_bits: int) -> tuple[list[int], list[int], list[int]]:
    bit = 0
    common = min(x_bits, y_bits, z_bits)
    max_bits = max(x_bits, y_bits, z_bits)
    x_pos: list[int] = []
    y_pos: list[int] = []
    z_pos: list[int] = []
    for _ in range(common):
        x_pos.append(bit)
        bit += 1
        y_pos.append(bit)
        bit += 1
        z_pos.append(bit)
        bit += 1
    for idx in range(common, max_bits):
        if idx < x_bits:
            x_pos.append(bit)
            bit += 1
        if idx < y_bits:
            y_pos.append(bit)
            bit += 1
        if idx < z_bits:
            z_pos.append(bit)
            bit += 1
    return (x_pos, y_pos, z_pos)

def _make_range(min_x: float, max_x: float, min_y: float, max_y: float, min_z: float, max_z: float, x_blocks: int, y_blocks: int, z_blocks: int) -> _SpaceRange:
    inv_bs_x = 1.0 / ((max_x - min_x) / float(x_blocks))
    inv_bs_y = 1.0 / ((max_y - min_y) / float(y_blocks))
    inv_bs_z = 1.0 / ((max_z - min_z) / float(z_blocks))
    x_bits = _calc_bits(x_blocks)
    y_bits = _calc_bits(y_blocks)
    z_bits = _calc_bits(z_blocks)
    x_pos, y_pos, z_pos = _compute_bit_positions(x_bits, y_bits, z_bits)
    return _SpaceRange(min_x=min_x, max_x=max_x, min_y=min_y, max_y=max_y, min_z=min_z, max_z=max_z, x_blocks=int(x_blocks), y_blocks=int(y_blocks), z_blocks=int(z_blocks), inv_bs_x=inv_bs_x, inv_bs_y=inv_bs_y, inv_bs_z=inv_bs_z, x_bits=x_bits, y_bits=y_bits, z_bits=z_bits, x_lut=_generate_morton_lut(x_bits, x_pos), y_lut=_generate_morton_lut(y_bits, y_pos), z_lut=_generate_morton_lut(z_bits, z_pos))

def _compute_bbox(pc: np.ndarray, x_blocks: int, y_blocks: int, z_blocks: int) -> _SpaceRange:
    if pc.shape[0] == 0:
        return _make_range(0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1, 1, 1)
    mins = pc.min(axis=0)
    maxs = pc.max(axis=0)
    eps = _BOUNDARY_EPS
    return _make_range(float(mins[0] - eps), float(maxs[0] + eps), float(mins[1] - eps), float(maxs[1] + eps), float(mins[2] - eps), float(maxs[2] + eps), int(x_blocks), int(y_blocks), int(z_blocks))

def _compute_block_indices(point: np.ndarray, range_: _SpaceRange) -> tuple[int, int, int]:
    cx = max(range_.min_x, min(float(point[0]), range_.max_x - _BOUNDARY_EPS))
    cy = max(range_.min_y, min(float(point[1]), range_.max_y - _BOUNDARY_EPS))
    cz = max(range_.min_z, min(float(point[2]), range_.max_z - _BOUNDARY_EPS))
    ix = int((cx - range_.min_x) * range_.inv_bs_x)
    iy = int((cy - range_.min_y) * range_.inv_bs_y)
    iz = int((cz - range_.min_z) * range_.inv_bs_z)
    ix = min(ix, range_.x_blocks - 1)
    iy = min(iy, range_.y_blocks - 1)
    iz = min(iz, range_.z_blocks - 1)
    return (ix, iy, iz)

def _compute_morton_code(point: np.ndarray, range_: _SpaceRange) -> int:
    ix, iy, iz = _compute_block_indices(point, range_)
    return int(range_.x_lut[ix] | range_.y_lut[iy] | range_.z_lut[iz])

@dataclass(eq=False)
class _MortonBlock:
    points: np.ndarray = field(default_factory=lambda: np.empty((_MORTON_BLOCK_SIZE, 3), dtype=np.float32))
    original_indices: np.ndarray = field(default_factory=lambda: np.empty(_MORTON_BLOCK_SIZE, dtype=np.int64))
    distance_cache: np.ndarray = field(default_factory=lambda: np.full(_MORTON_BLOCK_SIZE, np.inf, dtype=np.float32))
    count: int = 0
    max_dist: float = 0.0
    max_index: int = 0

    def add_point(self, point: np.ndarray, original_index: int) -> bool:
        if self.count >= _MORTON_BLOCK_SIZE:
            return False
        self.points[self.count] = point
        self.original_indices[self.count] = int(original_index)
        self.distance_cache[self.count] = np.float32(np.inf)
        self.count += 1
        return True

    def is_full(self) -> bool:
        return self.count == _MORTON_BLOCK_SIZE

    def update_distance(self, qx: float, qy: float, qz: float) -> None:
        if self.count == 0:
            self.max_dist = 0.0
            self.max_index = 0
            return
        q = np.array([qx, qy, qz], dtype=np.float32)
        diff = self.points[:self.count] - q
        dist = np.sum(diff * diff, axis=1, dtype=np.float32)
        updated = np.minimum(self.distance_cache[:self.count], dist)
        self.distance_cache[:self.count] = updated
        local_max_idx = int(np.argmax(updated))
        self.max_dist = float(updated[local_max_idx])
        self.max_index = local_max_idx

    def get_max_distance(self) -> float:
        return self.max_dist

    def get_farthest_point(self) -> int:
        if self.count == 0:
            return 0
        return int(self.original_indices[self.max_index])

@dataclass
class _PageTableEntry:
    blocks: list[_MortonBlock] = field(default_factory=list)
    point_count: int = 0

    def allocate(self, point: np.ndarray, idx: int) -> None:
        if not self.blocks or self.blocks[-1].is_full():
            self.blocks.append(_MortonBlock())
        self.blocks[-1].add_point(point, idx)
        self.point_count += 1

@dataclass
class _OccupiedTableEntry:
    page_table_ptr: _PageTableEntry | None = None
    occupied: bool = False

    def allocate(self, point: np.ndarray, idx: int) -> None:
        if not self.occupied:
            self.page_table_ptr = _PageTableEntry()
            self.occupied = True
        assert self.page_table_ptr is not None
        self.page_table_ptr.allocate(point, idx)

    def is_occupied(self) -> bool:
        return self.occupied

@dataclass(eq=False)
class _CacheBlock:
    parent: _CacheBlock | None = None
    parent_slot_index: int = 0
    max_distances: np.ndarray = field(default_factory=lambda: np.zeros(_CACHE_BLOCK_SIZE, dtype=np.float32))
    farthest_points: np.ndarray = field(default_factory=lambda: np.zeros(_CACHE_BLOCK_SIZE, dtype=np.int64))
    global_max_distance: float = 0.0
    global_max_index: int = 0
    internal_children: list[_CacheBlock | None] = field(default_factory=lambda: [None] * _CACHE_BLOCK_SIZE)
    leaf_children: list[_MortonBlock | None] = field(default_factory=lambda: [None] * _CACHE_BLOCK_SIZE)

    def get_max_distance(self) -> float:
        return self.global_max_distance

    def get_farthest_point(self) -> int:
        return int(self.farthest_points[self.global_max_index])

    def get_max(self) -> tuple[float, int]:
        return (self.global_max_distance, self.get_farthest_point())

    def rebuild_from_leaves(self, blocks: list[_MortonBlock]) -> None:
        gmax = -1.0
        gidx = 0
        for idx in range(_CACHE_BLOCK_SIZE):
            if idx < len(blocks) and blocks[idx] is not None:
                block = blocks[idx]
                self.leaf_children[idx] = block
                self.max_distances[idx] = np.float32(block.get_max_distance())
                self.farthest_points[idx] = np.int64(block.get_farthest_point())
            else:
                self.leaf_children[idx] = None
                self.max_distances[idx] = np.float32(0.0)
                self.farthest_points[idx] = np.int64(0)
            if float(self.max_distances[idx]) > gmax:
                gmax = float(self.max_distances[idx])
                gidx = idx
        self.global_max_distance = 0.0 if gmax < 0.0 else gmax
        self.global_max_index = gidx

    def rebuild_from_internal(self, blocks: list[_CacheBlock]) -> None:
        gmax = -1.0
        gidx = 0
        for idx in range(_CACHE_BLOCK_SIZE):
            if idx < len(blocks) and blocks[idx] is not None:
                block = blocks[idx]
                self.internal_children[idx] = block
                self.max_distances[idx] = np.float32(block.get_max_distance())
                self.farthest_points[idx] = np.int64(block.get_farthest_point())
            else:
                self.internal_children[idx] = None
                self.max_distances[idx] = np.float32(0.0)
                self.farthest_points[idx] = np.int64(0)
            if float(self.max_distances[idx]) > gmax:
                gmax = float(self.max_distances[idx])
                gidx = idx
        self.global_max_distance = 0.0 if gmax < 0.0 else gmax
        self.global_max_index = gidx

    def set_internal_child(self, index: int, child: _CacheBlock | None) -> None:
        self.internal_children[index] = child
        if child is not None:
            child.parent = self
            child.parent_slot_index = index

class _MortonStructure:

    def __init__(self, pc: np.ndarray, range_: _SpaceRange):
        self.pc = pc
        self.range = range_
        self.occupied_table = [_OccupiedTableEntry() for _ in range(range_.total_blocks())]
        self.cache_levels: list[list[_CacheBlock]] = []
        self.leaf_blocks_per_l1: list[list[_MortonBlock]] = []
        self.leaf_block_to_l1_index: dict[_MortonBlock, int] = {}
        self.cache_built = False

    def allocate(self, point_index: int) -> None:
        point = self.pc[point_index]
        morton_id = _compute_morton_code(point, self.range)
        hash_idx = morton_id % len(self.occupied_table)
        self.occupied_table[hash_idx].allocate(point, point_index)

    def build_multilevel_cache(self, q_index: int) -> None:
        self.cache_levels.clear()
        self.leaf_blocks_per_l1.clear()
        self.leaf_block_to_l1_index.clear()
        self.cache_built = False
        qx, qy, qz = map(float, self.pc[q_index])
        all_blocks: list[_MortonBlock] = []
        for entry in self.occupied_table:
            if entry.is_occupied():
                assert entry.page_table_ptr is not None
                for block in entry.page_table_ptr.blocks:
                    block.update_distance(qx, qy, qz)
                    all_blocks.append(block)
        if not all_blocks:
            return
        total = len(all_blocks)
        l1_count = (total + (_CACHE_BLOCK_SIZE - 1)) // _CACHE_BLOCK_SIZE
        self.leaf_blocks_per_l1 = [[] for _ in range(l1_count)]
        current_level: list[_CacheBlock] = []
        for idx in range(l1_count):
            cache_block = _CacheBlock()
            start = idx * _CACHE_BLOCK_SIZE
            end = min(start + _CACHE_BLOCK_SIZE, total)
            leaves = all_blocks[start:end]
            self.leaf_blocks_per_l1[idx] = leaves
            for leaf in leaves:
                self.leaf_block_to_l1_index[leaf] = idx
            cache_block.rebuild_from_leaves(leaves)
            current_level.append(cache_block)
        self.cache_levels.append(current_level)
        while len(self.cache_levels[-1]) > 1:
            prev = self.cache_levels[-1]
            next_count = (len(prev) + (_CACHE_BLOCK_SIZE - 1)) // _CACHE_BLOCK_SIZE
            next_level: list[_CacheBlock] = []
            for idx in range(next_count):
                cache_block = _CacheBlock()
                start = idx * _CACHE_BLOCK_SIZE
                end = min(start + _CACHE_BLOCK_SIZE, len(prev))
                children = prev[start:end]
                for child_idx, child in enumerate(children):
                    cache_block.set_internal_child(child_idx, child)
                cache_block.rebuild_from_internal(children)
                next_level.append(cache_block)
            self.cache_levels.append(next_level)
        self.cache_built = True

    def update_morton_code_blocks(self, morton_hash_id: int, qx: float, qy: float, qz: float) -> list[_MortonBlock]:
        affected: list[_MortonBlock] = []
        if morton_hash_id >= len(self.occupied_table):
            return affected
        entry = self.occupied_table[morton_hash_id]
        if not entry.is_occupied():
            return affected
        assert entry.page_table_ptr is not None
        for block in entry.page_table_ptr.blocks:
            block.update_distance(qx, qy, qz)
            affected.append(block)
        return affected

    def update_cache_levels_from_blocks(self, blocks: list[_MortonBlock]) -> None:
        if not self.cache_built or not self.cache_levels or (not blocks):
            return
        l1_size = len(self.cache_levels[0])
        if l1_size == 0:
            return
        touched = [False] * l1_size
        affected: list[_CacheBlock] = []
        for block in blocks:
            idx = self.leaf_block_to_l1_index.get(block)
            if idx is not None and (not touched[idx]):
                touched[idx] = True
                cache_block = self.cache_levels[0][idx]
                cache_block.rebuild_from_leaves(self.leaf_blocks_per_l1[idx])
                affected.append(cache_block)
        if affected:
            self._propagate_updates_upward(affected)

    def get_global_max_from_cache(self) -> tuple[float, int]:
        if not self.cache_built or not self.cache_levels:
            return (0.0, 0)
        top = self.cache_levels[-1]
        if not top:
            return (0.0, 0)
        return top[0].get_max()

    def get_morton_codes_in_range(self, q_index: int, distance_sq: float) -> list[int]:
        if distance_sq < 0.0:
            distance_sq = 0.0
        radius = math.sqrt(distance_sq)
        nx = int(math.ceil(radius / self.range.block_size_x()))
        ny = int(math.ceil(radius / self.range.block_size_y()))
        nz = int(math.ceil(radius / self.range.block_size_z()))
        point = self.pc[q_index]
        cx, cy, cz = _compute_block_indices(point, self.range)
        codes: list[int] = []
        for dz in range(-nz, nz + 1):
            for dy in range(-ny, ny + 1):
                for dx in range(-nx, nx + 1):
                    bx = cx + dx
                    by = cy + dy
                    bz = cz + dz
                    if bx < 0 or bx >= self.range.x_blocks or by < 0 or (by >= self.range.y_blocks) or (bz < 0) or (bz >= self.range.z_blocks):
                        continue
                    code = int(self.range.x_lut[bx] | self.range.y_lut[by] | self.range.z_lut[bz])
                    codes.append(code % len(self.occupied_table))
        return codes

    def _propagate_updates_upward(self, current: list[_CacheBlock]) -> None:
        while current and current[0].parent is not None:
            parents: list[_CacheBlock] = []
            seen: set[_CacheBlock] = set()
            for child in current:
                parent = child.parent
                if parent is not None and parent not in seen:
                    seen.add(parent)
                    parents.append(parent)
            if not parents:
                break
            next_level: list[_CacheBlock] = []
            for parent in parents:
                children = [child for child in parent.internal_children if child is not None]
                parent.rebuild_from_internal(children)
                next_level.append(parent)
            current = next_level

def nsfps_python_exact(pc: np.ndarray, k: int, *, start_idx: int=0, x_blocks: int=16, y_blocks: int=16, z_blocks: int=16) -> np.ndarray:
    pc = _validate_point_cloud(pc, k)
    if not 0 <= int(start_idx) < int(pc.shape[0]):
        raise ValueError(f'Expected 0 <= start_idx < N, got start_idx={start_idx}, N={pc.shape[0]}')
    range_ = _compute_bbox(pc, int(x_blocks), int(y_blocks), int(z_blocks))
    structure = _MortonStructure(pc, range_)
    for point_index in range(pc.shape[0]):
        structure.allocate(point_index)
    structure.build_multilevel_cache(int(start_idx))
    sampled: list[int] = [int(start_idx)]
    for _ in range(1, int(k)):
        max_dist_sq, farthest = structure.get_global_max_from_cache()
        if max_dist_sq <= 0.0:
            break
        sampled.append(int(farthest))
        qx, qy, qz = map(float, pc[farthest])
        morton_ids = structure.get_morton_codes_in_range(int(farthest), max_dist_sq)
        all_affected: list[_MortonBlock] = []
        for morton_hash_id in morton_ids:
            blocks = structure.update_morton_code_blocks(morton_hash_id, qx, qy, qz)
            if blocks:
                all_affected.extend(blocks)
        structure.update_cache_levels_from_blocks(all_affected)
    return np.asarray(sampled, dtype=np.int64)
