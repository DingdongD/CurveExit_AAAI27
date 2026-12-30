from __future__ import annotations
import os
import torch
from methods.Vanilla._pointnet2_batch import get_pointnet2_batch_cuda
_fractal_partition_cpp_ext = None
_fractal_partition_cuda_ext = None
_fps_curve_cuda_ext = None

def _cuda_fps(xyz: torch.Tensor, npoint: int) -> torch.Tensor:
    pointnet2_cuda = get_pointnet2_batch_cuda()
    batch_size, n_points, _ = xyz.size()
    output = torch.empty((batch_size, npoint), dtype=torch.int32, device=xyz.device)
    temp = torch.full((batch_size, n_points), 10000000000.0, dtype=torch.float32, device=xyz.device)
    pointnet2_cuda.furthest_point_sampling_wrapper(batch_size, n_points, npoint, xyz, temp, output)
    return output

def _load_fractal_partition_cpp_ext():
    global _fractal_partition_cpp_ext
    if _fractal_partition_cpp_ext is not None:
        return _fractal_partition_cpp_ext
    try:
        import vd4fps_fractal_partition_cpp as _ext
    except ImportError:
        _ext = None
    _fractal_partition_cpp_ext = _ext
    return _ext

def _load_fractal_partition_cuda_ext():
    global _fractal_partition_cuda_ext
    if _fractal_partition_cuda_ext is not None:
        return _fractal_partition_cuda_ext
    try:
        import vd4fps_fractal_partition_cuda as _ext
    except ImportError:
        _ext = None
    _fractal_partition_cuda_ext = _ext
    return _ext

def _load_fps_curve_cuda_ext():
    global _fps_curve_cuda_ext
    if _fps_curve_cuda_ext is not None:
        return _fps_curve_cuda_ext
    try:
        import _fps_curve_cuda as _ext
    except ImportError:
        _ext = None
    _fps_curve_cuda_ext = _ext
    return _ext

def _adjust_list_to_sum(numbers, target_sum):
    current_sum = sum(numbers)
    if current_sum == target_sum:
        return numbers
    difference = target_sum - current_sum
    if numbers[0] < numbers[1]:
        numbers[1] += difference
    else:
        numbers[0] += difference
    return numbers

def _partition_branch_indices_single(xyz: torch.Tensor, tree_depth: int) -> tuple[torch.Tensor, torch.Tensor]:
    direction = tree_depth % 3
    axis_vals = xyz[:, direction]
    max_val = axis_vals.max()
    min_val = axis_vals.min()
    mid_val = (max_val + min_val) / 2
    mask_lt = axis_vals < mid_val
    idx0 = torch.nonzero(~mask_lt, as_tuple=False).reshape(-1).to(torch.int64)
    idx1 = torch.nonzero(mask_lt, as_tuple=False).reshape(-1).to(torch.int64)
    return (idx0, idx1)

def _partition_branch_indices_from_index(xyz_full: torch.Tensor, current_index: torch.Tensor, tree_depth: int) -> tuple[torch.Tensor, torch.Tensor]:
    direction = tree_depth % 3
    axis_vals = xyz_full.index_select(0, current_index)[:, direction]
    max_val = axis_vals.max()
    min_val = axis_vals.min()
    mid_val = (max_val + min_val) / 2
    mask_lt = axis_vals < mid_val
    idx0 = torch.nonzero(~mask_lt, as_tuple=False).reshape(-1).to(torch.int64)
    idx1 = torch.nonzero(mask_lt, as_tuple=False).reshape(-1).to(torch.int64)
    return (idx0, idx1)

def _allocate_branch_samples(branch_sizes: tuple[int, int], target_sum: int) -> tuple[int, int]:
    total = branch_sizes[0] + branch_sizes[1]
    if total == 0 or target_sum <= 0:
        return (0, 0)
    alloc = _adjust_list_to_sum([round(target_sum * branch_sizes[0] / total), round(target_sum * branch_sizes[1] / total)], target_sum)
    alloc = [min(int(alloc[0]), branch_sizes[0]), min(int(alloc[1]), branch_sizes[1])]
    deficit = target_sum - sum(alloc)
    if deficit > 0:
        room0 = branch_sizes[0] - alloc[0]
        take0 = min(room0, deficit)
        alloc[0] += take0
        deficit -= take0
    if deficit > 0:
        room1 = branch_sizes[1] - alloc[1]
        take1 = min(room1, deficit)
        alloc[1] += take1
    return (int(alloc[0]), int(alloc[1]))

def _fractalfps_indices_single(xyz: torch.Tensor, npoint: int, fps_th: int, tree_depth: int, global_index: torch.Tensor) -> torch.Tensor:
    n_points = int(xyz.shape[0])
    if npoint <= 0 or n_points == 0:
        return torch.empty((0,), dtype=torch.int64, device=xyz.device)
    sample_num = min(int(npoint), n_points)
    if n_points <= int(fps_th) or tree_depth > 10:
        local_idx = _cuda_fps(xyz.unsqueeze(0), sample_num).squeeze(0).long()
        return global_index[local_idx]
    idx0, idx1 = _partition_branch_indices_single(xyz, tree_depth)
    alloc0, alloc1 = _allocate_branch_samples((int(idx0.numel()), int(idx1.numel())), sample_num)
    outputs = []
    for branch_idx, branch_k in ((idx0, alloc0), (idx1, alloc1)):
        if branch_k <= 0 or branch_idx.numel() == 0:
            continue
        branch_xyz = xyz[branch_idx]
        branch_global = global_index[branch_idx]
        outputs.append(_fractalfps_indices_single(branch_xyz, branch_k, fps_th, tree_depth + 1, branch_global))
    if not outputs:
        return torch.empty((0,), dtype=torch.int64, device=xyz.device)
    return torch.cat(outputs, dim=0)

def _fractalfps_indices_single_from_index(xyz_full: torch.Tensor, current_index: torch.Tensor, npoint: int, fps_th: int, tree_depth: int, current_points: torch.Tensor | None=None) -> torch.Tensor:
    n_points = int(current_index.numel())
    if npoint <= 0 or n_points == 0:
        return torch.empty((0,), dtype=torch.int64, device=xyz_full.device)
    if current_points is None:
        current_points = xyz_full.index_select(0, current_index)
    sample_num = min(int(npoint), n_points)
    if n_points <= int(fps_th) or tree_depth > 10:
        local_idx = _cuda_fps(current_points.unsqueeze(0), sample_num).squeeze(0).long()
        return current_index[local_idx]
    idx0, idx1 = _partition_branch_indices_single(current_points, tree_depth)
    alloc0, alloc1 = _allocate_branch_samples((int(idx0.numel()), int(idx1.numel())), sample_num)
    outputs = []
    for branch_local_idx, branch_k in ((idx0, alloc0), (idx1, alloc1)):
        if branch_k <= 0 or branch_local_idx.numel() == 0:
            continue
        branch_global_idx = current_index.index_select(0, branch_local_idx)
        branch_points = current_points.index_select(0, branch_local_idx)
        outputs.append(_fractalfps_indices_single_from_index(xyz_full, branch_global_idx, branch_k, fps_th, tree_depth + 1, current_points=branch_points))
    if not outputs:
        return torch.empty((0,), dtype=torch.int64, device=xyz_full.device)
    return torch.cat(outputs, dim=0)

def _collect_fractal_leaf_tasks_single_from_index(xyz_full: torch.Tensor, current_index: torch.Tensor, npoint: int, fps_th: int, tree_depth: int, leaf_tasks: list[tuple[torch.Tensor, torch.Tensor, int]], current_points: torch.Tensor | None=None) -> None:
    n_points = int(current_index.numel())
    if npoint <= 0 or n_points == 0:
        return
    if current_points is None:
        current_points = xyz_full.index_select(0, current_index)
    sample_num = min(int(npoint), n_points)
    if n_points <= int(fps_th) or tree_depth > 10:
        leaf_tasks.append((current_points, current_index, sample_num))
        return
    idx0, idx1 = _partition_branch_indices_single(current_points, tree_depth)
    alloc0, alloc1 = _allocate_branch_samples((int(idx0.numel()), int(idx1.numel())), sample_num)
    for branch_local_idx, branch_k in ((idx0, alloc0), (idx1, alloc1)):
        if branch_k <= 0 or branch_local_idx.numel() == 0:
            continue
        branch_global_idx = current_index.index_select(0, branch_local_idx)
        branch_points = current_points.index_select(0, branch_local_idx)
        _collect_fractal_leaf_tasks_single_from_index(xyz_full, branch_global_idx, branch_k, fps_th, tree_depth + 1, leaf_tasks, current_points=branch_points)

def _collect_fractal_leaf_tasks_iterative(xyz_full: torch.Tensor, current_index: torch.Tensor, npoint: int, fps_th: int, tree_depth: int) -> list[tuple[torch.Tensor, torch.Tensor, int]]:
    leaf_tasks: list[tuple[torch.Tensor, torch.Tensor, int]] = []
    stack: list[tuple[torch.Tensor, torch.Tensor, int, int]] = [(current_index, xyz_full.index_select(0, current_index), int(npoint), int(tree_depth))]
    while stack:
        cur_index, cur_points, cur_npoint, cur_depth = stack.pop()
        n_points = int(cur_index.numel())
        if cur_npoint <= 0 or n_points == 0:
            continue
        sample_num = min(int(cur_npoint), n_points)
        if n_points <= int(fps_th) or cur_depth > 10:
            leaf_tasks.append((cur_points, cur_index, sample_num))
            continue
        idx0, idx1 = _partition_branch_indices_single(cur_points, cur_depth)
        alloc0, alloc1 = _allocate_branch_samples((int(idx0.numel()), int(idx1.numel())), sample_num)
        branches = []
        for branch_local_idx, branch_k in ((idx0, alloc0), (idx1, alloc1)):
            if branch_k <= 0 or branch_local_idx.numel() == 0:
                continue
            branch_global_idx = cur_index.index_select(0, branch_local_idx)
            branch_points = cur_points.index_select(0, branch_local_idx)
            branches.append((branch_global_idx, branch_points, branch_k, cur_depth + 1))
        stack.extend(reversed(branches))
    return leaf_tasks

def _solve_fractal_leaf_tasks_grouped(leaf_tasks: list[tuple[torch.Tensor, torch.Tensor, int]], device: torch.device) -> torch.Tensor:
    if not leaf_tasks:
        return torch.empty((0,), dtype=torch.int64, device=device)
    grouped: dict[tuple[int, int], list[int]] = {}
    for task_idx, (points, _global_index, sample_num) in enumerate(leaf_tasks):
        key = (int(points.shape[0]), int(sample_num))
        grouped.setdefault(key, []).append(task_idx)
    outputs: list[torch.Tensor | None] = [None] * len(leaf_tasks)
    for (_leaf_size, sample_num), task_ids in grouped.items():
        batch_points = torch.stack([leaf_tasks[idx][0] for idx in task_ids], dim=0)
        batch_local_idx = _cuda_fps(batch_points, sample_num).long()
        for batch_row, task_idx in enumerate(task_ids):
            global_index = leaf_tasks[task_idx][1]
            outputs[task_idx] = global_index[batch_local_idx[batch_row]]
    return torch.cat([out for out in outputs if out is not None], dim=0)

def _pack_fractal_leaf_tasks_compact(leaf_tasks: list[tuple[torch.Tensor, torch.Tensor, int]], device: torch.device) -> dict[str, torch.Tensor]:
    if not leaf_tasks:
        return {'packed_points': torch.empty((0, 3), dtype=torch.float32, device=device), 'packed_indices': torch.empty((0,), dtype=torch.int64, device=device), 'leaf_offsets': torch.empty((0,), dtype=torch.int64, device=device), 'leaf_sizes': torch.empty((0,), dtype=torch.int64, device=device), 'leaf_samples': torch.empty((0,), dtype=torch.int64, device=device), 'group_offsets': torch.empty((0,), dtype=torch.int64, device=device), 'group_counts': torch.empty((0,), dtype=torch.int64, device=device), 'group_leaf_sizes': torch.empty((0,), dtype=torch.int64, device=device), 'group_leaf_samples': torch.empty((0,), dtype=torch.int64, device=device), 'leaf_restore_order': torch.empty((0,), dtype=torch.int64, device=device)}
    enumerated = [(task_idx, leaf_points, leaf_global_index, int(sample_num)) for task_idx, (leaf_points, leaf_global_index, sample_num) in enumerate(leaf_tasks)]
    enumerated.sort(key=lambda item: (int(item[1].shape[0]), int(item[3]), int(item[0])))
    points = []
    indices = []
    offsets = []
    sizes = []
    samples = []
    group_offsets = []
    group_counts = []
    group_leaf_sizes = []
    group_leaf_samples = []
    leaf_restore_order = []
    cursor = 0
    prev_key: tuple[int, int] | None = None
    current_group_count = 0
    for task_idx, leaf_points, leaf_global_index, sample_num in enumerated:
        leaf_size = int(leaf_points.shape[0])
        key = (leaf_size, int(sample_num))
        if key != prev_key:
            if prev_key is not None:
                group_counts.append(current_group_count)
            group_offsets.append(cursor)
            group_leaf_sizes.append(leaf_size)
            group_leaf_samples.append(int(sample_num))
            current_group_count = 0
            prev_key = key
        points.append(leaf_points)
        indices.append(leaf_global_index)
        offsets.append(cursor)
        sizes.append(leaf_size)
        samples.append(int(sample_num))
        leaf_restore_order.append(int(task_idx))
        cursor += leaf_size
        current_group_count += 1
    if prev_key is not None:
        group_counts.append(current_group_count)
    return {'packed_points': torch.cat(points, dim=0), 'packed_indices': torch.cat(indices, dim=0), 'leaf_offsets': torch.tensor(offsets, dtype=torch.int64, device=device), 'leaf_sizes': torch.tensor(sizes, dtype=torch.int64, device=device), 'leaf_samples': torch.tensor(samples, dtype=torch.int64, device=device), 'group_offsets': torch.tensor(group_offsets, dtype=torch.int64, device=device), 'group_counts': torch.tensor(group_counts, dtype=torch.int64, device=device), 'group_leaf_sizes': torch.tensor(group_leaf_sizes, dtype=torch.int64, device=device), 'group_leaf_samples': torch.tensor(group_leaf_samples, dtype=torch.int64, device=device), 'leaf_restore_order': torch.tensor(leaf_restore_order, dtype=torch.int64, device=device)}

def _solve_fractal_leaf_tasks_grouped_compact(compact: dict[str, torch.Tensor], device: torch.device) -> torch.Tensor:
    packed_points = compact['packed_points']
    packed_indices = compact['packed_indices']
    leaf_offsets = compact['leaf_offsets']
    leaf_sizes = compact['leaf_sizes']
    leaf_samples = compact['leaf_samples']
    group_offsets = compact.get('group_offsets')
    group_counts = compact.get('group_counts')
    group_leaf_sizes = compact.get('group_leaf_sizes')
    group_leaf_samples = compact.get('group_leaf_samples')
    leaf_restore_order = compact.get('leaf_restore_order')
    n_leaves = int(leaf_offsets.numel())
    if n_leaves == 0:
        return torch.empty((0,), dtype=torch.int64, device=device)
    outputs: list[torch.Tensor | None] = [None] * n_leaves
    if packed_points.is_cuda and group_offsets is not None and (group_counts is not None) and (group_leaf_sizes is not None) and (group_leaf_samples is not None) and (leaf_restore_order is not None):
        ext = _load_fps_curve_cuda_ext()
        if ext is not None and hasattr(ext, 'fractal_solve_compact_cuda_tensor'):
            return ext.fractal_solve_compact_cuda_tensor(packed_points.contiguous(), packed_indices.contiguous(), leaf_offsets.contiguous(), leaf_sizes.contiguous(), leaf_samples.contiguous(), group_offsets.contiguous(), group_counts.contiguous(), group_leaf_sizes.contiguous(), group_leaf_samples.contiguous(), leaf_restore_order.contiguous()).to(torch.int64)
    if group_offsets is not None and group_counts is not None and (group_leaf_sizes is not None) and (group_leaf_samples is not None) and (leaf_restore_order is not None):
        orig_leaf_samples = torch.empty_like(leaf_samples)
        orig_leaf_samples[leaf_restore_order] = leaf_samples
        orig_leaf_offsets = torch.cumsum(orig_leaf_samples, dim=0) - orig_leaf_samples
        flat_out = torch.empty((int(orig_leaf_samples.sum().item()),), dtype=torch.int64, device=device)
        sample1_mask = leaf_samples == 1
        if bool(sample1_mask.any()):
            sample1_sorted_pos = torch.nonzero(sample1_mask, as_tuple=False).reshape(-1)
            sample1_point_pos = leaf_offsets.index_select(0, sample1_sorted_pos)
            sample1_selected = packed_indices.index_select(0, sample1_point_pos)
            sample1_orig_pos = leaf_restore_order.index_select(0, sample1_sorted_pos)
            sample1_output_pos = orig_leaf_offsets.index_select(0, sample1_orig_pos)
            flat_out[sample1_output_pos] = sample1_selected

        def _bulk_leaf_payload(sorted_pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            sub_leaf_offsets = leaf_offsets.index_select(0, sorted_pos)
            sub_leaf_sizes = leaf_sizes.index_select(0, sorted_pos)
            max_leaf = int(sub_leaf_sizes.max().item())
            rel = torch.arange(max_leaf, device=device, dtype=torch.int64).unsqueeze(0)
            valid = rel < sub_leaf_sizes.unsqueeze(1)
            gather_pos = sub_leaf_offsets.unsqueeze(1) + rel
            fallback_pos = sub_leaf_offsets.unsqueeze(1).expand_as(gather_pos)
            safe_pos = torch.where(valid, gather_pos, fallback_pos)
            batch_points = packed_points.index_select(0, safe_pos.reshape(-1)).view(-1, max_leaf, 3)
            batch_indices = packed_indices.index_select(0, safe_pos.reshape(-1)).view(-1, max_leaf)
            return (batch_points, batch_indices, sub_leaf_sizes)
        sample2_mask = leaf_samples == 2
        if bool(sample2_mask.any()):
            sample2_sorted_pos = torch.nonzero(sample2_mask, as_tuple=False).reshape(-1)
            sample2_points, sample2_indices, _ = _bulk_leaf_payload(sample2_sorted_pos)
            ref = sample2_points[:, :1, :]
            dist = ((sample2_points - ref) ** 2).sum(dim=2)
            farthest = dist.argmax(dim=1, keepdim=True)
            sample2_selected = torch.cat([sample2_indices[:, :1], torch.gather(sample2_indices, 1, farthest)], dim=1)
            sample2_orig_pos = leaf_restore_order.index_select(0, sample2_sorted_pos)
            sample2_output_pos = orig_leaf_offsets.index_select(0, sample2_orig_pos).unsqueeze(1) + torch.arange(2, device=device, dtype=torch.int64).unsqueeze(0)
            flat_out[sample2_output_pos.reshape(-1)] = sample2_selected.reshape(-1)
        remaining = leaf_samples[leaf_samples > 2].unique(sorted=True)
        for sample_value in remaining.tolist():
            sample_num = int(sample_value)
            batch_points, batch_indices, task_ids = _assemble_sample_groups_from_compact(compact, sample_num=sample_num, device=device)
            batch_local_idx = _cuda_fps(batch_points, sample_num).long()
            batch_selected = torch.gather(batch_indices, 1, batch_local_idx)
            base_offsets = orig_leaf_offsets.index_select(0, task_ids)
            rel = torch.arange(sample_num, device=device, dtype=torch.int64).unsqueeze(0)
            target_pos = base_offsets.unsqueeze(1) + rel
            flat_out[target_pos.reshape(-1)] = batch_selected.reshape(-1)
        return flat_out
    else:
        grouped: dict[tuple[int, int], list[int]] = {}
        for task_idx in range(n_leaves):
            key = (int(leaf_sizes[task_idx].item()), int(leaf_samples[task_idx].item()))
            grouped.setdefault(key, []).append(task_idx)
        for (_leaf_size, sample_num), task_ids in grouped.items():
            if sample_num == 1:
                for task_idx in task_ids:
                    start = int(leaf_offsets[task_idx].item())
                    outputs[task_idx] = packed_indices.narrow(0, start, 1)
            else:
                batch_points = torch.stack([packed_points.narrow(0, int(leaf_offsets[idx].item()), int(leaf_sizes[idx].item())) for idx in task_ids], dim=0)
                batch_local_idx = _cuda_fps(batch_points, sample_num).long()
                for batch_row, task_idx in enumerate(task_ids):
                    start = int(leaf_offsets[task_idx].item())
                    size = int(leaf_sizes[task_idx].item())
                    global_index = packed_indices.narrow(0, start, size)
                    outputs[task_idx] = global_index[batch_local_idx[batch_row]]
    return torch.cat([out for out in outputs if out is not None], dim=0)

def _assemble_sample_groups_from_compact(compact: dict[str, torch.Tensor], sample_num: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    packed_points = compact['packed_points']
    packed_indices = compact['packed_indices']
    group_offsets = compact['group_offsets']
    group_counts = compact['group_counts']
    group_leaf_sizes = compact['group_leaf_sizes']
    group_leaf_samples = compact['group_leaf_samples']
    leaf_restore_order = compact['leaf_restore_order']
    sample_group_ids = torch.nonzero(group_leaf_samples == sample_num, as_tuple=False).reshape(-1)
    if sample_group_ids.numel() == 0:
        return (torch.empty((0, 0, 3), dtype=packed_points.dtype, device=device), torch.empty((0, 0), dtype=packed_indices.dtype, device=device), torch.empty((0,), dtype=torch.int64, device=device))
    group_leaf_starts = torch.cumsum(group_counts, dim=0) - group_counts
    sample_counts = group_counts.index_select(0, sample_group_ids)
    sample_sizes = group_leaf_sizes.index_select(0, sample_group_ids)
    sample_offsets = group_offsets.index_select(0, sample_group_ids)
    sample_leaf_starts = group_leaf_starts.index_select(0, sample_group_ids)
    max_leaf = int(sample_sizes.max().item())
    total_leaves = int(sample_counts.sum().item())
    batch_points = torch.empty((total_leaves, max_leaf, 3), dtype=packed_points.dtype, device=device)
    batch_indices = torch.empty((total_leaves, max_leaf), dtype=packed_indices.dtype, device=device)
    task_chunks = []
    out_row = 0
    for group_idx in range(int(sample_group_ids.numel())):
        leaf_count = int(sample_counts[group_idx].item())
        leaf_size = int(sample_sizes[group_idx].item())
        point_offset = int(sample_offsets[group_idx].item())
        point_count = leaf_count * leaf_size
        group_points = packed_points.narrow(0, point_offset, point_count).view(leaf_count, leaf_size, 3)
        group_indices = packed_indices.narrow(0, point_offset, point_count).view(leaf_count, leaf_size)
        batch_points[out_row:out_row + leaf_count, :leaf_size, :] = group_points
        batch_indices[out_row:out_row + leaf_count, :leaf_size] = group_indices
        if leaf_size < max_leaf:
            pad_points = group_points[:, :1, :].expand(-1, max_leaf - leaf_size, -1)
            pad_indices = group_indices[:, :1].expand(-1, max_leaf - leaf_size)
            batch_points[out_row:out_row + leaf_count, leaf_size:, :] = pad_points
            batch_indices[out_row:out_row + leaf_count, leaf_size:] = pad_indices
        leaf_start = int(sample_leaf_starts[group_idx].item())
        task_chunks.append(leaf_restore_order.narrow(0, leaf_start, leaf_count))
        out_row += leaf_count
    return (batch_points, batch_indices, torch.cat(task_chunks, dim=0))

def _expand_fractal_leaf_tasks_compiled(xyz: torch.Tensor, current_index: torch.Tensor, npoint: int, fps_th: int, tree_depth: int) -> dict[str, torch.Tensor]:
    if xyz.is_cuda:
        ext = _load_fractal_partition_cuda_ext()
    else:
        ext = _load_fractal_partition_cpp_ext()
    if ext is not None and xyz.is_cuda and (os.environ.get('VD4FPS_FRACTAL_FAST_DEVICEQUEUE') == '1') and hasattr(ext, 'fractal_expand_tasks_devicequeue_torch'):
        return ext.fractal_expand_tasks_devicequeue_torch(xyz.contiguous(), current_index.contiguous(), int(npoint), int(fps_th), int(tree_depth))
    if ext is not None and xyz.is_cuda and (os.environ.get('VD4FPS_FRACTAL_FAST_LEVELWISE') == '1') and hasattr(ext, 'fractal_expand_tasks_levelwise_torch'):
        return ext.fractal_expand_tasks_levelwise_torch(xyz.contiguous(), current_index.contiguous(), int(npoint), int(fps_th), int(tree_depth))
    if ext is not None and hasattr(ext, 'fractal_expand_tasks_torch'):
        return ext.fractal_expand_tasks_torch(xyz.contiguous(), current_index.contiguous(), int(npoint), int(fps_th), int(tree_depth))
    leaf_tasks: list[tuple[torch.Tensor, torch.Tensor, int]] = []
    _collect_fractal_leaf_tasks_single_from_index(xyz, current_index, npoint, fps_th, tree_depth, leaf_tasks)
    return _pack_fractal_leaf_tasks_compact(leaf_tasks, xyz.device)

def Fractal_fps_recursive_indices_config(xyz: torch.Tensor, npoint: int, fps_th: int, tree_depth: int=0, global_index: torch.Tensor | None=None):
    squeeze = False
    if xyz.ndim == 2:
        xyz = xyz.unsqueeze(0)
        squeeze = True
    if xyz.ndim != 3:
        raise ValueError(f'Expected xyz shape (N, 3) or (B, N, 3), got {tuple(xyz.shape)}')
    batch_size, n_points, _ = xyz.shape
    if global_index is None:
        global_index = torch.arange(n_points, device=xyz.device, dtype=torch.int64).unsqueeze(0).repeat(batch_size, 1)
    outputs = []
    for batch_idx in range(batch_size):
        current_index = global_index[batch_idx]
        compact = _expand_fractal_leaf_tasks_compiled(xyz[batch_idx], current_index, npoint, fps_th, tree_depth)
        outputs.append(_solve_fractal_leaf_tasks_grouped_compact(compact, xyz.device))
    out = torch.stack(outputs, dim=0)
    return out.squeeze(0) if squeeze else out

def Fractal_fps_recursive_config(xyz: torch.Tensor, npoint: int, fps_th: int, tree_depth: int=0, global_index: torch.Tensor | None=None, executor=None):
    del executor
    squeeze = False
    if xyz.ndim == 2:
        xyz = xyz.unsqueeze(0)
        squeeze = True
    index_global = Fractal_fps_recursive_indices_config(xyz, npoint, fps_th, tree_depth=tree_depth, global_index=global_index)
    if index_global.ndim == 1:
        index_global = index_global.unsqueeze(0)
    gather_idx = index_global.unsqueeze(-1).expand(-1, -1, xyz.shape[-1]).long()
    samp_xyz = torch.gather(xyz, 1, gather_idx)
    if squeeze:
        return (samp_xyz.squeeze(0), index_global.squeeze(0))
    return (samp_xyz, index_global)
