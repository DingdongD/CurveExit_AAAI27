#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <pybind11/pybind11.h>

#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/partition.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace py = pybind11;

namespace {

struct LeafNode {
    int64_t start;
    int64_t size;
    int64_t sample;
    int64_t orig_order;
    int64_t path_code;
    int64_t depth;
};

struct NodeState {
    int64_t start;
    int64_t size;
    int64_t sample;
    int64_t depth;
    int64_t path_code;
};

std::pair<int64_t, int64_t> allocate_branch_samples(
    int64_t size0,
    int64_t size1,
    int64_t target_sum)
{
    const int64_t total = size0 + size1;
    if (total <= 0 || target_sum <= 0) {
        return {0, 0};
    }

    int64_t alloc0 = static_cast<int64_t>(std::llround(static_cast<double>(target_sum) * static_cast<double>(size0) / static_cast<double>(total)));
    int64_t alloc1 = static_cast<int64_t>(std::llround(static_cast<double>(target_sum) * static_cast<double>(size1) / static_cast<double>(total)));
    const int64_t diff = target_sum - (alloc0 + alloc1);
    if (alloc0 < alloc1) {
        alloc1 += diff;
    } else {
        alloc0 += diff;
    }

    alloc0 = std::min<int64_t>(alloc0, size0);
    alloc1 = std::min<int64_t>(alloc1, size1);
    int64_t deficit = target_sum - (alloc0 + alloc1);
    if (deficit > 0) {
        const int64_t room0 = size0 - alloc0;
        const int64_t take0 = std::min(room0, deficit);
        alloc0 += take0;
        deficit -= take0;
    }
    if (deficit > 0) {
        const int64_t room1 = size1 - alloc1;
        const int64_t take1 = std::min(room1, deficit);
        alloc1 += take1;
    }
    return {alloc0, alloc1};
}

__global__ void compute_axis_mid_kernel(
    const float* __restrict__ xyz,
    const int64_t* __restrict__ perm,
    int64_t start,
    int64_t size,
    int axis,
    float* __restrict__ out_mid)
{
    __shared__ float smin[256];
    __shared__ float smax[256];
    const int tid = threadIdx.x;
    float vmin = std::numeric_limits<float>::infinity();
    float vmax = -std::numeric_limits<float>::infinity();

    for (int64_t i = tid; i < size; i += blockDim.x) {
        const int64_t pidx = perm[start + i];
        const float v = xyz[pidx * 3 + axis];
        vmin = v < vmin ? v : vmin;
        vmax = v > vmax ? v : vmax;
    }
    smin[tid] = vmin;
    smax[tid] = vmax;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            smin[tid] = smin[tid] < smin[tid + stride] ? smin[tid] : smin[tid + stride];
            smax[tid] = smax[tid] > smax[tid + stride] ? smax[tid] : smax[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        *out_mid = (smin[0] + smax[0]) * 0.5f;
    }
}

struct AxisSplitDeviceMidPredicate {
    const float* xyz;
    const float* mid;
    int axis;

    __host__ __device__ bool operator()(const int64_t idx) const {
        return xyz[idx * 3 + axis] >= *mid;
    }
};

__device__ void allocate_branch_samples_device(
    int64_t size0,
    int64_t size1,
    int64_t target_sum,
    int64_t* sample0,
    int64_t* sample1)
{
    const int64_t total = size0 + size1;
    if (total <= 0 || target_sum <= 0) {
        *sample0 = 0;
        *sample1 = 0;
        return;
    }

    int64_t alloc0 = static_cast<int64_t>(llround(static_cast<double>(target_sum) * static_cast<double>(size0) / static_cast<double>(total)));
    int64_t alloc1 = static_cast<int64_t>(llround(static_cast<double>(target_sum) * static_cast<double>(size1) / static_cast<double>(total)));
    const int64_t diff = target_sum - (alloc0 + alloc1);
    if (alloc0 < alloc1) {
        alloc1 += diff;
    } else {
        alloc0 += diff;
    }

    alloc0 = alloc0 < size0 ? alloc0 : size0;
    alloc1 = alloc1 < size1 ? alloc1 : size1;
    int64_t deficit = target_sum - (alloc0 + alloc1);
    if (deficit > 0) {
        const int64_t room0 = size0 - alloc0;
        const int64_t take0 = room0 < deficit ? room0 : deficit;
        alloc0 += take0;
        deficit -= take0;
    }
    if (deficit > 0) {
        const int64_t room1 = size1 - alloc1;
        const int64_t take1 = room1 < deficit ? room1 : deficit;
        alloc1 += take1;
    }
    *sample0 = alloc0;
    *sample1 = alloc1;
}

__global__ void fractal_level_analyze_partition_kernel(
    const float* __restrict__ xyz,
    int64_t* __restrict__ perm,
    int64_t* __restrict__ temp_perm,
    const int64_t* __restrict__ starts,
    const int64_t* __restrict__ sizes,
    const int64_t* __restrict__ samples,
    const int64_t* __restrict__ depths,
    int64_t active_count,
    int64_t fps_th,
    int64_t* __restrict__ out_size0,
    int64_t* __restrict__ out_sample0,
    int64_t* __restrict__ out_sample1,
    int64_t* __restrict__ out_is_leaf)
{
    __shared__ float smin[256];
    __shared__ float smax[256];
    __shared__ int64_t scount0[256];
    __shared__ unsigned int write0;
    __shared__ unsigned int write1;

    const int node = blockIdx.x;
    if (node >= active_count) return;
    const int tid = threadIdx.x;
    const int64_t start = starts[node];
    const int64_t size = sizes[node];
    const int64_t sample = samples[node];
    const int64_t depth = depths[node];
    const int64_t sample_num = sample < size ? sample : size;

    if (sample_num <= 0 || size <= 0 || size <= fps_th || depth > 10) {
        if (tid == 0) {
            out_is_leaf[node] = 1;
            out_size0[node] = 0;
            out_sample0[node] = 0;
            out_sample1[node] = 0;
        }
        return;
    }

    const int axis = static_cast<int>(depth % 3);
    float vmin = std::numeric_limits<float>::infinity();
    float vmax = -std::numeric_limits<float>::infinity();
    for (int64_t i = tid; i < size; i += blockDim.x) {
        const int64_t pidx = perm[start + i];
        const float v = xyz[pidx * 3 + axis];
        vmin = v < vmin ? v : vmin;
        vmax = v > vmax ? v : vmax;
    }
    smin[tid] = vmin;
    smax[tid] = vmax;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            smin[tid] = smin[tid] < smin[tid + stride] ? smin[tid] : smin[tid + stride];
            smax[tid] = smax[tid] > smax[tid + stride] ? smax[tid] : smax[tid + stride];
        }
        __syncthreads();
    }
    const float mid = (smin[0] + smax[0]) * 0.5f;

    int64_t local_count0 = 0;
    for (int64_t i = tid; i < size; i += blockDim.x) {
        const int64_t pidx = perm[start + i];
        if (xyz[pidx * 3 + axis] >= mid) {
            ++local_count0;
        }
    }
    scount0[tid] = local_count0;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            scount0[tid] += scount0[tid + stride];
        }
        __syncthreads();
    }

    if (size <= 4096 && tid == 0) {
        const int64_t size0 = scount0[0];
        const int64_t size1 = size - size0;
        int64_t sample0 = 0;
        int64_t sample1 = 0;
        allocate_branch_samples_device(size0, size1, sample_num, &sample0, &sample1);
        out_is_leaf[node] = 0;
        out_size0[node] = size0;
        out_sample0[node] = sample0;
        out_sample1[node] = sample1;

        int64_t cursor0 = 0;
        int64_t cursor1 = 0;
        for (int64_t i = 0; i < size; ++i) {
            const int64_t pidx = perm[start + i];
            if (xyz[pidx * 3 + axis] >= mid) {
                temp_perm[start + cursor0++] = pidx;
            } else {
                temp_perm[start + size0 + cursor1++] = pidx;
            }
        }
        for (int64_t i = 0; i < size; ++i) {
            perm[start + i] = temp_perm[start + i];
        }
        return;
    }

    const int64_t size0 = scount0[0];
    const int64_t size1 = size - size0;
    if (tid == 0) {
        int64_t sample0 = 0;
        int64_t sample1 = 0;
        allocate_branch_samples_device(size0, size1, sample_num, &sample0, &sample1);
        out_is_leaf[node] = 0;
        out_size0[node] = size0;
        out_sample0[node] = sample0;
        out_sample1[node] = sample1;
        write0 = 0;
        write1 = 0;
    }
    __syncthreads();

    for (int64_t i = tid; i < size; i += blockDim.x) {
        const int64_t pidx = perm[start + i];
        if (xyz[pidx * 3 + axis] >= mid) {
            const unsigned int pos = atomicAdd(&write0, 1u);
            temp_perm[start + static_cast<int64_t>(pos)] = pidx;
        } else {
            const unsigned int pos = atomicAdd(&write1, 1u);
            temp_perm[start + size0 + static_cast<int64_t>(pos)] = pidx;
        }
    }
    __syncthreads();
    for (int64_t i = tid; i < size; i += blockDim.x) {
        perm[start + i] = temp_perm[start + i];
    }
}

__global__ void fractal_devicequeue_partition_kernel(
    const float* __restrict__ xyz,
    int64_t* __restrict__ perm,
    int64_t* __restrict__ temp_perm,
    const int64_t* __restrict__ starts,
    const int64_t* __restrict__ sizes,
    const int64_t* __restrict__ samples,
    const int64_t* __restrict__ depths,
    const int64_t* __restrict__ path_codes,
    int64_t active_count,
    int64_t fps_th,
    int64_t* __restrict__ next_starts,
    int64_t* __restrict__ next_sizes,
    int64_t* __restrict__ next_samples,
    int64_t* __restrict__ next_depths,
    int64_t* __restrict__ next_path_codes,
    int64_t* __restrict__ next_count,
    int64_t* __restrict__ leaf_starts,
    int64_t* __restrict__ leaf_sizes,
    int64_t* __restrict__ leaf_samples,
    int64_t* __restrict__ leaf_depths,
    int64_t* __restrict__ leaf_path_codes,
    int64_t* __restrict__ leaf_count)
{
    __shared__ float smin[256];
    __shared__ float smax[256];
    __shared__ int64_t scount0[256];
    __shared__ unsigned int write0;
    __shared__ unsigned int write1;

    const int node = blockIdx.x;
    if (node >= active_count) return;
    const int tid = threadIdx.x;
    const int64_t start = starts[node];
    const int64_t size = sizes[node];
    const int64_t sample = samples[node];
    const int64_t depth = depths[node];
    const int64_t path_code = path_codes[node];
    const int64_t sample_num = sample < size ? sample : size;

    if (sample_num <= 0 || size <= 0 || size <= fps_th || depth > 10) {
        if (tid == 0 && sample_num > 0 && size > 0) {
            const int64_t pos = atomicAdd(reinterpret_cast<unsigned long long*>(leaf_count), 1ULL);
            leaf_starts[pos] = start;
            leaf_sizes[pos] = size;
            leaf_samples[pos] = sample_num;
            leaf_depths[pos] = depth;
            leaf_path_codes[pos] = path_code;
        }
        return;
    }

    const int axis = static_cast<int>(depth % 3);
    float vmin = std::numeric_limits<float>::infinity();
    float vmax = -std::numeric_limits<float>::infinity();
    for (int64_t i = tid; i < size; i += blockDim.x) {
        const int64_t pidx = perm[start + i];
        const float v = xyz[pidx * 3 + axis];
        vmin = v < vmin ? v : vmin;
        vmax = v > vmax ? v : vmax;
    }
    smin[tid] = vmin;
    smax[tid] = vmax;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            smin[tid] = smin[tid] < smin[tid + stride] ? smin[tid] : smin[tid + stride];
            smax[tid] = smax[tid] > smax[tid + stride] ? smax[tid] : smax[tid + stride];
        }
        __syncthreads();
    }
    const float mid = (smin[0] + smax[0]) * 0.5f;

    int64_t local_count0 = 0;
    for (int64_t i = tid; i < size; i += blockDim.x) {
        const int64_t pidx = perm[start + i];
        if (xyz[pidx * 3 + axis] >= mid) {
            ++local_count0;
        }
    }
    scount0[tid] = local_count0;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            scount0[tid] += scount0[tid + stride];
        }
        __syncthreads();
    }

    const int64_t size0 = scount0[0];
    const int64_t size1 = size - size0;
    int64_t sample0 = 0;
    int64_t sample1 = 0;
    if (tid == 0) {
        allocate_branch_samples_device(size0, size1, sample_num, &sample0, &sample1);
        if (size <= 4096) {
            int64_t cursor0 = 0;
            int64_t cursor1 = 0;
            for (int64_t i = 0; i < size; ++i) {
                const int64_t pidx = perm[start + i];
                if (xyz[pidx * 3 + axis] >= mid) {
                    temp_perm[start + cursor0++] = pidx;
                } else {
                    temp_perm[start + size0 + cursor1++] = pidx;
                }
            }
            for (int64_t i = 0; i < size; ++i) {
                perm[start + i] = temp_perm[start + i];
            }
        } else {
            write0 = 0;
            write1 = 0;
        }
    }
    __syncthreads();

    if (size > 4096) {
        for (int64_t i = tid; i < size; i += blockDim.x) {
            const int64_t pidx = perm[start + i];
            if (xyz[pidx * 3 + axis] >= mid) {
                const unsigned int pos = atomicAdd(&write0, 1u);
                temp_perm[start + static_cast<int64_t>(pos)] = pidx;
            } else {
                const unsigned int pos = atomicAdd(&write1, 1u);
                temp_perm[start + size0 + static_cast<int64_t>(pos)] = pidx;
            }
        }
        __syncthreads();
        for (int64_t i = tid; i < size; i += blockDim.x) {
            perm[start + i] = temp_perm[start + i];
        }
    }
    __syncthreads();

    if (tid == 0) {
        allocate_branch_samples_device(size0, size1, sample_num, &sample0, &sample1);
        if (sample0 > 0 && size0 > 0) {
            const int64_t pos = atomicAdd(reinterpret_cast<unsigned long long*>(next_count), 1ULL);
            next_starts[pos] = start;
            next_sizes[pos] = size0;
            next_samples[pos] = sample0;
            next_depths[pos] = depth + 1;
            next_path_codes[pos] = path_code << 1;
        }
        if (sample1 > 0 && size1 > 0) {
            const int64_t pos = atomicAdd(reinterpret_cast<unsigned long long*>(next_count), 1ULL);
            next_starts[pos] = start + size0;
            next_sizes[pos] = size1;
            next_samples[pos] = sample1;
            next_depths[pos] = depth + 1;
            next_path_codes[pos] = (path_code << 1) | 1;
        }
    }
}

py::dict fractal_expand_tasks_torch_cuda(
    torch::Tensor xyz,
    torch::Tensor current_index,
    int64_t npoint,
    int64_t fps_th,
    int64_t tree_depth)
{
    if (!xyz.is_cuda()) {
        throw std::invalid_argument("xyz must be a CUDA tensor");
    }
    if (xyz.dim() != 2 || xyz.size(1) != 3) {
        throw std::invalid_argument("xyz must have shape (N, 3)");
    }
    if (current_index.dim() != 1) {
        throw std::invalid_argument("current_index must have shape (N,)");
    }
    if (current_index.size(0) != xyz.size(0)) {
        throw std::invalid_argument("current_index length must match xyz.shape[0]");
    }

    c10::cuda::CUDAGuard device_guard(xyz.device());
    auto perm_cur = current_index.contiguous().to(xyz.device(), torch::kLong).clone();
    auto xyz_c = xyz.contiguous();
    auto long_opts = torch::TensorOptions().dtype(torch::kLong).device(xyz.device());

    std::vector<NodeState> stack;
    stack.push_back(NodeState{0, xyz.size(0), std::min<int64_t>(npoint, xyz.size(0)), tree_depth, 0});
    std::vector<LeafNode> leaf_nodes;
    int64_t leaf_order = 0;

    auto mid_t = torch::empty({1}, xyz.options().dtype(torch::kFloat));

    while (!stack.empty()) {
        NodeState node = stack.back();
        stack.pop_back();

        if (node.sample <= 0 || node.size <= 0) {
            continue;
        }
        const int64_t sample_num = std::min<int64_t>(node.sample, node.size);
        if (node.size <= fps_th || node.depth > 10) {
            leaf_nodes.push_back(LeafNode{node.start, node.size, sample_num, leaf_order++, node.path_code, node.depth});
            continue;
        }

        const int axis = static_cast<int>(node.depth % 3);
        compute_axis_mid_kernel<<<1, 256, 0, at::cuda::getDefaultCUDAStream()>>>(
            xyz_c.data_ptr<float>(),
            perm_cur.data_ptr<int64_t>(),
            node.start,
            node.size,
            axis,
            mid_t.data_ptr<float>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        auto begin = thrust::device_pointer_cast(perm_cur.data_ptr<int64_t>() + node.start);
        auto end = begin + node.size;
        auto split_it = thrust::stable_partition(
            thrust::cuda::par.on(at::cuda::getDefaultCUDAStream()),
            begin,
            end,
            AxisSplitDeviceMidPredicate{xyz_c.data_ptr<float>(), mid_t.data_ptr<float>(), axis});
        const int64_t size0 = split_it - begin;
        const int64_t size1 = node.size - size0;
        auto alloc = allocate_branch_samples(size0, size1, sample_num);
        const int64_t sample0 = alloc.first;
        const int64_t sample1 = alloc.second;

        if (sample1 > 0 && size1 > 0) {
            stack.push_back(NodeState{node.start + size0, size1, sample1, node.depth + 1, (node.path_code << 1) | 1});
        }
        if (sample0 > 0 && size0 > 0) {
            stack.push_back(NodeState{node.start, size0, sample0, node.depth + 1, node.path_code << 1});
        }
    }

    std::stable_sort(
        leaf_nodes.begin(),
        leaf_nodes.end(),
        [](const LeafNode& a, const LeafNode& b) {
            if (a.size != b.size) return a.size < b.size;
            if (a.sample != b.sample) return a.sample < b.sample;
            return a.orig_order < b.orig_order;
        });

    py::dict result;
    if (leaf_nodes.empty()) {
        result["packed_points"] = torch::empty({0, 3}, xyz.options());
        result["packed_indices"] = torch::empty({0}, long_opts);
        result["leaf_offsets"] = torch::empty({0}, long_opts);
        result["leaf_sizes"] = torch::empty({0}, long_opts);
        result["leaf_samples"] = torch::empty({0}, long_opts);
        result["group_offsets"] = torch::empty({0}, long_opts);
        result["group_counts"] = torch::empty({0}, long_opts);
        result["group_leaf_sizes"] = torch::empty({0}, long_opts);
        result["group_leaf_samples"] = torch::empty({0}, long_opts);
        result["leaf_restore_order"] = torch::empty({0}, long_opts);
        return result;
    }

    int64_t total_points = 0;
    for (const auto& leaf : leaf_nodes) {
        total_points += leaf.size;
    }
    auto packed_indices = torch::empty({total_points}, long_opts);
    std::vector<int64_t> leaf_offsets;
    std::vector<int64_t> leaf_sizes;
    std::vector<int64_t> leaf_samples;
    std::vector<int64_t> group_offsets;
    std::vector<int64_t> group_counts;
    std::vector<int64_t> group_leaf_sizes;
    std::vector<int64_t> group_leaf_samples;
    std::vector<int64_t> leaf_restore_order;

    int64_t cursor = 0;
    std::pair<int64_t, int64_t> prev_group{-1, -1};
    int64_t current_group_count = 0;
    for (const auto& leaf : leaf_nodes) {
        const std::pair<int64_t, int64_t> group_key{leaf.size, leaf.sample};
        if (group_key != prev_group) {
            if (prev_group.first != -1) {
                group_counts.push_back(current_group_count);
            }
            group_offsets.push_back(cursor);
            group_leaf_sizes.push_back(leaf.size);
            group_leaf_samples.push_back(leaf.sample);
            current_group_count = 0;
            prev_group = group_key;
        }

        packed_indices.narrow(0, cursor, leaf.size).copy_(perm_cur.narrow(0, leaf.start, leaf.size));
        leaf_offsets.push_back(cursor);
        leaf_sizes.push_back(leaf.size);
        leaf_samples.push_back(leaf.sample);
        leaf_restore_order.push_back(leaf.orig_order);
        cursor += leaf.size;
        current_group_count += 1;
    }
    if (prev_group.first != -1) {
        group_counts.push_back(current_group_count);
    }

    auto packed_points = xyz_c.index_select(0, packed_indices);
    result["packed_points"] = packed_points;
    result["packed_indices"] = packed_indices;
    result["leaf_offsets"] = torch::tensor(leaf_offsets, long_opts);
    result["leaf_sizes"] = torch::tensor(leaf_sizes, long_opts);
    result["leaf_samples"] = torch::tensor(leaf_samples, long_opts);
    result["group_offsets"] = torch::tensor(group_offsets, long_opts);
    result["group_counts"] = torch::tensor(group_counts, long_opts);
    result["group_leaf_sizes"] = torch::tensor(group_leaf_sizes, long_opts);
    result["group_leaf_samples"] = torch::tensor(group_leaf_samples, long_opts);
    result["leaf_restore_order"] = torch::tensor(leaf_restore_order, long_opts);
    return result;
}

py::dict fractal_expand_tasks_levelwise_torch_cuda(
    torch::Tensor xyz,
    torch::Tensor current_index,
    int64_t npoint,
    int64_t fps_th,
    int64_t tree_depth)
{
    if (!xyz.is_cuda()) {
        throw std::invalid_argument("xyz must be a CUDA tensor");
    }
    if (xyz.dim() != 2 || xyz.size(1) != 3) {
        throw std::invalid_argument("xyz must have shape (N, 3)");
    }
    if (current_index.dim() != 1) {
        throw std::invalid_argument("current_index must have shape (N,)");
    }
    if (current_index.size(0) != xyz.size(0)) {
        throw std::invalid_argument("current_index length must match xyz.shape[0]");
    }

    c10::cuda::CUDAGuard device_guard(xyz.device());
    auto perm_cur = current_index.contiguous().to(xyz.device(), torch::kLong).clone();
    auto temp_perm = torch::empty_like(perm_cur);
    auto xyz_c = xyz.contiguous();
    auto long_opts = torch::TensorOptions().dtype(torch::kLong).device(xyz.device());

    std::vector<NodeState> active;
    active.push_back(NodeState{0, xyz.size(0), std::min<int64_t>(npoint, xyz.size(0)), tree_depth, 0});
    std::vector<LeafNode> leaf_nodes;

    while (!active.empty()) {
        const int64_t active_count = static_cast<int64_t>(active.size());
        std::vector<int64_t> h_starts(active.size());
        std::vector<int64_t> h_sizes(active.size());
        std::vector<int64_t> h_samples(active.size());
        std::vector<int64_t> h_depths(active.size());
        for (size_t i = 0; i < active.size(); ++i) {
            h_starts[i] = active[i].start;
            h_sizes[i] = active[i].size;
            h_samples[i] = active[i].sample;
            h_depths[i] = active[i].depth;
        }

        auto starts = torch::tensor(h_starts, long_opts);
        auto sizes = torch::tensor(h_sizes, long_opts);
        auto samples = torch::tensor(h_samples, long_opts);
        auto depths = torch::tensor(h_depths, long_opts);
        auto out_size0 = torch::empty({active_count}, long_opts);
        auto out_sample0 = torch::empty({active_count}, long_opts);
        auto out_sample1 = torch::empty({active_count}, long_opts);
        auto out_is_leaf = torch::empty({active_count}, long_opts);

        fractal_level_analyze_partition_kernel<<<active_count, 256, 0, at::cuda::getDefaultCUDAStream()>>>(
            xyz_c.data_ptr<float>(),
            perm_cur.data_ptr<int64_t>(),
            temp_perm.data_ptr<int64_t>(),
            starts.data_ptr<int64_t>(),
            sizes.data_ptr<int64_t>(),
            samples.data_ptr<int64_t>(),
            depths.data_ptr<int64_t>(),
            active_count,
            fps_th,
            out_size0.data_ptr<int64_t>(),
            out_sample0.data_ptr<int64_t>(),
            out_sample1.data_ptr<int64_t>(),
            out_is_leaf.data_ptr<int64_t>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        std::vector<int64_t> h_size0(active.size());
        std::vector<int64_t> h_sample0(active.size());
        std::vector<int64_t> h_sample1(active.size());
        std::vector<int64_t> h_is_leaf(active.size());
        cudaMemcpy(h_size0.data(), out_size0.data_ptr<int64_t>(), active.size() * sizeof(int64_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_sample0.data(), out_sample0.data_ptr<int64_t>(), active.size() * sizeof(int64_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_sample1.data(), out_sample1.data_ptr<int64_t>(), active.size() * sizeof(int64_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_is_leaf.data(), out_is_leaf.data_ptr<int64_t>(), active.size() * sizeof(int64_t), cudaMemcpyDeviceToHost);

        std::vector<NodeState> next_active;
        next_active.reserve(active.size() * 2);
        for (size_t i = 0; i < active.size(); ++i) {
            const NodeState& node = active[i];
            const int64_t sample_num = std::min<int64_t>(node.sample, node.size);
            if (h_is_leaf[i]) {
                if (sample_num > 0 && node.size > 0) {
                    leaf_nodes.push_back(LeafNode{node.start, node.size, sample_num, 0, node.path_code, node.depth});
                }
                continue;
            }

            const int64_t size0 = h_size0[i];
            const int64_t size1 = node.size - size0;
            const int64_t sample0 = h_sample0[i];
            const int64_t sample1 = h_sample1[i];
            if (sample0 > 0 && size0 > 0) {
                next_active.push_back(NodeState{node.start, size0, sample0, node.depth + 1, node.path_code << 1});
            }
            if (sample1 > 0 && size1 > 0) {
                next_active.push_back(NodeState{node.start + size0, size1, sample1, node.depth + 1, (node.path_code << 1) | 1});
            }
        }
        active = std::move(next_active);
    }

    std::stable_sort(
        leaf_nodes.begin(),
        leaf_nodes.end(),
        [](const LeafNode& a, const LeafNode& b) {
            const int64_t a_key = a.path_code << (16 - std::min<int64_t>(a.depth, 16));
            const int64_t b_key = b.path_code << (16 - std::min<int64_t>(b.depth, 16));
            if (a_key != b_key) return a_key < b_key;
            return a.depth < b.depth;
        });
    for (size_t i = 0; i < leaf_nodes.size(); ++i) {
        leaf_nodes[i].orig_order = static_cast<int64_t>(i);
    }

    std::stable_sort(
        leaf_nodes.begin(),
        leaf_nodes.end(),
        [](const LeafNode& a, const LeafNode& b) {
            if (a.size != b.size) return a.size < b.size;
            if (a.sample != b.sample) return a.sample < b.sample;
            return a.orig_order < b.orig_order;
        });

    py::dict result;
    if (leaf_nodes.empty()) {
        result["packed_points"] = torch::empty({0, 3}, xyz.options());
        result["packed_indices"] = torch::empty({0}, long_opts);
        result["leaf_offsets"] = torch::empty({0}, long_opts);
        result["leaf_sizes"] = torch::empty({0}, long_opts);
        result["leaf_samples"] = torch::empty({0}, long_opts);
        result["group_offsets"] = torch::empty({0}, long_opts);
        result["group_counts"] = torch::empty({0}, long_opts);
        result["group_leaf_sizes"] = torch::empty({0}, long_opts);
        result["group_leaf_samples"] = torch::empty({0}, long_opts);
        result["leaf_restore_order"] = torch::empty({0}, long_opts);
        return result;
    }

    int64_t total_points = 0;
    for (const auto& leaf : leaf_nodes) {
        total_points += leaf.size;
    }
    auto packed_indices = torch::empty({total_points}, long_opts);
    std::vector<int64_t> leaf_offsets;
    std::vector<int64_t> leaf_sizes;
    std::vector<int64_t> leaf_samples;
    std::vector<int64_t> group_offsets;
    std::vector<int64_t> group_counts;
    std::vector<int64_t> group_leaf_sizes;
    std::vector<int64_t> group_leaf_samples;
    std::vector<int64_t> leaf_restore_order;

    int64_t cursor = 0;
    std::pair<int64_t, int64_t> prev_group{-1, -1};
    int64_t current_group_count = 0;
    for (const auto& leaf : leaf_nodes) {
        const std::pair<int64_t, int64_t> group_key{leaf.size, leaf.sample};
        if (group_key != prev_group) {
            if (prev_group.first != -1) {
                group_counts.push_back(current_group_count);
            }
            group_offsets.push_back(cursor);
            group_leaf_sizes.push_back(leaf.size);
            group_leaf_samples.push_back(leaf.sample);
            current_group_count = 0;
            prev_group = group_key;
        }

        packed_indices.narrow(0, cursor, leaf.size).copy_(perm_cur.narrow(0, leaf.start, leaf.size));
        leaf_offsets.push_back(cursor);
        leaf_sizes.push_back(leaf.size);
        leaf_samples.push_back(leaf.sample);
        leaf_restore_order.push_back(leaf.orig_order);
        cursor += leaf.size;
        current_group_count += 1;
    }
    if (prev_group.first != -1) {
        group_counts.push_back(current_group_count);
    }

    auto packed_points = xyz_c.index_select(0, packed_indices);
    result["packed_points"] = packed_points;
    result["packed_indices"] = packed_indices;
    result["leaf_offsets"] = torch::tensor(leaf_offsets, long_opts);
    result["leaf_sizes"] = torch::tensor(leaf_sizes, long_opts);
    result["leaf_samples"] = torch::tensor(leaf_samples, long_opts);
    result["group_offsets"] = torch::tensor(group_offsets, long_opts);
    result["group_counts"] = torch::tensor(group_counts, long_opts);
    result["group_leaf_sizes"] = torch::tensor(group_leaf_sizes, long_opts);
    result["group_leaf_samples"] = torch::tensor(group_leaf_samples, long_opts);
    result["leaf_restore_order"] = torch::tensor(leaf_restore_order, long_opts);
    return result;
}

py::dict fractal_expand_tasks_devicequeue_torch_cuda(
    torch::Tensor xyz,
    torch::Tensor current_index,
    int64_t npoint,
    int64_t fps_th,
    int64_t tree_depth)
{
    if (!xyz.is_cuda()) {
        throw std::invalid_argument("xyz must be a CUDA tensor");
    }
    if (xyz.dim() != 2 || xyz.size(1) != 3) {
        throw std::invalid_argument("xyz must have shape (N, 3)");
    }
    if (current_index.dim() != 1) {
        throw std::invalid_argument("current_index must have shape (N,)");
    }
    if (current_index.size(0) != xyz.size(0)) {
        throw std::invalid_argument("current_index length must match xyz.shape[0]");
    }

    c10::cuda::CUDAGuard device_guard(xyz.device());
    auto perm_cur = current_index.contiguous().to(xyz.device(), torch::kLong).clone();
    auto temp_perm = torch::empty_like(perm_cur);
    auto xyz_c = xyz.contiguous();
    auto long_opts = torch::TensorOptions().dtype(torch::kLong).device(xyz.device());

    const int64_t max_nodes = 1LL << 13;
    auto active_starts = torch::empty({max_nodes}, long_opts);
    auto active_sizes = torch::empty({max_nodes}, long_opts);
    auto active_samples = torch::empty({max_nodes}, long_opts);
    auto active_depths = torch::empty({max_nodes}, long_opts);
    auto active_paths = torch::empty({max_nodes}, long_opts);
    auto next_starts = torch::empty({max_nodes}, long_opts);
    auto next_sizes = torch::empty({max_nodes}, long_opts);
    auto next_samples = torch::empty({max_nodes}, long_opts);
    auto next_depths = torch::empty({max_nodes}, long_opts);
    auto next_paths = torch::empty({max_nodes}, long_opts);

    auto leaf_starts = torch::empty({max_nodes}, long_opts);
    auto leaf_sizes_t = torch::empty({max_nodes}, long_opts);
    auto leaf_samples_t = torch::empty({max_nodes}, long_opts);
    auto leaf_depths = torch::empty({max_nodes}, long_opts);
    auto leaf_paths = torch::empty({max_nodes}, long_opts);
    auto counters = torch::empty({2}, long_opts);

    std::vector<int64_t> h_init_start{0};
    std::vector<int64_t> h_init_size{xyz.size(0)};
    std::vector<int64_t> h_init_sample{std::min<int64_t>(npoint, xyz.size(0))};
    std::vector<int64_t> h_init_depth{tree_depth};
    std::vector<int64_t> h_init_path{0};
    cudaMemcpy(active_starts.data_ptr<int64_t>(), h_init_start.data(), sizeof(int64_t), cudaMemcpyHostToDevice);
    cudaMemcpy(active_sizes.data_ptr<int64_t>(), h_init_size.data(), sizeof(int64_t), cudaMemcpyHostToDevice);
    cudaMemcpy(active_samples.data_ptr<int64_t>(), h_init_sample.data(), sizeof(int64_t), cudaMemcpyHostToDevice);
    cudaMemcpy(active_depths.data_ptr<int64_t>(), h_init_depth.data(), sizeof(int64_t), cudaMemcpyHostToDevice);
    cudaMemcpy(active_paths.data_ptr<int64_t>(), h_init_path.data(), sizeof(int64_t), cudaMemcpyHostToDevice);

    int64_t active_count = 1;
    int64_t leaf_count_h = 0;
    cudaMemset(counters.data_ptr<int64_t>(), 0, 2 * sizeof(int64_t));
    while (active_count > 0) {
        cudaMemset(counters.data_ptr<int64_t>(), 0, sizeof(int64_t));
        fractal_devicequeue_partition_kernel<<<active_count, 256, 0, at::cuda::getDefaultCUDAStream()>>>(
            xyz_c.data_ptr<float>(),
            perm_cur.data_ptr<int64_t>(),
            temp_perm.data_ptr<int64_t>(),
            active_starts.data_ptr<int64_t>(),
            active_sizes.data_ptr<int64_t>(),
            active_samples.data_ptr<int64_t>(),
            active_depths.data_ptr<int64_t>(),
            active_paths.data_ptr<int64_t>(),
            active_count,
            fps_th,
            next_starts.data_ptr<int64_t>(),
            next_sizes.data_ptr<int64_t>(),
            next_samples.data_ptr<int64_t>(),
            next_depths.data_ptr<int64_t>(),
            next_paths.data_ptr<int64_t>(),
            counters.data_ptr<int64_t>(),
            leaf_starts.data_ptr<int64_t>(),
            leaf_sizes_t.data_ptr<int64_t>(),
            leaf_samples_t.data_ptr<int64_t>(),
            leaf_depths.data_ptr<int64_t>(),
            leaf_paths.data_ptr<int64_t>(),
            counters.data_ptr<int64_t>() + 1);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        int64_t h_counts[2] = {0, 0};
        cudaMemcpy(h_counts, counters.data_ptr<int64_t>(), 2 * sizeof(int64_t), cudaMemcpyDeviceToHost);
        active_count = h_counts[0];
        leaf_count_h = h_counts[1];
        if (active_count > max_nodes || leaf_count_h > max_nodes) {
            throw std::runtime_error("Fractal device queue capacity exceeded");
        }
        std::swap(active_starts, next_starts);
        std::swap(active_sizes, next_sizes);
        std::swap(active_samples, next_samples);
        std::swap(active_depths, next_depths);
        std::swap(active_paths, next_paths);
    }

    std::vector<LeafNode> leaf_nodes;
    leaf_nodes.reserve(static_cast<size_t>(leaf_count_h));
    if (leaf_count_h > 0) {
        std::vector<int64_t> h_leaf_starts(static_cast<size_t>(leaf_count_h));
        std::vector<int64_t> h_leaf_sizes(static_cast<size_t>(leaf_count_h));
        std::vector<int64_t> h_leaf_samples(static_cast<size_t>(leaf_count_h));
        std::vector<int64_t> h_leaf_depths(static_cast<size_t>(leaf_count_h));
        std::vector<int64_t> h_leaf_paths(static_cast<size_t>(leaf_count_h));
        cudaMemcpy(h_leaf_starts.data(), leaf_starts.data_ptr<int64_t>(), leaf_count_h * sizeof(int64_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_leaf_sizes.data(), leaf_sizes_t.data_ptr<int64_t>(), leaf_count_h * sizeof(int64_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_leaf_samples.data(), leaf_samples_t.data_ptr<int64_t>(), leaf_count_h * sizeof(int64_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_leaf_depths.data(), leaf_depths.data_ptr<int64_t>(), leaf_count_h * sizeof(int64_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_leaf_paths.data(), leaf_paths.data_ptr<int64_t>(), leaf_count_h * sizeof(int64_t), cudaMemcpyDeviceToHost);
        for (int64_t i = 0; i < leaf_count_h; ++i) {
            leaf_nodes.push_back(LeafNode{
                h_leaf_starts[static_cast<size_t>(i)],
                h_leaf_sizes[static_cast<size_t>(i)],
                h_leaf_samples[static_cast<size_t>(i)],
                0,
                h_leaf_paths[static_cast<size_t>(i)],
                h_leaf_depths[static_cast<size_t>(i)],
            });
        }
    }

    std::stable_sort(
        leaf_nodes.begin(),
        leaf_nodes.end(),
        [](const LeafNode& a, const LeafNode& b) {
            const int64_t a_key = a.path_code << (16 - std::min<int64_t>(a.depth, 16));
            const int64_t b_key = b.path_code << (16 - std::min<int64_t>(b.depth, 16));
            if (a_key != b_key) return a_key < b_key;
            return a.depth < b.depth;
        });
    for (size_t i = 0; i < leaf_nodes.size(); ++i) {
        leaf_nodes[i].orig_order = static_cast<int64_t>(i);
    }

    std::stable_sort(
        leaf_nodes.begin(),
        leaf_nodes.end(),
        [](const LeafNode& a, const LeafNode& b) {
            if (a.size != b.size) return a.size < b.size;
            if (a.sample != b.sample) return a.sample < b.sample;
            return a.orig_order < b.orig_order;
        });

    py::dict result;
    if (leaf_nodes.empty()) {
        result["packed_points"] = torch::empty({0, 3}, xyz.options());
        result["packed_indices"] = torch::empty({0}, long_opts);
        result["leaf_offsets"] = torch::empty({0}, long_opts);
        result["leaf_sizes"] = torch::empty({0}, long_opts);
        result["leaf_samples"] = torch::empty({0}, long_opts);
        result["group_offsets"] = torch::empty({0}, long_opts);
        result["group_counts"] = torch::empty({0}, long_opts);
        result["group_leaf_sizes"] = torch::empty({0}, long_opts);
        result["group_leaf_samples"] = torch::empty({0}, long_opts);
        result["leaf_restore_order"] = torch::empty({0}, long_opts);
        return result;
    }

    int64_t total_points = 0;
    for (const auto& leaf : leaf_nodes) total_points += leaf.size;
    auto packed_indices = torch::empty({total_points}, long_opts);
    std::vector<int64_t> leaf_offsets;
    std::vector<int64_t> leaf_sizes;
    std::vector<int64_t> leaf_samples;
    std::vector<int64_t> group_offsets;
    std::vector<int64_t> group_counts;
    std::vector<int64_t> group_leaf_sizes;
    std::vector<int64_t> group_leaf_samples;
    std::vector<int64_t> leaf_restore_order;

    int64_t cursor = 0;
    std::pair<int64_t, int64_t> prev_group{-1, -1};
    int64_t current_group_count = 0;
    for (const auto& leaf : leaf_nodes) {
        const std::pair<int64_t, int64_t> group_key{leaf.size, leaf.sample};
        if (group_key != prev_group) {
            if (prev_group.first != -1) group_counts.push_back(current_group_count);
            group_offsets.push_back(cursor);
            group_leaf_sizes.push_back(leaf.size);
            group_leaf_samples.push_back(leaf.sample);
            current_group_count = 0;
            prev_group = group_key;
        }
        packed_indices.narrow(0, cursor, leaf.size).copy_(perm_cur.narrow(0, leaf.start, leaf.size));
        leaf_offsets.push_back(cursor);
        leaf_sizes.push_back(leaf.size);
        leaf_samples.push_back(leaf.sample);
        leaf_restore_order.push_back(leaf.orig_order);
        cursor += leaf.size;
        current_group_count += 1;
    }
    if (prev_group.first != -1) group_counts.push_back(current_group_count);

    auto packed_points = xyz_c.index_select(0, packed_indices);
    result["packed_points"] = packed_points;
    result["packed_indices"] = packed_indices;
    result["leaf_offsets"] = torch::tensor(leaf_offsets, long_opts);
    result["leaf_sizes"] = torch::tensor(leaf_sizes, long_opts);
    result["leaf_samples"] = torch::tensor(leaf_samples, long_opts);
    result["group_offsets"] = torch::tensor(group_offsets, long_opts);
    result["group_counts"] = torch::tensor(group_counts, long_opts);
    result["group_leaf_sizes"] = torch::tensor(group_leaf_sizes, long_opts);
    result["group_leaf_samples"] = torch::tensor(group_leaf_samples, long_opts);
    result["leaf_restore_order"] = torch::tensor(leaf_restore_order, long_opts);
    return result;
}

}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "CUDA-native Fractal leaf-task expansion";
    m.def(
        "fractal_expand_tasks_torch",
        &fractal_expand_tasks_torch_cuda,
        py::arg("xyz"),
        py::arg("current_index"),
        py::arg("npoint"),
        py::arg("fps_th"),
        py::arg("tree_depth") = 0,
        "Expand recursive Fractal partition into compact leaf tasks on CUDA");
    m.def(
        "fractal_expand_tasks_levelwise_torch",
        &fractal_expand_tasks_levelwise_torch_cuda,
        py::arg("xyz"),
        py::arg("current_index"),
        py::arg("npoint"),
        py::arg("fps_th"),
        py::arg("tree_depth") = 0,
        "Expand Fractal partition into compact leaf tasks with a level-wise CUDA task queue");
    m.def(
        "fractal_expand_tasks_devicequeue_torch",
        &fractal_expand_tasks_devicequeue_torch_cuda,
        py::arg("xyz"),
        py::arg("current_index"),
        py::arg("npoint"),
        py::arg("fps_th"),
        py::arg("tree_depth") = 0,
        "Expand Fractal partition with device-side next queue and leaf emission");
}
