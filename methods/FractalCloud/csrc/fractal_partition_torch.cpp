#include <torch/extension.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace py = pybind11;

namespace {

std::pair<int64_t, int64_t> allocate_branch_samples(
    int64_t size0,
    int64_t size1,
    int64_t target_sum)
{
    const int64_t total = size0 + size1;
    if (total <= 0 || target_sum <= 0) {
        return {0, 0};
    }

    int64_t alloc0 = static_cast<int64_t>(std::llround(
        static_cast<double>(target_sum) * static_cast<double>(size0) / static_cast<double>(total)));
    int64_t alloc1 = static_cast<int64_t>(std::llround(
        static_cast<double>(target_sum) * static_cast<double>(size1) / static_cast<double>(total)));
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

struct LeafTask {
    std::vector<int64_t> local_rows;
    int64_t sample_num;
    int64_t original_order;
};

struct TaskCollector {
    std::vector<LeafTask> tasks;
    int64_t next_order = 0;
};

void collect_leaf_tasks_raw(
    const float* xyz_ptr,
    const std::vector<int64_t>& rows,
    int64_t npoint,
    int64_t fps_th,
    int64_t tree_depth,
    TaskCollector& out)
{
    const int64_t n_points = static_cast<int64_t>(rows.size());
    if (npoint <= 0 || n_points == 0) {
        return;
    }

    const int64_t sample_num = std::min<int64_t>(npoint, n_points);
    if (n_points <= fps_th || tree_depth > 10) {
        out.tasks.push_back(LeafTask{rows, sample_num, out.next_order++});
        return;
    }

    const int64_t direction = tree_depth % 3;
    float min_val = std::numeric_limits<float>::infinity();
    float max_val = -std::numeric_limits<float>::infinity();
    for (const int64_t row : rows) {
        const float v = xyz_ptr[row * 3 + direction];
        min_val = std::min(min_val, v);
        max_val = std::max(max_val, v);
    }
    const float mid_val = (max_val + min_val) * 0.5f;

    std::vector<int64_t> idx0;
    std::vector<int64_t> idx1;
    idx0.reserve(rows.size());
    idx1.reserve(rows.size());
    for (const int64_t row : rows) {
        const float v = xyz_ptr[row * 3 + direction];
        if (v < mid_val) {
            idx1.push_back(row);
        } else {
            idx0.push_back(row);
        }
    }

    auto [alloc0, alloc1] = allocate_branch_samples(
        static_cast<int64_t>(idx0.size()),
        static_cast<int64_t>(idx1.size()),
        sample_num);

    if (alloc0 > 0 && !idx0.empty()) {
        collect_leaf_tasks_raw(xyz_ptr, idx0, alloc0, fps_th, tree_depth + 1, out);
    }
    if (alloc1 > 0 && !idx1.empty()) {
        collect_leaf_tasks_raw(xyz_ptr, idx1, alloc1, fps_th, tree_depth + 1, out);
    }
}

py::dict fractal_expand_tasks_torch(
    torch::Tensor xyz,
    torch::Tensor current_index,
    int64_t npoint,
    int64_t fps_th,
    int64_t tree_depth)
{
    if (xyz.device().is_cuda()) {
        throw std::invalid_argument("fractal_expand_tasks_torch CPU extension only supports CPU tensors");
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

    xyz = xyz.contiguous();
    if (xyz.scalar_type() != torch::kFloat32) {
        xyz = xyz.to(torch::kFloat32);
    }
    if (current_index.scalar_type() != torch::kLong) {
        current_index = current_index.to(torch::kLong);
    }
    current_index = current_index.contiguous();

    const auto n_rows = xyz.size(0);
    std::vector<int64_t> rows(static_cast<size_t>(n_rows));
    for (int64_t i = 0; i < n_rows; ++i) {
        rows[static_cast<size_t>(i)] = i;
    }

    TaskCollector collector;
    collect_leaf_tasks_raw(
        xyz.data_ptr<float>(),
        rows,
        npoint,
        fps_th,
        tree_depth,
        collector);

    auto long_opts = torch::TensorOptions().dtype(torch::kLong).device(xyz.device());
    py::dict result;
    if (collector.tasks.empty()) {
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

    std::stable_sort(
        collector.tasks.begin(),
        collector.tasks.end(),
        [](const LeafTask& lhs, const LeafTask& rhs) {
            const auto key_l = std::make_pair(
                static_cast<int64_t>(lhs.local_rows.size()),
                lhs.sample_num);
            const auto key_r = std::make_pair(
                static_cast<int64_t>(rhs.local_rows.size()),
                rhs.sample_num);
            if (key_l != key_r) {
                return key_l < key_r;
            }
            return lhs.original_order < rhs.original_order;
        });

    int64_t total_points = 0;
    for (const auto& task : collector.tasks) {
        total_points += static_cast<int64_t>(task.local_rows.size());
    }

    auto packed_points = torch::empty({total_points, 3}, xyz.options());
    auto packed_indices = torch::empty({total_points}, long_opts);
    auto leaf_offsets = torch::empty({static_cast<int64_t>(collector.tasks.size())}, long_opts);
    auto leaf_sizes = torch::empty({static_cast<int64_t>(collector.tasks.size())}, long_opts);
    auto leaf_samples = torch::empty({static_cast<int64_t>(collector.tasks.size())}, long_opts);
    auto leaf_restore_order = torch::empty({static_cast<int64_t>(collector.tasks.size())}, long_opts);

    auto* packed_points_ptr = packed_points.data_ptr<float>();
    auto* packed_indices_ptr = packed_indices.data_ptr<int64_t>();
    auto* leaf_offsets_ptr = leaf_offsets.data_ptr<int64_t>();
    auto* leaf_sizes_ptr = leaf_sizes.data_ptr<int64_t>();
    auto* leaf_samples_ptr = leaf_samples.data_ptr<int64_t>();
    auto* leaf_restore_order_ptr = leaf_restore_order.data_ptr<int64_t>();
    const auto* xyz_ptr = xyz.data_ptr<float>();
    const auto* current_index_ptr = current_index.data_ptr<int64_t>();

    std::vector<int64_t> group_offsets_vec;
    std::vector<int64_t> group_counts_vec;
    std::vector<int64_t> group_leaf_sizes_vec;
    std::vector<int64_t> group_leaf_samples_vec;
    group_offsets_vec.reserve(collector.tasks.size());
    group_counts_vec.reserve(collector.tasks.size());
    group_leaf_sizes_vec.reserve(collector.tasks.size());
    group_leaf_samples_vec.reserve(collector.tasks.size());

    int64_t cursor = 0;
    int64_t prev_size = -1;
    int64_t prev_sample = -1;
    int64_t current_group_count = 0;

    for (int64_t task_idx = 0; task_idx < static_cast<int64_t>(collector.tasks.size()); ++task_idx) {
        const auto& task = collector.tasks[static_cast<size_t>(task_idx)];
        const int64_t leaf_size = static_cast<int64_t>(task.local_rows.size());
        const int64_t sample_num = task.sample_num;
        if (task_idx == 0 || leaf_size != prev_size || sample_num != prev_sample) {
            if (task_idx != 0) {
                group_counts_vec.push_back(current_group_count);
            }
            group_offsets_vec.push_back(cursor);
            group_leaf_sizes_vec.push_back(leaf_size);
            group_leaf_samples_vec.push_back(sample_num);
            current_group_count = 0;
            prev_size = leaf_size;
            prev_sample = sample_num;
        }

        leaf_offsets_ptr[task_idx] = cursor;
        leaf_sizes_ptr[task_idx] = leaf_size;
        leaf_samples_ptr[task_idx] = sample_num;
        leaf_restore_order_ptr[task_idx] = task.original_order;

        for (int64_t i = 0; i < leaf_size; ++i) {
            const int64_t row = task.local_rows[static_cast<size_t>(i)];
            packed_points_ptr[(cursor + i) * 3 + 0] = xyz_ptr[row * 3 + 0];
            packed_points_ptr[(cursor + i) * 3 + 1] = xyz_ptr[row * 3 + 1];
            packed_points_ptr[(cursor + i) * 3 + 2] = xyz_ptr[row * 3 + 2];
            packed_indices_ptr[cursor + i] = current_index_ptr[row];
        }

        cursor += leaf_size;
        current_group_count += 1;
    }
    group_counts_vec.push_back(current_group_count);

    result["packed_points"] = packed_points;
    result["packed_indices"] = packed_indices;
    result["leaf_offsets"] = leaf_offsets;
    result["leaf_sizes"] = leaf_sizes;
    result["leaf_samples"] = leaf_samples;
    result["group_offsets"] = torch::tensor(group_offsets_vec, long_opts);
    result["group_counts"] = torch::tensor(group_counts_vec, long_opts);
    result["group_leaf_sizes"] = torch::tensor(group_leaf_sizes_vec, long_opts);
    result["group_leaf_samples"] = torch::tensor(group_leaf_samples_vec, long_opts);
    result["leaf_restore_order"] = leaf_restore_order;
    return result;
}

}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "Compiled Fractal leaf-task expansion for CPU tensors";
    m.def(
        "fractal_expand_tasks_torch",
        &fractal_expand_tasks_torch,
        py::arg("xyz"),
        py::arg("current_index"),
        py::arg("npoint"),
        py::arg("fps_th"),
        py::arg("tree_depth") = 0,
        "Expand recursive Fractal partition into compact leaf tasks on CPU tensors");
}
