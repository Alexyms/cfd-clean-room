// A batch of sums of the first kind on the device (sums.hpp).

#include "sums.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

#include "pairwise.cuh"
#include "run_internal.cuh"

namespace cfdcore::cuda::detail {

namespace {

// The threads of the batch's one-block kernel.
constexpr unsigned combine_threads = 1024;

// Each leaf's sum, one leaf per thread.
__global__ void batch_leaves_kernel(plan_view p, const double* terms) {
    const std::int64_t leaf = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    if (leaf >= p.leaves) {
        return;
    }
    const auto at = [&](std::int64_t i) { return terms[i]; };
    p.values[leaf] = pairwise_leaf(at, p.leaf_first[leaf], p.leaf_count[leaf]);
}

// The nodes level by level and each sum's blocks, in one block.
__global__ void batch_combine_kernel(plan_view p) { pairwise_combine(p); }

std::size_t words_bytes(std::size_t n) { return device_resources::carve_bytes(n); }

}  // namespace

std::size_t sum_batch::arena_bytes(const std::vector<sum_segment>& segments) {
    if (segments.empty()) {
        return 0;
    }
    const host_plan p = plan_of(segments);
    const std::size_t leaves = p.leaf_first.size();
    const std::size_t nodes = p.node_left.size();
    return 2 * words_bytes(leaves) + 2 * words_bytes(nodes) + words_bytes(p.level_start.size()) +
           words_bytes(p.roots.size()) + words_bytes(p.root_start.size()) +
           words_bytes(leaves + nodes) + words_bytes(segments.size());
}

status sum_batch::build(device_resources& run, const std::vector<sum_segment>& segments,
                        bool interval) {
    *this = sum_batch();
    if (segments.empty()) {
        return {};
    }
    const host_plan p = plan_of(segments);
    sums_ = segments.size();
    for (const sum_segment& s : segments) {
        terms_ = std::max(terms_, s.first + s.count);
    }
    leaves_ = p.leaf_first.size();
    nodes_ = p.node_left.size();
    levels_ = static_cast<int>(p.level_start.size()) - 1;
    const auto words = [&](std::size_t n) {
        return interval ? run.carve_interval_words(n) : run.carve_words(n);
    };
    const auto doubles = [&](std::size_t n) {
        return interval ? run.carve_interval(n) : run.carve(n);
    };
    leaf_first_ = words(leaves_);
    leaf_count_ = words(leaves_);
    node_left_ = words(nodes_);
    node_right_ = words(nodes_);
    level_start_ = words(p.level_start.size());
    roots_ = words(p.roots.size());
    root_start_ = words(p.root_start.size());
    values_ = doubles(leaves_ + nodes_);
    results_ = doubles(sums_);
    const std::pair<device_words, const std::vector<std::int64_t>*> copies[] = {
        {leaf_first_, &p.leaf_first},   {leaf_count_, &p.leaf_count},
        {node_left_, &p.node_left},     {node_right_, &p.node_right},
        {level_start_, &p.level_start}, {roots_, &p.roots},
        {root_start_, &p.root_start}};
    for (const auto& [to, from] : copies) {
        const status s = run.upload_words(to, *from);
        if (!s.ok()) {
            return s;
        }
    }
    return {};
}

plan_view sum_batch::view() const {
    plan_view v;
    v.leaf_first = leaf_first_.data;
    v.leaf_count = leaf_count_.data;
    v.leaves = static_cast<std::int64_t>(leaves_);
    v.node_left = node_left_.data;
    v.node_right = node_right_.data;
    v.level_start = level_start_.data;
    v.levels = levels_;
    v.roots = roots_.data;
    v.root_start = root_start_.data;
    v.sums = static_cast<std::int64_t>(sums_);
    v.values = values_.data;
    v.results = results_.data;
    return v;
}

status sum_batch::enqueue(device_resources& run, device_span terms) const {
    if (sums_ == 0) {
        return {};
    }
    if (terms.size < terms_) {
        throw std::invalid_argument("sum_batch: the terms array is shorter than the batch reads");
    }
    cudaStream_t stream = run.stream();
    const plan_view v = view();
    // A batch whose sums are all empty has no leaf: its results are 0.0.
    if (leaves_ > 0) {
        batch_leaves_kernel<<<blocks_for(leaves_), threads, 0, stream>>>(v, terms.data);
        const status s = launched("batch_leaves_kernel");
        if (!s.ok()) {
            return s;
        }
    }
    batch_combine_kernel<<<1, combine_threads, 0, stream>>>(v);
    return launched("batch_combine_kernel");
}

status sum_batch::enqueue_leaves(device_resources& run, device_span terms) const {
    if (leaves_ == 0) {
        return {};
    }
    if (terms.size < terms_) {
        throw std::invalid_argument("sum_batch: the terms array is shorter than the batch reads");
    }
    batch_leaves_kernel<<<blocks_for(leaves_), threads, 0, run.stream()>>>(view(), terms.data);
    return launched("batch_leaves_kernel");
}

}  // namespace cfdcore::cuda::detail
