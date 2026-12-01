// The pairwise sum's device side (prompts 100 and 101): one leaf's sum, and a
// plan evaluated by the threads of one block. Shared by the reduction plans
// (reductions.cu) and the class step's sum batches (sums.cu), so that both
// evaluate one expression.

#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "pairwise_plan.hpp"

namespace cfdcore::cuda::detail {

// reduce.cpp's `pairwise` on one leaf of n terms (at most 128): term(f + i)
// for i below n, below eight terms added to 0.0 one by one, otherwise into
// eight accumulators combined as NumPy combines them and the rest added after.
template <typename Term>
__device__ __forceinline__ double pairwise_leaf(const Term& term, std::int64_t f, std::int64_t n) {
    constexpr auto unroll = static_cast<std::int64_t>(pairwise_unroll);
    double sum = 0.0;
    if (n < unroll) {
        for (std::int64_t i = 0; i < n; ++i) {
            sum += term(f + i);
        }
        return sum;
    }
    double r[pairwise_unroll];
    for (std::int64_t j = 0; j < unroll; ++j) {
        r[j] = term(f + j);
    }
    std::int64_t i = unroll;
    for (; i < n - (n % unroll); i += unroll) {
        for (std::int64_t j = 0; j < unroll; ++j) {
            r[j] += term(f + i + j);
        }
    }
    sum = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; ++i) {
        sum += term(f + i);
    }
    return sum;
}

// A plan on the device: its arrays (pairwise_plan.hpp's host_plan, copied),
// the values of its leaves and nodes, and one result per sum. Plain data,
// passed to a kernel by value.
struct plan_view {
    const std::int64_t* leaf_first = nullptr;
    const std::int64_t* leaf_count = nullptr;
    std::int64_t leaves = 0;
    const std::int64_t* node_left = nullptr;
    const std::int64_t* node_right = nullptr;
    const std::int64_t* level_start = nullptr;
    int levels = 0;
    const std::int64_t* roots = nullptr;
    const std::int64_t* root_start = nullptr;
    std::int64_t sums = 0;
    double* values = nullptr;
    double* results = nullptr;
};

// The plan's inner nodes level by level, by the threads of one block, then each
// sum's roots added to 0.0 in block order, one thread per sum. Every thread of
// the block calls it; the leaves' values must be written and visible to the
// block (a __syncthreads after them). Each result is written to results[s];
// the block is synchronised on return.
__device__ __forceinline__ void pairwise_combine(const plan_view& p) {
    for (int h = 0; h < p.levels; ++h) {
        for (std::int64_t k = p.level_start[h] + threadIdx.x; k < p.level_start[h + 1];
             k += blockDim.x) {
            p.values[p.leaves + k] = p.values[p.node_left[k]] + p.values[p.node_right[k]];
        }
        __syncthreads();
    }
    for (std::int64_t s = threadIdx.x; s < p.sums; s += blockDim.x) {
        double total = 0.0;
        for (std::int64_t k = p.root_start[s]; k < p.root_start[s + 1]; ++k) {
            total += p.values[p.roots[k]];
        }
        p.results[s] = total;
    }
    __syncthreads();
}

// A whole plan by the threads of one block: the leaves strided over the
// threads, then pairwise_combine. Every thread of the block calls it.
template <typename Term>
__device__ __forceinline__ void pairwise_in_block(const plan_view& p, const Term& term) {
    for (std::int64_t leaf = threadIdx.x; leaf < p.leaves; leaf += blockDim.x) {
        p.values[leaf] = pairwise_leaf(term, p.leaf_first[leaf], p.leaf_count[leaf]);
    }
    __syncthreads();
    pairwise_combine(p);
}

}  // namespace cfdcore::cuda::detail
