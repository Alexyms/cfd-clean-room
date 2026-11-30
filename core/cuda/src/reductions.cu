// The device's reduction plans (reductions.hpp).

#include "cfdcore/cuda/reductions.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

#include "cfdcore/lanes.hpp"
#include "run_internal.cuh"

namespace cfdcore::cuda {

namespace {

// NumPy's block for the pairwise sum, and the accumulators of a block
// (reduce.cpp's block_size and unroll).
constexpr std::size_t block_size = 128;
constexpr std::size_t unroll = 8;

// The threads of the one-block kernels.
constexpr unsigned combine_threads = 1024;

// The quiet NaN std::numeric_limits<double>::quiet_NaN() gives on x86-64, which
// reduce::max_norm returns; written by its bits, since the constexpr host
// function cannot be called in device code.
constexpr std::uint64_t quiet_nan_bits = 0x7ff8000000000000ULL;

// The host's plan of the pairwise trees (prompt 98's plan_of, kernels98.cu).
struct host_plan {
    std::vector<std::int64_t> leaf_first;
    std::vector<std::int64_t> leaf_count;
    std::vector<std::int64_t> node_left;
    std::vector<std::int64_t> node_right;
    std::vector<std::int64_t> level_start;
    std::vector<std::int64_t> roots;
};

// reduce.cpp's `pairwise` as a plan of `n` terms from `first`: returns the
// subtree's id, a leaf as -1, -2, ... in the order made, a node as its index.
std::int64_t plan_pairwise(host_plan& p, std::vector<int>& node_height,
                           std::vector<std::pair<std::int64_t, std::int64_t>>& nodes,
                           std::size_t first, std::size_t n) {
    if (n <= block_size) {
        p.leaf_first.push_back(static_cast<std::int64_t>(first));
        p.leaf_count.push_back(static_cast<std::int64_t>(n));
        return -static_cast<std::int64_t>(p.leaf_first.size());
    }
    std::size_t half = n / 2;
    half -= half % unroll;
    const std::int64_t l = plan_pairwise(p, node_height, nodes, first, half);
    const std::int64_t r = plan_pairwise(p, node_height, nodes, first + half, n - half);
    const auto height = [&](std::int64_t id) {
        return id < 0 ? 0 : node_height[static_cast<std::size_t>(id)];
    };
    nodes.emplace_back(l, r);
    node_height.push_back(1 + std::max(height(l), height(r)));
    return static_cast<std::int64_t>(nodes.size()) - 1;
}

// The plan of n terms in blocks of `block`, the last block holding what
// remains; the nodes numbered by height so that a level's children are made.
host_plan plan_of(std::size_t n, std::size_t block) {
    host_plan p;
    std::vector<int> node_height;
    std::vector<std::pair<std::int64_t, std::int64_t>> nodes;
    std::vector<std::int64_t> raw_roots;
    for (std::size_t first = 0; first < n; first += block) {
        raw_roots.push_back(
            plan_pairwise(p, node_height, nodes, first, std::min(block, n - first)));
    }
    const auto leaves = static_cast<std::int64_t>(p.leaf_first.size());
    const int highest =
        node_height.empty() ? 0 : *std::max_element(node_height.begin(), node_height.end());
    std::vector<std::int64_t> id_of(nodes.size());
    p.level_start.push_back(0);
    for (int h = 1; h <= highest; ++h) {
        for (std::size_t k = 0; k < nodes.size(); ++k) {
            if (node_height[k] == h) {
                id_of[k] = static_cast<std::int64_t>(p.node_left.size());
                p.node_left.push_back(0);
                p.node_right.push_back(0);
            }
        }
        p.level_start.push_back(static_cast<std::int64_t>(p.node_left.size()));
    }
    const auto final_id = [&](std::int64_t raw) {
        return raw < 0 ? -raw - 1 : leaves + id_of[static_cast<std::size_t>(raw)];
    };
    for (std::size_t k = 0; k < nodes.size(); ++k) {
        p.node_left[static_cast<std::size_t>(id_of[k])] = final_id(nodes[k].first);
        p.node_right[static_cast<std::size_t>(id_of[k])] = final_id(nodes[k].second);
    }
    for (const std::int64_t raw : raw_roots) {
        p.roots.push_back(final_id(raw));
    }
    return p;
}

bool tree_kind(reduction kind) { return kind != reduction::max_norm; }

// The block the plan cuts the terms into, refusing a block of 0 where one is read.
std::size_t block_of(reduction kind, std::size_t n, std::size_t block) {
    switch (kind) {
        case reduction::pairwise_sum:
            return std::max<std::size_t>(1, n);
        case reduction::max_norm:
            return 0;
        case reduction::blocked_dot:
        case reduction::norm:
            if (block == 0) {
                throw std::invalid_argument("reduction_plan: the block length is at least 1");
            }
            return block;
    }
    return block;
}

// The term of a tree: a value, or one rounded product.
enum class term_kind { value, product, square };

template <term_kind T>
__device__ __forceinline__ double term(const double* a, const double* b, std::int64_t i) {
    if constexpr (T == term_kind::value) {
        return a[i];
    } else if constexpr (T == term_kind::product) {
        return a[i] * b[i];
    } else {
        return a[i] * a[i];
    }
}

// reduce.cpp's `pairwise` on one leaf (at most 128 terms), one leaf per thread.
template <term_kind T>
__global__ void leaves_kernel(const std::int64_t* first, const std::int64_t* count,
                              std::int64_t leaves, const double* a, const double* b,
                              double* values) {
    const std::int64_t leaf = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    if (leaf >= leaves) {
        return;
    }
    const std::int64_t f = first[leaf];
    const std::int64_t n = count[leaf];
    double sum = 0.0;
    if (n < static_cast<std::int64_t>(unroll)) {
        for (std::int64_t i = 0; i < n; ++i) {
            sum += term<T>(a, b, f + i);
        }
    } else {
        double r[unroll];
        for (std::size_t j = 0; j < unroll; ++j) {
            r[j] = term<T>(a, b, f + static_cast<std::int64_t>(j));
        }
        std::int64_t i = unroll;
        for (; i < n - (n % static_cast<std::int64_t>(unroll)); i += unroll) {
            for (std::size_t j = 0; j < unroll; ++j) {
                r[j] += term<T>(a, b, f + i + static_cast<std::int64_t>(j));
            }
        }
        sum = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; ++i) {
            sum += term<T>(a, b, f + i);
        }
    }
    values[leaf] = sum;
}

// The inner nodes level by level in one block, then the blocks' roots added to
// 0.0 in block order by one thread; the square root of the total for a norm.
__global__ void combine_kernel(const std::int64_t* left, const std::int64_t* right,
                               const std::int64_t* level_start, int levels, std::int64_t leaves,
                               const std::int64_t* roots, std::int64_t blocks, bool root,
                               double* values, double* result) {
    for (int h = 0; h < levels; ++h) {
        for (std::int64_t k = level_start[h] + threadIdx.x; k < level_start[h + 1];
             k += blockDim.x) {
            values[leaves + k] = values[left[k]] + values[right[k]];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        double total = 0.0;
        for (std::int64_t k = 0; k < blocks; ++k) {
            total += values[roots[k]];
        }
        *result = root ? sqrt(total) : total;
    }
}

// The maximum's partials: the blocks of the first pass, and its threads.
constexpr unsigned max_blocks = 256;
constexpr unsigned max_threads = 256;

// The larger of two magnitudes, a NaN kept: once either is a NaN the result is
// one, since every comparison with a NaN is false.
__device__ __forceinline__ double larger(double m, double v) {
    return (v > m || v != v) ? v : m;
}

// A block's largest by warp shuffles, then across the block's warps.
__device__ double block_largest(double v) {
    __shared__ double warp_values[32];
    for (int offset = 16; offset > 0; offset /= 2) {
        v = larger(v, __shfl_down_sync(0xffffffffu, v, offset));
    }
    const unsigned lane = threadIdx.x % 32;
    const unsigned warp = threadIdx.x / 32;
    if (lane == 0) {
        warp_values[warp] = v;
    }
    __syncthreads();
    v = threadIdx.x < blockDim.x / 32 ? warp_values[lane] : 0.0;
    if (warp == 0) {
        for (int offset = 16; offset > 0; offset /= 2) {
            v = larger(v, __shfl_down_sync(0xffffffffu, v, offset));
        }
    }
    return v;
}

// The largest magnitude, the first pass: each thread's over its grid stride,
// then each block's into its partial. A maximum is exact in any order, so the
// tree's shape changes no bit.
__global__ void max_partials_kernel(const double* a, std::int64_t n, double* partials) {
    double m = 0.0;
    for (std::int64_t i = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
         i < n; i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        m = larger(m, fabs(a[i]));
    }
    m = block_largest(m);
    if (threadIdx.x == 0) {
        partials[blockIdx.x] = m;
    }
}

// The second pass: the partials' largest by one block; the quiet NaN where any
// value was a NaN, whatever its sign and payload, as reduce::max_norm gives it.
__global__ void max_final_kernel(const double* partials, unsigned count, double* result) {
    double m = 0.0;
    for (unsigned i = threadIdx.x; i < count; i += blockDim.x) {
        m = larger(m, partials[i]);
    }
    m = block_largest(m);
    if (threadIdx.x == 0) {
        *result = m != m ? CFDCORE_BIT_CAST(double, quiet_nan_bits) : m;
    }
}

// The value of an empty sum or product: +0.0, as the host's.
__global__ void zero_kernel(double* result) { *result = 0.0; }

}  // namespace

std::size_t reduction_plan::arena_bytes(reduction kind, std::size_t n, std::size_t block) {
    const std::size_t cut = block_of(kind, n, block);
    if (n == 0) {
        return 0;
    }
    if (!tree_kind(kind)) {
        return device_resources::carve_bytes(max_blocks);
    }
    const host_plan p = plan_of(n, cut);
    const std::size_t leaves = p.leaf_first.size();
    const std::size_t nodes = p.node_left.size();
    return 2 * device_resources::carve_bytes(leaves) + 2 * device_resources::carve_bytes(nodes) +
           device_resources::carve_bytes(p.level_start.size()) +
           device_resources::carve_bytes(p.roots.size()) +
           device_resources::carve_bytes(leaves + nodes);
}

reduction_plan::reduction_plan(device_resources& run, reduction kind, std::size_t n,
                               std::size_t block, status& out)
    : kind_(kind), n_(n), block_(block_of(kind, n, block)) {
    out = {};
    if (n == 0) {
        return;
    }
    if (!tree_kind(kind)) {
        values_ = run.carve(max_blocks);
        return;
    }
    const host_plan p = plan_of(n, block_);
    leaves_ = p.leaf_first.size();
    nodes_ = p.node_left.size();
    blocks_ = p.roots.size();
    levels_ = static_cast<int>(p.level_start.size()) - 1;
    leaf_first_ = run.carve_words(leaves_);
    leaf_count_ = run.carve_words(leaves_);
    node_left_ = run.carve_words(nodes_);
    node_right_ = run.carve_words(nodes_);
    level_start_ = run.carve_words(p.level_start.size());
    roots_ = run.carve_words(blocks_);
    values_ = run.carve(leaves_ + nodes_);
    const std::pair<device_words, const std::vector<std::int64_t>*> copies[] = {
        {leaf_first_, &p.leaf_first}, {leaf_count_, &p.leaf_count},
        {node_left_, &p.node_left},   {node_right_, &p.node_right},
        {level_start_, &p.level_start}, {roots_, &p.roots}};
    for (const auto& [to, from] : copies) {
        out = run.upload_words(to, *from);
        if (!out.ok()) {
            return;
        }
    }
}

status reduction_plan::enqueue(device_resources& run, device_span a, device_span b,
                               device_span out) const {
    if (a.size != n_ || (kind_ == reduction::blocked_dot && b.size != n_)) {
        throw std::invalid_argument("reduction_plan: an array does not hold the plan's terms");
    }
    if (out.size < 1) {
        throw std::invalid_argument("reduction_plan: the result's array holds no double");
    }
    cudaStream_t stream = run.stream();
    if (n_ == 0) {
        zero_kernel<<<1, 1, 0, stream>>>(out.data);
        return detail::launched("zero_kernel");
    }
    if (kind_ == reduction::max_norm) {
        max_partials_kernel<<<max_blocks, max_threads, 0, stream>>>(
            a.data, static_cast<std::int64_t>(n_), values_.data);
        const status s = detail::launched("max_partials_kernel");
        if (!s.ok()) {
            return s;
        }
        max_final_kernel<<<1, max_threads, 0, stream>>>(values_.data, max_blocks, out.data);
        return detail::launched("max_final_kernel");
    }
    const unsigned leaf_blocks = detail::blocks_for(leaves_);
    const auto leaves = static_cast<std::int64_t>(leaves_);
    switch (kind_) {
        case reduction::pairwise_sum:
            leaves_kernel<term_kind::value><<<leaf_blocks, detail::threads, 0, stream>>>(
                leaf_first_.data, leaf_count_.data, leaves, a.data, nullptr, values_.data);
            break;
        case reduction::blocked_dot:
            leaves_kernel<term_kind::product><<<leaf_blocks, detail::threads, 0, stream>>>(
                leaf_first_.data, leaf_count_.data, leaves, a.data, b.data, values_.data);
            break;
        default:
            leaves_kernel<term_kind::square><<<leaf_blocks, detail::threads, 0, stream>>>(
                leaf_first_.data, leaf_count_.data, leaves, a.data, nullptr, values_.data);
            break;
    }
    status s = detail::launched("leaves_kernel");
    if (!s.ok()) {
        return s;
    }
    combine_kernel<<<1, combine_threads, 0, stream>>>(
        node_left_.data, node_right_.data, level_start_.data, levels_, leaves, roots_.data,
        static_cast<std::int64_t>(blocks_), kind_ == reduction::norm, values_.data, out.data);
    return detail::launched("combine_kernel");
}

}  // namespace cfdcore::cuda
