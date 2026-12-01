// The plan of NumPy's pairwise sum, built on the host (prompt 100's plan_of,
// moved here from reductions.cu by prompt 101 so that the sum batches of the
// class step share it). Plain C++: no CUDA header.
//
// A plan evaluates reduce.cpp's `pairwise` recursion on the device without
// recursion: its leaves (at most 128 terms each) one per thread, its inner
// nodes level by level, lowest first, so that a level's children are made
// before it is; and the roots of its blocks added to 0.0 in block order.

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace cfdcore::cuda::detail {

// NumPy's block for the pairwise sum, and the accumulators of a block
// (reduce.cpp's block_size and unroll).
inline constexpr std::size_t pairwise_block = 128;
inline constexpr std::size_t pairwise_unroll = 8;

// One sum of a plan: `count` terms from `first`, cut into blocks of `block`
// terms (the last holding what remains), each block's pairwise sum added to
// 0.0 in block order. A block of `count` is reduce::pairwise_sum; a block of a
// buffer's fill is reduce::buffered_sum. A count of 0 is a sum of 0.0.
struct sum_segment {
    std::size_t first = 0;
    std::size_t count = 0;
    std::size_t block = 0;
};

// The host's plan of one or more sums over one array of terms.
//
// leaf_first, leaf_count: each leaf's first term (an index into the terms) and
//                         its count
// node_left, node_right:  each inner node's children by id: a leaf's id is its
//                         index, a node's the leaves' count plus its index; the
//                         nodes ordered by height
// level_start:            where each height starts among the nodes, one more
//                         entry than the heights
// roots:                  each block's root by id, the sums' blocks in order
// root_start:             where each sum's roots start, one more entry than the
//                         sums
struct host_plan {
    std::vector<std::int64_t> leaf_first;
    std::vector<std::int64_t> leaf_count;
    std::vector<std::int64_t> node_left;
    std::vector<std::int64_t> node_right;
    std::vector<std::int64_t> level_start;
    std::vector<std::int64_t> roots;
    std::vector<std::int64_t> root_start;
};

// reduce.cpp's `pairwise` as a plan of `n` terms from `first`: returns the
// subtree's id, a leaf as -1, -2, ... in the order made, a node as its index.
inline std::int64_t plan_pairwise(host_plan& p, std::vector<int>& node_height,
                                  std::vector<std::pair<std::int64_t, std::int64_t>>& nodes,
                                  std::size_t first, std::size_t n) {
    if (n <= pairwise_block) {
        p.leaf_first.push_back(static_cast<std::int64_t>(first));
        p.leaf_count.push_back(static_cast<std::int64_t>(n));
        return -static_cast<std::int64_t>(p.leaf_first.size());
    }
    std::size_t half = n / 2;
    half -= half % pairwise_unroll;
    const std::int64_t l = plan_pairwise(p, node_height, nodes, first, half);
    const std::int64_t r = plan_pairwise(p, node_height, nodes, first + half, n - half);
    const auto height = [&](std::int64_t id) {
        return id < 0 ? 0 : node_height[static_cast<std::size_t>(id)];
    };
    nodes.emplace_back(l, r);
    node_height.push_back(1 + std::max(height(l), height(r)));
    return static_cast<std::int64_t>(nodes.size()) - 1;
}

// The plan of the sums `segments`, the nodes of all of them numbered by height
// together, so that one pass of levels makes every sum's nodes.
inline host_plan plan_of(const std::vector<sum_segment>& segments) {
    host_plan p;
    std::vector<int> node_height;
    std::vector<std::pair<std::int64_t, std::int64_t>> nodes;
    std::vector<std::int64_t> raw_roots;
    std::vector<std::int64_t> raw_start;
    for (const sum_segment& s : segments) {
        raw_start.push_back(static_cast<std::int64_t>(raw_roots.size()));
        const std::size_t block = std::max<std::size_t>(1, s.block);
        for (std::size_t at = 0; at < s.count; at += block) {
            raw_roots.push_back(plan_pairwise(p, node_height, nodes, s.first + at,
                                              std::min(block, s.count - at)));
        }
    }
    raw_start.push_back(static_cast<std::int64_t>(raw_roots.size()));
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
    p.root_start = std::move(raw_start);
    return p;
}

// The plan of n terms in blocks of `block`: one sum (prompt 100's plan_of).
inline host_plan plan_of(std::size_t n, std::size_t block) {
    return plan_of(std::vector<sum_segment>{{0, n, block}});
}

}  // namespace cfdcore::cuda::detail
