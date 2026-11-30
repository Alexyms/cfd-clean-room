// The device's reduction plans (Phase 6 step 7, prompt 100; ADR-018 E, Alex's
// answer 1): prompt 98's fixed-order forms made into components a run carves at
// set-up and enqueues on its stream, inside a CUDA graph or out of one, the
// result left in a device double.
//
// Each plan is the host's `reduce` bit for bit (ADR-017 G), with one exception:
// on an array that holds NaNs of more than one payload, the NaN a sum, a dot
// product or a norm returns may carry another payload than the host's (test
// 100's S6); that it is a NaN, and every other value, are the host's. The
// maximum returns the quiet NaN always, and an array with a single NaN gives the
// host's bits in every plan. No stop or refusal reads a NaN's payload.
//
//   pairwise_sum: NumPy's pairwise sum of a contiguous array, the first kind, a
//                 sum a stop, a refusal or a budget reads: reduce::pairwise_sum,
//                 0.0 added to the pairwise sum of all the terms
//   blocked_dot:  the dot product in fixed blocks, the second kind:
//                 reduce::blocked_dot, each block's products summed in the
//                 pairwise order without the leading 0.0, the blocks' sums added
//                 to 0.0 in block order
//   norm:         std::sqrt(reduce::blocked_dot(a, a, block)), the residual norm
//                 of the pressure correction's form
//   max_norm:     reduce::max_norm, the largest magnitude, the quiet NaN where
//                 any value is a NaN
//
// A plan is built on the host from reduce.cpp's recursion and evaluated on the
// device as prompt 98 evaluated it: the pairwise tree's leaves (at most 128
// terms, eight accumulators, or one below eight terms) one per thread, its
// inner nodes level by level in one block, then the blocks' roots added to 0.0
// in block order by one thread. The maximum, exact in any order, is a tree: a
// running maximum per thread over a grid stride, a NaN kept, each block's by
// warp shuffles into 256 partials, and the partials' by one block. Every term and
// every addition is the host's operation on the host's operands under the
// build's flags (--fmad=false): a plan changes where an addition is made, never
// which operands it adds.

#pragma once

#include <cstddef>
#include <cstdint>

#include "cfdcore/cuda/run.hpp"

namespace cfdcore::cuda {

enum class reduction { pairwise_sum, blocked_dot, norm, max_norm };

class reduction_plan {
public:
    // The arena bytes a plan of `kind` over n terms in blocks of `block` takes
    // (block unused by pairwise_sum, which is one block of the whole array, and
    // by max_norm). Throws std::invalid_argument for a block of 0 with
    // blocked_dot or norm.
    static std::size_t arena_bytes(reduction kind, std::size_t n, std::size_t block = 0);

    // A plan over n terms, its arrays carved from `run`'s arena and copied
    // there. Throws std::invalid_argument for a block of 0 with blocked_dot or
    // norm, or an arena too small (arena_bytes says how much it takes); returns
    // the copy's status in `out`.
    reduction_plan(device_resources& run, reduction kind, std::size_t n, std::size_t block,
                   status& out);

    // Enqueues the reduction of `a` (and `b`, for blocked_dot) on the run's
    // stream: the result is written to out.data[0] on the device, which no
    // other array of the call may overlap. Waits for nothing, so it may be
    // recorded in a graph. Throws std::invalid_argument when `a` (or `b`) does
    // not hold the plan's n terms or `out` holds no double; `b` is ignored by
    // the plans other than blocked_dot.
    status enqueue(device_resources& run, device_span a, device_span b, device_span out) const;

    reduction kind() const { return kind_; }
    std::size_t size() const { return n_; }
    std::size_t block() const { return block_; }
    // The pairwise tree's leaves, inner nodes and blocks.
    std::size_t leaves() const { return leaves_; }
    std::size_t nodes() const { return nodes_; }
    std::size_t blocks() const { return blocks_; }

private:
    reduction kind_;
    std::size_t n_;
    std::size_t block_;
    std::size_t leaves_ = 0;
    std::size_t nodes_ = 0;
    std::size_t blocks_ = 0;
    int levels_ = 0;
    // The plan's arrays on the device: each leaf's first term and count; each
    // inner node's children by id (a leaf's id is its index, a node's the
    // leaves' count plus its index), the nodes ordered by height; where each
    // height starts; each block's root in block order; the values of the
    // leaves and nodes, or the maximum's 256 partials.
    device_words leaf_first_;
    device_words leaf_count_;
    device_words node_left_;
    device_words node_right_;
    device_words level_start_;
    device_words roots_;
    device_span values_;
};

}  // namespace cfdcore::cuda
