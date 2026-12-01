// A batch of sums of the first kind on the device (prompt 101): several
// NumPy-ordered sums over one array of terms, made by two kernels together,
// each sum the host's reduce::pairwise_sum or reduce::buffered_sum of its
// terms bit for bit. The class step books its budget through three batches a
// step, so that its thirty or so sums cost two launches each batch rather than
// two each sum.
//
// The plan is built on the host (pairwise_plan.hpp) and carved from a run's
// arena when an interval is set up; enqueueing it waits for nothing, so it
// records into a graph. Plain C++ on the host side: no CUDA header.

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "cfdcore/cuda/run.hpp"
#include "pairwise_plan.hpp"

namespace cfdcore::cuda::detail {

struct plan_view;

class sum_batch {
public:
    // The arena bytes a batch of `segments` takes.
    static std::size_t arena_bytes(const std::vector<sum_segment>& segments);

    sum_batch() = default;

    // Builds the plan of `segments` (pairwise_plan.hpp), carves its arrays and
    // a result per sum from `run`'s arena, and copies the plan there. A
    // segment's terms lie at [first, first + count) of the terms array the
    // batch is enqueued on. With `interval` the arrays are carved from the
    // run's interval arena (device_resources::carve_interval) instead.
    status build(device_resources& run, const std::vector<sum_segment>& segments,
                 bool interval = false);

    // Enqueues the batch on `terms` (at least `terms_needed()` long): the
    // leaves, one per thread, then the nodes and each sum's blocks in one
    // block. Each result lands in results().data[s]. Throws
    // std::invalid_argument for a terms array too short.
    status enqueue(device_resources& run, device_span terms) const;

    // The leaves alone, as enqueue makes them: for a caller whose own one-block
    // kernel combines the nodes (pairwise_combine) before it reads the sums.
    status enqueue_leaves(device_resources& run, device_span terms) const;

    // The plan as a kernel reads it.
    plan_view view() const;

    device_span results() const { return results_; }
    std::size_t sums() const { return sums_; }
    std::size_t terms_needed() const { return terms_; }
    std::size_t leaves() const { return leaves_; }
    std::size_t nodes() const { return nodes_; }
    // The kernels an enqueue launches: none for a batch of no sums, one for a
    // batch whose sums are all empty, two otherwise.
    std::size_t launches() const { return sums_ == 0 ? 0 : (leaves_ > 0 ? 2 : 1); }

private:
    std::size_t sums_ = 0;
    std::size_t terms_ = 0;
    std::size_t leaves_ = 0;
    std::size_t nodes_ = 0;
    int levels_ = 0;
    device_words leaf_first_;
    device_words leaf_count_;
    device_words node_left_;
    device_words node_right_;
    device_words level_start_;
    device_words roots_;
    device_words root_start_;
    device_span values_;
    device_span results_;
};

}  // namespace cfdcore::cuda::detail
