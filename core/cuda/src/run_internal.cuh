// The run object's own state (run.hpp), for the device code of core/cuda/
// alone: the CUDA handles that the public header keeps opaque, and the helpers
// every module of the device uses to turn a CUDA error into a status.

#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "cfdcore/cuda/run.hpp"

namespace cfdcore::cuda::detail {

// The status of a CUDA call: ok for cudaSuccess, out_of_memory for
// cudaErrorMemoryAllocation, device_error for any other error, with the
// runtime's number and string and the call's name.
status status_of(cudaError_t error, const char* call);

// The launch just enqueued: cudaGetLastError's status.
inline status launched(const char* kernel) { return status_of(cudaGetLastError(), kernel); }

// A recorded graph and the key it was recorded on: the addresses and lengths of
// the arrays its work reads and writes.
struct graph_slot {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    std::vector<std::uintptr_t> key;
    std::int64_t recordings = 0;
    graph_slot() = default;
    graph_slot(const graph_slot&) = delete;
    graph_slot& operator=(const graph_slot&) = delete;
    ~graph_slot();
    // Frees the graph and its executable form, leaving the slot empty.
    void clear();
};

// The key of a set of arrays: each one's address and length.
std::vector<std::uintptr_t> key_of(std::span<const device_span> arrays);

// Whether the slot holds a graph recorded on `key`: a graph is replayed only on
// the arrays it was recorded with.
bool current(const graph_slot& slot, const std::vector<std::uintptr_t>& key);

// Instantiates `graph`, already built, as the slot's on `key`, freeing any
// earlier one; the slot owns `graph` from the call on, whatever its outcome.
status instantiate(graph_slot& slot, cudaGraph_t graph, std::vector<std::uintptr_t> key);

// Ends the capture running on a stream when the guard's scope is left without
// `release()`, which is how an exception leaves it: the work enqueued while a
// stream is captured may throw (a plan's refusal of its arrays), and a stream
// left capturing refuses every later call with error 900. A capture that its
// owner ends itself is released first. `owns_graph` says whether the graph the
// capture ends with is the capture's own, to destroy (a capture of the stream
// into a new graph), or the caller's, which the capture only adds nodes to.
class capture_guard {
public:
    capture_guard(cudaStream_t stream, bool owns_graph)
        : stream_(stream), owns_graph_(owns_graph) {}
    capture_guard(const capture_guard&) = delete;
    capture_guard& operator=(const capture_guard&) = delete;
    ~capture_guard() {
        if (!released_) {
            cudaGraph_t graph = nullptr;
            cudaStreamEndCapture(stream_, &graph);
            if (owns_graph_ && graph != nullptr) {
                cudaGraphDestroy(graph);
            }
        }
    }
    void release() { released_ = true; }

private:
    cudaStream_t stream_;
    bool owns_graph_;
    bool released_ = false;
};

// Holds a graph being built and destroys it if the scope is left without
// `release()`, so that a graph a throw interrupts is not leaked; `release()`
// hands it to its next owner.
class graph_owner {
public:
    explicit graph_owner(cudaGraph_t graph) : graph_(graph) {}
    graph_owner(const graph_owner&) = delete;
    graph_owner& operator=(const graph_owner&) = delete;
    ~graph_owner() {
        if (graph_ != nullptr) {
            cudaGraphDestroy(graph_);
        }
    }
    cudaGraph_t release() {
        cudaGraph_t graph = graph_;
        graph_ = nullptr;
        return graph;
    }

private:
    cudaGraph_t graph_;
};

struct resources_state {
    cudaStream_t stream = nullptr;
    char* arena = nullptr;
    std::size_t capacity = 0;
    std::size_t carved = 0;
    std::int64_t* pinned = nullptr;
    char* interval_arena = nullptr;
    std::size_t interval_capacity = 0;
    std::size_t interval_carved = 0;
    std::vector<std::unique_ptr<graph_slot>> graphs;
    resources_state() = default;
    resources_state(const resources_state&) = delete;
    resources_state& operator=(const resources_state&) = delete;
    // Frees the graphs, the pinned buffer, the interval's arena, the arena and
    // the stream, in that order, ignoring errors: a destructor reports none, and after a kernel's
    // fault every call returns the fault.
    ~resources_state();
};

// The threads per block of the module's elementwise kernels, and the blocks
// for n elements (at least one).
constexpr unsigned threads = 256;
inline unsigned blocks_for(std::size_t n) {
    const std::size_t b = (n + threads - 1) / threads;
    return static_cast<unsigned>(b == 0 ? 1 : b);
}

}  // namespace cfdcore::cuda::detail
