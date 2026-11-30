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

struct resources_state {
    cudaStream_t stream = nullptr;
    char* arena = nullptr;
    std::size_t capacity = 0;
    std::size_t carved = 0;
    std::int64_t* pinned = nullptr;
    std::vector<std::unique_ptr<graph_slot>> graphs;
    resources_state() = default;
    resources_state(const resources_state&) = delete;
    resources_state& operator=(const resources_state&) = delete;
    // Frees the graphs, the pinned buffer, the arena and the stream, in that
    // order, ignoring errors: a destructor reports none, and after a kernel's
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
