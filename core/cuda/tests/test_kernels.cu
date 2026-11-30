// The kernels the `cuda` tests launch themselves (device_tests.hpp).

#include <cuda_runtime.h>

#include "../src/run_internal.cuh"
#include "test_kernels.hpp"

namespace cuda_tests {

namespace {

template <int D>
__global__ void index_map_kernel(cfdcore::cuda::device_layout<D> fields, std::int64_t* out) {
    const std::size_t cell = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    const std::size_t n = fields.cell_count;
    if (cell >= n) {
        return;
    }
    for (int d = 0; d < D; ++d) {
        const std::size_t at = fields.position(d, cell);
        const std::size_t high = at + 1 < fields.cells[d] ? cell + fields.cell_stride[d] : n;
        out[(3 * d) * n + cell] = static_cast<std::int64_t>(at);
        out[(3 * d + 1) * n + cell] = static_cast<std::int64_t>(high);
        out[(3 * d + 2) * n + cell] = static_cast<std::int64_t>(fields.low_face(d, cell));
    }
}

__global__ void fault_kernel(double* nowhere) { *nowhere = 1.0; }

__global__ void empty_kernel() {}

// One thread that holds the stream for `nanoseconds` of the device's global
// timer, which ticks at a fixed rate whatever the SM clock does.
__global__ void spin_kernel(unsigned long long nanoseconds) {
    unsigned long long start = 0;
    unsigned long long now = 0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
    do {
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    } while (now - start < nanoseconds);
}

}  // namespace

template <int D>
cfdcore::cuda::status index_map(cfdcore::cuda::device_run<D>& run,
                                cfdcore::cuda::device_words out) {
    const std::size_t n = run.indexing().cell_count;
    index_map_kernel<D><<<cfdcore::cuda::detail::blocks_for(n), cfdcore::cuda::detail::threads,
                          0, run.stream()>>>(run.indexing(), out.data);
    const auto s = cfdcore::cuda::detail::launched("index_map_kernel");
    return s.ok() ? run.synchronize() : s;
}

cfdcore::cuda::status fault(cfdcore::cuda::device_resources& run) {
    fault_kernel<<<1, 1, 0, run.stream()>>>(nullptr);
    return cfdcore::cuda::detail::launched("fault_kernel");
}

cfdcore::cuda::status refused(cfdcore::cuda::device_resources& run) {
    empty_kernel<<<1, 4096, 0, run.stream()>>>();
    return cfdcore::cuda::detail::launched("empty_kernel");
}

cfdcore::cuda::status spin(cfdcore::cuda::device_resources& run, std::int64_t nanoseconds) {
    spin_kernel<<<1, 1, 0, run.stream()>>>(static_cast<unsigned long long>(nanoseconds));
    return cfdcore::cuda::detail::launched("spin_kernel");
}

template cfdcore::cuda::status index_map<1>(cfdcore::cuda::device_run<1>&,
                                            cfdcore::cuda::device_words);
template cfdcore::cuda::status index_map<2>(cfdcore::cuda::device_run<2>&,
                                            cfdcore::cuda::device_words);

}  // namespace cuda_tests
