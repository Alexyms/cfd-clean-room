// The kernels the `cuda` tests launch themselves (test_kernels.cu), declared
// for the host compiler.
//
// index_map: for each cell and direction d, from the run's device_layout<D> on
//            the device: out[(3 d) * n + cell] the cell's position along d,
//            out[(3 d + 1) * n + cell] its high neighbour's index (n where it
//            has none), out[(3 d + 2) * n + cell] its low face normal to d;
//            `out` holds 3 D n words; waits for the kernel
// fault:     a kernel that writes through a null pointer, on the run's stream
// refused:   a launch of more threads per block than any device allows
// spin:      a kernel that holds the run's stream for `nanoseconds` on the device's
//            global timer, without waiting for it
// cuda_library: CUDA's own log, exp or pow (function 0, 1 or 2) over device
//            arrays, out[i] = f(x[i]) or pow(x[i], y[i]); y is read for pow alone

#pragma once

#include "cfdcore/cuda/run.hpp"

namespace cuda_tests {

template <int D>
cfdcore::cuda::status index_map(cfdcore::cuda::device_run<D>& run,
                                cfdcore::cuda::device_words out);
cfdcore::cuda::status fault(cfdcore::cuda::device_resources& run);
cfdcore::cuda::status refused(cfdcore::cuda::device_resources& run);
cfdcore::cuda::status spin(cfdcore::cuda::device_resources& run, std::int64_t nanoseconds);
cfdcore::cuda::status cuda_library(cfdcore::cuda::device_resources& run, int function,
                                   cfdcore::cuda::device_span x, cfdcore::cuda::device_span y,
                                   cfdcore::cuda::device_span out);

}  // namespace cuda_tests
