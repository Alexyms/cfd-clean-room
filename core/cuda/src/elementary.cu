// The device form of the C library's log, exp and pow over arrays
// (elementary.hpp).

#include "cfdcore/cuda/elementary.hpp"

#include <stdexcept>

#include "elementary.cuh"
#include "run_internal.cuh"

namespace cfdcore::cuda::elementary {

namespace {

template <function F>
__global__ void evaluate_kernel(const double* x, const double* y, double* out, std::size_t n) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i < n) {
        if constexpr (F == function::log) {
            out[i] = log(x[i]);
        } else if constexpr (F == function::exp) {
            out[i] = exp(x[i]);
        } else {
            out[i] = power(x[i], y[i]);
        }
    }
}

}  // namespace

status evaluate(device_resources& run, function f, device_span x, device_span y,
                device_span out) {
    const std::size_t n = out.size;
    if (x.size != n) {
        throw std::invalid_argument("elementary::evaluate: x and out differ in length");
    }
    if (f == function::power ? y.size != n : y.size != 0) {
        throw std::invalid_argument(
            "elementary::evaluate: y is the exponent of power, as long as x, and empty "
            "otherwise");
    }
    if (n == 0) {
        return {};
    }
    const unsigned blocks = detail::blocks_for(n);
    switch (f) {
        case function::log:
            evaluate_kernel<function::log>
                <<<blocks, detail::threads, 0, run.stream()>>>(x.data, nullptr, out.data, n);
            break;
        case function::exp:
            evaluate_kernel<function::exp>
                <<<blocks, detail::threads, 0, run.stream()>>>(x.data, nullptr, out.data, n);
            break;
        case function::power:
            evaluate_kernel<function::power>
                <<<blocks, detail::threads, 0, run.stream()>>>(x.data, y.data, out.data, n);
            break;
    }
    return detail::launched("elementary evaluate_kernel");
}

}  // namespace cfdcore::cuda::elementary
