// The limited QUICK face value on the device (faces.hpp).

#include "cfdcore/cuda/faces.hpp"

#include <stdexcept>

#include "cfdcore/scalar.hpp"
#include "run_internal.cuh"

namespace cfdcore::cuda {

namespace {

__global__ void limited_kernel(const double* c_up, const double* c_c, const double* c_d,
                               const double* quick, double* out, std::size_t n) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i < n) {
        out[i] = scalar::limited_face_value(c_up[i], c_c[i], c_d[i], quick[i]);
    }
}

}  // namespace

status limited_face_values(device_resources& run, device_span c_up, device_span c_c,
                           device_span c_d, device_span quick, device_span out) {
    const std::size_t n = out.size;
    if (c_up.size != n || c_c.size != n || c_d.size != n || quick.size != n) {
        throw std::invalid_argument("limited_face_values: the arrays differ in length");
    }
    if (n == 0) {
        return {};
    }
    limited_kernel<<<detail::blocks_for(n), detail::threads, 0, run.stream()>>>(
        c_up.data, c_c.data, c_d.data, quick.data, out.data, n);
    return detail::launched("limited_kernel");
}

}  // namespace cfdcore::cuda
