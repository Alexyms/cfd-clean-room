// The CUDA toolchain's module (device.hpp): the device query and the
// elementwise operations the build's flags decide.

#include "cfdcore/cuda/device.hpp"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace cfdcore::cuda {

namespace {

// A CUDA call's error as an exception carrying the runtime's message.
void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string("cuda: ") + what + ": " + cudaGetErrorString(status));
    }
}

// One element of `elementwise`. Each case is written as the host writes it, so
// that the flags alone decide whether the device rounds as the host does.
__global__ void elementwise_kernel(operation op, const double* a, const double* b, const double* c,
                                   double* out, std::size_t n) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= n) {
        return;
    }
    switch (op) {
        case operation::multiply_add:
            out[i] = a[i] * b[i] + c[i];
            break;
        case operation::divide:
            out[i] = a[i] / b[i];
            break;
        case operation::square_root:
            out[i] = sqrt(a[i]);
            break;
        case operation::multiply:
            out[i] = a[i] * b[i];
            break;
        case operation::multiply_add_float: {
            const float x = static_cast<float>(a[i]);
            const float y = static_cast<float>(b[i]);
            const float z = static_cast<float>(c[i]);
            out[i] = static_cast<double>(x * y + z);
            break;
        }
        case operation::divide_float:
            out[i] = static_cast<double>(static_cast<float>(a[i]) / static_cast<float>(b[i]));
            break;
        case operation::square_root_float:
            out[i] = static_cast<double>(sqrtf(static_cast<float>(a[i])));
            break;
        case operation::multiply_float:
            out[i] = static_cast<double>(static_cast<float>(a[i]) * static_cast<float>(b[i]));
            break;
    }
}

}  // namespace

device_info first_device() {
    device_info info;
    int count = 0;
    const cudaError_t found = cudaGetDeviceCount(&count);
    if (found != cudaSuccess) {
        info.reason = std::string("no CUDA device: ") + cudaGetErrorString(found);
        return info;
    }
    if (count == 0) {
        info.reason = "no CUDA device: the runtime found none";
        return info;
    }
    cudaDeviceProp prop{};
    const cudaError_t read = cudaGetDeviceProperties(&prop, 0);
    if (read != cudaSuccess) {
        info.reason = std::string("the device's properties: ") + cudaGetErrorString(read);
        return info;
    }
    info.name = prop.name;
    info.major = prop.major;
    info.minor = prop.minor;
    info.multiprocessors = prop.multiProcessorCount;
    info.l2_bytes = static_cast<std::size_t>(prop.l2CacheSize);
    info.global_bytes = prop.totalGlobalMem;
    info.memory_bus_bits = prop.memoryBusWidth;
    cudaRuntimeGetVersion(&info.runtime);
    cudaDriverGetVersion(&info.driver);
    // The build's code is for sm_89 (CMAKE_CUDA_ARCHITECTURES 89): a device of
    // a lower capability cannot run it.
    if (prop.major * 10 + prop.minor < 89) {
        info.reason = "the device's compute capability is below 8.9, the build's";
        return info;
    }
    info.available = true;
    return info;
}

void elementwise(operation op, std::span<const double> a, std::span<const double> b,
                 std::span<const double> c, std::span<double> out) {
    const std::size_t n = out.size();
    if (a.size() != n || b.size() != n || c.size() != n) {
        throw std::invalid_argument("elementwise: the arrays differ in length");
    }
    if (n == 0) {
        return;
    }
    const std::size_t bytes = n * sizeof(double);
    double* device = nullptr;
    check(cudaMalloc(&device, 4 * bytes), "cudaMalloc");
    try {
        check(cudaMemcpy(device, a.data(), bytes, cudaMemcpyHostToDevice), "copy a");
        check(cudaMemcpy(device + n, b.data(), bytes, cudaMemcpyHostToDevice), "copy b");
        check(cudaMemcpy(device + 2 * n, c.data(), bytes, cudaMemcpyHostToDevice), "copy c");
        const unsigned threads = 256;
        const auto blocks = static_cast<unsigned>((n + threads - 1) / threads);
        elementwise_kernel<<<blocks, threads>>>(op, device, device + n, device + 2 * n,
                                                device + 3 * n, n);
        check(cudaGetLastError(), "the kernel's launch");
        check(cudaMemcpy(out.data(), device + 3 * n, bytes, cudaMemcpyDeviceToHost), "copy out");
    } catch (...) {
        cudaFree(device);
        throw;
    }
    check(cudaFree(device), "cudaFree");
}

}  // namespace cfdcore::cuda
