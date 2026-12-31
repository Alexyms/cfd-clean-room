// The probe's device layer: a launch over an index range, a reduction, a device
// array and the date clock. Everything else in the probe is written on these.

#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <string>
#include <vector>

#define PROBE_SHARED __host__ __device__

// The fault a build carries (CMakeLists.txt): 0 none, 1 the advection term times
// 0.9, 2 the viscosity times 0.9, 3 no pressure gradient in direction 1.
#ifndef PROBE125_FAULT
#define PROBE125_FAULT 0
#endif

namespace probe {

inline void check(cudaError_t status, const char* what) {
    if (status == cudaSuccess) return;
    std::fprintf(stderr, "device error %d (%s) in %s\n", int(status), cudaGetErrorString(status),
                 what);
    std::exit(3);
}

inline void wait_for_device() { check(cudaDeviceSynchronize(), "synchronize"); }

// Seconds on the date clock (prompt 125, section 4), and on the monotonic clock,
// which is recorded beside it only to show a stretch in which the date stepped.
inline double seconds(clockid_t clock) {
    timespec now{};
    clock_gettime(clock, &now);
    return double(now.tv_sec) + 1e-9 * double(now.tv_nsec);
}
inline double date_seconds() { return seconds(CLOCK_REALTIME); }
inline double monotonic_seconds() { return seconds(CLOCK_MONOTONIC); }

// Bytes of device memory the program's arrays hold.
inline std::size_t& device_bytes() {
    static std::size_t bytes = 0;
    return bytes;
}

template <class T>
struct array {
    T* data = nullptr;
    int size = 0;

    array() = default;
    array(const array&) = delete;
    array& operator=(const array&) = delete;
    ~array() { release(); }

    void allocate(int count) {
        release();
        size = count;
        check(cudaMalloc(&data, sizeof(T) * std::size_t(count)), "malloc");
        check(cudaMemset(data, 0, sizeof(T) * std::size_t(count)), "memset");
        device_bytes() += sizeof(T) * std::size_t(count);
    }
    void release() {
        if (data == nullptr) return;
        cudaFree(data);
        device_bytes() -= sizeof(T) * std::size_t(size);
        data = nullptr;
    }
    void upload(const std::vector<T>& from) {
        check(cudaMemcpy(data, from.data(), sizeof(T) * from.size(), cudaMemcpyHostToDevice),
              "upload");
    }
    std::vector<T> download() const {
        std::vector<T> to(size);
        check(cudaMemcpy(to.data(), data, sizeof(T) * to.size(), cudaMemcpyDeviceToHost),
              "download");
        return to;
    }
    void swap(array& other) {
        std::swap(data, other.data);
        std::swap(size, other.size);
    }
};

constexpr int block_threads = 256;

template <class F>
__global__ void for_each_kernel(int count, F body) {
    const int index = int(blockIdx.x) * block_threads + int(threadIdx.x);
    if (index < count) body(index);
}

// Runs body(index) for every index below count, one thread each.
template <class F>
void for_each(int count, F body) {
    if (count <= 0) return;
    for_each_kernel<<<(count + block_threads - 1) / block_threads, block_threads>>>(count, body);
    check(cudaGetLastError(), "launch");
}

struct sum_of {
    PROBE_SHARED static double join(double a, double b) { return a + b; }
};
struct largest_of {
    PROBE_SHARED static double join(double a, double b) { return a > b ? a : b; }
};

constexpr int reduction_blocks = 1024;

template <int M, class Join, class F>
__global__ void reduce_kernel(int count, int chunk, double* out, F body) {
    __shared__ double partial[M][block_threads];
    double mine[M] = {};
    const int first = int(blockIdx.x) * chunk + int(threadIdx.x);
    const int last = min(count, (int(blockIdx.x) + 1) * chunk);
    for (int index = first; index < last; index += block_threads) {
        double term[M] = {};
        body(index, term);
        for (int m = 0; m < M; ++m) mine[m] = Join::join(mine[m], term[m]);
    }
    for (int m = 0; m < M; ++m) partial[m][threadIdx.x] = mine[m];
    for (int width = block_threads / 2; width > 0; width /= 2) {
        __syncthreads();
        if (int(threadIdx.x) < width) {
            for (int m = 0; m < M; ++m) {
                partial[m][threadIdx.x] =
                    Join::join(partial[m][threadIdx.x], partial[m][threadIdx.x + width]);
            }
        }
    }
    if (threadIdx.x == 0) {
        for (int m = 0; m < M; ++m) out[blockIdx.x * M + m] = partial[m][0];
    }
}

template <int M>
struct totals {
    double value[M];
};

// Joins the M terms that body(index, terms) writes, over every index below count,
// in double precision whatever the fields' precision is. The body may also write
// fields. Each block joins one contiguous part into pinned host memory and the
// host joins the parts, in the same order every time. The terms of a maximum are
// at least zero. Waits for the device.
template <int M, class Join, class F>
totals<M> reduce(int count, F body) {
    static double* parts = [] {
        double* pinned = nullptr;
        check(cudaHostAlloc(&pinned, sizeof(double) * 8 * reduction_blocks, cudaHostAllocMapped),
              "pinned memory");
        return pinned;
    }();
    static_assert(M <= 8);
    const int threads = (count + block_threads - 1) / block_threads;
    const int chunk = std::max(1, (threads + reduction_blocks - 1) / reduction_blocks) *
                      block_threads;
    const int blocks = (count + chunk - 1) / chunk;
    reduce_kernel<M, Join><<<blocks, block_threads>>>(count, chunk, parts, body);
    check(cudaGetLastError(), "reduction");
    wait_for_device();
    totals<M> result{};
    for (int b = 0; b < blocks; ++b) {
        for (int m = 0; m < M; ++m) {
            result.value[m] = Join::join(result.value[m], parts[b * M + m]);
        }
    }
    return result;
}

}  // namespace probe
