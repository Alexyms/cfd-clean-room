// Prompt 98, item 2: the device measured (docs/reports/phase6_cuda_design.md).
//
//   device98 OUT.json
//
// Each measurement is repeated (REPEATS timed runs after WARMUPS untimed ones)
// and reported as its median, least and greatest. Device work is timed by CUDA
// events; what includes the host (a launch, a synchronisation, a copy) by the
// host's steady clock. The measurements:
//
// - copy: the DRAM copy bandwidth, one array of doubles copied to another, each
//   512 MiB, far beyond the 32 MiB L2; bytes read and written over the time. The
//   runtime's device-to-device cudaMemcpy beside it.
// - l2: the read bandwidth on working sets from 1 MiB to 256 MiB, each read many
//   times over inside one launch through __ldcg (cached in L2, not in L1), so
//   that a set inside the L2 is read from it after the first pass. The array is
//   filled with hashed bits, which no cache or link can compress, and the
//   values are combined by a 32-bit integer multiply by three and an add, in
//   which no repeated pass cancels, the passes' order matters (so the compiler
//   cannot fold them into one), and no floating-point unit limits the rate. A copy within the working set
//   (half read, half written) beside it.
// - flops: fused multiply-adds (the fma function, which --fmad does not change)
//   in double and in single precision, on eight independent chains per thread
//   and on one dependent chain, two operations each, at full occupancy and with
//   one warp per multiprocessor (where a chain's latency shows); and in double a
//   multiply and an add as written, which this build (--fmad=false) keeps apart.
// - launch: an empty kernel launched back to back, and launched and
//   synchronised each time; an empty stream's synchronisation; and 100 empty
//   kernels launched as one CUDA graph, per kernel.
// - transfer: a 320x120 cell field (38,400 doubles) to the device and back,
//   from pageable and from pinned memory; 256 MiB pinned beside it.
//
// Nothing here is the solver's: the kernels are the measurement's own.

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

namespace {

constexpr int WARMUPS = 3;
constexpr int REPEATS = 21;

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "cuda: %s: %s\n", what, cudaGetErrorString(status));
        std::exit(2);
    }
}

struct summary {
    double median = 0.0;
    double least = 0.0;
    double greatest = 0.0;
};

summary summarise(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return {values[values.size() / 2], values.front(), values.back()};
}

// The seconds of `work` on the device, by events, repeated.
summary device_seconds(const std::function<void()>& work) {
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start), "event");
    check(cudaEventCreate(&stop), "event");
    for (int i = 0; i < WARMUPS; ++i) {
        work();
    }
    check(cudaDeviceSynchronize(), "warm-up");
    std::vector<double> seconds;
    for (int i = 0; i < REPEATS; ++i) {
        check(cudaEventRecord(start), "record");
        work();
        check(cudaEventRecord(stop), "record");
        check(cudaEventSynchronize(stop), "synchronise");
        float ms = 0.0f;
        check(cudaEventElapsedTime(&ms, start, stop), "elapsed");
        seconds.push_back(ms * 1e-3);
    }
    check(cudaGetLastError(), "a kernel");
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return summarise(seconds);
}

// The seconds of one call of `work` by the host's clock: each repeat times
// `count` calls in a row and gives their mean, and the repeats are summarised.
summary host_seconds(const std::function<void()>& work, int count) {
    for (int i = 0; i < WARMUPS * count / 10 + 1; ++i) {
        work();
    }
    std::vector<double> seconds;
    for (int r = 0; r < REPEATS; ++r) {
        const auto started = std::chrono::steady_clock::now();
        for (int i = 0; i < count; ++i) {
            work();
        }
        const auto ended = std::chrono::steady_clock::now();
        seconds.push_back(std::chrono::duration<double>(ended - started).count() / count);
    }
    return summarise(seconds);
}

__global__ void copy_kernel(const double* __restrict__ in, double* __restrict__ out,
                            std::size_t n) {
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x; i < n;
         i += stride) {
        out[i] = in[i];
    }
}

// Hashed bits (splitmix64 of the index) in every element.
__global__ void fill_kernel(unsigned long long* out, std::size_t n) {
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x; i < n;
         i += stride) {
        unsigned long long z = i + 0x9E3779B97F4A7C15ull;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        out[i] = z ^ (z >> 31);
    }
}

__global__ void read_kernel(const uint4* __restrict__ in, std::size_t n, int passes,
                            unsigned* __restrict__ sink) {
    const std::size_t first = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    unsigned acc = 0;
    for (int p = 0; p < passes; ++p) {
        for (std::size_t i = first; i < n; i += stride) {
            const uint4 v = __ldcg(in + i);
            acc = acc * 3u + ((v.x ^ v.y) + (v.z ^ v.w));
        }
    }
    sink[first] = acc;
}

__global__ void copy_passes_kernel(const double2* __restrict__ in, double2* __restrict__ out,
                                   std::size_t n, int passes) {
    const std::size_t first = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (int p = 0; p < passes; ++p) {
        for (std::size_t i = first; i < n; i += stride) {
            __stcg(out + i, __ldcg(in + i));
        }
    }
}

template <typename T>
__global__ void independent_fma(T* out, int iterations, T b, T c) {
    const std::size_t t = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    T a0 = static_cast<T>(t % 7) * T(1e-3), a1 = a0 + T(1), a2 = a0 + T(2), a3 = a0 + T(3);
    T a4 = a0 + T(4), a5 = a0 + T(5), a6 = a0 + T(6), a7 = a0 + T(7);
    for (int i = 0; i < iterations; ++i) {
        a0 = fma(a0, b, c);
        a1 = fma(a1, b, c);
        a2 = fma(a2, b, c);
        a3 = fma(a3, b, c);
        a4 = fma(a4, b, c);
        a5 = fma(a5, b, c);
        a6 = fma(a6, b, c);
        a7 = fma(a7, b, c);
    }
    out[t] = ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7));
}

template <typename T>
__global__ void dependent_fma(T* out, int iterations, T b, T c) {
    const std::size_t t = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    T a = static_cast<T>(t % 7) * T(1e-3);
    for (int i = 0; i < 8 * iterations; ++i) {
        a = fma(a, b, c);
    }
    out[t] = a;
}

// A multiply and an add as written: two instructions under --fmad=false.
__global__ void independent_multiply_add(double* out, int iterations, double b, double c) {
    const std::size_t t = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    double a0 = static_cast<double>(t % 7) * 1e-3, a1 = a0 + 1, a2 = a0 + 2, a3 = a0 + 3;
    double a4 = a0 + 4, a5 = a0 + 5, a6 = a0 + 6, a7 = a0 + 7;
    for (int i = 0; i < iterations; ++i) {
        a0 = a0 * b + c;
        a1 = a1 * b + c;
        a2 = a2 * b + c;
        a3 = a3 * b + c;
        a4 = a4 * b + c;
        a5 = a5 * b + c;
        a6 = a6 * b + c;
        a7 = a7 * b + c;
    }
    out[t] = ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7));
}

__global__ void empty_kernel() {}

// The seconds of one empty kernel launched as one of `nodes` in a CUDA graph,
// the graph launched and synchronised, repeated.
summary graph_kernel_seconds(int nodes) {
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    cudaGraph_t graph;
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "capture");
    for (int i = 0; i < nodes; ++i) {
        empty_kernel<<<1, 1, 0, stream>>>();
    }
    check(cudaStreamEndCapture(stream, &graph), "capture");
    cudaGraphExec_t exec;
    check(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
    const summary s = host_seconds(
        [&] {
            cudaGraphLaunch(exec, stream);
            cudaStreamSynchronize(stream);
        },
        50);
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
    return {s.median / nodes, s.least / nodes, s.greatest / nodes};
}

std::string field(const char* name, const summary& s, double scale = 1.0) {
    char buffer[256];
    std::snprintf(buffer, sizeof buffer,
                  "\"%s\": {\"median\": %.6e, \"least\": %.6e, \"greatest\": %.6e}", name,
                  s.median * scale, s.least * scale, s.greatest * scale);
    return buffer;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: device98 OUT.json\n");
        return 1;
    }
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, 0), "properties");
    int runtime = 0, driver = 0, clock_khz = 0, memory_khz = 0;
    cudaRuntimeGetVersion(&runtime);
    cudaDriverGetVersion(&driver);
    cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, 0);
    cudaDeviceGetAttribute(&memory_khz, cudaDevAttrMemoryClockRate, 0);
    const int sms = prop.multiProcessorCount;
    std::vector<std::string> out;
    {
        char buffer[512];
        std::snprintf(buffer, sizeof buffer,
                      "\"device\": {\"name\": \"%s\", \"capability\": \"%d.%d\", "
                      "\"multiprocessors\": %d, \"l2_bytes\": %d, \"global_bytes\": %zu, "
                      "\"memory_bus_bits\": %d, \"clock_khz\": %d, \"memory_clock_khz\": %d, "
                      "\"runtime\": %d, \"driver\": %d, \"repeats\": %d, \"warmups\": %d}",
                      prop.name, prop.major, prop.minor, sms, prop.l2CacheSize,
                      prop.totalGlobalMem, prop.memoryBusWidth, clock_khz, memory_khz, runtime,
                      driver, REPEATS, WARMUPS);
        out.push_back(buffer);
    }

    // The DRAM copy.
    {
        const std::size_t n = (512ull << 20) / sizeof(double);
        double *a = nullptr, *b = nullptr;
        check(cudaMalloc(&a, n * sizeof(double)), "malloc");
        check(cudaMalloc(&b, n * sizeof(double)), "malloc");
        check(cudaMemset(a, 0, n * sizeof(double)), "memset");
        const double bytes = 2.0 * static_cast<double>(n * sizeof(double));
        const summary kernel = device_seconds([&] { copy_kernel<<<sms * 16, 256>>>(a, b, n); });
        const summary runtime_copy = device_seconds(
            [&] { cudaMemcpy(b, a, n * sizeof(double), cudaMemcpyDeviceToDevice); });
        out.push_back("\"copy\": {\"bytes_moved\": " + std::to_string(bytes) + ", " +
                      field("kernel_seconds", kernel) + ", " +
                      field("memcpy_seconds", runtime_copy) + "}");
        cudaFree(a);
        cudaFree(b);
    }

    // The L2 and beyond: read bandwidth by working set.
    {
        const std::size_t largest = 256ull << 20;
        double* a = nullptr;
        double* b = nullptr;
        unsigned* sink = nullptr;
        check(cudaMalloc(&a, largest), "malloc");
        check(cudaMalloc(&b, largest), "malloc");
        fill_kernel<<<sms * 16, 256>>>(reinterpret_cast<unsigned long long*>(a),
                                       largest / sizeof(double));
        check(cudaDeviceSynchronize(), "fill");
        // Exactly the blocks the device holds at once, so that every pass sweeps
        // the whole working set while every thread is resident. A larger grid runs
        // in waves, each wave's blocks making all their passes over their own part
        // of the set, which would measure a set smaller than the one named.
        const int threads = 256;
        int per_sm = 0;
        check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, read_kernel, threads, 0),
              "occupancy");
        int per_sm_copy = 0;
        check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm_copy, copy_passes_kernel,
                                                            threads, 0),
              "occupancy");
        const int blocks = sms * per_sm;
        const int copy_blocks = sms * per_sm_copy;
        check(cudaMalloc(&sink, sizeof(unsigned) * blocks * threads), "malloc");
        std::string rows = "\"l2\": [";
        const std::size_t mib[] = {1, 2, 4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 64, 128, 256};
        bool first = true;
        for (std::size_t m : mib) {
            const std::size_t bytes = m << 20;
            const std::size_t n2 = bytes / sizeof(uint4);
            // About 4 GiB read per launch, at least one pass.
            const int passes = static_cast<int>(std::max<std::size_t>(1, (4ull << 30) / bytes));
            const summary read = device_seconds([&] {
                read_kernel<<<blocks, threads>>>(reinterpret_cast<const uint4*>(a), n2, passes,
                                                 sink);
            });
            // A copy within the set: half of it read, half written.
            const std::size_t half = n2 / 2;
            const summary copied = device_seconds([&] {
                copy_passes_kernel<<<copy_blocks, threads>>>(reinterpret_cast<const double2*>(a),
                                                        reinterpret_cast<double2*>(b), half,
                                                        passes);
            });
            char buffer[512];
            std::snprintf(buffer, sizeof buffer,
                          "%s{\"mib\": %zu, \"passes\": %d, \"bytes_read\": %.6e, %s, "
                          "\"copy_bytes_moved\": %.6e, %s}",
                          first ? "" : ", ", m, passes,
                          static_cast<double>(bytes) * passes, field("read_seconds", read).c_str(),
                          2.0 * static_cast<double>(half * sizeof(double2)) * passes,
                          field("copy_seconds", copied).c_str());
            rows += buffer;
            first = false;
        }
        rows += "], \"l2_grid\": {\"threads\": " + std::to_string(threads) +
                ", \"read_blocks\": " + std::to_string(blocks) +
                ", \"copy_blocks\": " + std::to_string(copy_blocks) + "}";
        out.push_back(rows);
        cudaFree(a);
        cudaFree(b);
        cudaFree(sink);
    }

    // Floating-point throughput.
    {
        const int blocks = sms * 32;
        const int threads = 256;
        const double count = static_cast<double>(blocks) * threads;
        double* d = nullptr;
        float* f = nullptr;
        check(cudaMalloc(&d, sizeof(double) * blocks * threads), "malloc");
        check(cudaMalloc(&f, sizeof(float) * blocks * threads), "malloc");
        const int it64 = 2048;
        const int it32 = 65536;
        const double ops64 = 2.0 * 8.0 * it64 * count;
        const double ops32 = 2.0 * 8.0 * it32 * count;
        const summary fp64 = device_seconds(
            [&] { independent_fma<double><<<blocks, threads>>>(d, it64, 0.999999, 1e-6); });
        const summary fp64_chain = device_seconds(
            [&] { dependent_fma<double><<<blocks, threads>>>(d, it64, 0.999999, 1e-6); });
        const summary fp64_unfused = device_seconds(
            [&] { independent_multiply_add<<<blocks, threads>>>(d, it64, 0.999999, 1e-6); });
        const summary fp32 = device_seconds(
            [&] { independent_fma<float><<<blocks, threads>>>(f, it32, 0.999999f, 1e-6f); });
        const summary fp32_chain = device_seconds(
            [&] { dependent_fma<float><<<blocks, threads>>>(f, it32, 0.999999f, 1e-6f); });
        // One warp per multiprocessor: too few threads to hide a chain's latency.
        const double few = static_cast<double>(sms) * 32;
        const summary fp64_few = device_seconds(
            [&] { independent_fma<double><<<sms, 32>>>(d, it64, 0.999999, 1e-6); });
        const summary fp64_few_chain = device_seconds(
            [&] { dependent_fma<double><<<sms, 32>>>(d, it64, 0.999999, 1e-6); });
        const summary fp32_few = device_seconds(
            [&] { independent_fma<float><<<sms, 32>>>(f, it64, 0.999999f, 1e-6f); });
        const summary fp32_few_chain = device_seconds(
            [&] { dependent_fma<float><<<sms, 32>>>(f, it64, 0.999999f, 1e-6f); });
        char buffer[2048];
        std::snprintf(buffer, sizeof buffer,
                      "\"flops\": {\"threads\": %.0f, \"fp64_operations\": %.6e, "
                      "\"fp32_operations\": %.6e, %s, %s, %s, %s, %s, "
                      "\"few_threads\": %.0f, \"few_operations\": %.6e, %s, %s, %s, %s}",
                      count, ops64, ops32, field("fp64_independent_seconds", fp64).c_str(),
                      field("fp64_dependent_seconds", fp64_chain).c_str(),
                      field("fp64_multiply_add_unfused_seconds", fp64_unfused).c_str(),
                      field("fp32_independent_seconds", fp32).c_str(),
                      field("fp32_dependent_seconds", fp32_chain).c_str(), few,
                      2.0 * 8.0 * it64 * few,
                      field("few_fp64_independent_seconds", fp64_few).c_str(),
                      field("few_fp64_dependent_seconds", fp64_few_chain).c_str(),
                      field("few_fp32_independent_seconds", fp32_few).c_str(),
                      field("few_fp32_dependent_seconds", fp32_few_chain).c_str());
        out.push_back(buffer);
        cudaFree(d);
        cudaFree(f);
    }

    // A launch and a synchronisation.
    {
        const summary back_to_back = host_seconds([] { empty_kernel<<<1, 1>>>(); }, 10000);
        check(cudaDeviceSynchronize(), "synchronise");
        const summary round_trip = host_seconds(
            [] {
                empty_kernel<<<1, 1>>>();
                cudaStreamSynchronize(nullptr);
            },
            2000);
        const summary idle_sync = host_seconds([] { cudaStreamSynchronize(nullptr); }, 10000);
        const summary graph = graph_kernel_seconds(100);
        out.push_back("\"launch\": {" + field("back_to_back_seconds", back_to_back) + ", " +
                      field("launch_and_sync_seconds", round_trip) + ", " +
                      field("idle_stream_sync_seconds", idle_sync) + ", " +
                      field("graph_kernel_seconds", graph) + "}");
    }

    // A 320x120 cell field to the device and back.
    {
        const std::size_t n = 320 * 120;
        const std::size_t bytes = n * sizeof(double);
        std::vector<double> pageable(n, 1.0);
        double* pinned = nullptr;
        double* device = nullptr;
        check(cudaMallocHost(&pinned, bytes), "pinned");
        check(cudaMalloc(&device, bytes), "malloc");
        std::fill(pinned, pinned + n, 1.0);
        const summary h2d_pageable = host_seconds(
            [&] { cudaMemcpy(device, pageable.data(), bytes, cudaMemcpyHostToDevice); }, 500);
        const summary d2h_pageable = host_seconds(
            [&] { cudaMemcpy(pageable.data(), device, bytes, cudaMemcpyDeviceToHost); }, 500);
        const summary h2d_pinned =
            host_seconds([&] { cudaMemcpy(device, pinned, bytes, cudaMemcpyHostToDevice); }, 500);
        const summary d2h_pinned =
            host_seconds([&] { cudaMemcpy(pinned, device, bytes, cudaMemcpyDeviceToHost); }, 500);
        cudaFree(device);
        cudaFreeHost(pinned);

        const std::size_t big = 256ull << 20;
        double* big_pinned = nullptr;
        double* big_device = nullptr;
        check(cudaMallocHost(&big_pinned, big), "pinned");
        check(cudaMalloc(&big_device, big), "malloc");
        std::fill(big_pinned, big_pinned + big / sizeof(double), 1.0);
        const summary big_h2d =
            host_seconds([&] { cudaMemcpy(big_device, big_pinned, big, cudaMemcpyHostToDevice); }, 3);
        const summary big_d2h =
            host_seconds([&] { cudaMemcpy(big_pinned, big_device, big, cudaMemcpyDeviceToHost); }, 3);
        cudaFree(big_device);
        cudaFreeHost(big_pinned);
        out.push_back("\"transfer\": {\"field_bytes\": " + std::to_string(bytes) +
                      ", \"large_bytes\": " + std::to_string(big) + ", " +
                      field("field_h2d_pageable_seconds", h2d_pageable) + ", " +
                      field("field_d2h_pageable_seconds", d2h_pageable) + ", " +
                      field("field_h2d_pinned_seconds", h2d_pinned) + ", " +
                      field("field_d2h_pinned_seconds", d2h_pinned) + ", " +
                      field("large_h2d_pinned_seconds", big_h2d) + ", " +
                      field("large_d2h_pinned_seconds", big_d2h) + "}");
    }

    std::ofstream file(argv[1]);
    file << "{\n";
    for (std::size_t i = 0; i < out.size(); ++i) {
        file << " " << out[i] << (i + 1 < out.size() ? ",\n" : "\n");
    }
    file << "}\n";
    return 0;
}
