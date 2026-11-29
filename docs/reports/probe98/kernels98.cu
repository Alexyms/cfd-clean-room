// Prompt 98, item 3: the device side of the parity probe (kernels98.hpp).

#include "kernels98.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cub/device/device_reduce.cuh>
#include <functional>
#include <vector>

#ifndef PROBE98_BUILD
#error "PROBE98_BUILD names the flags this object is built with"
#endif

namespace probe98 {

namespace {

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "cuda: %s: %s\n", what, cudaGetErrorString(status));
        std::exit(2);
    }
}

// A device array of doubles, freed with its owner.
struct device_array {
    double* data = nullptr;
    std::size_t size = 0;
    explicit device_array(std::size_t n) : size(n) {
        check(cudaMalloc(&data, std::max<std::size_t>(1, n) * sizeof(double)), "malloc");
    }
    device_array(std::span<const double> host) : device_array(host.size()) {
        if (!host.empty()) {
            check(cudaMemcpy(data, host.data(), host.size() * sizeof(double),
                             cudaMemcpyHostToDevice),
                  "copy in");
        }
    }
    ~device_array() { cudaFree(data); }
    device_array(const device_array&) = delete;
    device_array& operator=(const device_array&) = delete;
    void copy_to(std::span<double> host) const {
        check(cudaMemcpy(host.data(), data, host.size() * sizeof(double), cudaMemcpyDeviceToHost),
              "copy out");
    }
};

template <typename T>
struct device_vector {
    T* data = nullptr;
    explicit device_vector(const std::vector<T>& host) {
        check(cudaMalloc(&data, std::max<std::size_t>(1, host.size()) * sizeof(T)), "malloc");
        if (!host.empty()) {
            check(cudaMemcpy(data, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice),
                  "copy in");
        }
    }
    ~device_vector() { cudaFree(data); }
    device_vector(const device_vector&) = delete;
    device_vector& operator=(const device_vector&) = delete;
};

unsigned blocks_for(std::size_t n, unsigned threads) {
    return static_cast<unsigned>(std::max<std::size_t>(1, (n + threads - 1) / threads));
}

// NumPy's minimum and maximum as scalar.hpp's np_minimum and np_maximum: the
// first argument where it is the lesser (greater) or a NaN, else the second.
__device__ __forceinline__ double np_minimum(double a, double b) {
    return (a < b || a != a) ? a : b;
}
__device__ __forceinline__ double np_maximum(double a, double b) {
    return (a > b || a != a) ? a : b;
}

// scalar::limited_face_value's expressions, in its order.
__device__ __forceinline__ double limited_face_value(double c_up, double c_c, double c_d,
                                                     double quick) {
    const double d_down = c_d - c_c;
    const bool defined = d_down != 0.0;
    const double r = (c_c - c_up) / d_down;
    const double psi_quick = 2.0 * (quick - c_c) / d_down;
    double low = np_minimum(2.0 * r, (1.0 + 3.0 * r) / 4.0);
    low = np_minimum(low, psi_quick);
    low = np_minimum(low, 2.0);
    const double psi = np_maximum(0.0, low);
    return defined ? c_c + 0.5 * psi * d_down : c_c;
}

__global__ void limited_kernel(const double* c_up, const double* c_c, const double* c_d,
                               const double* quick, double* out, std::size_t n) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i < n) {
        out[i] = limited_face_value(c_up[i], c_c[i], c_d[i], quick[i]);
    }
}

__global__ void elementary_kernel(function f, const double* x, const double* y, double* out,
                                  std::size_t n) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= n) {
        return;
    }
    switch (f) {
        case function::log:
            out[i] = log(x[i]);
            break;
        case function::pow:
            out[i] = pow(x[i], y[i]);
            break;
        case function::exp:
            out[i] = exp(x[i]);
            break;
    }
}

// One term of a reduction: a value, or one rounded product.
__device__ __forceinline__ double term(const double* a, const double* b, std::size_t i) {
    return b == nullptr ? a[i] : a[i] * b[i];
}

// reduce.cpp's `pairwise` on one leaf (at most 128 terms).
__global__ void leaves_kernel(const std::size_t* first, const std::size_t* count, int leaves,
                              const double* a, const double* b, double* values) {
    const int leaf = blockIdx.x * blockDim.x + threadIdx.x;
    if (leaf >= leaves) {
        return;
    }
    const std::size_t f = first[leaf];
    const std::size_t n = count[leaf];
    double sum = 0.0;
    if (n < 8) {
        for (std::size_t i = 0; i < n; ++i) {
            sum += term(a, b, f + i);
        }
    } else {
        double r[8];
        for (int j = 0; j < 8; ++j) {
            r[j] = term(a, b, f + j);
        }
        std::size_t i = 8;
        for (; i < n - (n % 8); i += 8) {
            for (int j = 0; j < 8; ++j) {
                r[j] += term(a, b, f + i + j);
            }
        }
        sum = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; ++i) {
            sum += term(a, b, f + i);
        }
    }
    values[leaf] = sum;
}

// The inner nodes level by level, then the roots in block order by one thread.
__global__ void combine_kernel(const int* left, const int* right, const int* level_start,
                               int levels, int leaves, const int* roots, int blocks,
                               double* values, double* result) {
    for (int h = 0; h < levels; ++h) {
        for (int k = level_start[h] + static_cast<int>(threadIdx.x); k < level_start[h + 1];
             k += blockDim.x) {
            values[leaves + k] = values[left[k]] + values[right[k]];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        double total = 0.0;
        for (int k = 0; k < blocks; ++k) {
            total += values[roots[k]];
        }
        *result = total;
    }
}

// A tree dot product: each thread's products summed grid-stride, then the
// block's by warp shuffles; the partials by one block the same way.
__device__ double block_sum(double v) {
    __shared__ double warp_sums[32];
    for (int offset = 16; offset > 0; offset /= 2) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    if (lane == 0) {
        warp_sums[warp] = v;
    }
    __syncthreads();
    v = threadIdx.x < blockDim.x / 32 ? warp_sums[lane] : 0.0;
    if (warp == 0) {
        for (int offset = 16; offset > 0; offset /= 2) {
            v += __shfl_down_sync(0xffffffffu, v, offset);
        }
    }
    return v;
}

__global__ void tree_dot_partials(const double* a, const double* b, std::size_t n,
                                  double* partials) {
    double v = 0.0;
    for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        v += a[i] * b[i];
    }
    v = block_sum(v);
    if (threadIdx.x == 0) {
        partials[blockIdx.x] = v;
    }
}

__global__ void tree_dot_final(const double* partials, int count, double* result) {
    double v = 0.0;
    for (int i = threadIdx.x; i < count; i += blockDim.x) {
        v += partials[i];
    }
    v = block_sum(v);
    if (threadIdx.x == 0) {
        *result = v;
    }
}

// The median seconds of one call of `work` on `stream`, from repeated
// batches: launched one after another, and (graph true) the batch captured once
// as a CUDA graph whose launch is timed.
double seconds_of(const std::function<void(cudaStream_t)>& work, bool graph) {
    const int batch = 200;
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    cudaGraphExec_t exec = nullptr;
    cudaGraph_t captured = nullptr;
    if (graph) {
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "capture");
        for (int i = 0; i < batch; ++i) {
            work(stream);
        }
        check(cudaStreamEndCapture(stream, &captured), "capture");
        check(cudaGraphInstantiate(&exec, captured, 0), "instantiate");
    }
    const auto one_batch = [&] {
        if (graph) {
            check(cudaGraphLaunch(exec, stream), "graph launch");
        } else {
            for (int i = 0; i < batch; ++i) {
                work(stream);
            }
        }
    };
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start), "event");
    check(cudaEventCreate(&stop), "event");
    for (int i = 0; i < 3; ++i) {
        one_batch();
    }
    std::vector<double> runs;
    for (int r = 0; r < 11; ++r) {
        check(cudaEventRecord(start, stream), "record");
        one_batch();
        check(cudaEventRecord(stop, stream), "record");
        check(cudaEventSynchronize(stop), "synchronise");
        float ms = 0.0f;
        check(cudaEventElapsedTime(&ms, start, stop), "elapsed");
        runs.push_back(ms * 1e-3 / batch);
    }
    check(cudaGetLastError(), "a kernel");
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    if (graph) {
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(captured);
    }
    cudaStreamDestroy(stream);
    std::sort(runs.begin(), runs.end());
    return runs[runs.size() / 2];
}

// A plan resident on the device.
struct device_plan {
    int leaves = 0;
    int levels = 0;
    int blocks = 0;
    device_vector<std::size_t> first;
    device_vector<std::size_t> count;
    device_vector<int> left;
    device_vector<int> right;
    device_vector<int> level_start;
    device_vector<int> roots;
    device_array values;
    device_array result;
    explicit device_plan(const plan& p)
        : leaves(static_cast<int>(p.leaf_first.size())),
          levels(static_cast<int>(p.level_start.size()) - 1),
          blocks(static_cast<int>(p.roots.size())),
          first(p.leaf_first),
          count(p.leaf_count),
          left(p.node_left),
          right(p.node_right),
          level_start(p.level_start),
          roots(p.roots),
          values(p.leaf_first.size() + p.node_left.size()),
          result(1) {}
    void run(const double* a, const double* b, cudaStream_t stream = nullptr) {
        leaves_kernel<<<blocks_for(static_cast<std::size_t>(leaves), 128), 128, 0, stream>>>(
            first.data, count.data, leaves, a, b, values.data);
        combine_kernel<<<1, 1024, 0, stream>>>(left.data, right.data, level_start.data, levels,
                                               leaves, roots.data, blocks, values.data,
                                               result.data);
    }
};

// reduce.cpp's `pairwise` as a plan: returns the subtree's id.
int plan_pairwise(plan& p, std::vector<int>& height, std::vector<int>& node_height,
                  std::vector<std::pair<int, int>>& nodes, std::size_t first, std::size_t n) {
    if (n <= 128) {
        p.leaf_first.push_back(first);
        p.leaf_count.push_back(n);
        height.push_back(0);
        return -static_cast<int>(p.leaf_first.size());  // leaves as -1, -2, ...
    }
    std::size_t half = n / 2;
    half -= half % 8;
    const int l = plan_pairwise(p, height, node_height, nodes, first, half);
    const int r = plan_pairwise(p, height, node_height, nodes, first + half, n - half);
    const auto h = [&](int id) { return id < 0 ? 0 : node_height[id]; };
    nodes.emplace_back(l, r);
    node_height.push_back(1 + std::max(h(l), h(r)));
    return static_cast<int>(nodes.size()) - 1;
}

}  // namespace

const char* build_name() { return PROBE98_BUILD; }

void limited_face_values(std::span<const double> c_up, std::span<const double> c_c,
                         std::span<const double> c_d, std::span<const double> quick,
                         std::span<double> out) {
    const std::size_t n = out.size();
    device_array a(c_up), b(c_c), c(c_d), q(quick), o(n);
    limited_kernel<<<blocks_for(n, 256), 256>>>(a.data, b.data, c.data, q.data, o.data, n);
    check(cudaGetLastError(), "limited_kernel");
    o.copy_to(out);
}

void elementary(function f, std::span<const double> x, std::span<const double> y,
                std::span<double> out) {
    const std::size_t n = out.size();
    device_array dx(x), dy(y.empty() ? x : y), o(n);
    elementary_kernel<<<blocks_for(n, 256), 256>>>(f, dx.data, dy.data, o.data, n);
    check(cudaGetLastError(), "elementary_kernel");
    o.copy_to(out);
}

plan plan_of(std::size_t n, std::size_t block) {
    plan p;
    std::vector<int> height;
    std::vector<int> node_height;
    std::vector<std::pair<int, int>> nodes;
    std::vector<int> raw_roots;
    for (std::size_t first = 0; first < n; first += block) {
        raw_roots.push_back(
            plan_pairwise(p, height, node_height, nodes, first, std::min(block, n - first)));
    }
    // Number the nodes by height: leaves 0 .. L - 1, then the nodes of height 1,
    // 2, ... in the order they were made.
    const int leaves = static_cast<int>(p.leaf_first.size());
    const int highest =
        node_height.empty() ? 0 : *std::max_element(node_height.begin(), node_height.end());
    std::vector<int> id_of(nodes.size());
    p.level_start.push_back(0);
    for (int h = 1; h <= highest; ++h) {
        for (std::size_t k = 0; k < nodes.size(); ++k) {
            if (node_height[k] == h) {
                id_of[k] = static_cast<int>(p.node_left.size());
                p.node_left.push_back(0);
                p.node_right.push_back(0);
            }
        }
        p.level_start.push_back(static_cast<int>(p.node_left.size()));
    }
    const auto final_id = [&](int raw) { return raw < 0 ? -raw - 1 : leaves + id_of[raw]; };
    for (std::size_t k = 0; k < nodes.size(); ++k) {
        p.node_left[id_of[k]] = final_id(nodes[k].first);
        p.node_right[id_of[k]] = final_id(nodes[k].second);
    }
    for (int raw : raw_roots) {
        p.roots.push_back(final_id(raw));
    }
    return p;
}

double fixed_order(const plan& p, std::span<const double> a, std::span<const double> b) {
    if (a.empty()) {
        return 0.0;
    }
    device_array da(a);
    device_array db(b.empty() ? a : b);
    device_plan dp(p);
    dp.run(da.data, b.empty() ? nullptr : db.data);
    check(cudaGetLastError(), "fixed order");
    double result = 0.0;
    check(cudaMemcpy(&result, dp.result.data, sizeof(double), cudaMemcpyDeviceToHost), "result");
    return result;
}

timed time_fixed_order(const plan& p, std::span<const double> a, std::span<const double> b) {
    device_array da(a);
    device_array db(b.empty() ? a : b);
    device_plan dp(p);
    const double* pb = b.empty() ? nullptr : db.data;
    timed t;
    const auto work = [&](cudaStream_t s) { dp.run(da.data, pb, s); };
    t.seconds = seconds_of(work, false);
    t.graph_seconds = seconds_of(work, true);
    check(cudaMemcpy(&t.result, dp.result.data, sizeof(double), cudaMemcpyDeviceToHost), "result");
    return t;
}

timed time_cub_sum(std::span<const double> a) {
    device_array da(a), out(1);
    std::size_t bytes = 0;
    check(cub::DeviceReduce::Sum(nullptr, bytes, da.data, out.data, static_cast<int>(a.size())),
          "cub size");
    void* scratch = nullptr;
    check(cudaMalloc(&scratch, std::max<std::size_t>(1, bytes)), "malloc");
    timed t;
    const auto work = [&](cudaStream_t s) {
        cub::DeviceReduce::Sum(scratch, bytes, da.data, out.data, static_cast<int>(a.size()), s);
    };
    t.seconds = seconds_of(work, false);
    t.graph_seconds = seconds_of(work, true);
    check(cudaMemcpy(&t.result, out.data, sizeof(double), cudaMemcpyDeviceToHost), "result");
    cudaFree(scratch);
    return t;
}

timed time_tree_dot(std::span<const double> a, std::span<const double> b) {
    device_array da(a), db(b), out(1);
    const int blocks = static_cast<int>(std::min<std::size_t>(256, blocks_for(a.size(), 256)));
    device_array partials(static_cast<std::size_t>(blocks));
    timed t;
    const auto work = [&](cudaStream_t s) {
        tree_dot_partials<<<blocks, 256, 0, s>>>(da.data, db.data, a.size(), partials.data);
        tree_dot_final<<<1, 256, 0, s>>>(partials.data, blocks, out.data);
    };
    t.seconds = seconds_of(work, false);
    t.graph_seconds = seconds_of(work, true);
    check(cudaMemcpy(&t.result, out.data, sizeof(double), cudaMemcpyDeviceToHost), "result");
    return t;
}

}  // namespace probe98
