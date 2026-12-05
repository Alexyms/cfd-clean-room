// Prompt 106, section 1: which way of setting a while node's condition from the device
// compute-sanitizer runs, in a standalone program that uses nothing of the project.
//
//   nvcc -arch=sm_89 -std=c++20 -O2 -o conditional106 conditional106.cu
//   conditional106 MODE ITERATIONS
//
// Every mode runs one graph: a reset kernel, then a while node whose body adds one to
// each of 30,720 doubles (a kernel of 120 blocks of 256 threads) and counts the
// iteration, ITERATIONS times. The modes differ in which kernel sets the condition:
//
//   one_thread   a kernel of one thread after the work, as the march and the planted
//                solve set theirs;
//   block_zero   the work's own kernel, block 0's thread 0 after its share of the
//                work, while the other blocks may still run, as the pressure
//                correction's direction kernel sets its own;
//   last_block   the work's own kernel, thread 0 of the last block to finish, after a
//                fence and a counter, as the class step's fused sweep sets its own;
//   block_zero_first  as block_zero, with block 0's thread 0 setting the condition
//                before its share of the work;
//   big_last     as block_zero, the kernel's arguments one struct of about 1.9 KB
//                (the pressure correction's `view` is of that size) whose last
//                member is the handle, as the direction kernel's is;
//   big_first    as big_last, the handle the struct's first member;
//   big_one_thread  the work kernel, then the one-thread kernel taking the struct
//                with the handle last;
//   upstream_one_thread  as one_thread, with a one-thread kernel before the while
//                node, in the parent graph, setting the condition first (as the
//                march's entry kernel does);
//   upstream_block_zero  as block_zero, with the work's kernel also launched once
//                before the while node, in the parent graph, its block 0 setting
//                the condition first (as the conjugate gradients' first direction
//                kernel does);
//   same_both    the block_zero kernel launched once before the while node, in the
//                parent graph, and again as the body: one kernel function setting
//                the handle from both graphs, as the direction kernel does;
//   same_serial_both  as same_both with a kernel of one thread that does the whole
//                iteration's work itself.
//
// The program prints its mode, the iterations counted and whether the array holds
// what they added; a CUDA error is printed with its code and the program exits 1.

#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>

namespace {

constexpr int blocks = 120;
constexpr int threads = 256;
constexpr int cells = blocks * threads;

bool check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::printf("error %d (%s) in %s\n", static_cast<int>(e), cudaGetErrorString(e), what);
        return false;
    }
    return true;
}

enum class mode {
    one_thread,
    block_zero,
    last_block,
    block_zero_first,
    big_last,
    big_first,
    big_one_thread,
    upstream_one_thread,
    upstream_block_zero,
    same_both,
    same_serial_both
};

// About the size of the pressure correction's `view` (about 1.9 KB).
constexpr int padding = 236;

struct big_last_args {
    double* a;
    long long* words;
    long long limit;
    double pad[padding];
    cudaGraphConditionalHandle h;
};

struct big_first_args {
    cudaGraphConditionalHandle h;
    double* a;
    long long* words;
    long long limit;
    double pad[padding];
};

__global__ void reset_kernel(long long* words) {
    words[0] = 0;
    words[1] = 0;
}

__global__ void work_kernel(double* a) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < cells) {
        a[i] = a[i] + 1.0;
    }
}

__global__ void count_kernel(long long* words, long long limit, cudaGraphConditionalHandle h) {
    words[0] += 1;
    cudaGraphSetConditional(h, words[0] < limit ? 1u : 0u);
}

// The work and the count in one kernel; block 0's thread 0 sets the condition.
template <bool First>
__global__ void block_zero_kernel(double* a, long long* words, long long limit,
                                  cudaGraphConditionalHandle h) {
    const bool setter = blockIdx.x == 0 && threadIdx.x == 0;
    // Block 0 counts and decides before any block of a later launch can read the
    // count: the condition is read only after this launch ends.
    if (First && setter) {
        words[0] += 1;
        cudaGraphSetConditional(h, words[0] < limit ? 1u : 0u);
    }
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < cells) {
        a[i] = a[i] + 1.0;
    }
    if (!First && setter) {
        words[0] += 1;
        cudaGraphSetConditional(h, words[0] < limit ? 1u : 0u);
    }
}

// block_zero_kernel<false> with its arguments in one struct.
template <class Args>
__global__ void big_kernel(Args v) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < cells) {
        v.a[i] = v.a[i] + 1.0;
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        v.words[0] += 1;
        cudaGraphSetConditional(v.h, v.words[0] < v.limit ? 1u : 0u);
    }
}

// Before the while node, in the parent graph: the condition opened by one thread.
__global__ void open_kernel(cudaGraphConditionalHandle h) { cudaGraphSetConditional(h, 1u); }

// The same by block 0's thread 0 of a kernel of many blocks that writes a scratch
// array, as the conjugate gradients' first direction kernel writes p.
__global__ void open_wide_kernel(double* scratch, cudaGraphConditionalHandle h) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < cells) {
        scratch[i] = static_cast<double>(i);
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        cudaGraphSetConditional(h, 1u);
    }
}

// An iteration's work, count and condition by one thread.
__global__ void serial_kernel(double* a, long long* words, long long limit,
                              cudaGraphConditionalHandle h) {
    for (int i = 0; i < cells; ++i) {
        a[i] = a[i] + 1.0;
    }
    words[0] += 1;
    cudaGraphSetConditional(h, words[0] < limit ? 1u : 0u);
}

// count_kernel with its arguments in one struct.
__global__ void big_count_kernel(big_last_args v) {
    v.words[0] += 1;
    cudaGraphSetConditional(v.h, v.words[0] < v.limit ? 1u : 0u);
}

// The work, then the last block to finish counts and sets the condition.
__global__ void last_block_kernel(double* a, long long* words, long long limit,
                                  cudaGraphConditionalHandle h) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < cells) {
        a[i] = a[i] + 1.0;
    }
    __shared__ bool last;
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        const unsigned long long done =
            atomicAdd(reinterpret_cast<unsigned long long*>(&words[1]), 1ull);
        last = done + 1 == static_cast<unsigned long long>(gridDim.x);
    }
    __syncthreads();
    if (last && threadIdx.x == 0) {
        __threadfence();
        words[1] = 0;
        words[0] += 1;
        cudaGraphSetConditional(h, words[0] < limit ? 1u : 0u);
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::printf("usage: conditional106 MODE ITERATIONS (the modes are in its header)\n");
        return 2;
    }
    mode m;
    if (std::strcmp(argv[1], "one_thread") == 0) {
        m = mode::one_thread;
    } else if (std::strcmp(argv[1], "block_zero") == 0) {
        m = mode::block_zero;
    } else if (std::strcmp(argv[1], "last_block") == 0) {
        m = mode::last_block;
    } else if (std::strcmp(argv[1], "block_zero_first") == 0) {
        m = mode::block_zero_first;
    } else if (std::strcmp(argv[1], "big_last") == 0) {
        m = mode::big_last;
    } else if (std::strcmp(argv[1], "big_first") == 0) {
        m = mode::big_first;
    } else if (std::strcmp(argv[1], "big_one_thread") == 0) {
        m = mode::big_one_thread;
    } else if (std::strcmp(argv[1], "upstream_one_thread") == 0) {
        m = mode::upstream_one_thread;
    } else if (std::strcmp(argv[1], "upstream_block_zero") == 0) {
        m = mode::upstream_block_zero;
    } else if (std::strcmp(argv[1], "same_both") == 0) {
        m = mode::same_both;
    } else if (std::strcmp(argv[1], "same_serial_both") == 0) {
        m = mode::same_serial_both;
    } else {
        std::printf("unknown mode %s\n", argv[1]);
        return 2;
    }
    const long long iterations = std::atoll(argv[2]);
    double* a = nullptr;
    long long* words = nullptr;
    cudaStream_t stream = nullptr;
    if (!check(cudaMalloc(&a, cells * sizeof(double)), "cudaMalloc") ||
        !check(cudaMalloc(&words, 2 * sizeof(long long)), "cudaMalloc") ||
        !check(cudaMemset(a, 0, cells * sizeof(double)), "cudaMemset") ||
        !check(cudaStreamCreate(&stream), "cudaStreamCreate")) {
        return 1;
    }
    cudaGraph_t graph = nullptr;
    if (!check(cudaGraphCreate(&graph, 0), "cudaGraphCreate")) {
        return 1;
    }
    cudaGraphConditionalHandle h{};
    if (!check(cudaGraphConditionalHandleCreate(&h, graph, 1, cudaGraphCondAssignDefault),
               "cudaGraphConditionalHandleCreate")) {
        return 1;
    }
    // The parent graph's one node before the while node: the reset kernel, or in
    // the upstream modes the kernel that opens the condition (the words are then
    // reset before the launch).
    const bool upstream = m == mode::upstream_one_thread || m == mode::upstream_block_zero ||
                          m == mode::same_both || m == mode::same_serial_both;
    double* scratch = nullptr;
    if (upstream && (!check(cudaMalloc(&scratch, cells * sizeof(double)), "cudaMalloc") ||
                     !check(cudaMemset(words, 0, 2 * sizeof(long long)), "cudaMemset"))) {
        return 1;
    }
    if (!check(cudaStreamBeginCaptureToGraph(stream, graph, nullptr, nullptr, 0,
                                             cudaStreamCaptureModeThreadLocal),
               "cudaStreamBeginCaptureToGraph")) {
        return 1;
    }
    if (m == mode::upstream_one_thread) {
        open_kernel<<<1, 1, 0, stream>>>(h);
    } else if (m == mode::upstream_block_zero) {
        open_wide_kernel<<<blocks, threads, 0, stream>>>(scratch, h);
    } else if (m == mode::same_both) {
        block_zero_kernel<false><<<blocks, threads, 0, stream>>>(a, words, iterations, h);
    } else if (m == mode::same_serial_both) {
        serial_kernel<<<1, 1, 0, stream>>>(a, words, iterations, h);
    } else {
        reset_kernel<<<1, 1, 0, stream>>>(words);
    }
    cudaGraph_t captured = nullptr;
    if (!check(cudaStreamEndCapture(stream, &captured), "cudaStreamEndCapture")) {
        return 1;
    }
    size_t count = 0;
    cudaGraphGetNodes(graph, nullptr, &count);
    cudaGraphNode_t reset_node = nullptr;
    count = 1;
    cudaGraphGetNodes(graph, &reset_node, &count);
    cudaGraphNodeParams params{};
    params.type = cudaGraphNodeTypeConditional;
    params.conditional.handle = h;
    params.conditional.type = cudaGraphCondTypeWhile;
    params.conditional.size = 1;
    cudaGraphNode_t node = nullptr;
    if (!check(cudaGraphAddNode(&node, graph, &reset_node, nullptr, 1, &params),
               "cudaGraphAddNode")) {
        return 1;
    }
    cudaGraph_t body = params.conditional.phGraph_out[0];
    if (!check(cudaStreamBeginCaptureToGraph(stream, body, nullptr, nullptr, 0,
                                             cudaStreamCaptureModeThreadLocal),
               "cudaStreamBeginCaptureToGraph")) {
        return 1;
    }
    switch (m) {
    case mode::one_thread:
    case mode::upstream_one_thread:
        work_kernel<<<blocks, threads, 0, stream>>>(a);
        count_kernel<<<1, 1, 0, stream>>>(words, iterations, h);
        break;
    case mode::block_zero:
    case mode::upstream_block_zero:
    case mode::same_both:
        block_zero_kernel<false><<<blocks, threads, 0, stream>>>(a, words, iterations, h);
        break;
    case mode::same_serial_both:
        serial_kernel<<<1, 1, 0, stream>>>(a, words, iterations, h);
        break;
    case mode::block_zero_first:
        block_zero_kernel<true><<<blocks, threads, 0, stream>>>(a, words, iterations, h);
        break;
    case mode::last_block:
        last_block_kernel<<<blocks, threads, 0, stream>>>(a, words, iterations, h);
        break;
    case mode::big_last:
    case mode::big_one_thread: {
        big_last_args v{};
        v.a = a;
        v.words = words;
        v.limit = iterations;
        v.h = h;
        if (m == mode::big_last) {
            big_kernel<big_last_args><<<blocks, threads, 0, stream>>>(v);
        } else {
            work_kernel<<<blocks, threads, 0, stream>>>(a);
            big_count_kernel<<<1, 1, 0, stream>>>(v);
        }
        break;
    }
    case mode::big_first: {
        big_first_args v{};
        v.a = a;
        v.words = words;
        v.limit = iterations;
        v.h = h;
        big_kernel<big_first_args><<<blocks, threads, 0, stream>>>(v);
        break;
    }
    }
    if (!check(cudaStreamEndCapture(stream, &captured), "cudaStreamEndCapture")) {
        return 1;
    }
    cudaGraphExec_t exec = nullptr;
    if (!check(cudaGraphInstantiate(&exec, graph, 0), "cudaGraphInstantiate") ||
        !check(cudaGraphLaunch(exec, stream), "cudaGraphLaunch") ||
        !check(cudaStreamSynchronize(stream), "cudaStreamSynchronize")) {
        return 1;
    }
    long long counted[2] = {};
    double first = 0.0;
    double last = 0.0;
    if (!check(cudaMemcpy(counted, words, sizeof counted, cudaMemcpyDeviceToHost), "cudaMemcpy") ||
        !check(cudaMemcpy(&first, a, sizeof first, cudaMemcpyDeviceToHost), "cudaMemcpy") ||
        !check(cudaMemcpy(&last, a + cells - 1, sizeof last, cudaMemcpyDeviceToHost),
               "cudaMemcpy")) {
        return 1;
    }
    const bool right = counted[0] == iterations && first == static_cast<double>(iterations) &&
                       last == static_cast<double>(iterations);
    std::printf("%s iterations %lld array %s\n", argv[1], counted[0], right ? "right" : "WRONG");
    return right ? 0 : 1;
}
