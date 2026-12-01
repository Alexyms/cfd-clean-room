// Prompt 101's measure of one graph node's cost on the device (prediction (d)).
//
//   nvcc -O2 -std=c++20 -arch=sm_89 nodes101.cu -o nodes101 && ./nodes101 > nodes.json
//
// Two forms, each on a device held busy for two seconds first (ADR-018 F):
// a graph of N kernel nodes in a chain, each kernel of `blocks` blocks of 256
// threads that do nothing but return, for N from 1 to 128, launched 200 times
// back to back with one wait, its time on the device's clock by CUDA events;
// and a graph whose while node runs a body of one such kernel and one of one
// thread that counts the iterations and ends the loop at M, for M from 1 to
// 512. The slope of the time against N (or M) is a node's (or an iteration's)
// cost; one block and 151 blocks (320x120's cells at 256 a block) both.

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(x)                                                                     \
    do {                                                                             \
        cudaError_t e_ = (x);                                                        \
        if (e_ != cudaSuccess) {                                                     \
            std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_));            \
            std::exit(1);                                                            \
        }                                                                            \
    } while (0)

__global__ void empty_kernel() {}

__global__ void count_kernel(int* state, int limit, cudaGraphConditionalHandle loop) {
    state[0] += 1;
    cudaGraphSetConditional(loop, state[0] < limit ? 1u : 0u);
}

__global__ void reset_kernel(int* state) { state[0] = 0; }

__global__ void spin_kernel(long long cycles) {
    const long long start = clock64();
    while (clock64() - start < cycles) {
    }
}

// The device held busy: spin kernels for `seconds`.
void hold_busy(cudaStream_t s, double seconds) {
    cudaEvent_t a, b;
    CHECK(cudaEventCreate(&a));
    CHECK(cudaEventCreate(&b));
    float elapsed = 0.0f;
    CHECK(cudaEventRecord(a, s));
    while (elapsed < seconds * 1e3) {
        for (int k = 0; k < 20; ++k) {
            spin_kernel<<<64, 256, 0, s>>>(200000);
        }
        CHECK(cudaEventRecord(b, s));
        CHECK(cudaEventSynchronize(b));
        CHECK(cudaEventElapsedTime(&elapsed, a, b));
    }
    CHECK(cudaEventDestroy(a));
    CHECK(cudaEventDestroy(b));
}

// The median of `rounds` timings of `launches` launches of `exec`, seconds per launch.
double timed(cudaGraphExec_t exec, cudaStream_t s, int launches, int rounds) {
    cudaEvent_t a, b;
    CHECK(cudaEventCreate(&a));
    CHECK(cudaEventCreate(&b));
    std::vector<double> times;
    for (int r = 0; r < rounds; ++r) {
        CHECK(cudaEventRecord(a, s));
        for (int k = 0; k < launches; ++k) {
            CHECK(cudaGraphLaunch(exec, s));
        }
        CHECK(cudaEventRecord(b, s));
        CHECK(cudaEventSynchronize(b));
        float ms = 0.0f;
        CHECK(cudaEventElapsedTime(&ms, a, b));
        times.push_back(ms * 1e-3 / launches);
    }
    std::sort(times.begin(), times.end());
    CHECK(cudaEventDestroy(a));
    CHECK(cudaEventDestroy(b));
    return times[times.size() / 2];
}

cudaGraphExec_t chain_graph(cudaStream_t s, int nodes, int blocks) {
    cudaGraph_t g;
    CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    for (int k = 0; k < nodes; ++k) {
        empty_kernel<<<blocks, 256, 0, s>>>();
    }
    CHECK(cudaStreamEndCapture(s, &g));
    cudaGraphExec_t exec;
    CHECK(cudaGraphInstantiate(&exec, g, 0));
    CHECK(cudaGraphDestroy(g));
    return exec;
}

cudaGraphExec_t loop_graph(cudaStream_t s, int* state, int iterations, int blocks) {
    cudaGraph_t g;
    CHECK(cudaGraphCreate(&g, 0));
    cudaGraphConditionalHandle loop;
    CHECK(cudaGraphConditionalHandleCreate(&loop, g, 1, cudaGraphCondAssignDefault));
    cudaGraphNode_t reset;
    cudaKernelNodeParams kp{};
    void* reset_args[] = {&state};
    kp.func = reinterpret_cast<void*>(reset_kernel);
    kp.gridDim = dim3(1);
    kp.blockDim = dim3(1);
    kp.kernelParams = reset_args;
    CHECK(cudaGraphAddKernelNode(&reset, g, nullptr, 0, &kp));
    cudaGraphNodeParams params{};
    params.type = cudaGraphNodeTypeConditional;
    params.conditional.handle = loop;
    params.conditional.type = cudaGraphCondTypeWhile;
    params.conditional.size = 1;
    cudaGraphNode_t node;
    CHECK(cudaGraphAddNode(&node, g, &reset, nullptr, 1, &params));
    cudaGraph_t body = params.conditional.phGraph_out[0];
    CHECK(cudaStreamBeginCaptureToGraph(s, body, nullptr, nullptr, 0,
                                        cudaStreamCaptureModeThreadLocal));
    empty_kernel<<<blocks, 256, 0, s>>>();
    count_kernel<<<1, 1, 0, s>>>(state, iterations, loop);
    cudaGraph_t captured;
    CHECK(cudaStreamEndCapture(s, &captured));
    cudaGraphExec_t exec;
    CHECK(cudaGraphInstantiate(&exec, g, 0));
    CHECK(cudaGraphDestroy(g));
    return exec;
}

int main() {
    cudaStream_t s;
    CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    int* state;
    CHECK(cudaMalloc(&state, sizeof(int)));
    hold_busy(s, 2.0);
    std::printf("{\n \"chain\": [\n");
    const int counts[] = {1, 2, 4, 8, 16, 32, 64, 128};
    const int widths[] = {1, 151};
    bool first = true;
    for (const int blocks : widths) {
        for (const int n : counts) {
            cudaGraphExec_t exec = chain_graph(s, n, blocks);
            hold_busy(s, 0.2);
            const double t = timed(exec, s, 200, 9);
            std::printf("%s  {\"blocks\": %d, \"nodes\": %d, \"seconds\": %.9e}", first ? "" : ",\n",
                        blocks, n, t);
            first = false;
            CHECK(cudaGraphExecDestroy(exec));
        }
    }
    std::printf("\n ],\n \"loop\": [\n");
    first = true;
    const int iterations[] = {1, 8, 32, 128, 512};
    for (const int blocks : widths) {
        for (const int m : iterations) {
            cudaGraphExec_t exec = loop_graph(s, state, m, blocks);
            hold_busy(s, 0.2);
            const double t = timed(exec, s, 50, 9);
            int done = 0;
            CHECK(cudaMemcpy(&done, state, sizeof(int), cudaMemcpyDeviceToHost));
            std::printf("%s  {\"blocks\": %d, \"iterations\": %d, \"done\": %d, \"seconds\": %.9e}",
                        first ? "" : ",\n", blocks, m, done, t);
            first = false;
            CHECK(cudaGraphExecDestroy(exec));
        }
    }
    std::printf("\n ]\n}\n");
    return 0;
}
