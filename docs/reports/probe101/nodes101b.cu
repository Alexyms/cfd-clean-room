// Prompt 101b's measure of a conditional node's cost on the device (review 101's S1).
//
//   nvcc -O2 -std=c++20 -arch=sm_89 nodes101b.cu -o nodes101b && ./nodes101b > cond.json
//
// Prompt 101's nodes101.cu measured a kernel node in a chain (about 0.4 us) and a
// while node's iteration (about 3.6 us), and a graph with one while node 100 us
// dearer than a chain of kernels. This program tells a node's cost per
// instance from its cost per launch: graphs of N instances in a series, N from
// 1 to 32, each instance on its own handle; the slope of the time on N is the
// cost of an instance and the intercept the cost of the launch.
//
//   chain          N kernel nodes that return at once
//   flag_return    N kernels that read a device flag and return at once (flag 0)
//   flag_work      the same with the flag set: each does an add and a store
//   if_taken       N times: a kernel that sets a handle, an if node whose body is
//                  one kernel (the body runs)
//   if_skipped     the same with the handle set to 0 (the body does not run)
//   while_once     N times: a kernel that sets a handle, a while node whose body
//                  is one kernel that sets the handle to 0 (one iteration)
//   while_skipped  the same with the handle set to 0 (no iteration)
//   nested         one graph of the step graph's shape: an if node in the root,
//                  another in its body, a while node in that body's body, 18
//                  kernel nodes outside the loop and one in it, each kernel
//                  empty but those that set a handle; and a chain of the same
//                  19 kernels
//
// The conditional shapes and the nested graph are made twice: with handles made
// as the step graph makes them (no default assigned at a launch), and, as
// `*_assign`, with the flag that assigns a default at each launch, which
// prompt 101's nodes101.cu and the planted solve used.
//
// Each graph is launched 200 times back to back with one wait, its time on the
// device's clock by CUDA events, the median of nine rounds, after the device was
// held busy for two seconds and again for 0.2 s before each graph (ADR-018 F).

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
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

// Sets a handle to a value: the kernel that precedes a conditional node, as the
// step's kernels set theirs.
__global__ void set_kernel(cudaGraphConditionalHandle handle, unsigned value) {
    cudaGraphSetConditional(handle, value);
}

// Ends a while node's loop after one iteration.
__global__ void once_kernel(cudaGraphConditionalHandle handle) {
    cudaGraphSetConditional(handle, 0u);
}

// A while node's counter: counts the iterations and ends the loop at `limit`.
__global__ void count_kernel(int* state, int limit, cudaGraphConditionalHandle loop) {
    state[0] += 1;
    cudaGraphSetConditional(loop, state[0] < limit ? 1u : 0u);
}

__global__ void reset_kernel(int* state) { state[0] = 0; }

// The alternative to an if node: a kernel that reads a flag in device memory and
// returns at once when it is clear, or does a little work when it is set.
__global__ void flag_kernel(int* flag) {
    if (flag[0] == 0) {
        return;
    }
    flag[1] += 1;
}

__global__ void spin_kernel(long long cycles) {
    const long long start = clock64();
    while (clock64() - start < cycles) {
    }
}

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

// Graph building: a kernel node after `after` (none for the first), returning
// the node.
struct builder {
    cudaGraph_t graph;
    cudaGraphNode_t last = nullptr;

    cudaGraphNode_t kernel(cudaGraph_t into, cudaGraphNode_t after, const void* func,
                           void** args, unsigned blocks = 1) {
        cudaKernelNodeParams kp{};
        kp.func = const_cast<void*>(func);
        kp.gridDim = dim3(blocks);
        kp.blockDim = dim3(blocks == 1 ? 1 : 256);
        kp.kernelParams = args;
        cudaGraphNode_t node = nullptr;
        CHECK(cudaGraphAddKernelNode(&node, into, after != nullptr ? &after : nullptr,
                                     after != nullptr ? 1 : 0, &kp));
        return node;
    }

    cudaGraphNode_t empty(cudaGraph_t into, cudaGraphNode_t after) {
        return kernel(into, after, reinterpret_cast<const void*>(empty_kernel), nullptr);
    }

    cudaGraphNode_t set(cudaGraph_t into, cudaGraphNode_t after, cudaGraphConditionalHandle h,
                        unsigned value) {
        void* args[] = {&h, &value};
        return kernel(into, after, reinterpret_cast<const void*>(set_kernel), args);
    }

    cudaGraphNode_t once(cudaGraph_t into, cudaGraphNode_t after, cudaGraphConditionalHandle h) {
        void* args[] = {&h};
        return kernel(into, after, reinterpret_cast<const void*>(once_kernel), args);
    }

    // A conditional node of `type` on a new handle after `after`; the body.
    cudaGraphNode_t conditional(cudaGraph_t into, cudaGraphNode_t after,
                                cudaGraphConditionalHandle h, cudaGraphConditionalNodeType type,
                                cudaGraph_t& body) {
        cudaGraphNodeParams params{};
        params.type = cudaGraphNodeTypeConditional;
        params.conditional.handle = h;
        params.conditional.type = type;
        params.conditional.size = 1;
        cudaGraphNode_t node = nullptr;
        CHECK(cudaGraphAddNode(&node, into, after != nullptr ? &after : nullptr, nullptr,
                               after != nullptr ? 1 : 0, &params));
        body = params.conditional.phGraph_out[0];
        return node;
    }

    // `assign_default` is the flag that makes the runtime assign the handle's
    // default value at each launch of the graph; the step graph's handles are
    // made without it (a kernel sets each), prompt 101's T5 and the planted solve's
    // with it.
    cudaGraphConditionalHandle handle(cudaGraph_t into, bool assign_default) {
        cudaGraphConditionalHandle h;
        CHECK(cudaGraphConditionalHandleCreate(&h, into, 0,
                                               assign_default ? cudaGraphCondAssignDefault : 0u));
        return h;
    }
};

cudaGraphExec_t instantiate(cudaGraph_t g) {
    cudaGraphExec_t exec;
    CHECK(cudaGraphInstantiate(&exec, g, 0));
    CHECK(cudaGraphDestroy(g));
    return exec;
}

cudaGraphExec_t chain_graph(int nodes) {
    builder b;
    CHECK(cudaGraphCreate(&b.graph, 0));
    cudaGraphNode_t at = nullptr;
    for (int k = 0; k < nodes; ++k) {
        at = b.empty(b.graph, at);
    }
    return instantiate(b.graph);
}

cudaGraphExec_t flag_graph(int nodes, int* flag) {
    builder b;
    CHECK(cudaGraphCreate(&b.graph, 0));
    cudaGraphNode_t at = nullptr;
    for (int k = 0; k < nodes; ++k) {
        void* args[] = {&flag};
        at = b.kernel(b.graph, at, reinterpret_cast<const void*>(flag_kernel), args);
    }
    return instantiate(b.graph);
}

// N times: set a handle, a conditional node on it whose body is `body`.
enum class shape { if_taken, if_skipped, while_once, while_skipped };

cudaGraphExec_t conditional_graph(int instances, shape what, bool assign_default) {
    builder b;
    CHECK(cudaGraphCreate(&b.graph, 0));
    cudaGraphNode_t at = nullptr;
    const bool is_while = what == shape::while_once || what == shape::while_skipped;
    const unsigned value = (what == shape::if_taken || what == shape::while_once) ? 1u : 0u;
    for (int k = 0; k < instances; ++k) {
        const cudaGraphConditionalHandle h = b.handle(b.graph, assign_default);
        at = b.set(b.graph, at, h, value);
        cudaGraph_t body = nullptr;
        at = b.conditional(b.graph, at, h,
                           is_while ? cudaGraphCondTypeWhile : cudaGraphCondTypeIf, body);
        b.empty(body, nullptr);
        if (is_while) {
            // The body's second kernel ends the loop; a skipped loop never runs it.
            cudaGraphNode_t first = nullptr;
            size_t n = 1;
            CHECK(cudaGraphGetNodes(body, &first, &n));
            b.once(body, first, h);
        }
    }
    return instantiate(b.graph);
}

// The step graph's shape: root (one kernel that sets `go`, then the if node),
// its body (nine kernels, the last setting `solve`, then the if node), that
// body's body (one kernel setting `loop`, the while node, seven kernels). The
// while body is one kernel that ends the loop. 18 kernels outside the loop.
cudaGraphExec_t nested_graph(bool assign_default) {
    builder b;
    CHECK(cudaGraphCreate(&b.graph, 0));
    const cudaGraphConditionalHandle go = b.handle(b.graph, assign_default);
    const cudaGraphConditionalHandle solve = b.handle(b.graph, assign_default);
    const cudaGraphConditionalHandle loop = b.handle(b.graph, assign_default);
    cudaGraphNode_t at = b.set(b.graph, nullptr, go, 1u);
    cudaGraph_t go_body = nullptr;
    b.conditional(b.graph, at, go, cudaGraphCondTypeIf, go_body);
    cudaGraphNode_t in_go = nullptr;
    for (int k = 0; k < 8; ++k) {
        in_go = b.empty(go_body, in_go);
    }
    in_go = b.set(go_body, in_go, solve, 1u);
    cudaGraph_t solve_body = nullptr;
    b.conditional(go_body, in_go, solve, cudaGraphCondTypeIf, solve_body);
    cudaGraphNode_t in_solve = b.set(solve_body, nullptr, loop, 1u);
    cudaGraph_t loop_body = nullptr;
    in_solve = b.conditional(solve_body, in_solve, loop, cudaGraphCondTypeWhile, loop_body);
    b.once(loop_body, nullptr, loop);
    for (int k = 0; k < 7; ++k) {
        in_solve = b.empty(solve_body, in_solve);
    }
    return instantiate(b.graph);
}

// An if node nested `depth` deep: each body holds the set of the next handle and
// its if node, the innermost one empty kernel. Nothing follows any if node.
cudaGraphExec_t nested_if_graph(int depth) {
    builder b;
    CHECK(cudaGraphCreate(&b.graph, 0));
    cudaGraph_t into = b.graph;
    for (int d = 0; d < depth; ++d) {
        const cudaGraphConditionalHandle h = b.handle(b.graph, false);
        const cudaGraphNode_t at = b.set(into, nullptr, h, 1u);
        cudaGraph_t body = nullptr;
        b.conditional(into, at, h, cudaGraphCondTypeIf, body);
        into = body;
    }
    b.empty(into, nullptr);
    return instantiate(b.graph);
}

// N if nodes none of which depends on another: N sets, each with its own if
// node, all roots of the graph.
cudaGraphExec_t parallel_if_graph(int instances) {
    builder b;
    CHECK(cudaGraphCreate(&b.graph, 0));
    for (int k = 0; k < instances; ++k) {
        const cudaGraphConditionalHandle h = b.handle(b.graph, false);
        const cudaGraphNode_t at = b.set(b.graph, nullptr, h, 1u);
        cudaGraph_t body = nullptr;
        b.conditional(b.graph, at, h, cudaGraphCondTypeIf, body);
        b.empty(body, nullptr);
    }
    return instantiate(b.graph);
}

// One if node followed by `after` kernels in a chain.
cudaGraphExec_t if_then_chain_graph(int after) {
    builder b;
    CHECK(cudaGraphCreate(&b.graph, 0));
    const cudaGraphConditionalHandle h = b.handle(b.graph, false);
    cudaGraphNode_t at = b.set(b.graph, nullptr, h, 1u);
    cudaGraph_t body = nullptr;
    at = b.conditional(b.graph, at, h, cudaGraphCondTypeIf, body);
    b.empty(body, nullptr);
    for (int k = 0; k < after; ++k) {
        at = b.empty(b.graph, at);
    }
    return instantiate(b.graph);
}

// A while node run `iterations` times: a kernel that clears the counter, one
// that sets the handle, and the node, whose body is an empty kernel of `blocks`
// blocks and the counter's kernel. The handle is made as the step graph's are.
cudaGraphExec_t loop_graph(int iterations, int blocks, int* state) {
    builder b;
    CHECK(cudaGraphCreate(&b.graph, 0));
    cudaGraphConditionalHandle h = b.handle(b.graph, false);
    void* reset_args[] = {&state};
    cudaGraphNode_t at = b.kernel(b.graph, nullptr, reinterpret_cast<const void*>(reset_kernel),
                                  reset_args);
    at = b.set(b.graph, at, h, 1u);
    cudaGraph_t body = nullptr;
    b.conditional(b.graph, at, h, cudaGraphCondTypeWhile, body);
    const cudaGraphNode_t work =
        b.kernel(body, nullptr, reinterpret_cast<const void*>(empty_kernel), nullptr,
                 static_cast<unsigned>(blocks));
    int limit = iterations;
    void* count_args[] = {&state, &limit, &h};
    b.kernel(body, work, reinterpret_cast<const void*>(count_kernel), count_args);
    return instantiate(b.graph);
}

void emit(const char* name, int blocks, int instances, double seconds, bool& first) {
    std::printf("%s  {\"shape\": \"%s\", \"blocks\": %d, \"instances\": %d, \"seconds\": %.9e}",
                first ? "" : ",\n", name, blocks, instances, seconds);
    first = false;
}

int main() {
    cudaStream_t s;
    CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    int* flag;
    CHECK(cudaMalloc(&flag, 2 * sizeof(int)));
    hold_busy(s, 2.0);
    std::printf("{\n \"rows\": [\n");
    bool first = true;
    const int counts[] = {1, 2, 4, 8, 16, 32};
    const auto time_it = [&](cudaGraphExec_t exec) {
        hold_busy(s, 0.2);
        const double t = timed(exec, s, 200, 9);
        CHECK(cudaGraphExecDestroy(exec));
        return t;
    };
    for (const int n : counts) {
        emit("chain", 1, n, time_it(chain_graph(n)), first);
    }
    for (const int value : {0, 1}) {
        const int host[2] = {value, 0};
        CHECK(cudaMemcpy(flag, host, sizeof host, cudaMemcpyHostToDevice));
        for (const int n : counts) {
            emit(value == 0 ? "flag_return" : "flag_work", 1, n, time_it(flag_graph(n, flag)),
                 first);
        }
    }
    const std::pair<const char*, shape> shapes[] = {{"if_taken", shape::if_taken},
                                                     {"if_skipped", shape::if_skipped},
                                                     {"while_once", shape::while_once},
                                                     {"while_skipped", shape::while_skipped}};
    for (const bool assign : {false, true}) {
        for (const auto& [name, what] : shapes) {
            const std::string label = std::string(name) + (assign ? "_assign" : "");
            for (const int n : counts) {
                emit(label.c_str(), 1, n, time_it(conditional_graph(n, what, assign)), first);
            }
        }
        emit(assign ? "nested_assign" : "nested", 1, 1, time_it(nested_graph(assign)), first);
    }
    emit("nested_chain", 1, 19, time_it(chain_graph(19)), first);
    // What the cost depends on: the depth of a nest, siblings, and what follows.
    for (const int n : {1, 2, 4, 8}) {
        emit("if_nested", 1, n, time_it(nested_if_graph(n)), first);
    }
    for (const int n : counts) {
        emit("if_parallel", 1, n, time_it(parallel_if_graph(n)), first);
    }
    for (const int n : {0, 1, 4, 16, 64}) {
        emit("if_then_chain", 1, n, time_it(if_then_chain_graph(n)), first);
    }
    // A while node's iterations, flagless as the step graph's.
    int* state;
    CHECK(cudaMalloc(&state, sizeof(int)));
    for (const int blocks : {1, 151}) {
        for (const int m : {1, 2, 4, 8, 16, 32}) {
            emit(blocks == 1 ? "while_iterations" : "while_iterations_151", blocks, m,
                 time_it(loop_graph(m, blocks, state)), first);
        }
    }
    std::printf("\n ]\n}\n");
    return 0;
}
