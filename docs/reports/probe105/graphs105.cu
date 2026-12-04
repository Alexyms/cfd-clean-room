// Prompt 105b, test S6: a standalone program that uses one feature of a CUDA graph
// and nothing of the project, to be run as several processes at once while the
// driver's events are counted (share105.py).
//
//   nvcc -arch=sm_89 -std=c++20 -O2 -o graphs105 graphs105.cu
//   graphs105 MODE SECONDS ITERATIONS
//
// Every mode does the same work an iteration: a kernel of 120 blocks of 256 threads
// that adds one to each element of an array of 30,720 doubles, then a one-thread
// kernel that counts the iteration. The modes differ in how the iterations are
// driven, so that the events can follow a feature:
//
//   plain     a graph of ITERATIONS copies of the two kernels, no conditional node;
//   while     a while node whose body is the two kernels, the count setting its
//             condition (the device decides the stop);
//   while_if  the while node's body an IF node around the work kernel, its
//             condition set by a kernel before it (true every iteration), then the
//             count;
//   nested    the while node's body an IF node whose body is a while node of three
//             iterations of the work, then the count (the form of a flow chunk's
//             outer iteration around its solves);
//   while_while  the while node's body a while node of three iterations of the
//             work, then the count, with no IF node (the laminar chunk's outer
//             iteration around its pressure solve).
//
// The graph is replayed until SECONDS have passed; the program prints its mode,
// the replays, the iterations and whether the array holds what the iterations
// added. A CUDA error is printed with its code and the program exits 1.

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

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

__global__ void work_kernel(double* a) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < cells) {
        a[i] = a[i] + 1.0;
    }
}

// Counts an iteration; with a handle, sets the while node's condition until the
// count of this launch reaches `limit`.
__global__ void count_kernel(long long* words, long long limit, cudaGraphConditionalHandle h,
                             bool loop) {
    words[0] += 1;
    words[1] += 1;
    if (loop) {
        cudaGraphSetConditional(h, words[1] < limit ? 1u : 0u);
    }
}

__global__ void reset_kernel(long long* words) { words[1] = 0; }

__global__ void open_kernel(cudaGraphConditionalHandle h) { cudaGraphSetConditional(h, 1u); }

__global__ void open_both_kernel(cudaGraphConditionalHandle a, cudaGraphConditionalHandle b) {
    cudaGraphSetConditional(a, 1u);
    cudaGraphSetConditional(b, 1u);
}

// The inner while's own count: three iterations a time.
__global__ void inner_kernel(long long* words, cudaGraphConditionalHandle h) {
    words[2] += 1;
    cudaGraphSetConditional(h, (words[2] % 3) != 0 ? 1u : 0u);
}

struct capture {
    cudaStream_t stream;
    bool begin(cudaGraph_t into) {
        return check(cudaStreamBeginCaptureToGraph(stream, into, nullptr, nullptr, 0,
                                                   cudaStreamCaptureModeThreadLocal),
                     "cudaStreamBeginCaptureToGraph");
    }
    bool end() {
        cudaGraph_t g = nullptr;
        return check(cudaStreamEndCapture(stream, &g), "cudaStreamEndCapture");
    }
};

// A conditional node of `type` at the end of `graph` (after `after`, or a root).
bool add_conditional(cudaGraph_t graph, cudaGraphNode_t* after, cudaGraphConditionalHandle h,
                     cudaGraphConditionalNodeType type, cudaGraph_t& body,
                     cudaGraphNode_t& node) {
    cudaGraphNodeParams params{};
    params.type = cudaGraphNodeTypeConditional;
    params.conditional.handle = h;
    params.conditional.type = type;
    params.conditional.size = 1;
    if (!check(cudaGraphAddNode(&node, graph, after, nullptr, after == nullptr ? 0 : 1, &params),
               "cudaGraphAddNode")) {
        return false;
    }
    body = params.conditional.phGraph_out[0];
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 4) {
        std::printf("usage: graphs105 plain|while|while_if|nested|while_while SECONDS "
                    "ITERATIONS\n");
        return 2;
    }
    const char* mode = argv[1];
    const double seconds = std::atof(argv[2]);
    const long long iterations = std::atoll(argv[3]);
    double* a = nullptr;
    long long* words = nullptr;
    cudaStream_t stream = nullptr;
    if (!check(cudaMalloc(&a, cells * sizeof(double)), "cudaMalloc") ||
        !check(cudaMalloc(&words, 4 * sizeof(long long)), "cudaMalloc") ||
        !check(cudaMemset(a, 0, cells * sizeof(double)), "cudaMemset") ||
        !check(cudaMemset(words, 0, 4 * sizeof(long long)), "cudaMemset") ||
        !check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreate")) {
        return 1;
    }
    capture cap{stream};
    cudaGraph_t graph = nullptr;
    if (!check(cudaGraphCreate(&graph, 0), "cudaGraphCreate")) {
        return 1;
    }
    bool ok = true;
    if (std::strcmp(mode, "plain") == 0) {
        ok = cap.begin(graph);
        for (long long i = 0; ok && i < iterations; ++i) {
            work_kernel<<<blocks, threads, 0, stream>>>(a);
            count_kernel<<<1, 1, 0, stream>>>(words, 0, 0, false);
        }
        ok = ok && cap.end();
    } else {
        cudaGraphConditionalHandle loop = 0;
        ok = check(cudaGraphConditionalHandleCreate(&loop, graph, 1, cudaGraphCondAssignDefault),
                   "cudaGraphConditionalHandleCreate");
        cudaGraphNode_t reset = nullptr;
        ok = ok && cap.begin(graph);
        if (ok) {
            reset_kernel<<<1, 1, 0, stream>>>(words);
            ok = cap.end();
        }
        size_t count = 0;
        ok = ok && check(cudaGraphGetRootNodes(graph, nullptr, &count), "cudaGraphGetRootNodes");
        std::vector<cudaGraphNode_t> roots(count);
        ok = ok && check(cudaGraphGetRootNodes(graph, roots.data(), &count), "roots");
        reset = roots.empty() ? nullptr : roots[0];
        cudaGraph_t body = nullptr;
        cudaGraphNode_t node = nullptr;
        ok = ok && add_conditional(graph, &reset, loop, cudaGraphCondTypeWhile, body, node);
        if (ok && std::strcmp(mode, "while_while") == 0) {
            cudaGraphConditionalHandle inner = 0;
            ok = check(cudaGraphConditionalHandleCreate(&inner, graph, 0, 0),
                       "cudaGraphConditionalHandleCreate (inner)");
            ok = ok && cap.begin(body);
            if (ok) {
                open_kernel<<<1, 1, 0, stream>>>(inner);
                ok = cap.end();
            }
            size_t n = 0;
            ok = ok && check(cudaGraphGetRootNodes(body, nullptr, &n), "roots");
            std::vector<cudaGraphNode_t> first(n);
            ok = ok && check(cudaGraphGetRootNodes(body, first.data(), &n), "roots");
            cudaGraph_t inner_body = nullptr;
            cudaGraphNode_t inner_node = nullptr;
            ok = ok && add_conditional(body, &first[0], inner, cudaGraphCondTypeWhile, inner_body,
                                       inner_node);
            ok = ok && cap.begin(inner_body);
            if (ok) {
                work_kernel<<<blocks, threads, 0, stream>>>(a);
                inner_kernel<<<1, 1, 0, stream>>>(words, inner);
                ok = cap.end();
            }
            if (ok) {
                ok = check(cudaStreamBeginCaptureToGraph(stream, body, &inner_node, nullptr, 1,
                                                         cudaStreamCaptureModeThreadLocal),
                           "cudaStreamBeginCaptureToGraph (count)");
                if (ok) {
                    count_kernel<<<1, 1, 0, stream>>>(words, iterations, loop, true);
                    ok = cap.end();
                }
            }
        } else if (ok && std::strcmp(mode, "while") == 0) {
            ok = cap.begin(body);
            if (ok) {
                work_kernel<<<blocks, threads, 0, stream>>>(a);
                count_kernel<<<1, 1, 0, stream>>>(words, iterations, loop, true);
                ok = cap.end();
            }
        } else if (ok) {
            const bool nested = std::strcmp(mode, "nested") == 0;
            if (!nested && std::strcmp(mode, "while_if") != 0) {
                std::printf("unknown mode %s\n", mode);
                return 2;
            }
            cudaGraphConditionalHandle go = 0;
            ok = check(cudaGraphConditionalHandleCreate(&go, graph, 0, 0),
                       "cudaGraphConditionalHandleCreate (if)");
            // The inner while's condition is set open before each entry: a handle's
            // default is assigned once a launch, not each time its node is reached.
            cudaGraphConditionalHandle inner = 0;
            if (nested) {
                ok = ok && check(cudaGraphConditionalHandleCreate(&inner, graph, 0, 0),
                                 "cudaGraphConditionalHandleCreate (inner)");
            }
            ok = ok && cap.begin(body);
            if (ok) {
                // One kernel, so that the IF node follows the body's one root.
                if (nested) {
                    open_both_kernel<<<1, 1, 0, stream>>>(go, inner);
                } else {
                    open_kernel<<<1, 1, 0, stream>>>(go);
                }
                ok = cap.end();
            }
            size_t n = 0;
            ok = ok && check(cudaGraphGetRootNodes(body, nullptr, &n), "roots");
            std::vector<cudaGraphNode_t> first(n);
            ok = ok && check(cudaGraphGetRootNodes(body, first.data(), &n), "roots");
            cudaGraph_t if_body = nullptr;
            cudaGraphNode_t if_node = nullptr;
            ok = ok && add_conditional(body, &first[0], go, cudaGraphCondTypeIf, if_body, if_node);
            if (ok && !nested) {
                ok = cap.begin(if_body);
                if (ok) {
                    work_kernel<<<blocks, threads, 0, stream>>>(a);
                    ok = cap.end();
                }
            } else if (ok) {
                cudaGraph_t inner_body = nullptr;
                cudaGraphNode_t inner_node = nullptr;
                ok = ok && add_conditional(if_body, nullptr, inner, cudaGraphCondTypeWhile,
                                           inner_body, inner_node);
                ok = ok && cap.begin(inner_body);
                if (ok) {
                    work_kernel<<<blocks, threads, 0, stream>>>(a);
                    inner_kernel<<<1, 1, 0, stream>>>(words, inner);
                    ok = cap.end();
                }
            }
            // The count after the IF node.
            if (ok) {
                ok = check(cudaStreamBeginCaptureToGraph(stream, body, &if_node, nullptr, 1,
                                                         cudaStreamCaptureModeThreadLocal),
                           "cudaStreamBeginCaptureToGraph (count)");
                if (ok) {
                    count_kernel<<<1, 1, 0, stream>>>(words, iterations, loop, true);
                    ok = cap.end();
                }
            }
        }
    }
    cudaGraphExec_t exec = nullptr;
    ok = ok && check(cudaGraphInstantiate(&exec, graph, 0), "cudaGraphInstantiate");
    if (!ok) {
        return 1;
    }
    const auto start = std::chrono::steady_clock::now();
    long long replays = 0;
    double elapsed = 0.0;
    while (elapsed < seconds) {
        if (!check(cudaGraphLaunch(exec, stream), "cudaGraphLaunch") ||
            !check(cudaStreamSynchronize(stream), "cudaStreamSynchronize")) {
            return 1;
        }
        ++replays;
        elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    }
    long long host[4] = {};
    std::vector<double> values(cells);
    if (!check(cudaMemcpy(host, words, sizeof(host), cudaMemcpyDeviceToHost), "cudaMemcpy") ||
        !check(cudaMemcpy(values.data(), a, cells * sizeof(double), cudaMemcpyDeviceToHost),
               "cudaMemcpy")) {
        return 1;
    }
    const bool three =
        std::strcmp(mode, "nested") == 0 || std::strcmp(mode, "while_while") == 0;
    const long long per = three ? 3 : 1;
    const double expected = static_cast<double>(host[0] * per);
    bool right = true;
    for (const double v : values) {
        right = right && v == expected;
    }
    std::printf("%s replays %lld iterations %lld seconds %.1f right %s\n", mode, replays, host[0],
                elapsed, right ? "yes" : "no");
    return right ? 0 : 1;
}
