// The planted solve's device side (planted.hpp): one cell per thread, the
// shared expressions, the stop read on the device.

#include "cfdcore/cuda/planted.hpp"

#include <stdexcept>
#include <vector>

#include "run_internal.cuh"

namespace cfdcore::cuda::planted {

namespace {

// The stop's state on the device, in `state_`: the sweeps so far, whether the
// stop held, whether another sweep follows, and the stop's kernel's runs.
enum word : std::size_t {
    sweeps_word = 0,
    converged_word = 1,
    go_word = 2,
    evaluations_word = 3,
    words = 4
};

// Where omega and the stop are in the solve's parameters on the device.
enum parameter : std::size_t { omega_at = 0, stop_at = 1, parameters = 2 };

// The iterate is x0 after an even count of sweeps and x1 after an odd one; the
// next iterate is the other. The sweeps are read from the device, so that one
// recorded graph serves every sweep.
__device__ __forceinline__ bool odd(const std::int64_t* state) { return state[sweeps_word] & 1; }

// The start: the first iterate is `start`, no sweep made, the loop entered.
__global__ void begin_kernel(const double* start, double* x0, std::size_t n,
                             std::int64_t* state) {
    const std::size_t cell = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (cell < n) {
        x0[cell] = start[cell];
    }
    if (cell == 0) {
        state[sweeps_word] = 0;
        state[converged_word] = 0;
        state[go_word] = 1;
        state[evaluations_word] = 0;
    }
}

// What a sweep reads, by value.
struct operands {
    device_layout<2> fields;
    const double* b;
    const double* a;
    const double* g_x;
    const double* g_y;
    const std::int64_t* fluid;
    const double* parameters;
};

// One sweep, one cell per thread: the residual of the iterate into r and the
// next iterate, by the shared expressions; a missing neighbour is +0.0, as the
// CPU core's row of zeros gives it.
__global__ void sweep_kernel(operands in, const std::int64_t* state, double* x0, double* x1,
                             double* r) {
    const std::size_t cell = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (cell >= in.fields.cell_count) {
        return;
    }
    const bool flip = odd(state);
    const double* x = flip ? x1 : x0;
    double* next = flip ? x0 : x1;
    const std::size_t i = in.fields.position(0, cell);
    const std::size_t j = in.fields.position(1, cell);
    const std::size_t sx = in.fields.cell_stride[0];
    const std::size_t sy = in.fields.cell_stride[1];
    const double x_west = i > 0 ? x[cell - sx] : 0.0;
    const double x_east = i + 1 < in.fields.cells[0] ? x[cell + sx] : 0.0;
    const double x_south = j > 0 ? x[cell - sy] : 0.0;
    const double x_north = j + 1 < in.fields.cells[1] ? x[cell + sy] : 0.0;
    const std::size_t fx = in.fields.low_face(0, cell);
    const std::size_t fy = in.fields.low_face(1, cell);
    const auto fluid = static_cast<lanes::mask>(in.fluid[cell]);
    const double ri = residual(in.b[cell], in.a[cell], x[cell], in.g_x[fx], x_west,
                               in.g_x[fx + sx], x_east, in.g_y[fy], x_south, in.g_y[fy + sy],
                               x_north, fluid);
    r[cell] = ri;
    next[cell] = update(x[cell], ri, in.a[cell], in.parameters[omega_at], fluid);
}

// The stop, read on the device from the maximum plan's result: the iterate
// stays when every |r| is within the stop (a NaN maximum is not), or at the
// cap; otherwise the sweep is counted and the next iterate becomes the
// iterate. Once the stop has held it holds again, so a further launch leaves
// the state as it is. In a graph the decision sets the while node's flag.
template <bool InGraph>
__global__ void decide_kernel(const double* largest, const double* parameters,
                              const std::int64_t* limit, std::int64_t* state,
                              cudaGraphConditionalHandle handle) {
    const bool met = *largest <= parameters[stop_at];
    const std::int64_t cap = *limit;
    const std::int64_t sweeps = state[sweeps_word];
    state[evaluations_word] += 1;
    bool go = false;
    if (met) {
        state[converged_word] = 1;
    } else if (sweeps < cap) {
        state[sweeps_word] = sweeps + 1;
        go = true;
    }
    state[go_word] = go;
    if constexpr (InGraph) {
        cudaGraphSetConditional(handle, go ? 1u : 0u);
    }
}

// The copy out: the returned iterate into `out`. With begin_kernel's copy of
// `start` into x0, the copy in, these are the solve's two field copies, one
// each per solve and none per sweep. The CPU core's solve has no copy in, since
// it reads `start` as its first iterate; a port that does the same reads `start`
// in the first sweep (ADR-018 K, 4).
__global__ void finish_kernel(const double* x0, const double* x1, const std::int64_t* state,
                              double* out, std::size_t n) {
    const std::size_t cell = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (cell < n) {
        out[cell] = odd(state) ? x1[cell] : x0[cell];
    }
}

}  // namespace

std::size_t device_solve::arena_bytes(const layout::layout<2>& fields) {
    const std::size_t cell = device_run<2>::cell_field_bytes(fields);
    return 6 * cell + device_run<2>::face_field_bytes(fields, 0) +
           device_run<2>::face_field_bytes(fields, 1) + device_resources::carve_bytes(1) +
           device_resources::carve_bytes(words) + device_resources::carve_bytes(parameters) +
           device_resources::carve_bytes(1) +
           reduction_plan::arena_bytes(reduction::max_norm, fields.cell_count());
}

device_solve::device_solve(device_run<2>& run, status& out)
    : run_(&run),
      slot_(run.add_graph()),
      b_(run.cell_field()),
      a_(run.cell_field()),
      g_x_(run.face_field(0)),
      g_y_(run.face_field(1)),
      x0_(run.cell_field()),
      x1_(run.cell_field()),
      r_(run.cell_field()),
      largest_(run.carve(1)),
      parameters_(run.carve(parameters)),
      fluid_(run.carve_words(run.indexing().cell_count)),
      state_(run.carve_words(words)),
      cap_(run.carve_words(1)),
      maximum_(run, reduction::max_norm, run.indexing().cell_count, 0, out) {}

status device_solve::upload(const system& s) {
    const std::size_t n = run_->indexing().cell_count;
    if (s.fluid.size() != n) {
        throw std::invalid_argument("planted solve: fluid does not have the layout's length");
    }
    status st = run_->upload(b_, s.b);
    if (st.ok()) {
        st = run_->upload(a_, s.a);
    }
    if (st.ok()) {
        st = run_->upload(g_x_, s.g_x);
    }
    if (st.ok()) {
        st = run_->upload(g_y_, s.g_y);
    }
    if (st.ok()) {
        std::vector<std::int64_t> masks(n);
        for (std::size_t i = 0; i < n; ++i) {
            masks[i] = static_cast<std::int64_t>(s.fluid[i]);
        }
        st = run_->upload_words(fluid_, masks);
    }
    if (st.ok()) {
        st = run_->upload(parameters_, std::vector<double>{s.omega, s.stop});
    }
    if (st.ok()) {
        st = run_->upload_words(cap_, std::vector<std::int64_t>{s.cap});
    }
    return st;
}

std::int64_t device_solve::recordings() const { return run_->recordings(slot_); }

namespace {

void check_fields(const device_layout<2>& fields, device_span start, device_span out) {
    if (start.size != fields.cell_count || out.size != fields.cell_count) {
        throw std::invalid_argument("planted solve: start and out are cell fields");
    }
    if (start.data == out.data) {
        throw std::invalid_argument("planted solve: start and out are distinct fields");
    }
}

}  // namespace

status device_solve::begin(device_span start) {
    const std::size_t n = run_->indexing().cell_count;
    begin_kernel<<<detail::blocks_for(n), detail::threads, 0, run_->stream()>>>(
        start.data, x0_.data, n, state_.data);
    return detail::launched("begin_kernel");
}

status device_solve::iteration(bool in_graph) {
    const std::size_t n = run_->indexing().cell_count;
    cudaStream_t stream = run_->stream();
    const operands in{run_->indexing(), b_.data,     a_.data,         g_x_.data,
                      g_y_.data,          fluid_.data, parameters_.data};
    sweep_kernel<<<detail::blocks_for(n), detail::threads, 0, stream>>>(in, state_.data,
                                                                         x0_.data, x1_.data,
                                                                         r_.data);
    status s = detail::launched("sweep_kernel");
    if (s.ok()) {
        s = maximum_.enqueue(*run_, r_, {}, largest_);
    }
    if (!s.ok()) {
        return s;
    }
    if (in_graph) {
        decide_kernel<true><<<1, 1, 0, stream>>>(largest_.data, parameters_.data, cap_.data,
                                                 state_.data, handle_);
    } else {
        decide_kernel<false><<<1, 1, 0, stream>>>(largest_.data, parameters_.data, cap_.data,
                                                  state_.data, 0);
    }
    return detail::launched("decide_kernel");
}

status device_solve::solve_graph(device_span start, device_span out, outcome& result) {
    check_fields(run_->indexing(), start, out);
    detail::graph_slot& slot = *run_->state().graphs[slot_];
    const device_span key[] = {start, out};
    auto wanted = detail::key_of(key);
    if (!detail::current(slot, wanted)) {
        // The graph: begin, then a while node whose body is one iteration and
        // whose flag the stop's kernel sets, then finish. The parts are captured
        // into the graph and the body's graph in turn.
        cudaStream_t stream = run_->stream();
        cudaGraph_t graph = nullptr;
        status s = detail::status_of(cudaGraphCreate(&graph, 0), "cudaGraphCreate");
        if (!s.ok()) {
            return s;
        }
        detail::graph_owner owner(graph);
        const auto capture_into = [&](cudaGraph_t into, const cudaGraphNode_t* after,
                                      std::size_t count, const auto& work) {
            status c = detail::status_of(
                cudaStreamBeginCaptureToGraph(stream, into, after, nullptr, count,
                                              cudaStreamCaptureModeThreadLocal),
                "cudaStreamBeginCaptureToGraph");
            if (!c.ok()) {
                return c;
            }
            status w;
            {
                // A throw out of the work ends the capture, which adds to the
                // caller's graph and does not own it (see record in run.cu).
                detail::capture_guard guard(stream, false);
                w = work();
                guard.release();
            }
            cudaGraph_t captured = nullptr;
            c = detail::status_of(cudaStreamEndCapture(stream, &captured),
                                  "cudaStreamEndCapture");
            return w.ok() ? c : w;
        };
        // The graph's nodes with no dependants, after a capture into it.
        const auto leaves = [&](cudaGraph_t of, std::vector<cudaGraphNode_t>& out_nodes) {
            std::size_t count = 0;
            status c = detail::status_of(cudaGraphGetNodes(of, nullptr, &count),
                                         "cudaGraphGetNodes");
            std::vector<cudaGraphNode_t> nodes(count);
            if (c.ok()) {
                c = detail::status_of(cudaGraphGetNodes(of, nodes.data(), &count),
                                      "cudaGraphGetNodes");
            }
            out_nodes.clear();
            for (std::size_t k = 0; c.ok() && k < count; ++k) {
                std::size_t dependants = 0;
                c = detail::status_of(
                    cudaGraphNodeGetDependentNodes(nodes[k], nullptr, nullptr, &dependants),
                    "cudaGraphNodeGetDependentNodes");
                if (dependants == 0) {
                    out_nodes.push_back(nodes[k]);
                }
            }
            return c;
        };
        cudaGraphConditionalHandle handle = 0;
        std::vector<cudaGraphNode_t> after;
        cudaGraphNode_t loop = nullptr;
        s = capture_into(graph, nullptr, 0, [&] { return begin(start); });
        if (s.ok()) {
            s = leaves(graph, after);
        }
        if (s.ok()) {
            s = detail::status_of(
                cudaGraphConditionalHandleCreate(&handle, graph, 1, cudaGraphCondAssignDefault),
                "cudaGraphConditionalHandleCreate");
        }
        cudaGraphNodeParams params{};
        if (s.ok()) {
            params.type = cudaGraphNodeTypeConditional;
            params.conditional.handle = handle;
            params.conditional.type = cudaGraphCondTypeWhile;
            params.conditional.size = 1;
            s = detail::status_of(cudaGraphAddNode(&loop, graph, after.data(), nullptr,
                                                   after.size(), &params),
                                  "cudaGraphAddNode (while)");
        }
        if (s.ok()) {
            handle_ = handle;
            s = capture_into(params.conditional.phGraph_out[0], nullptr, 0,
                             [&] { return iteration(true); });
        }
        if (s.ok()) {
            s = capture_into(graph, &loop, 1, [&] { return finish_enqueue(out); });
        }
        if (!s.ok()) {
            return s;
        }
        s = detail::instantiate(slot, owner.release(), std::move(wanted));
        if (!s.ok()) {
            return s;
        }
    }
    status s = run_->replay(slot_);
    if (!s.ok()) {
        return s;
    }
    return read_state(result);
}

status device_solve::solve_host(device_span start, device_span out, outcome& result) {
    check_fields(run_->indexing(), start, out);
    status s = begin(start);
    std::vector<std::int64_t> state(words);
    while (s.ok()) {
        s = iteration(false);
        if (s.ok()) {
            // The host's wait for the stop, each iteration.
            s = run_->download_words(state_, state);
        }
        if (!s.ok() || state[go_word] == 0) {
            break;
        }
    }
    if (s.ok()) {
        s = finish_enqueue(out);
    }
    return s.ok() ? read_state(result) : s;
}

status device_solve::solve_launched(device_span start, device_span out,
                                    std::int64_t evaluations, outcome& result) {
    check_fields(run_->indexing(), start, out);
    status s = begin(start);
    for (std::int64_t k = 0; s.ok() && k < evaluations; ++k) {
        s = iteration(false);
    }
    if (s.ok()) {
        s = finish_enqueue(out);
    }
    return s.ok() ? read_state(result) : s;
}

status device_solve::finish_enqueue(device_span out) {
    const std::size_t n = run_->indexing().cell_count;
    finish_kernel<<<detail::blocks_for(n), detail::threads, 0, run_->stream()>>>(
        x0_.data, x1_.data, state_.data, out.data, n);
    return detail::launched("finish_kernel");
}

status device_solve::read_state(outcome& result) {
    std::vector<std::int64_t> state(words);
    const status s = run_->download_words(state_, state);
    result.sweeps = state[sweeps_word];
    result.converged = state[converged_word] != 0;
    result.evaluations = state[evaluations_word];
    return s;
}

}  // namespace cfdcore::cuda::planted
