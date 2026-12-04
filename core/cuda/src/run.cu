// The device's run object (run.hpp).

#include "run_internal.cuh"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

namespace cfdcore::cuda {

namespace detail {

status status_of(cudaError_t error, const char* call) {
    if (error == cudaSuccess) {
        return {};
    }
    status out;
    out.code = error == cudaErrorMemoryAllocation ? status_code::out_of_memory
                                                  : status_code::device_error;
    out.error = static_cast<int>(error);
    out.call = call;
    out.message = cudaGetErrorString(error);
    // A failed call also leaves its error as the runtime's last error, which the
    // next launch's check (`launched`, cudaGetLastError) would report again as
    // its own: an out-of-memory refusal of one run's creation would fail the
    // first kernel of the next. The error is reported here, so it is cleared; a
    // sticky error (a kernel's fault) is not cleared by the call and stays.
    (void)cudaGetLastError();
    return out;
}

graph_slot::~graph_slot() { clear(); }

void graph_slot::clear() {
    if (exec != nullptr) {
        cudaGraphExecDestroy(exec);
        exec = nullptr;
    }
    if (graph != nullptr) {
        cudaGraphDestroy(graph);
        graph = nullptr;
    }
    key.clear();
}

std::vector<std::uintptr_t> key_of(std::span<const device_span> arrays) {
    std::vector<std::uintptr_t> key;
    key.reserve(2 * arrays.size());
    for (const device_span& a : arrays) {
        key.push_back(reinterpret_cast<std::uintptr_t>(a.data));
        key.push_back(a.size);
    }
    return key;
}

bool current(const graph_slot& slot, const std::vector<std::uintptr_t>& key) {
    return slot.exec != nullptr && slot.key == key;
}

status instantiate(graph_slot& slot, cudaGraph_t graph, std::vector<std::uintptr_t> key) {
    slot.clear();
    slot.graph = graph;
    const status made = status_of(cudaGraphInstantiate(&slot.exec, graph, 0), "cudaGraphInstantiate");
    if (!made.ok()) {
        slot.exec = nullptr;
        slot.clear();
        return made;
    }
    slot.key = std::move(key);
    ++slot.recordings;
    return {};
}

resources_state::~resources_state() {
    graphs.clear();
    if (pinned != nullptr) {
        cudaFreeHost(pinned);
    }
    if (interval_arena != nullptr) {
        cudaFree(interval_arena);
    }
    if (arena != nullptr) {
        cudaFree(arena);
    }
    stream_holder.reset();
}

}  // namespace detail

template <int D>
device_layout<D> device_layout_of(const layout::layout<D>& fields) {
    device_layout<D> out{};
    for (int d = 0; d < D; ++d) {
        out.cells[d] = fields.cells(d);
        out.cell_stride[d] = fields.cell_stride(d);
        out.face_count[d] = fields.face_count(d);
    }
    out.cell_count = fields.cell_count();
    return out;
}

status device_memory(std::size_t& free_bytes, std::size_t& total_bytes) {
    return detail::status_of(cudaMemGetInfo(&free_bytes, &total_bytes), "cudaMemGetInfo");
}

namespace {

constexpr std::size_t line = 256;

// The run's state made, or null with `out` set.
std::unique_ptr<detail::resources_state> make_state(std::size_t arena_bytes, status& out) {
    if (arena_bytes == 0) {
        throw std::invalid_argument("device_resources: the arena holds at least one byte");
    }
    auto state = std::make_unique<detail::resources_state>();
    out = detail::status_of(cudaStreamCreateWithFlags(&state->stream, cudaStreamNonBlocking),
                            "cudaStreamCreateWithFlags");
    if (!out.ok()) {
        state->stream = nullptr;
        return nullptr;
    }
    state->stream_holder =
        std::shared_ptr<CUstream_st>(state->stream, [](CUstream_st* s) { cudaStreamDestroy(s); });
    void* arena = nullptr;
    out = detail::status_of(cudaMalloc(&arena, arena_bytes), "cudaMalloc");
    if (!out.ok()) {
        return nullptr;
    }
    state->arena = static_cast<char*>(arena);
    state->capacity = arena_bytes;
    void* pinned = nullptr;
    out = detail::status_of(
        cudaMallocHost(&pinned, device_resources::pinned_words * sizeof(std::int64_t)),
        "cudaMallocHost");
    if (!out.ok()) {
        return nullptr;
    }
    state->pinned = static_cast<std::int64_t*>(pinned);
    return state;
}

}  // namespace

std::size_t device_resources::carve_bytes(std::size_t count) {
    const std::size_t bytes = std::max<std::size_t>(1, count) * sizeof(double);
    return (bytes + line - 1) / line * line;
}

std::unique_ptr<device_resources> device_resources::create(std::size_t arena_bytes,
                                                           status& out) {
    auto state = make_state(arena_bytes, out);
    if (state == nullptr) {
        return nullptr;
    }
    return std::unique_ptr<device_resources>(new device_resources(std::move(state)));
}

device_resources::device_resources(std::unique_ptr<detail::resources_state> state)
    : state_(std::move(state)) {}

device_resources::~device_resources() = default;

device_span device_resources::carve(std::size_t count) {
    const std::size_t bytes = carve_bytes(count);
    if (bytes > state_->capacity - state_->carved) {
        throw std::invalid_argument("device_resources: the arena is too small for the carve: " +
                                    std::to_string(bytes) + " bytes asked, " +
                                    std::to_string(state_->capacity - state_->carved) +
                                    " left");
    }
    device_span out{reinterpret_cast<double*>(state_->arena + state_->carved), count};
    state_->carved += bytes;
    return out;
}

device_words device_resources::carve_words(std::size_t count) {
    static_assert(sizeof(std::int64_t) == sizeof(double));
    const device_span raw = carve(count);
    return {reinterpret_cast<std::int64_t*>(raw.data), count};
}

std::size_t device_resources::arena_bytes() const { return state_->capacity; }

status device_resources::reset_interval_arena(std::size_t bytes) {
    status s = synchronize();
    for (auto& slot : state_->graphs) {
        slot->clear();
    }
    if (state_->interval_arena != nullptr) {
        const status freed =
            detail::status_of(cudaFree(state_->interval_arena), "cudaFree (interval)");
        state_->interval_arena = nullptr;
        if (s.ok()) {
            s = freed;
        }
    }
    state_->interval_capacity = 0;
    state_->interval_carved = 0;
    if (!s.ok() || bytes == 0) {
        return s;
    }
    void* arena = nullptr;
    s = detail::status_of(cudaMalloc(&arena, bytes), "cudaMalloc (interval)");
    if (!s.ok()) {
        return s;
    }
    state_->interval_arena = static_cast<char*>(arena);
    state_->interval_capacity = bytes;
    return {};
}

device_span device_resources::carve_interval(std::size_t count) {
    const std::size_t bytes = carve_bytes(count);
    if (bytes > state_->interval_capacity - state_->interval_carved) {
        throw std::invalid_argument(
            "device_resources: the interval's arena is too small for the carve: " +
            std::to_string(bytes) + " bytes asked, " +
            std::to_string(state_->interval_capacity - state_->interval_carved) + " left");
    }
    device_span out{reinterpret_cast<double*>(state_->interval_arena + state_->interval_carved),
                    count};
    state_->interval_carved += bytes;
    return out;
}

device_words device_resources::carve_interval_words(std::size_t count) {
    const device_span raw = carve_interval(count);
    return {reinterpret_cast<std::int64_t*>(raw.data), count};
}

std::size_t device_resources::interval_arena_bytes() const { return state_->interval_capacity; }
std::size_t device_resources::carved_bytes() const { return state_->carved; }

CUstream_st* device_resources::stream() const { return state_->stream; }

status device_resources::share_stream(const device_resources& owner) {
    const status s = synchronize();
    if (!s.ok()) {
        return s;
    }
    state_->stream_holder = owner.state_->stream_holder;
    state_->stream = owner.state_->stream;
    return {};
}

status device_resources::upload(device_span to, std::span<const double> from) {
    if (to.size != from.size()) {
        throw std::invalid_argument("upload: the device array and the host's differ in length");
    }
    if (from.empty()) {
        return {};
    }
    status s = detail::status_of(cudaMemcpyAsync(to.data, from.data(), from.size_bytes(),
                                                 cudaMemcpyHostToDevice, state_->stream),
                                 "cudaMemcpyAsync (upload)");
    return s.ok() ? synchronize() : s;
}

status device_resources::download(device_span from, std::span<double> to) {
    if (from.size != to.size()) {
        throw std::invalid_argument("download: the device array and the host's differ in length");
    }
    if (to.empty()) {
        return {};
    }
    status s = detail::status_of(cudaMemcpyAsync(to.data(), from.data, to.size_bytes(),
                                                 cudaMemcpyDeviceToHost, state_->stream),
                                 "cudaMemcpyAsync (download)");
    return s.ok() ? synchronize() : s;
}

status device_resources::upload_words(device_words to, std::span<const std::int64_t> from) {
    if (to.size != from.size()) {
        throw std::invalid_argument("upload_words: the device array and the host's differ in length");
    }
    if (from.empty()) {
        return {};
    }
    status s = detail::status_of(cudaMemcpyAsync(to.data, from.data(), from.size_bytes(),
                                                 cudaMemcpyHostToDevice, state_->stream),
                                 "cudaMemcpyAsync (upload_words)");
    return s.ok() ? synchronize() : s;
}

status device_resources::download_words(device_words from, std::span<std::int64_t> to) {
    if (from.size != to.size()) {
        throw std::invalid_argument(
            "download_words: the device array and the host's differ in length");
    }
    if (to.size() > pinned_words) {
        throw std::invalid_argument("download_words: more words than the pinned buffer holds");
    }
    if (to.empty()) {
        return {};
    }
    status s = detail::status_of(cudaMemcpyAsync(state_->pinned, from.data, to.size_bytes(),
                                                 cudaMemcpyDeviceToHost, state_->stream),
                                 "cudaMemcpyAsync (download_words)");
    if (s.ok()) {
        s = synchronize();
    }
    if (s.ok()) {
        std::copy(state_->pinned, state_->pinned + to.size(), to.begin());
    }
    return s;
}

status device_resources::synchronize() {
    return detail::status_of(cudaStreamSynchronize(state_->stream), "cudaStreamSynchronize");
}

std::size_t device_resources::add_graph() {
    state_->graphs.push_back(std::make_unique<detail::graph_slot>());
    return state_->graphs.size() - 1;
}

namespace {

detail::graph_slot& slot_of(detail::resources_state& state, std::size_t slot) {
    if (slot >= state.graphs.size()) {
        throw std::invalid_argument("graph slot " + std::to_string(slot) + " was not added");
    }
    return *state.graphs[slot];
}

}  // namespace

status device_resources::record(std::size_t slot, std::span<const device_span> key,
                                const std::function<status()>& enqueue) {
    detail::graph_slot& g = slot_of(*state_, slot);
    auto wanted = detail::key_of(key);
    if (detail::current(g, wanted)) {
        return {};
    }
    status s = detail::status_of(
        cudaStreamBeginCapture(state_->stream, cudaStreamCaptureModeThreadLocal),
        "cudaStreamBeginCapture");
    if (!s.ok()) {
        return s;
    }
    status work;
    {
        // A throw out of the work ends the capture too (prompt 100b, test 100's S4):
        // the guard ends it on the way out and the exception goes on.
        detail::capture_guard guard(state_->stream, true);
        work = enqueue();
        guard.release();
    }
    cudaGraph_t graph = nullptr;
    // The capture is ended whatever the work met, so that the stream is usable.
    s = detail::status_of(cudaStreamEndCapture(state_->stream, &graph), "cudaStreamEndCapture");
    if (!work.ok()) {
        if (graph != nullptr) {
            cudaGraphDestroy(graph);
        }
        return work;
    }
    if (!s.ok()) {
        return s;
    }
    return detail::instantiate(g, graph, std::move(wanted));
}

status device_resources::replay(std::size_t slot) {
    detail::graph_slot& g = slot_of(*state_, slot);
    if (g.exec == nullptr) {
        throw std::invalid_argument("graph slot " + std::to_string(slot) + " holds no graph");
    }
    return detail::status_of(cudaGraphLaunch(g.exec, state_->stream), "cudaGraphLaunch");
}

std::int64_t device_resources::recordings(std::size_t slot) const {
    return slot_of(*state_, slot).recordings;
}

status device_resources::device_seconds(const std::function<status()>& work,
                                        double& seconds) {
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    status s = detail::status_of(cudaEventCreate(&start), "cudaEventCreate");
    if (s.ok()) {
        s = detail::status_of(cudaEventCreate(&stop), "cudaEventCreate");
    }
    if (s.ok()) {
        s = detail::status_of(cudaEventRecord(start, state_->stream), "cudaEventRecord");
    }
    if (s.ok()) {
        s = work();
    }
    if (s.ok()) {
        s = detail::status_of(cudaEventRecord(stop, state_->stream), "cudaEventRecord");
    }
    if (s.ok()) {
        s = detail::status_of(cudaEventSynchronize(stop), "cudaEventSynchronize");
    }
    if (s.ok()) {
        float ms = 0.0f;
        s = detail::status_of(cudaEventElapsedTime(&ms, start, stop), "cudaEventElapsedTime");
        seconds = static_cast<double>(ms) * 1e-3;
    }
    if (start != nullptr) {
        cudaEventDestroy(start);
    }
    if (stop != nullptr) {
        cudaEventDestroy(stop);
    }
    return s;
}

// ---- device_run<D>

template <int D>
std::unique_ptr<device_run<D>> device_run<D>::create(const layout::layout<D>& fields,
                                                     std::size_t arena_bytes, status& out) {
    auto state = make_state(arena_bytes, out);
    if (state == nullptr) {
        return nullptr;
    }
    return std::unique_ptr<device_run<D>>(
        new device_run<D>(std::move(state), device_layout_of(fields)));
}

template <int D>
device_run<D>::device_run(std::unique_ptr<detail::resources_state> state,
                          const device_layout<D>& indexing)
    : device_resources(std::move(state)), indexing_(indexing) {}

template <int D>
std::size_t device_run<D>::cell_field_bytes(const layout::layout<D>& fields) {
    return carve_bytes(fields.cell_count());
}

template <int D>
std::size_t device_run<D>::face_field_bytes(const layout::layout<D>& fields, int d) {
    if (d < 0 || d >= D) {
        throw std::invalid_argument("face_field_bytes: the direction is outside 0 to D - 1");
    }
    return carve_bytes(fields.face_count(d));
}

template <int D>
device_span device_run<D>::cell_field() {
    return carve(indexing_.cell_count);
}

template <int D>
device_span device_run<D>::face_field(int d) {
    if (d < 0 || d >= D) {
        throw std::invalid_argument("face_field: the direction is outside 0 to D - 1");
    }
    return carve(indexing_.face_count[d]);
}

template device_layout<1> device_layout_of<1>(const layout::layout<1>&);
template device_layout<2> device_layout_of<2>(const layout::layout<2>&);
template class device_run<1>;
template class device_run<2>;

}  // namespace cfdcore::cuda
