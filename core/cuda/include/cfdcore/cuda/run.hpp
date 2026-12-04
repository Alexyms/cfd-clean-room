// The device's run object (Phase 6 step 7, prompt 100; ADR-018 A and F): what
// a run holds on the device, allocated once when the run is set up and freed
// when it ends.
//
// A run object owns a CUDA stream, one arena of device memory from which every
// array of the run is carved at set-up, a small pinned host buffer through
// which the host reads a stop's flags, and the CUDA graphs recorded on the run.
// Nothing is allocated after set-up: a step enqueues work on the stream and
// replays graphs. The destructor frees all of it.
//
// The device's arrays are laid out as `layout::layout<D>` lays out the host's
// (layout.hpp): a cell field row-major with direction 0 the fastest, a face
// field normal to d with n_d + 1 entries along d, the same strides per
// direction, so that an index means the same cell or face on both sides.
// `device_layout<D>` carries those strides to a kernel, its index helpers
// shared with the host (CFDCORE_SHARED).
//
// Errors follow CLAUDE.md's convention. A caller's programming error that no
// run can meet (arrays of different lengths, an arena too small for what is
// carved from it, a field asked for outside it) throws std::invalid_argument.
// A condition a run can meet, a CUDA error among them (the device's memory
// exhausted, a kernel's fault, a driver gone), is returned as a `status`
// carrying the runtime's number and message; a binding raises it as an
// exception of the core's own.
//
// The host side of this header is plain C++: it includes no CUDA header, so
// that a translation unit built by the host compiler can call it.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>

#include "cfdcore/lanes.hpp"
#include "cfdcore/layout.hpp"

// The runtime's stream type, as cuda_runtime.h declares it.
struct CUstream_st;

namespace cfdcore::cuda {

// What a device call met.
//
// ok:            nothing
// out_of_memory: the device could not give the memory asked for (another
//                process may hold it); `error` is cudaErrorMemoryAllocation
// device_error:  any other CUDA error: a launch refused, a kernel's fault
//                reported at the next synchronisation, the driver gone
enum class status_code { ok, out_of_memory, device_error };

// A device call's outcome. `error` is the CUDA runtime's error number (0 for
// none), `call` the call that met it, `message` the runtime's string for it.
struct status {
    status_code code = status_code::ok;
    int error = 0;
    std::string call;
    std::string message;
    bool ok() const { return code == status_code::ok; }
};

// An array of doubles on the device: its address there and its length. Plain
// data, copied freely; the run that carved it owns the memory, and the span is
// valid while the run is.
struct device_span {
    double* data = nullptr;
    std::size_t size = 0;
};

// A flow state resident on the device (prompt 105): its faces normal to each
// direction (m/s) and its kinematic eddy viscosity (cells, m^2/s; empty when
// laminar), arrays a device flow solve holds, which a device march copies on the
// device. Defined after device_span below.
struct flow_source;

// An array of 64-bit words on the device (counts, flags, masks).
struct device_words {
    std::int64_t* data = nullptr;
    std::size_t size = 0;
};

struct flow_source {
    device_span faces[2];
    device_span eddy_viscosity;
};

// The strides of a layout, for a kernel: plain data that a launch copies.
//
// cells:       the cell count per direction, direction 0 first
// cell_stride: the offset from a cell to its high neighbour along d, in the
//              cell field (layout::cell_stride); also the stride of the faces
//              normal to d along d (layout::face_stride)
// face_count:  the length of the face field normal to d
// cell_count:  the length of a cell field
template <int D>
struct device_layout {
    std::size_t cells[D];
    std::size_t cell_stride[D];
    std::size_t face_count[D];
    std::size_t cell_count;

    // The cell's position along direction d, 0 to cells[d] - 1.
    CFDCORE_INLINE CFDCORE_SHARED std::size_t position(int d, std::size_t cell) const {
        return (cell / cell_stride[d]) % cells[d];
    }

    // The face normal to d on the cell's low side, an index into that face
    // field: layout::low_face's expression.
    CFDCORE_INLINE CFDCORE_SHARED std::size_t low_face(int d, std::size_t cell) const {
        return cell + (cell / (cell_stride[d] * cells[d])) * cell_stride[d];
    }
};

// The strides of `fields`, read from its public accessors one direction at a
// time.
template <int D>
device_layout<D> device_layout_of(const layout::layout<D>& fields);

// The device's memory as the runtime reports it (cudaMemGetInfo), bytes.
status device_memory(std::size_t& free_bytes, std::size_t& total_bytes);

namespace detail {
struct resources_state;
}

// The stream, the arena, the pinned buffer and the graphs of a run; the part
// of a run object that does not depend on the layout. Not copyable or movable:
// spans carved from it and graphs recorded on it hold its addresses.
class device_resources {
public:
    // The bytes a carve of `count` doubles or words takes from the arena: the
    // count rounded up to whole 256-byte lines, so that every array starts on a
    // line, as cudaMalloc's own arrays do.
    static std::size_t carve_bytes(std::size_t count);

    // Makes the stream, the arena of `arena_bytes` (at least 1) and the pinned
    // buffer. Returns null with `out` set when the runtime cannot (the
    // device's memory exhausted is `out_of_memory`); `out` is ok otherwise.
    static std::unique_ptr<device_resources> create(std::size_t arena_bytes, status& out);

    virtual ~device_resources();
    device_resources(const device_resources&) = delete;
    device_resources& operator=(const device_resources&) = delete;

    // Carves `count` doubles (or words) from the arena, contents undefined.
    // Throws std::invalid_argument when the arena has fewer bytes left than
    // carve_bytes(count): the caller sized it.
    device_span carve(std::size_t count);
    device_words carve_words(std::size_t count);

    // The arena's size and the bytes carved from it so far.
    std::size_t arena_bytes() const;
    std::size_t carved_bytes() const;

    // An interval's arena (prompt 101): a second arena, made anew each time an
    // interval is set up, for what an interval holds and whose size can change
    // from one interval to the next (CLAUDE.md: every array is allocated when a
    // run or an interval is set up, none in a step). `reset_interval_arena`
    // waits for the stream, frees the previous interval arena (every span
    // carved from it is invalid after the call), clears every graph slot, since
    // a graph may hold the old arena's addresses, and makes one of `bytes` (no
    // allocation for 0). The run's destructor frees it. `carve_interval` and
    // `carve_interval_words` carve from it as `carve` does from the run's, and
    // throw std::invalid_argument when it is too small.
    status reset_interval_arena(std::size_t bytes);
    device_span carve_interval(std::size_t count);
    device_words carve_interval_words(std::size_t count);
    std::size_t interval_arena_bytes() const;

    // Copies between the host and the device on the stream, waiting for the
    // copy. Throws std::invalid_argument when the lengths differ.
    status upload(device_span to, std::span<const double> from);
    status download(device_span from, std::span<double> to);
    status upload_words(device_words to, std::span<const std::int64_t> from);
    // Through the pinned buffer, at most `pinned_words` words.
    status download_words(device_words from, std::span<std::int64_t> to);
    static constexpr std::size_t pinned_words = 64;

    // Waits for everything enqueued on the stream; a kernel's fault is
    // reported here.
    status synchronize();

    // The stream every call of the run enqueues on.
    CUstream_st* stream() const;

    // Makes this run enqueue on `owner`'s stream from the call on (prompt 105):
    // the modules a device flow solve calls (the momentum predictor, the
    // pressure correction) are built with streams of their own, and the flow's
    // graph captures their work only if they enqueue on its stream. Waits for
    // this run's own stream first; the stream is held by both runs and
    // destroyed with the last of them. A graph already recorded stays valid,
    // since a graph is launched on whatever stream `replay` names.
    status share_stream(const device_resources& owner);

    // ---- graphs (ADR-018 F)

    // A new graph slot, empty. Set-up only, like a carve.
    std::size_t add_graph();

    // Records the work `enqueue` puts on the stream as the slot's graph, unless
    // the slot holds a graph recorded on the same `key`. The key names the
    // device arrays the work reads and writes: work recorded on other arrays
    // (a field moved, another output) is recorded again, since a graph holds
    // the addresses it was recorded with. While `enqueue` runs the stream is
    // being captured: it enqueues, and must not synchronise. Throws
    // std::invalid_argument for a slot that was not added. An exception thrown
    // out of `enqueue` (a plan's refusal of its arrays, say) ends the capture
    // before it goes on, so that the stream is usable and the slot is as it was.
    status record(std::size_t slot, std::span<const device_span> key,
                  const std::function<status()>& enqueue);
    // Launches the slot's graph on the stream, without waiting. Throws
    // std::invalid_argument for an empty slot.
    status replay(std::size_t slot);
    // How many times the slot was recorded: once unless its key changed.
    std::int64_t recordings(std::size_t slot) const;

    // The seconds, on the device's clock, from before to after what `work`
    // enqueues on the stream (CUDA events recorded on either side; any wait of
    // the host's inside `work` is inside the interval).
    status device_seconds(const std::function<status()>& work, double& seconds);

    // The module's own state, for the device code of core/cuda/ alone.
    detail::resources_state& state() { return *state_; }
    const detail::resources_state& state() const { return *state_; }

protected:
    explicit device_resources(std::unique_ptr<detail::resources_state> state);

private:
    std::unique_ptr<detail::resources_state> state_;
};

// A run object on a layout: the resources and the layout's strides, with cell
// and face fields carved to its sizes.
template <int D>
class device_run : public device_resources {
public:
    // Makes the run's resources (device_resources::create) for `fields`.
    static std::unique_ptr<device_run> create(const layout::layout<D>& fields,
                                              std::size_t arena_bytes, status& out);

    // The bytes one cell field, and one face field normal to d, take from the
    // arena.
    static std::size_t cell_field_bytes(const layout::layout<D>& fields);
    static std::size_t face_field_bytes(const layout::layout<D>& fields, int d);

    // A cell field and a face field normal to d, carved at set-up. Throws
    // std::invalid_argument for a d outside 0 to D - 1, or an arena too small.
    device_span cell_field();
    device_span face_field(int d);

    // The layout's strides, for a kernel.
    const device_layout<D>& indexing() const { return indexing_; }

private:
    device_run(std::unique_ptr<detail::resources_state> state, const device_layout<D>& indexing);
    device_layout<D> indexing_;
};

}  // namespace cfdcore::cuda
