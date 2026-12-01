// The march on the device (Phase 6 step 7, prompt 102; ADR-018 B, C, F and K,
// 5): the CPU core's `march::run<2>` (cfdcore/march.hpp) bit for bit, the class
// fields, the budgets, the arrival maps and the recovery fields resident on the
// device from `restore` to the run's end.
//
// A step is every class's step (cuda/transport.hpp, its classes-together form:
// every class in one launch per kernel), then the step's observation as
// `march::run::observe` makes it: the step count and time, the sensors'
// readings and their channels in `monitor.channel_sums`' order, the channel
// fields, the arrival maps, each class's free-area mean and the recovery's
// fields and times, and the hold. A chunk of steps is one CUDA graph launch: a
// while node over the steps, each step's solves a while node nested in it,
// which runs while any class sweeps; the stops a step can make (a class's
// refusal or breach, the hold, the chunk's or the interval's end) are read on
// the device. The host waits for a chunk's launch and its report, then copies
// the chunk's rows (each step's count, time, budgets, readings, channels,
// means, sweeps and cap flags) once and waits for the copy. An interval's data (its conditions, faces, eddy viscosity and
// sources) cross once per interval, as the CPU core's march takes them; a
// checkpoint, a frame and the end read the fields back.
//
// A breach or a refusal stops the march in the step and class it is met, as on
// the CPU core: the classes before the failing one have taken the step, the
// failing class has on a breach and has booked its source, inflow and outflow
// on a refused bound, and the classes after it have not. The device steps the
// classes together, so the classes after the failing one are put back as the
// step found them (their fields and budgets), and the state is the CPU core's.
//
// Errors are the CPU core's: what its march throws std::invalid_argument for,
// this one throws for, with the same message; a refusal is its
// `transport::refusal`; a CUDA error is a `cuda::status`.

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "cfdcore/cuda/run.hpp"
#include "cfdcore/cuda/transport.hpp"
#include "cfdcore/march.hpp"
#include "cfdcore/scalar.hpp"
#include "cfdcore/transport.hpp"

namespace cfdcore::cuda::march {

namespace host = cfdcore::march;

// The march graph's shape (prompt 102's measured choices). Every shape gives
// the same bits.
//
// outer_while: a chunk's steps are one graph launch, a while node over them;
//              otherwise the host launches a graph of one step per step
// sums:        how each batch of the step's sums is made (transport.hpp's
//              sums_form): a terms kernel and the leaves (the default), the
//              leaves forming their terms, or prompt 101's three kernels
struct shape {
    bool outer_while = true;
    cfdcore::cuda::transport::sums_form sums = cfdcore::cuda::transport::sums_form::terms_kernel;
};

// The nodes of the march's graph, as last recorded: a step's outside the
// solves' while node (that node counted), and one iteration's in its body.
struct graph_nodes {
    std::int64_t per_step = 0;
    std::int64_t per_iteration = 0;
};

// The recovery tracker's state, as cfdcore::recovery::tracker holds it.
struct recovery_state {
    std::vector<double> last_above;
    std::vector<double> sensor_time;
    std::vector<double> mean_time;
    std::vector<double> class_since;
    double room_since = 0.0;
    double t = 0.0;
};

class run {
public:
    // A run on a scheme's grid (which must outlive it) with the transport's
    // spacings, keys and physics and the monitor's setup, as the CPU core's
    // run takes them, and room for `chunk` (at least 1) steps between two
    // waits. Returns null with `out` set when the device cannot hold it.
    // Throws std::invalid_argument as the CPU core's run throws.
    static std::unique_ptr<run> create(const scalar::scheme<2>& scheme,
                                       const cfdcore::transport::geometry<2>& spacing,
                                       const cfdcore::transport::settings& keys,
                                       std::vector<cfdcore::transport::class_physics> physics,
                                       host::monitor_setup monitor, std::size_t chunk,
                                       status& out);

    ~run();
    run(const run&) = delete;
    run& operator=(const run&) = delete;

    std::size_t classes() const;
    std::size_t sensors() const;
    bool has_recovery() const;
    std::size_t chunk() const;

    // The free area, m^2 per unit depth, formed as the CPU core's run forms it.
    double free_area() const;

    // The whole resident state, as the CPU core's restore sets it; every
    // interval cleared. Throws std::invalid_argument as it throws.
    status restore(const host::resident& state);

    // An interval and its plan, as the CPU core's interval sets them: a
    // refusal of set_interval or set_step in `refused`, nothing kept. Throws
    // std::invalid_argument as it throws.
    status interval(const std::vector<cfdcore::transport::conditions<2>>& each,
                    const cfdcore::transport::interval_input<2>& input, const host::plan& p,
                    cfdcore::transport::refusal& refused);

    // The steps left in the interval: 0 without one.
    std::size_t remaining() const;

    // At most n steps of the interval, as the CPU core's march takes them, each
    // written to `out`'s next row; `result` as it returns it. Launched a chunk
    // at a time, each launch waited for with its report and its rows' copy.
    // Throws std::invalid_argument as it throws.
    status march(std::size_t n, const host::rows& out, host::result& result);

    // The resident state read back: the class fields [classes, cells], class
    // k's budget, the arrival maps [events, channels, cells] and their last
    // update's time, the recovery's state (empty arrays without a recovery).
    status fields(std::span<double> out);
    status budget_of(std::size_t k, cfdcore::transport::budget& out);
    status maps(std::vector<double>& first_above, double& t);
    status recovery(recovery_state& out);
    std::int64_t step() const;
    double time() const;
    bool held() const;

    // Each class's record of the last step the march took (the CPU core's
    // step_record of that class's step: its sweeps, cap flag, leftover, bound,
    // accumulated leftover, supply and leftovers formed), read from the device,
    // one per class. After a breach or a refusal, the records of the step it
    // stopped in, as far as each class's step went.
    status last_records(std::vector<cfdcore::transport::step_record>& out);

    // The graph's shape for the steps that follow (recorded again).
    void set_shape(const shape& s);
    shape current_shape() const;
    // The nodes of the graph as last recorded, and how many times it has been
    // recorded.
    graph_nodes nodes() const;
    std::int64_t recordings() const;

    // The run object, for timing (device_seconds) and the memory it holds.
    device_run<2>& device();

    struct state;

private:
    explicit run(std::unique_ptr<state> s);
    std::unique_ptr<state> state_;
};

}  // namespace cfdcore::cuda::march
