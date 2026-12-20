// The march on the device (march.hpp).
//
// A chunk is one graph: the entry kernel, then a while node over the chunk's
// steps whose body is the classes-together step (transport_internal.cuh), the
// step's close and the observation of its cells. The step's close is one
// thread: it finds the first class whose step refused or breached, and either
// puts back the classes after it, or counts the step, forms its time, reads the
// sensors and their channels, the means and the recovery's times and the hold,
// writes the step's row and decides whether the next step is taken. The
// observation of the cells (the channel fields, the arrival maps and the local
// recovery field) is a kernel over every channel's cells, which puts back the
// fields of the classes after a failing one instead when the step failed.

#include "cfdcore/cuda/march.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include "cfdcore/arrival.hpp"
#include "cfdcore/channels.hpp"
#include "cfdcore/cuda/transport.hpp"
#include "cfdcore/march_cells.hpp"
#include "cfdcore/recovery.hpp"
#include "cfdcore/reduce.hpp"
#include "run_internal.cuh"
#include "transport_internal.cuh"

namespace cfdcore::cuda::march {

namespace {

namespace together = cfdcore::cuda::transport::internal;
using lanes::mask;
using march_cells::not_set;

// The march's words on the device.
enum word : std::size_t {
    m_run,     // whether the next step is taken (the classes-together step reads it)
    m_asked,   // the steps the launch is asked for
    m_taken,   // the steps the launch has taken
    m_step,    // the run's step count
    m_i,       // the step within the interval's plan
    m_steps,   // the plan's steps
    m_phase,   // what the step's cells do: 0 nothing, 1 the observation, 2 put back
    words_count = 8
};

// The march's reals on the device.
enum real : std::size_t {
    x_t,           // the run's time, s
    x_t_start,     // the plan's start, s
    x_t_end,       // the plan's end, s
    x_dt,          // the plan's step, s
    x_maps_t,      // the arrival maps' last update, s
    x_rec_t,       // the recovery's last update, s
    x_room_since,  // since when the room has been within spec, s
    x_hold,        // the hold, s (0 without one)
    reals_count = 8
};

// What a launch leaves for the host: the failing class's refusal and record
// (the code 0 for none), the steps taken, the hold, the step count, the step
// within the plan and the time.
enum report_at : std::size_t {
    rp_code,
    rp_class,
    rp_value,
    rp_other,
    rp_record,  // together::record_size values
    rp_taken = 12,
    rp_held,
    rp_step,
    rp_i,
    rp_t,
    report_size = 32
};
static_assert(std::size_t{rp_record} + together::record_size == std::size_t{rp_taken});

// What the march's kernels read, by value.
struct march_args {
    std::int64_t* words;
    double* reals;
    double* report;
    double* rows;
    std::size_t classes;
    std::size_t cells;
    std::size_t sensor_count;
    std::size_t events;
    std::size_t row_size;
    const std::int64_t* sensors;       // each sensor's cell
    const std::int64_t* member_start;  // channel k's members at [start[k], start[k + 1])
    const std::int64_t* members;
    const double* thresholds;
    const double* onsets;
    const std::int64_t* live;  // the non-SOLID cells' masks
    double* first_above;       // [events, channels, cells]
    double* readings;          // [classes, sensors]
    double* channel_readings;  // [channels, sensors]
    std::int64_t* put_back;    // per class: put back after a failing class
    // The recovery's (null without one).
    bool recovery;
    bool has_hold;
    double free_area;
    const double* targets;
    const std::int64_t* defined;
    double* last_above;   // [channels, cells]
    double* sensor_time;  // [classes, sensors]
    double* mean_time;    // [classes]
    double* class_since;  // [channels]
    double* means;        // [classes]
    // The chunk's while node, set when `set_outer` (the graph's while form).
    cudaGraphConditionalHandle outer;
    bool set_outer;
};

__device__ __forceinline__ std::size_t thread_index() {
    return blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
}

// A class's report and words cleared for the next step.
__device__ __forceinline__ void clear_class(const together::together_view& v, std::size_t k) {
    double* report = v.reports + k * v.report_stride;
    report[together::rep_code] = 0.0;
    report[together::rep_class] = 0.0;
    report[together::rep_taken] = 0.0;
    report[together::rep_value] = 0.0;
    report[together::rep_other] = 0.0;
    std::int64_t* w = v.words + k * together::words_count;
    w[together::w_go] = 0;
    w[together::w_solve] = 0;
    w[together::w_loop] = 0;
}

// The run's state into the report.
__device__ __forceinline__ void report_state(const march_args& m, bool held) {
    m.report[rp_taken] = static_cast<double>(m.words[m_taken]);
    m.report[rp_held] = held ? 1.0 : 0.0;
    m.report[rp_step] = static_cast<double>(m.words[m_step]);
    m.report[rp_i] = static_cast<double>(m.words[m_i]);
    m.report[rp_t] = m.reals[x_t];
}

// Whether the hold holds (the CPU core's `run::held`).
__device__ __forceinline__ bool hold_holds(const march_args& m) {
    return m.recovery &&
           march_cells::held_at(m.has_hold, m.reals[x_hold], m.reals[x_room_since],
                                m.reals[x_rec_t]);
}

// A launch's start: nothing taken, every class cleared, the first step taken
// when steps are asked for and the hold does not hold (the CPU core's march
// returns at once when it holds). One thread.
__global__ void entry_kernel(march_args m, together::together_view v) {
    std::int64_t* w = m.words;
    w[m_taken] = 0;
    w[m_phase] = 0;
    for (std::size_t k = 0; k < v.classes; ++k) {
        clear_class(v, k);
    }
    for (std::size_t r = 0; r < rp_taken; ++r) {
        m.report[r] = 0.0;
    }
    const bool held = hold_holds(m);
    w[m_run] = w[m_asked] > 0 && !held ? 1 : 0;
    report_state(m, held);
    if (m.set_outer) {
        cudaGraphSetConditional(m.outer, w[m_run] != 0 ? 1u : 0u);
    }
}

// The step's close (one thread), after every class's step: the stop a class
// made, or the step counted and observed at its sensors, its row written.
__global__ void close_step_kernel(march_args m, together::together_view v) {
    std::int64_t* w = m.words;
    if (w[m_run] == 0) {
        w[m_phase] = 0;
        if (m.set_outer) {
            cudaGraphSetConditional(m.outer, 0u);
        }
        return;
    }
    const std::size_t c = v.classes;
    const std::size_t s = m.sensor_count;
    // The first class whose step refused or breached: the CPU core's march
    // stops there, the classes after it not stepped.
    std::size_t f = c;
    for (std::size_t k = 0; k < c; ++k) {
        if (v.reports[k * v.report_stride + together::rep_code] != 0.0) {
            f = k;
            break;
        }
    }
    if (f < c) {
        const double* rep = v.reports + f * v.report_stride;
        m.report[rp_code] = rep[together::rep_code];
        m.report[rp_class] = static_cast<double>(f);
        m.report[rp_value] = rep[together::rep_value];
        m.report[rp_other] = rep[together::rep_other];
        // The record a breach carries; a refusal's is the CPU core's untouched one.
        const bool breach =
            rep[together::rep_code] == static_cast<double>(cfdcore::transport::status::breach);
        const double* record = rep + together::report_head;
        double* out = m.report + rp_record;
        const cfdcore::transport::step_record none;
        out[together::rec_sweeps] =
            breach ? record[together::rec_sweeps] : static_cast<double>(none.sweeps);
        out[together::rec_converged] =
            breach ? record[together::rec_converged] : (none.converged ? 1.0 : 0.0);
        out[together::rec_leftover] = breach ? record[together::rec_leftover] : none.leftover;
        out[together::rec_bound] = breach ? record[together::rec_bound] : none.bound;
        out[together::rec_accumulated] =
            breach ? record[together::rec_accumulated] : none.accumulated;
        out[together::rec_supplied] = breach ? record[together::rec_supplied] : none.supplied;
        out[together::rec_sums] =
            breach ? record[together::rec_sums] : static_cast<double>(none.leftover_sums);
        // The classes after it that took the step are put back: their budgets
        // here, their fields by the cells' kernel.
        for (std::size_t k = 0; k < c; ++k) {
            const bool back = k > f && v.words[k * together::words_count + together::w_go] != 0;
            m.put_back[k] = back ? 1 : 0;
            if (back) {
                for (std::size_t b = 0; b < together::budget_size; ++b) {
                    v.budgets[k * together::budget_size + b] =
                        v.saved[k * together::budget_size + b];
                }
            }
        }
        w[m_phase] = 2;
        w[m_run] = 0;
        report_state(m, hold_holds(m));
        if (m.set_outer) {
            cudaGraphSetConditional(m.outer, 0u);
        }
        return;
    }
    // The step's count and time (`IntervalPlan.time`: the interval's end exactly
    // at its last step).
    const std::int64_t i = w[m_i] + 1;
    w[m_i] = i;
    w[m_step] = w[m_step] + 1;
    const double t = i == w[m_steps] ? m.reals[x_t_end]
                                     : m.reals[x_t_start] + static_cast<double>(i) * m.reals[x_dt];
    m.reals[x_t] = t;
    // The readings and their channels, as `observe` reads them.
    for (std::size_t k = 0; k < c; ++k) {
        for (std::size_t j = 0; j < s; ++j) {
            m.readings[k * s + j] = v.fields[k][m.sensors[j]];
        }
    }
    for (std::size_t k = 0; k < c; ++k) {
        for (std::size_t j = 0; j < s; ++j) {
            double total = 0.0;
            for (std::int64_t at = m.member_start[k]; at < m.member_start[k + 1]; ++at) {
                total = march_cells::channel_add(total, m.readings[m.members[at] * s + j]);
            }
            m.channel_readings[k * s + j] = total;
        }
    }
    m.reals[x_maps_t] = t;
    if (m.recovery) {
        // `[b.current / self.free_area for b in solver.budget]`.
        for (std::size_t k = 0; k < c; ++k) {
            m.means[k] = v.budgets[k * together::budget_size + together::b_current] / m.free_area;
        }
        bool room = true;
        for (std::size_t k = 0; k < c; ++k) {
            bool within = true;
            for (std::size_t j = 0; j < s; ++j) {
                within = within && m.channel_readings[k * s + j] < m.thresholds[k];
            }
            room = room && within;
            m.class_since[k] = march_cells::since_after(within, m.class_since[k], t);
        }
        m.reals[x_room_since] = march_cells::since_after(room, m.reals[x_room_since], t);
        for (std::size_t k = 0; k < c; ++k) {
            const bool defined = m.defined[k] != 0;
            for (std::size_t j = 0; j < s; ++j) {
                double& when = m.sensor_time[k * s + j];
                when = march_cells::hundred_to_one(m.readings[k * s + j], m.targets[k], defined,
                                                   when, t);
            }
            m.mean_time[k] =
                march_cells::hundred_to_one(m.means[k], m.targets[k], defined, m.mean_time[k], t);
        }
        m.reals[x_rec_t] = t;
    }
    // The step's row: the count, the time, each class's budget terms (NaN for a
    // term not set), readings, channels, means, sweeps and cap flags.
    double* row = m.rows + static_cast<std::size_t>(w[m_taken]) * m.row_size;
    row[0] = static_cast<double>(w[m_step]);
    row[1] = t;
    double* at = row + 2;
    for (std::size_t k = 0; k < c; ++k) {
        const double* b = v.budgets + k * together::budget_size;
        at[0] = b[together::b_initial_set] != 0.0 ? b[together::b_initial] : not_set();
        at[1] = b[together::b_inflow];
        at[2] = b[together::b_outflow];
        at[3] = b[together::b_source];
        for (std::size_t slot = 0; slot < cfdcore::transport::slots; ++slot) {
            at[4 + slot] = b[together::b_deposited + slot];
        }
        at[8] = b[together::b_current_set] != 0.0 ? b[together::b_current] : not_set();
        at[9] = b[together::b_leftover];
        at[10] = b[together::b_leftover_absolute];
        at += cfdcore::march::budget_terms;
    }
    for (std::size_t r = 0; r < c * s; ++r) {
        at[r] = m.readings[r];
    }
    at += c * s;
    for (std::size_t r = 0; r < c * s; ++r) {
        at[r] = m.channel_readings[r];
    }
    at += c * s;
    if (m.recovery) {
        for (std::size_t k = 0; k < c; ++k) {
            at[k] = m.means[k];
        }
        at += c;
    }
    for (std::size_t k = 0; k < c; ++k) {
        const double* record = v.reports + k * v.report_stride + together::report_head;
        at[k] = record[together::rec_sweeps];
        at[c + k] = record[together::rec_converged];
    }
    w[m_taken] = w[m_taken] + 1;
    w[m_phase] = 1;
    for (std::size_t k = 0; k < c; ++k) {
        clear_class(v, k);
    }
    const bool held = hold_holds(m);
    w[m_run] = w[m_taken] < w[m_asked] && !held ? 1 : 0;
    report_state(m, held);
    if (m.set_outer) {
        cudaGraphSetConditional(m.outer, w[m_run] != 0 ? 1u : 0u);
    }
}

// The step's cells, channel k's on grid row k: the channel's value at the cell
// (its members added in order), the started events' arrival maps and the local
// recovery field, as `observe` updates them; or, after a failing class, the
// fields of the classes after it put back.
__global__ void observe_cells_kernel(march_args m, together::together_view v) {
    const std::size_t i = thread_index();
    const std::size_t k = blockIdx.y;
    const std::int64_t phase = m.words[m_phase];
    if (i >= m.cells || phase == 0) {
        return;
    }
    if (phase == 2) {
        if (m.put_back[k] != 0) {
            v.fields[k][i] = v.held[k][i];
        }
        return;
    }
    const double t = m.reals[x_t];
    const bool started = m.events > 0 && m.onsets[0] <= t;
    if (!started && !m.recovery) {
        return;
    }
    double sum = 0.0;
    for (std::int64_t at = m.member_start[k]; at < m.member_start[k + 1]; ++at) {
        sum = march_cells::channel_add(sum, v.fields[m.members[at]][i]);
    }
    const mask live = static_cast<mask>(m.live[i]);
    const double threshold = m.thresholds[k];
    // `np.flatnonzero(onsets <= t)`: the started events, in order.
    for (std::size_t e = 0; e < m.events && m.onsets[e] <= t; ++e) {
        double* map = m.first_above + (e * m.classes + k) * m.cells;
        map[i] = march_cells::arrival_value(sum, threshold, live, t, map[i]);
    }
    if (m.recovery) {
        double* last = m.last_above + k * m.cells;
        last[i] = march_cells::recovery_value(sum, threshold, live, t, last[i]);
    }
}

[[noreturn]] void refuse(const std::string& why) {
    throw std::invalid_argument("march: " + why);
}

void require_length(std::size_t got, std::size_t expected, const char* what) {
    if (got != expected) {
        refuse(std::string(what) + " does not have the length the run needs");
    }
}

void require_rows(std::size_t got, std::size_t needed, const char* what) {
    if (got < needed) {
        refuse(std::string(what) + " holds fewer rows than the steps asked for");
    }
}

// A host buffer of pinned memory, freed with the run.
struct pinned_doubles {
    double* data = nullptr;
    std::size_t size = 0;
    ~pinned_doubles() {
        if (data != nullptr) {
            cudaFreeHost(data);
        }
    }
};

}  // namespace

struct run::state {
    const scalar::scheme<2>* scheme = nullptr;
    std::unique_ptr<transport::solver> solver;
    std::size_t classes = 0;
    std::size_t cells = 0;
    std::size_t sensors = 0;
    std::size_t events = 0;
    std::size_t chunk = 1;
    std::size_t row_size = 0;
    bool recovery = false;
    bool has_hold = false;
    double hold = 0.0;
    double free_area = 0.0;
    // The device's arrays, carved from the solver's run.
    device_words words, sensor_cells, member_start, members, live, defined, put_back;
    device_span reals, report, rows, thresholds, onsets, targets, first_above, last_above,
        sensor_time, mean_time, class_since, readings, channel_readings, means;
    // The host's pinned copies of the report and the rows, and the word the
    // launch is asked for.
    pinned_doubles pinned_report, pinned_rows;
    std::int64_t* pinned_asked = nullptr;
    // The host's copy of the run's position.
    bool restored = false;
    bool interval = false;
    std::int64_t handovers = 0;
    host::plan plan{};
    std::int64_t i = 0;
    std::int64_t step = 0;
    double t = 0.0;
    bool held = false;
    // The graph.
    shape form;
    std::size_t slot = 0;
    graph_nodes nodes;
    // The step graph's arguments, for the entry kernel launched alone (the
    // per-step form).
    march_args args{};
    together::together_view view{};

    state() = default;
    state(const state&) = delete;
    state& operator=(const state&) = delete;
    ~state() {
        if (pinned_asked != nullptr) {
            cudaFreeHost(pinned_asked);
        }
    }
};

namespace {

// The bytes the march carves beside the solver's.
std::size_t march_bytes(std::size_t classes, std::size_t cells, std::size_t sensors,
                        std::size_t events, std::size_t members, bool recovery,
                        std::size_t chunk, std::size_t row_size) {
    const auto b = [](std::size_t n) { return device_resources::carve_bytes(n); };
    return b(words_count) + b(reals_count) + b(report_size) + b(chunk * row_size) + b(classes) +
           b(events) + b(classes) + b(classes) + b(events * classes * cells) +
           b(recovery ? classes * cells : 0) + 3 * b(classes * sensors) + 3 * b(classes) +
           b(sensors) + b(classes + 1) + b(members) + b(cells) + b(classes) + b(classes);
}

// The values of a row: the count, the time, the budgets, the readings and the
// channels, the means with a recovery, the sweeps and the cap flags.
std::size_t row_size_of(std::size_t classes, std::size_t sensors, bool recovery) {
    return 2 + classes * cfdcore::march::budget_terms + 2 * classes * sensors +
           (recovery ? classes : 0) + 2 * classes;
}

}  // namespace

run::run(std::unique_ptr<state> s) : state_(std::move(s)) {}
run::~run() = default;

std::unique_ptr<run> run::create(const scalar::scheme<2>& scheme,
                                 const cfdcore::transport::geometry<2>& spacing,
                                 const cfdcore::transport::settings& keys,
                                 std::vector<cfdcore::transport::class_physics> physics,
                                 host::monitor_setup monitor, std::size_t chunk, status& out) {
    if (chunk == 0) {
        throw std::invalid_argument("device march: a chunk holds at least one step");
    }
    const grid::grid<2>& g = scheme.mesh();
    const std::size_t classes = physics.size();
    const std::size_t cells = g.fields().cell_count();
    const std::size_t sensors = monitor.sensors.size();
    const std::size_t events = monitor.onsets.size();
    std::size_t members = 0;
    for (const auto& m : monitor.channels) {
        members += m.size();
    }
    const bool recovery = monitor.recovery.has_value();
    const std::size_t row_size = row_size_of(classes, sensors, recovery);
    auto s = std::make_unique<state>();
    s->scheme = &scheme;
    // The solver first, so that the transport's refusals come first, as the
    // CPU core's run makes its solver first.
    s->solver = transport::solver::create(
        scheme, spacing, keys, std::move(physics), 1, out, true,
        march_bytes(classes, cells, sensors, events, members, recovery, chunk, row_size));
    if (s->solver == nullptr) {
        return nullptr;
    }
    // The CPU core's checks of the monitor's setup, in its order, by its own
    // objects: the lists, the channels, the maps and the recovery's tracker.
    if (monitor.channels.size() != classes || monitor.thresholds.size() != classes) {
        refuse("the channels and thresholds are not one per class");
    }
    for (const std::size_t cell : monitor.sensors) {
        if (cell >= cells) {
            refuse("a sensor's cell is outside the grid");
        }
    }
    if (recovery && monitor.recovery->thresholds != monitor.thresholds) {
        refuse("the recovery's thresholds are not the run's");
    }
    const cfdcore::channels::set channel_set(monitor.channels);
    { const cfdcore::arrival::maps<2> check(g, monitor.thresholds, monitor.onsets); }
    if (recovery) {
        const cfdcore::recovery::tracker<2> check(g, *monitor.recovery, sensors);
        s->has_hold = monitor.recovery->hold.has_value();
        s->hold = monitor.recovery->hold.value_or(0.0);
    }
    s->classes = classes;
    s->cells = cells;
    s->sensors = sensors;
    s->events = events;
    s->chunk = chunk;
    s->row_size = row_size;
    s->recovery = recovery;
    // `np.outer(dy, dx)[live].sum()`, as the CPU core's run forms it.
    const auto volumes = s->solver->host_solver().volumes();
    std::vector<double> live_volumes;
    std::vector<std::int64_t> live(cells);
    for (std::size_t i = 0; i < cells; ++i) {
        live[i] = static_cast<std::int64_t>(g.solid(i) ? lanes::none : lanes::all);
        if (!g.solid(i)) {
            live_volumes.push_back(volumes[i]);
        }
    }
    s->free_area = reduce::pairwise_sum(live_volumes);
    // The host's pinned buffers.
    out = detail::status_of(cudaMallocHost(&s->pinned_report.data, report_size * sizeof(double)),
                            "cudaMallocHost");
    s->pinned_report.size = s->pinned_report.data != nullptr ? std::size_t{report_size} : 0;
    if (out.ok()) {
        out = detail::status_of(
            cudaMallocHost(&s->pinned_rows.data, chunk * row_size * sizeof(double)),
            "cudaMallocHost");
        s->pinned_rows.size = s->pinned_rows.data != nullptr ? chunk * row_size : 0;
    }
    if (out.ok()) {
        out = detail::status_of(cudaMallocHost(&s->pinned_asked, sizeof(std::int64_t)),
                                "cudaMallocHost");
    }
    if (!out.ok()) {
        return nullptr;
    }
    // The device's arrays.
    device_run<2>& r = s->solver->run();
    s->words = r.carve_words(words_count);
    s->reals = r.carve(reals_count);
    s->report = r.carve(report_size);
    s->rows = r.carve(chunk * row_size);
    s->thresholds = r.carve(classes);
    s->onsets = r.carve(events);
    s->targets = r.carve(classes);
    s->means = r.carve(classes);
    s->first_above = r.carve(events * classes * cells);
    s->last_above = r.carve(recovery ? classes * cells : 0);
    s->sensor_time = r.carve(classes * sensors);
    s->readings = r.carve(classes * sensors);
    s->channel_readings = r.carve(classes * sensors);
    s->mean_time = r.carve(classes);
    s->class_since = r.carve(classes);
    s->defined = r.carve_words(classes);
    s->sensor_cells = r.carve_words(sensors);
    s->member_start = r.carve_words(classes + 1);
    s->members = r.carve_words(members);
    s->live = r.carve_words(cells);
    s->put_back = r.carve_words(classes);
    std::vector<std::int64_t> start(classes + 1, 0), flat, sensor_words, defined(classes, 0);
    for (std::size_t k = 0; k < classes; ++k) {
        for (const std::size_t j : channel_set.members(k)) {
            flat.push_back(static_cast<std::int64_t>(j));
        }
        start[k + 1] = static_cast<std::int64_t>(flat.size());
    }
    for (const std::size_t cell : monitor.sensors) {
        sensor_words.push_back(static_cast<std::int64_t>(cell));
    }
    std::vector<double> targets(classes, 0.0);
    if (recovery) {
        for (std::size_t k = 0; k < classes; ++k) {
            targets[k] = monitor.recovery->target[k];
            defined[k] = monitor.recovery->defined[k] ? 1 : 0;
        }
    }
    const std::pair<device_span, const std::vector<double>*> doubles[] = {
        {s->thresholds, &monitor.thresholds}, {s->onsets, &monitor.onsets}, {s->targets, &targets}};
    for (const auto& [to, from] : doubles) {
        if (out.ok() && to.size > 0) {
            out = r.upload(to, *from);
        }
    }
    const std::pair<device_words, const std::vector<std::int64_t>*> words[] = {
        {s->sensor_cells, &sensor_words}, {s->member_start, &start}, {s->members, &flat},
        {s->live, &live}, {s->defined, &defined}};
    for (const auto& [to, from] : words) {
        if (out.ok() && to.size > 0) {
            out = r.upload_words(to, *from);
        }
    }
    if (out.ok()) {
        out = r.upload_words(s->words, std::vector<std::int64_t>(words_count, 0));
    }
    if (out.ok()) {
        out = r.upload(s->reals, std::vector<double>(reals_count, 0.0));
    }
    if (out.ok()) {
        out = r.upload(s->report, std::vector<double>(report_size, 0.0));
    }
    if (!out.ok()) {
        return nullptr;
    }
    march_args& m = s->args;
    m.words = s->words.data;
    m.reals = s->reals.data;
    m.report = s->report.data;
    m.rows = s->rows.data;
    m.classes = classes;
    m.cells = cells;
    m.sensor_count = sensors;
    m.events = events;
    m.row_size = row_size;
    m.sensors = s->sensor_cells.data;
    m.member_start = s->member_start.data;
    m.members = s->members.data;
    m.thresholds = s->thresholds.data;
    m.onsets = s->onsets.data;
    m.live = s->live.data;
    m.first_above = s->first_above.data;
    m.readings = s->readings.data;
    m.channel_readings = s->channel_readings.data;
    m.put_back = s->put_back.data;
    m.recovery = recovery;
    m.has_hold = s->has_hold;
    m.free_area = s->free_area;
    m.targets = s->targets.data;
    m.defined = s->defined.data;
    m.last_above = s->last_above.data;
    m.sensor_time = s->sensor_time.data;
    m.mean_time = s->mean_time.data;
    m.class_since = s->class_since.data;
    m.means = s->means.data;
    s->view = together::view_of(*s->solver);
    s->slot = r.add_graph();
    return std::unique_ptr<run>(new run(std::move(s)));
}

std::size_t run::classes() const { return state_->classes; }
std::size_t run::sensors() const { return state_->sensors; }
bool run::has_recovery() const { return state_->recovery; }
std::size_t run::chunk() const { return state_->chunk; }
double run::free_area() const { return state_->free_area; }
std::int64_t run::step() const { return state_->step; }
double run::time() const { return state_->t; }
bool run::held() const { return state_->held; }
device_run<2>& run::device() { return state_->solver->run(); }

std::int64_t run::handovers() const { return state_->handovers; }

std::size_t run::remaining() const {
    return state_->interval ? static_cast<std::size_t>(state_->plan.steps - state_->i) : 0;
}

status run::restore(const host::resident& r) {
    state& s = *state_;
    require_length(r.fields.size(), s.classes * s.cells, "the class fields");
    require_length(r.budgets.size(), s.classes, "the budgets");
    require_length(r.first_above.size(), s.events * s.classes * s.cells, "the arrival maps");
    if (!s.recovery) {
        if (!r.last_above.empty() || !r.sensor_time.empty() || !r.mean_time.empty() ||
            !r.class_since.empty()) {
            refuse("recovery fields given to a run without a recovery");
        }
    } else {
        // recovery::tracker::restore's checks, with its messages.
        const auto check = [](std::size_t got, std::size_t expected, const char* what) {
            if (got != expected) {
                throw std::invalid_argument(std::string("recovery: ") + what +
                                            " does not have the length the tracker needs");
            }
        };
        check(r.last_above.size(), s.classes * s.cells, "last_above");
        check(r.sensor_time.size(), s.classes * s.sensors, "sensor_time");
        check(r.mean_time.size(), s.classes, "mean_time");
        check(r.class_since.size(), s.classes, "class_since");
    }
    device_run<2>& run = s.solver->run();
    status st;
    for (std::size_t k = 0; st.ok() && k < s.classes; ++k) {
        st = s.solver->upload(s.solver->field(k), r.fields.subspan(k * s.cells, s.cells));
    }
    if (st.ok()) {
        st = s.solver->set_budgets(r.budgets);
    }
    if (st.ok() && s.first_above.size > 0) {
        st = run.upload(s.first_above, r.first_above);
    }
    std::vector<double> reals(reals_count, 0.0);
    reals[x_t] = r.t;
    reals[x_maps_t] = r.arrival_t;
    reals[x_hold] = s.hold;
    if (s.recovery) {
        if (st.ok()) {
            st = run.upload(s.last_above, r.last_above);
        }
        if (st.ok() && s.sensor_time.size > 0) {
            st = run.upload(s.sensor_time, r.sensor_time);
        }
        if (st.ok()) {
            st = run.upload(s.mean_time, r.mean_time);
        }
        if (st.ok()) {
            st = run.upload(s.class_since, r.class_since);
        }
        reals[x_room_since] = r.room_since;
        reals[x_rec_t] = r.recovery_t;
    }
    if (st.ok()) {
        st = run.upload(s.reals, reals);
    }
    std::vector<std::int64_t> words(words_count, 0);
    words[m_step] = r.step;
    if (st.ok()) {
        st = run.upload_words(s.words, words);
    }
    if (!st.ok()) {
        return st;
    }
    s.step = r.step;
    s.t = r.t;
    s.held = s.recovery && march_cells::held_at(s.has_hold, s.hold, r.room_since, r.recovery_t);
    s.restored = true;
    s.interval = false;
    return {};
}

status run::interval(const std::vector<cfdcore::transport::conditions<2>>& each,
                     const cfdcore::transport::interval_input<2>& input, const host::plan& p,
                     cfdcore::transport::refusal& refused,
                     const flow_source* source) {
    state& s = *state_;
    if (!s.restored) {
        refuse("an interval before the state is restored");
    }
    if (p.steps < 1 || p.first < 0 || p.first >= p.steps) {
        refuse("the plan's first step is not in [0, steps)");
    }
    s.interval = false;
    status st = s.solver->set_interval(each, input, refused, source);
    if (!st.ok() || !refused.ok()) {
        return st;
    }
    if (source != nullptr) {
        ++s.handovers;
    }
    st = s.solver->set_step(p.dt, refused);
    if (!st.ok() || !refused.ok()) {
        return st;
    }
    // The plan on the device: the step within it, its steps, its times.
    device_run<2>& run = s.solver->run();
    std::vector<std::int64_t> words(words_count, 0);
    st = run.download_words(s.words, words);
    if (st.ok()) {
        words[m_i] = p.first;
        words[m_steps] = p.steps;
        st = run.upload_words(s.words, words);
    }
    std::vector<double> reals(reals_count, 0.0);
    if (st.ok()) {
        st = run.download(s.reals, reals);
    }
    if (st.ok()) {
        reals[x_t_start] = p.t_start;
        reals[x_t_end] = p.t_end;
        reals[x_dt] = p.dt;
        st = run.upload(s.reals, reals);
    }
    if (!st.ok()) {
        return st;
    }
    s.plan = p;
    s.i = p.first;
    s.interval = true;
    return {};
}

namespace {

// Builds the march's graph in `form` into its slot: the entry kernel and a
// while node over the steps (outer_while), or one step (the per-step form,
// whose entry kernel is launched alone).
status build_graph(run::state& s) {
    device_run<2>& r = s.solver->run();
    cudaStream_t stream = r.stream();
    cudaGraph_t root = nullptr;
    status st = detail::status_of(cudaGraphCreate(&root, 0), "cudaGraphCreate");
    if (!st.ok()) {
        return st;
    }
    detail::graph_owner owner(root);
    detail::graph_builder build(stream);
    march_args m = s.args;
    m.set_outer = s.form.outer_while;
    cudaGraph_t body = root;
    if (s.form.outer_while) {
        st = detail::status_of(cudaGraphConditionalHandleCreate(&m.outer, root, 0, 0),
                               "cudaGraphConditionalHandleCreate");
        if (st.ok()) {
            st = build.capture(root, [&] {
                entry_kernel<<<1, 1, 0, stream>>>(m, s.view);
                return detail::launched("entry_kernel");
            });
        }
        if (st.ok()) {
            st = build.conditional(root, m.outer, cudaGraphCondTypeWhile, body);
        }
    }
    together::together_nodes counted;
    if (st.ok()) {
        together::together_control control;
        control.run = s.words.data + m_run;
        st = together::build_classes_step(*s.solver, root, body, control, counted);
    }
    if (st.ok()) {
        st = build.capture(body, [&] {
            close_step_kernel<<<1, 1, 0, stream>>>(m, s.view);
            status w = detail::launched("close_step_kernel");
            if (w.ok()) {
                const dim3 grid(detail::blocks_for(s.cells), static_cast<unsigned>(s.classes));
                observe_cells_kernel<<<grid, detail::threads, 0, stream>>>(m, s.view);
                w = detail::launched("observe_cells_kernel");
            }
            return w;
        });
    }
    if (!st.ok()) {
        return st;
    }
    s.nodes.per_step = detail::graph_builder::count(body);
    s.nodes.per_iteration = counted.per_iteration;
    // The key: the shape, so that a change of it records the graph again (an
    // interval clears the slot itself, since its arrays move).
    const device_span key[] = {device_span{nullptr, s.form.outer_while ? 1u : 0u}};
    return detail::instantiate(*r.state().graphs[s.slot], owner.release(), detail::key_of(key));
}

// The march's graph recorded unless it is current.
status ensure_graph(run::state& s) {
    device_run<2>& r = s.solver->run();
    const device_span key[] = {device_span{nullptr, s.form.outer_while ? 1u : 0u}};
    if (detail::current(*r.state().graphs[s.slot], detail::key_of(key))) {
        return {};
    }
    return build_graph(s);
}

// One launch of `count` steps (at most the chunk), the report read back after
// one wait and the rows taken copied into the pinned buffer.
status launch(run::state& s, std::size_t count) {
    device_run<2>& r = s.solver->run();
    cudaStream_t stream = r.stream();
    status st = ensure_graph(s);
    if (!st.ok()) {
        return st;
    }
    *s.pinned_asked = static_cast<std::int64_t>(count);
    st = detail::status_of(cudaMemcpyAsync(s.words.data + m_asked, s.pinned_asked,
                                           sizeof(std::int64_t), cudaMemcpyHostToDevice, stream),
                           "cudaMemcpyAsync (asked)");
    if (st.ok() && s.form.outer_while) {
        st = r.replay(s.slot);
    } else if (st.ok()) {
        march_args m = s.args;
        m.set_outer = false;
        entry_kernel<<<1, 1, 0, stream>>>(m, s.view);
        st = detail::launched("entry_kernel");
        for (std::size_t k = 0; st.ok() && k < count; ++k) {
            st = r.replay(s.slot);
        }
    }
    if (st.ok()) {
        st = detail::status_of(cudaMemcpyAsync(s.pinned_report.data, s.report.data,
                                               report_size * sizeof(double),
                                               cudaMemcpyDeviceToHost, stream),
                               "cudaMemcpyAsync (report)");
    }
    if (st.ok()) {
        st = r.synchronize();
    }
    const auto taken = static_cast<std::size_t>(s.pinned_report.data[rp_taken]);
    if (st.ok() && taken > 0) {
        st = detail::status_of(cudaMemcpyAsync(s.pinned_rows.data, s.rows.data,
                                               taken * s.row_size * sizeof(double),
                                               cudaMemcpyDeviceToHost, stream),
                               "cudaMemcpyAsync (rows)");
        if (st.ok()) {
            st = r.synchronize();
        }
    }
    return st;
}

}  // namespace

status run::march(std::size_t n, const host::rows& out, host::result& result) {
    state& s = *state_;
    if (!s.interval) {
        refuse("a march without an interval");
    }
    const std::size_t c = s.classes;
    const std::size_t sensors = s.sensors;
    const std::size_t asked = std::min(n, remaining());
    require_rows(out.step.size(), asked, "the rows' step column");
    require_rows(out.t.size(), asked, "the rows' time column");
    require_rows(out.budgets.size(), asked * c * cfdcore::march::budget_terms,
                 "the rows' budgets");
    require_rows(out.readings.size(), asked * c * sensors, "the rows' readings");
    require_rows(out.channels.size(), asked * c * sensors, "the rows' channels");
    if (s.recovery) {
        require_rows(out.means.size(), asked * c, "the rows' means");
    }
    require_rows(out.sweeps.size(), asked * c, "the rows' sweeps");
    require_rows(out.converged.size(), asked * c, "the rows' converged flags");
    result = host::result{};
    if (s.held) {
        result.reason = host::stop::held;
        return {};
    }
    std::size_t done = 0;
    while (done < asked) {
        const std::size_t count = std::min(asked - done, s.chunk);
        const status st = launch(s, count);
        if (!st.ok()) {
            return st;
        }
        const double* rep = s.pinned_report.data;
        const auto taken = static_cast<std::size_t>(rep[rp_taken]);
        for (std::size_t r = 0; r < taken; ++r) {
            const double* row = s.pinned_rows.data + r * s.row_size;
            const std::size_t at = done + r;
            out.step[at] = static_cast<std::int64_t>(row[0]);
            out.t[at] = row[1];
            const double* from = row + 2;
            const std::size_t terms = c * cfdcore::march::budget_terms;
            std::copy(from, from + terms, out.budgets.begin() + at * terms);
            from += terms;
            std::copy(from, from + c * sensors, out.readings.begin() + at * c * sensors);
            from += c * sensors;
            std::copy(from, from + c * sensors, out.channels.begin() + at * c * sensors);
            from += c * sensors;
            if (s.recovery) {
                std::copy(from, from + c, out.means.begin() + at * c);
                from += c;
            }
            for (std::size_t k = 0; k < c; ++k) {
                out.sweeps[at * c + k] = static_cast<std::int64_t>(from[k]);
                out.converged[at * c + k] = from[c + k] != 0.0 ? 1 : 0;
            }
        }
        done += taken;
        s.step = static_cast<std::int64_t>(rep[rp_step]);
        s.i = static_cast<std::int64_t>(rep[rp_i]);
        s.t = rep[rp_t];
        s.held = rep[rp_held] != 0.0;
        const auto code = static_cast<cfdcore::transport::status>(static_cast<int>(rep[rp_code]));
        if (code != cfdcore::transport::status::ok) {
            result.steps = done;
            result.reason = code == cfdcore::transport::status::breach ? host::stop::breach
                                                                       : host::stop::refused;
            result.refusal.code = code;
            result.refusal.size_class = static_cast<int>(rep[rp_class]);
            result.refusal.value = rep[rp_value];
            result.refusal.other = rep[rp_other];
            const double* record = rep + rp_record;
            result.record.sweeps = static_cast<std::int64_t>(record[together::rec_sweeps]);
            result.record.converged = record[together::rec_converged] != 0.0;
            result.record.leftover = record[together::rec_leftover];
            result.record.bound = record[together::rec_bound];
            result.record.accumulated = record[together::rec_accumulated];
            result.record.supplied = record[together::rec_supplied];
            result.record.leftover_sums = static_cast<std::int64_t>(record[together::rec_sums]);
            return {};
        }
        if (s.held) {
            result.steps = done;
            result.reason = host::stop::held;
            return {};
        }
    }
    result.steps = done;
    result.reason = s.i == s.plan.steps ? host::stop::interval_end : host::stop::count;
    return {};
}

status run::fields(std::span<double> out) {
    state& s = *state_;
    if (out.size() != s.classes * s.cells) {
        throw std::invalid_argument("device march: the fields' output is not [classes, cells]");
    }
    status st;
    for (std::size_t k = 0; st.ok() && k < s.classes; ++k) {
        st = s.solver->download(s.solver->field(k), out.subspan(k * s.cells, s.cells));
    }
    return st;
}

status run::budget_of(std::size_t k, cfdcore::transport::budget& out) {
    return state_->solver->budget_of(k, out);
}

status run::maps(std::vector<double>& first_above, double& t) {
    state& s = *state_;
    first_above.assign(s.first_above.size, 0.0);
    std::vector<double> reals(reals_count, 0.0);
    status st = s.solver->run().download(s.reals, reals);
    if (st.ok() && s.first_above.size > 0) {
        st = s.solver->run().download(s.first_above, first_above);
    }
    t = reals[x_maps_t];
    return st;
}

status run::recovery(recovery_state& out) {
    state& s = *state_;
    out = recovery_state{};
    if (!s.recovery) {
        return {};
    }
    device_run<2>& r = s.solver->run();
    out.last_above.assign(s.last_above.size, 0.0);
    out.sensor_time.assign(s.sensor_time.size, 0.0);
    out.mean_time.assign(s.mean_time.size, 0.0);
    out.class_since.assign(s.class_since.size, 0.0);
    std::vector<double> reals(reals_count, 0.0);
    status st = r.download(s.last_above, out.last_above);
    if (st.ok() && s.sensor_time.size > 0) {
        st = r.download(s.sensor_time, out.sensor_time);
    }
    if (st.ok()) {
        st = r.download(s.mean_time, out.mean_time);
    }
    if (st.ok()) {
        st = r.download(s.class_since, out.class_since);
    }
    if (st.ok()) {
        st = r.download(s.reals, reals);
    }
    out.room_since = reals[x_room_since];
    out.t = reals[x_rec_t];
    return st;
}

status run::last_records(std::vector<cfdcore::transport::step_record>& out) {
    state& s = *state_;
    const together::together_view& v = s.view;
    std::vector<double> reports(v.classes * v.report_stride);
    const status st =
        s.solver->run().download(device_span{v.reports, reports.size()}, reports);
    out.assign(v.classes, cfdcore::transport::step_record{});
    for (std::size_t k = 0; k < v.classes; ++k) {
        const double* r = reports.data() + k * v.report_stride + together::report_head;
        cfdcore::transport::step_record& record = out[k];
        record.sweeps = static_cast<std::int64_t>(r[together::rec_sweeps]);
        record.converged = r[together::rec_converged] != 0.0;
        record.leftover = r[together::rec_leftover];
        record.bound = r[together::rec_bound];
        record.accumulated = r[together::rec_accumulated];
        record.supplied = r[together::rec_supplied];
        record.leftover_sums = static_cast<std::int64_t>(r[together::rec_sums]);
    }
    return st;
}

void run::set_shape(const shape& s) { state_->form = s; }
shape run::current_shape() const { return state_->form; }
graph_nodes run::nodes() const { return state_->nodes; }

std::int64_t run::recordings() const {
    return state_->solver->run().recordings(state_->slot);
}

}  // namespace cfdcore::cuda::march
