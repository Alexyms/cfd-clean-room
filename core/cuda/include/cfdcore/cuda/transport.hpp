// One particle class advanced one time step on the device (Phase 6 step 7,
// prompt 101; ADR-018 B, C and K, 4): `transport::solver<2>::step` bit for bit,
// its fields resident on the device between steps.
//
// The CPU core's class step (cfdcore/transport.hpp) is the reference of first
// resort (ADR-018 C): every value is formed by the same operations in the same
// order, each element's arithmetic one shared expression (scalar_cells.hpp,
// transport_cells.hpp), and every sum the budget, the bound or the stop reads
// in NumPy's order through the pairwise plans (pairwise_plan.hpp). What the
// grid fixes is set up on the host by a CPU solver the device solver holds
// (its areas, reaches, masks and volumes, and its checks of an interval's
// inputs); what an interval fixes is computed on the device, once per interval
// as on the host (the advecting velocities, their fluxes, the face eddy
// viscosity, the conductances, the deposition per face and per cell, the
// stable step, the source's total and the recirculating intakes' drawn flux);
// what a step does is on the device.
//
// A step is one CUDA graph, recorded per class and per form on the fields it
// reads and writes (device_resources::record's key), replayed with no wait:
// the copy and its checks, the recirculated inflow values, the fluxes with the
// limiter and the vents, the explicit update and the source, the booking of
// the step's source, inflow and outflow, the bound, the implicit solve's
// set-up, the Jacobi solve with ADR-016's acceptance (the stop read on the
// device by a conditional while node), the leftover, the deposition, the
// current content and the breach test. A refusal the step meets (a field not
// finite, a step above the stable step, a bound negative or NaN, a breach) is
// read on the device by conditional nodes and comes back as the CPU core's
// `transport::refusal`; a CUDA error as a `cuda::status`.
//
// The Jacobi iteration has two forms (prompt 101): `unfused`, prompt 100's
// components composed (a sweep kernel, the maximum plan, a test, the leftover's
// pairwise plan in a conditional node, a decision), and `fused`, one kernel an
// iteration (the sweep and each block's largest residual, the blocks combined
// by the last block to finish, which forms the leftover itself when the
// max-norm stop holds and sets the loop's flag). Both are the CPU core's bit
// for bit; the fused form is the default.
//
// Two directions only: the product's grids are 2D, and no caller steps a 1D
// field on the device.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "cfdcore/cuda/run.hpp"
#include "cfdcore/scalar.hpp"
#include "cfdcore/transport.hpp"

namespace cfdcore::cuda::transport {

namespace host = cfdcore::transport;

// The Jacobi iteration's form: `unrolled` is the fused iteration as a number of
// plain kernel nodes (`set_unroll`) that do nothing once the solve has ended,
// then the while node for the sweeps past them (prompt 101b).
enum class jacobi_form { unfused, fused, unrolled };

// How the classes-together step of the march (prompt 102) makes each batch of
// its sums, every class's sums in one batch, each in its own order:
//
// terms_kernel: a kernel of the terms, one thread a term, then the leaves, the
//               nodes combined by the one-block kernel that reads the sums
//               (two kernels a batch)
// in_leaves:    one kernel of leaves that forms its terms as it reads them, the
//               nodes combined by the kernel that reads the sums (one kernel)
// separate:     prompt 101's: the terms, the leaves and the nodes, each a kernel
//               of its own, before the kernel that reads the sums (three)
enum class sums_form { terms_kernel, in_leaves, separate };

// A recorded step graph's nodes, counted as it is built.
//
// outside:        the nodes a step runs outside the Jacobi loop (the
//                 conditional nodes themselves counted), when it is not refused
// per_iteration:  the nodes one Jacobi iteration runs when the max-norm stop
//                 fails (the while node's body)
// per_iteration_tested: the same when the max-norm stop holds, with the
//                 leftover's nodes (unfused) in the conditional body
struct graph_nodes {
    std::int64_t outside = 0;
    std::int64_t per_iteration = 0;
    std::int64_t per_iteration_tested = 0;
};

// One step's outcome: the refusal (ok for none) and the CPU core's record.
// After a refusal before the solve (a field not finite, a step above the
// stable step, a bound negative or NaN) the record is not written; after a
// breach it is, as the CPU core writes it.
struct step_outcome {
    host::refusal refused;
    host::step_record record;
};

class solver {
public:
    // The arena bytes a solver on `scheme`'s grid with `classes` classes
    // reserves: the grid's arrays, a step's scratch, the budgets and the
    // records of `chunk` steps; with `together` each class's scratch of the
    // classes-together step as well (prompt 102), and `extra` bytes the caller
    // carves from the run's arena itself (the march's arrays).
    static std::size_t arena_bytes(const scalar::scheme<2>& scheme, std::size_t classes,
                                   std::size_t chunk, bool together = false,
                                   std::size_t extra = 0);

    // The solver on a scheme's grid (which must outlive it), with the CPU
    // core's spacings, keys and physics, and room for `chunk` (at least 1)
    // steps between two reads of their records. With `together` the solver
    // also holds each class's scratch of the classes-together step, which the
    // march on the device steps every class with at once (prompt 102), and
    // builds the classes' sums together at each interval; `extra` arena bytes
    // are left for the caller to carve (arena_bytes). Returns null with `out`
    // set when the device cannot hold it. Throws as the CPU core's solver
    // throws.
    static std::unique_ptr<solver> create(const scalar::scheme<2>& scheme,
                                          const host::geometry<2>& spacing,
                                          const host::settings& keys,
                                          std::vector<host::class_physics> physics,
                                          std::size_t chunk, status& out, bool together = false,
                                          std::size_t extra = 0);

    ~solver();
    solver(const solver&) = delete;
    solver& operator=(const solver&) = delete;

    std::size_t classes() const;

    // An interval's set-up: the CPU core's set_interval. The inputs are
    // checked on the host by the CPU core's checks, in its order, and a
    // refusal is returned in `refused` with nothing kept; otherwise they are
    // copied to the device and the interval's quantities computed there. The
    // budgets are kept; the step graphs are recorded again at the next step.
    // Throws std::invalid_argument as the CPU core's set_interval does.
    status set_interval(const std::vector<host::conditions<2>>& each,
                        const host::interval_input<2>& input, host::refusal& refused);

    // The interval's step, s, as the CPU core's set_step: refuses a step that
    // is not finite or not positive, else computes the deposition per face
    // times dt and dt times each source rate on the device. Throws
    // std::invalid_argument before an interval is set up.
    status set_step(double dt, host::refusal& refused);

    // The class's stable step on the interval set up, s (read once from the
    // device when the interval is set up). Throws std::invalid_argument for a
    // class out of range or before an interval.
    double stable_dt(std::size_t k) const;

    // Class k's resident field on the device, a cell field carved at set-up.
    device_span field(std::size_t k) const;
    // A spare cell field, for a step whose output is not its input.
    device_span spare() const;
    // Copies a host cell field to a device cell field of the solver's, and back.
    status upload(device_span to, std::span<const double> from);
    status download(device_span from, std::span<double> to);

    // One step of class k from the device field `c` into `out` (each a field
    // of the solver's, `field(j)` or `spare()`; `out` may be `c`), the budget
    // booked on the device, the record and the refusal read back after one
    // wait. Throws std::invalid_argument for a class out of range, a field
    // that is not the solver's, or a step before set_step.
    status step(std::size_t k, device_span c, device_span out, step_outcome& outcome);

    // `count` steps of class k in place on field(k), launched without a wait
    // between them, then one wait and the records read (at most `chunk` of
    // them; a step after a refusal does nothing). `outcomes` receives one per
    // step taken, the last holding the refusal if one ended the chunk. The
    // solver allocates nothing in a step or a chunk; `outcomes` grows only if
    // the caller's capacity is short (a caller that reserves `chunk` allocates
    // nothing either).
    status steps(std::size_t k, std::size_t count, std::vector<step_outcome>& outcomes);

    // A class's budget, read from the device, and every class's set whole.
    status budget_of(std::size_t k, host::budget& out);
    status set_budgets(const std::vector<host::budget>& budgets);

    // The Jacobi iteration's form for the steps that follow (fused by default).
    void set_form(jacobi_form form) { form_ = form; }
    jacobi_form form() const { return form_; }
    // The unrolled form's nodes before its while node (at least one; 8 by
    // default); the graphs of that form are recorded again at the next step.
    // Throws std::invalid_argument for zero.
    void set_unroll(std::size_t count);
    std::size_t unroll() const;

    // The nodes of class k's graph in the current form, as last recorded
    // (zeros before a step records it).
    graph_nodes nodes(std::size_t k) const;
    // How many times class k's graph in the current form has been recorded.
    std::int64_t recordings(std::size_t k) const;

    // The interval's and the last step's arrays, read from the device for the
    // parity tests (prediction (a)), each named as the CPU core's accessor of
    // the same name: per class and direction the advecting velocity, the
    // volume flux, the conductance, the deposition per face times dt and the
    // inflow values; per class the deposition per cell and dt times the source
    // rate (empty without a source); per direction the face eddy viscosity
    // (empty on the laminar path); the last step's start field, explicit field
    // and advective fluxes per direction, and its implicit system's diagonal,
    // right-hand side and stop (one value); and per class the source's total
    // and each recirculation's drawn flux.
    enum class quantity {
        advecting_velocity,
        volume_flux,
        conductance,
        deposition_step,
        inflow,
        deposition_cell,
        source_step,
        face_eddy_viscosity,
        start_field,
        explicit_field,
        advective,
        diagonal,
        rhs,
        stop
    };
    status read(quantity q, std::size_t k, int d, std::vector<double>& out);
    status source_total(std::size_t k, double& out);
    status drawn(std::size_t k, std::vector<double>& out);

    // The run object, for timing (device_seconds) and the memory it holds.
    device_run<2>& run();

    // The CPU core's solver the device solver holds (the grid's arrays and the
    // interval's checks), read-only.
    const host::solver<2>& host_solver() const;

    // The seconds, on the device's clock, of `count` steps of class k from
    // `c` into `out` launched back to back with one wait (device_seconds).
    status timed_steps(std::size_t k, device_span c, device_span out, std::size_t count,
                       double& seconds);

    struct state;

    // The module's own state, for the device code of core/cuda/ alone (the
    // march's classes-together step, transport_internal.cuh).
    state& own_state() { return *state_; }

private:
    explicit solver(std::unique_ptr<state> s);
    std::unique_ptr<state> state_;
    jacobi_form form_ = jacobi_form::fused;
};

}  // namespace cfdcore::cuda::transport
