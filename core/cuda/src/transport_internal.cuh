// The class step's layout on the device and its classes-together form (prompt
// 102), for the device code of core/cuda/ alone: transport.cu builds the step,
// march.cu reads what each class's step left and closes the march's step.
//
// A class's state on the device is a few small arrays, each read by index: its
// words (the Jacobi solve's state and the flags its kernels hand on), its reals
// (the step's scalars), its report (a refusal, then the step's record) and its
// budget (MassBudget's terms). The indices below are the layout both files read.
//
// The classes-together step (`build_classes_step`) runs every class's step in
// one launch per kernel, a class per grid row (blockIdx.y), where prompt 101's
// step graph runs one class through conditional nodes: a class's refusal
// before the step, its bound refused and its solve's loop are each a word of
// the class that its kernels read and return at once on, so that one graph
// steps every class with no conditional node but the solves' one while node,
// which runs while any class sweeps. Each class's arithmetic, its sums' order
// and its stop are the class step's own, and so the CPU core's.

#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "cfdcore/cuda/run.hpp"
#include "cfdcore/cuda/transport.hpp"
#include "cfdcore/transport.hpp"

namespace cfdcore::cuda::transport::internal {

// Words: the Jacobi solve's state and the flags a step's kernels hand on.
enum word : std::size_t {
    w_bad,        // a cell of the field is not finite (copy_check)
    w_any,        // a cell's diagonal has a non-zero extra term (setup)
    w_sweeps,     // the solve's sweeps so far
    w_converged,  // whether the stop held
    w_id,         // the residuals formed so far (the acceptance's residual id)
    w_formed,     // the id of the residual the last leftover was formed from
    w_sums,       // the leftovers formed
    w_diffuses,   // whether the system diffuses (implicit_setup::diffuses)
    w_met,        // whether the last residual met the max-norm stop
    w_accepted,   // whether the last leftover met its bound
    w_worst,      // the stable step's largest rate, its bits (atomicMax)
    // The classes-together step's flags, in place of prompt 101's conditional
    // nodes: the class takes this step, its solve runs, its solve sweeps again.
    w_go,
    w_solve,
    w_loop,
    words_count = 16
};

// Doubles: the step's scalars.
enum real : std::size_t {
    r_dt,        // the interval's step, s
    r_stop,      // the max-norm stop
    r_largest,   // the last residual's largest magnitude
    r_leftover,  // the last leftover formed
    r_bound,     // the step's leftover bound
    r_supplied,  // the particles supplied, S_n
    reals_count = 8
};

// The report a step leaves for the host: the chunk's refusal, how many steps
// wrote a record, the refusal's numbers, then one record per step.
enum report_at : std::size_t {
    rep_code,
    rep_class,
    rep_taken,
    rep_value,
    rep_other,
    report_head = 8
};
enum record_at : std::size_t {
    rec_sweeps,
    rec_converged,
    rec_leftover,
    rec_bound,
    rec_accumulated,
    rec_supplied,
    rec_sums,
    record_size = 8
};

// A class's budget on the device: MassBudget's terms, with a flag beside each
// optional one.
enum budget_at : std::size_t {
    b_initial_set,
    b_initial,
    b_inflow,
    b_outflow,
    b_source,
    b_deposited,  // four slots, DEPOSIT_SURFACES' order
    b_current_set = b_deposited + cfdcore::transport::slots,
    b_current,
    b_leftover,
    budget_size = 16
};

// The classes-together step's own counters, which count the blocks of every
// class to find the last block of a whole launch: the copy's, the set-up's and
// the Jacobi iteration's.
enum together_counter : std::size_t {
    t_copy,
    t_setup,
    t_sweep,
    together_counters = 4
};

// What a march hands the classes-together step on the device: the word that
// says whether the step is taken at all (zero once the march has stopped), the
// counters above, and the handle of the solves' while node, which the set-up's
// and the iteration's last block set.
struct together_control {
    const std::int64_t* run = nullptr;
    unsigned* counters = nullptr;
    cudaGraphConditionalHandle loop = 0;
    std::int64_t classes = 0;
};

// Class k's arrays on the device as the march reads them: each at k times its
// stride. The report holds the class's refusal (rep_code, rep_value, rep_other)
// and its step's record at report_head; the words its w_go (the class took the
// step); the budget its terms; `saved` the budget as the step found it; the
// field the class's resident field and `held` the field as the step found it,
// so that a step stopped at an earlier class can be undone for this one.
struct together_view {
    double* reports = nullptr;
    std::size_t report_stride = 0;
    std::int64_t* words = nullptr;
    double* budgets = nullptr;
    double* saved = nullptr;
    double* const* fields = nullptr;
    const double* const* held = nullptr;
    std::size_t classes = 0;
};

// The classes-together step's shape (prompt 102's measured choices).
//
// fused_sums: each batch of sums made by one kernel of leaves that forms its
//             terms as it reads them, and its nodes combined by the one-block
//             kernel that reads the sums; otherwise a terms kernel, the leaves
//             and the combine as prompt 101 made them, three kernels a batch
struct together_shape {
    bool fused_sums = true;
};

// The nodes a classes-together step's graph holds outside the solves' while
// node, and in its body.
struct together_nodes {
    std::int64_t outside = 0;
    std::int64_t per_iteration = 0;
};

// The bytes of the classes-together scratch a solver of `classes` classes on
// `fields` takes beside prompt 101's arrays (solver::arena_bytes adds them when
// the solver is made for it).
std::size_t together_bytes(const layout::layout<2>& fields, std::size_t classes);

// The view of a solver made for the classes-together step. Throws
// std::invalid_argument for a solver made without it.
together_view view_of(solver& s);

// Adds one classes-together step of every class after `body`'s leaves, in the
// solver's current interval and step: the copies and their checks, each batch of
// sums, the recirculation, the fluxes, the explicit update, the booking, the
// set-up, the solves' while node (its handle made on `root`, the graph that is
// instantiated), the final leftovers, the outputs and the closing. Every class's
// resident field is stepped in place. Throws std::invalid_argument for a solver
// made without the classes-together scratch or before set_step.
status build_classes_step(solver& s, cudaGraph_t root, cudaGraph_t body,
                          const together_control& control, const together_shape& shape,
                          together_nodes& nodes);

}  // namespace cfdcore::cuda::transport::internal
