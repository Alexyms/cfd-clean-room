// The device's k-epsilon model and wall functions (turbulence.hpp), for the
// device code of core/cuda/ alone: what the kernels read, and the functions the
// device's flow solve (flow.cu) calls to put a step's work, or the boundary's,
// into a graph it builds.
//
// Each element's arithmetic is the CPU core's expression on the same operands
// (turbulence.cpp, walls.cpp, scalar.cpp), transcribed for two directions
// (ADR-018 G, option 2) or called through the shared helpers of scalar_cells.hpp,
// under the build's flags (--fmad=false).

#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "cfdcore/cuda/run.hpp"
#include "cfdcore/lanes.hpp"
#include "pressure_internal.cuh"
#include "run_internal.cuh"

namespace cfdcore::cuda::turbulence::internal {

using mask = lanes::mask;

// The step's words, by index.
enum step_word : int {
    s_status,     // host::step_status as its number
    s_moving,     // a non-SOLID cell moves (the pseudo-time step has a value)
    s_dt_bits,    // the largest pseudo-time step's bits (not negative)
    s_bad_k,      // k is not positive and finite in some non-SOLID cell
    s_bad_eps,    // the same of eps
    step_word_count
};
constexpr std::int64_t status_ok = 0;
constexpr std::int64_t status_nothing_moves = 1;
constexpr std::int64_t status_k_not_positive = 2;
constexpr std::int64_t status_eps_not_positive = 3;

// One implicit solve's words and reals, by index.
enum solve_word : int {
    v_any,          // a diagonal has an extra term (something diffuses or sinks)
    v_nan,          // some |b| is NaN
    v_maxb,         // the largest |b|'s bits
    v_done,         // the conjugate gradients have ended (or did not run)
    v_converged,    // the conjugate gradients' field met the stop
    v_iterations,   // the conjugate gradients' iterations
    v_restarts,     // their restarts from the true residual
    v_outside,      // the recursion's residual misses the stop
    v_outside2,     // the true residual misses the stop
    v_check,        // this iteration confirms on the true residual
    v_restart,      // the next direction is a restart's
    v_nonpositive,  // the field leaves a cell it solves for at or below zero
    v_fallback,     // Jacobi solves from C* instead
    v_jdone,        // Jacobi has ended
    v_jconverged,   // Jacobi's field met the stop
    v_sweeps,       // Jacobi's sweeps
    v_current,      // Jacobi's iterate is x1 (else x0)
    v_jout,         // Jacobi's residual misses the stop
    v_counter,      // the row kernels' arrival counter (an unsigned)
    solve_word_count
};
enum solve_real : int { r_stop, r_rz, r_rz_new, r_alpha, r_beta, solve_real_count };

// What a step's kernels read of the model: the grid, the constants, the fixed
// arrays and the step's own arrays on the device. Plain data, passed by value.
struct model_view {
    std::size_t nx = 0;
    std::size_t ny = 0;
    std::size_t n = 0;
    std::size_t f0 = 0;  // u's faces, ny (nx + 1)
    std::size_t f1 = 0;  // v's faces, (ny + 1) nx
    std::size_t corners = 0;
    double c_mu = 0.0;
    double c_1 = 0.0;
    double c_2 = 0.0;
    double sigma_k = 0.0;
    double sigma_e = 0.0;
    double eta_0 = 0.0;
    double beta = 0.0;
    double cfl = 0.0;
    double nu = 0.0;
    double tol = 0.0;
    std::int64_t max_iter = 0;
    bool has_r = false;
    bool upwind = true;
    bool vented = false;
    // Fixed at set-up: the widths, the far shares, the faces' areas, the
    // volumes, the cells not SOLID, the faces with a flux and those diffusion
    // crosses, the vent faces (words, null without vents), the grid's SOLID
    // flags (words), each pair's spans and where its gradient is defined (u's
    // pair along y, v's along x), and each direction's QUICK weights (pos 0..2,
    // neg 0..2, one per interior face).
    const double* cell_w[2] = {};
    const double* face_w[2] = {};
    const double* far_share[2] = {};
    const double* area[2] = {};
    const double* volume = nullptr;
    const mask* fluid = nullptr;
    const mask* live[2] = {};
    const mask* inner[2] = {};
    const std::int64_t* vents[2] = {};
    const std::int64_t* solid = nullptr;
    const double* span[2] = {};
    const mask* defined[2] = {};
    const double* weights[2][6] = {};
    // A step's arrays.
    double* carried[2] = {};
    double* flux[2] = {};
    double* adv[2] = {};
    double* cond[2] = {};
    double* shear = nullptr;
    double* strain = nullptr;
    double* production = nullptr;
    double* ratio = nullptr;
    double* decay_k = nullptr;  // eps / k, eps_wall / k where held (prompt 121)
    double* eta = nullptr;
    double* cube = nullptr;
    double* rng_r = nullptr;
    double* growth_eps = nullptr;
    double* decay_eps = nullptr;
    double* dt = nullptr;
    double* k_star = nullptr;
    double* eps_star = nullptr;
    // The implicit solves' scratch, shared by k's and eps's in turn.
    double* a_p = nullptr;
    double* b = nullptr;
    double* c = nullptr;
    double* r = nullptr;
    double* inverse = nullptr;
    double* z = nullptr;
    double* p = nullptr;
    double* q = nullptr;
    double* x[2] = {};
    double* rowsums = nullptr;
    mask* free = nullptr;
    pressure::internal::row_plan plan;
    std::int64_t* step_words = nullptr;
    // Each solve's words and reals, k's then eps's.
    std::int64_t* solve_words[2] = {};
    double* solve_reals[2] = {};
};

// The conditions a step reads (`host::conditions`), on the device: the inflow
// values per direction (face fields), each component's tangential velocity on
// the low and the high edge (u's along y: nx + 1 entries; v's along x: ny + 1),
// the cells whose eps is held and whose production is given (masks) and their
// values.
struct conditions_view {
    const double* inflow_k[2] = {};
    const double* inflow_eps[2] = {};
    const double* low[2] = {};
    const double* high[2] = {};
    const mask* held = nullptr;
    const double* eps_wall = nullptr;
    const mask* given = nullptr;
    const double* production = nullptr;
};

// What a step reads and writes beyond the model: the iterate (k, eps, nu_t),
// the faces (u, v), the conditions, and the three outputs. `skip`, where not
// null, is a word a caller sets to make every kernel of the step return at
// once (the flow solve's iteration that failed before the step).
struct step_io {
    const double* k = nullptr;
    const double* eps = nullptr;
    const double* nu_t = nullptr;
    const double* u = nullptr;
    const double* v = nullptr;
    conditions_view c;
    double* k_out = nullptr;
    double* eps_out = nullptr;
    double* nu_t_out = nullptr;
    const std::int64_t* skip = nullptr;
};

// The handles of one step's conditional nodes: each solve's conjugate
// gradients and its Jacobi fallback, k's then eps's. Created on the graph the
// step is added to, which must instantiate them all.
struct step_handles {
    cudaGraphConditionalHandle cg[2] = {};
    cudaGraphConditionalHandle jacobi[2] = {};
};

// The model's device state: its run, its view, its arrays for the host's calls
// and the CPU core's model built beside it.
struct model_state;

// Adds a whole step (`host::model::step`) to `graph` after its leaves, by
// `build` on the model's stream: the pseudo-time step, the terms, the explicit
// fields, each implicit solve with its fallback, the positivity test and the
// end of the step. The handles are created on `root`, the graph the caller
// instantiates. The step's status, solves' results and bad cells' flags are
// left in the model's words.
status build_step(const model_view& m, const step_io& io, detail::graph_builder& build,
                  cudaGraph_t root, cudaGraph_t graph, step_handles& handles);

// The model's view, and the run its arrays are carved from (the flow solve's
// graph enqueues on its stream).
const model_view& view_of(const model_state& s);
device_resources& run_of(model_state& s);

// A step's results read back: its status, each solve's numbers (`implicit_result`'s
// iterations, restarts, converged, fallbacks and fallback sweeps).
struct step_numbers {
    std::int64_t status = 0;
    std::int64_t iterations[2] = {};
    std::int64_t restarts[2] = {};
    bool converged[2] = {true, true};
    int fallbacks[2] = {};
    std::int64_t fallback_sweeps[2] = {};
};
step_numbers numbers_of(const std::int64_t* step_words, const std::int64_t* const* solve_words);

// The boundary's device side (`walls::boundary`): the wall cells and their
// walls, the stencils' wall faces, the outflow entries, the edges' conditions,
// and the conditions' own arrays, which a step reads through `conditions()`.
struct wall_view {
    std::size_t nx = 0;
    std::size_t ny = 0;
    std::size_t n = 0;
    double rho = 0.0;
    double nu = 0.0;
    double kappa = 0.0;
    double e = 0.0;
    double floor = 0.0;
    double root_c_mu = 0.0;
    const mask* fluid = nullptr;
    const mask* live[2] = {};
    // The wall cells: each one's cell, its walls' first and end; each wall's
    // direction, distance and its own tangential velocity (one a wall in 2D).
    std::size_t wall_cells = 0;
    const std::int64_t* cell = nullptr;
    const std::int64_t* first = nullptr;
    const std::int64_t* last = nullptr;
    const std::int64_t* direction = nullptr;
    const double* distance = nullptr;
    const double* speed = nullptr;
    // The stencils' wall faces, u's pair then v's: the corner, the two cells and
    // the distance of each.
    std::size_t stencil_faces[2] = {};
    const std::int64_t* corner[2] = {};
    const std::int64_t* cell_low[2] = {};
    const std::int64_t* cell_high[2] = {};
    const double* stencil_distance[2] = {};
    // The outflow entries: each one's direction, face and cell.
    std::size_t outflows = 0;
    const std::int64_t* out_direction = nullptr;
    const std::int64_t* out_face = nullptr;
    const std::int64_t* out_cell = nullptr;
    // The edges' tangential conditions of u's pair (nx + 1 entries) and v's
    // (ny + 1): masks of the known entries and their values, low then high.
    const mask* known[2][2] = {};
    const double* value[2][2] = {};
    // The conditions' own arrays.
    double* inflow_k[2] = {};
    double* inflow_eps[2] = {};
    double* tangential[2][2] = {};
    double* eps_wall = nullptr;
    double* production = nullptr;
    const mask* wall_mask = nullptr;
    // The stand-ins' running maxima of k and eps over the non-SOLID cells, as
    // ordered keys, and their NaN flags.
    std::int64_t* words = nullptr;
};

struct boundary_state;

// The conditions of a boundary's arrays, as a step reads them.
conditions_view conditions_of(const wall_view& w);
const wall_view& view_of(const boundary_state& s);

// Enqueues the conditions' formation (`walls::boundary::conditions`) on `stream`
// from the faces u, v and the iterate k, eps, into the boundary's arrays; every
// kernel returns at once where `skip` is set.
status enqueue_conditions(const wall_view& w, const double* u, const double* v, const double* k,
                          const double* eps, const std::int64_t* skip, cudaStream_t stream);

// Enqueues the wall viscosity (`walls::boundary::wall_viscosity`) on `stream`:
// `elsewhere[c]` copied to `out[c]`, then each stencil wall face's value from k.
status enqueue_wall_viscosity(const wall_view& w, const double* k, const double* const* elsewhere,
                              double* const* out, const std::int64_t* skip, cudaStream_t stream);

}  // namespace cfdcore::cuda::turbulence::internal
