// The pressure correction on the device (Phase 6 step 7, prompt 103; ADR-018 C,
// F and K, 6): the CPU core's `pressure`, `multigrid` and `dense` modules
// (cfdcore/pressure.hpp, multigrid.hpp, dense.hpp) bit for bit, on two
// directions.
//
// What runs on the device, in the CPU core's order: the p' equation's
// coefficients (d on every face, an outlet's borrowed from the face inward of
// it, the couplings and the diagonal, zero in SOLID cells), the right-hand side
// (less its mean on a closed domain), the multigrid's hierarchy built for each
// system (the finest level's dominance test, each level's smoother, the 2x2
// aggregation's Galerkin sums, the coarsest level's dense matrix and its
// pseudo-inverse by the CPU core's own one-sided Jacobi eigensolver with NumPy's
// cutoff), the V-cycle (weighted Jacobi, restriction, prolongation, the coarsest
// level's product with its pseudo-inverse in `reduce`'s order), or the Jacobi
// preconditioner, the conjugate gradients with every dot product in
// `reduce::blocked_dot`'s fixed order (a block per row of cells, the rows'
// sums added in order) and the stop confirmed on the true residual, the closed
// domain's projection and pin, and the correction of u, v and p. Each element's
// arithmetic is the CPU core's expression on the same operands, transcribed
// (ADR-018 G, option 2), under the build's flags (--fmad=false), and every sum
// is formed in the CPU core's order, so every value is the CPU core's bit for
// bit, and every count and status with it.
//
// A correction is one CUDA graph: the arguments' copy from pinned buffers, the
// equation, the hierarchy, the conjugate gradients as a while node whose body is
// one iteration (its stop, its cap and its refusals read on the device by the
// iteration's kernels), the correction, and the corrected fields' copy back. The
// host waits once. The coarse levels of the V-cycle, too small to fill the
// device, run inside one kernel of one block, from the first level of at most
// `shape::block_cells` cells down to the coarsest and back; the pseudo-inverse
// is formed inside one kernel of one block.
//
// Errors follow CLAUDE.md's convention. What the CPU core throws
// std::invalid_argument for (an array of another length, keys outside their
// ranges), these throw for too; a status of the solve (not dominant, not
// converged, a division by zero) is the CPU core's `solve_status`; a CUDA
// error is a `cuda::status`.

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "cfdcore/cuda/run.hpp"
#include "cfdcore/dense.hpp"
#include "cfdcore/grid.hpp"
#include "cfdcore/layout.hpp"
#include "cfdcore/multigrid.hpp"
#include "cfdcore/pressure.hpp"

// The runtime's graph type, as cuda_runtime.h declares it.
struct CUgraph_st;

namespace cfdcore::cuda::pressure {

namespace host = cfdcore::pressure;

// The correction's shape. Every shape gives the same bits.
//
// block_cells:      the levels of at most this many cells, from the first such
//                   level down to the coarsest and back, run inside one kernel of
//                   one block; the finer levels run a kernel a pass. 0 leaves the
//                   coarsest level's solve alone in that kernel.
// coarsest_on_host: the corrector's option (prompt 103's measurement): the
//                   coarsest level's pseudo-inverse formed by the CPU core's own
//                   eigensolver (dense::semidefinite) between two launches, the
//                   dense matrix crossing to the host and its pseudo-inverse back,
//                   instead of by the one-block kernel; the planted solver's
//                   calls do not read it.
struct shape {
    std::size_t block_cells = 600;
    bool coarsest_on_host = false;
};

// The device's time of one V-cycle's passes on each level, s, measured by CUDA
// events around each level's kernels outside a graph (prompt 103's measurement):
// `down` and `up` per level finer than the block's first; `block` the one-block
// kernel's, which holds the levels from `first_block_level` down and the
// coarsest's solve.
struct cycle_times {
    std::vector<double> down;
    std::vector<double> up;
    double block = 0.0;
    std::size_t first_block_level = 0;
};

// The conjugate gradients and the multigrid on one layout, for a five-point
// system the caller hands in (the parity tests' planted systems). Every array is
// carved when the solver is created; a call allocates nothing on the device.
class solver {
public:
    // Returns null with `out` set when the device cannot hold it. Throws
    // std::invalid_argument for multigrid keys outside their ranges, as the CPU
    // core's hierarchy does, or a row of cells longer than a kernel's shared
    // memory holds (max_row). `extra_bytes` more are left in the run's arena
    // for its owner to carve (the corrector's arrays).
    static std::unique_ptr<solver> create(const layout::layout<2>& fields, bool with_multigrid,
                                          const multigrid::keys& keys, status& out,
                                          shape form = {}, std::size_t extra_bytes = 0);
    static constexpr std::size_t max_row = 4096;

    ~solver();
    solver(const solver&) = delete;
    solver& operator=(const solver&) = delete;

    // Copies a system on the solver's layout to the device; every call below
    // reads the system last loaded. Throws std::invalid_argument for a system on
    // another layout.
    status load(const multigrid::system<2>& s);

    // A x (`multigrid::apply_operator`) of the loaded system.
    status apply_operator(std::span<const double> x, std::span<double> out);

    // The hierarchy's build for the loaded system (`hierarchy::build`), and its
    // levels and coarsest matrices read back. Throws std::invalid_argument
    // without the multigrid.
    status build(multigrid::build_status& built);
    std::size_t levels() const;
    // Level l's five coefficient arrays into `out` (on that level's layout) and
    // its smoother (empty on the coarsest level).
    status level(std::size_t l, multigrid::system<2>& out, std::vector<double>& smoother);
    status coarsest(std::vector<double>& matrix, std::vector<double>& inverse);

    // One V-cycle of the last build, r to z (`hierarchy::cycle`).
    status cycle(std::span<const double> r, std::span<double> z);

    // `solver::prepare` and `precondition` of the CPU core under k, with the
    // projection on the cells with an equation where `project` holds (as the
    // CPU core's caller sets k.project from `cells_with_equation`).
    status precondition(const host::solve_keys& k, bool project, std::span<const double> r,
                        std::span<double> z, host::solve_status& prepared);

    // `solver::solve` of the CPU core on the loaded system: from zero, the
    // result's numbers as it returns them. Where the status is not ok, x holds
    // nothing of use.
    status solve(std::span<const double> f, const host::solve_keys& k, bool project,
                 std::span<double> x, host::solve_result& result);

    // The V-cycle's time by level (cycle_times), on the last build, `repeats`
    // cycles each.
    status time_cycle(std::span<const double> r, int repeats, cycle_times& out);

    // The graph's shape for the calls that follow.
    void set_shape(shape form);
    shape current_shape() const;

    struct state;
    state& internals() { return *state_; }

private:
    explicit solver(std::unique_ptr<state> s);
    std::unique_ptr<state> state_;
};

// The pseudo-inverse of a symmetric positive semi-definite n by n matrix on the
// device (`dense::semidefinite::pseudo_inverse`) by the one-block kernel the
// hierarchy forms its coarsest level's with, for the parity tests' planted
// matrices. `eigen` is the CPU core's eigen_status; `out` is not written after
// not_converged. Throws std::invalid_argument for arrays that are not n by n.
status pseudo_inverse(std::span<const double> matrix, std::size_t n, double rcond,
                      std::span<double> out, dense::eigen_status& eigen);

// The correction's parts by the device's clock, s, for the probe: the
// arguments' copy, the equation and the right-hand side, the hierarchy (of it,
// the pseudo-inverse), the conjugate gradients and the correction, the fields'
// copy back. Each is timed alone by CUDA events, outside the graph.
struct correction_times {
    double upload = 0.0;
    double equation = 0.0;
    double build = 0.0;
    double pseudo_inverse = 0.0;
    double solve = 0.0;
    double apply = 0.0;
    double download = 0.0;
};

// The whole pressure correction on the device (`pressure::corrector<2>`), the
// correction its `correct` makes run as one graph. Built from what the CPU
// core's corrector is built from; its refusals are the CPU core's.
class corrector final : public host::correction<2> {
public:
    // A corrector on `g` (which must outlive it). Returns null with `out` set
    // when the device cannot hold it. Throws std::invalid_argument as the CPU
    // core's corrector throws, and for a row longer than solver::max_row.
    static std::unique_ptr<corrector> create(const grid::grid<2>& g,
                                             const host::corrector_input<2>& input, status& out,
                                             shape form = {});

    ~corrector() override;
    corrector(const corrector&) = delete;
    corrector& operator=(const corrector&) = delete;

    // The correction (host::correction): the arguments cross to the device, the
    // corrected u, v and p cross back, and p' too where `p_prime` is not empty.
    // A CUDA error returns the status `device_error`, its cause in
    // `last_status`; the outputs then hold nothing of use. Throws
    // std::invalid_argument as the CPU core's `correct` does.
    host::solve_result correct(const std::array<std::span<const double>, 2>& star,
                               const std::array<std::span<const double>, 2>& diagonal,
                               std::span<const double> p,
                               const std::array<std::span<double>, 2>& velocity,
                               std::span<double> p_next, std::span<double> p_prime) override;
    const grid::grid<2>& mesh() const override;
    const status& last_status() const;

    bool needs_pin() const;
    std::size_t pin_cell() const;

    // The blocks apart, for the parity tests, each as the CPU core's of the same
    // name: the equation from the diagonals and its d on each direction's faces;
    // the right-hand side; the correction by a given p'.
    status assemble(const std::array<std::span<const double>, 2>& diagonal);
    status equation(multigrid::system<2>& out);
    status face_d(int c, std::span<double> out);
    status right_hand_side(const std::array<std::span<const double>, 2>& star,
                           std::span<double> out);
    // `apply` on the equation last assembled: p_prime in and out, as the CPU
    // core's.
    status apply(const std::array<std::span<const double>, 2>& star, std::span<const double> p,
                 std::span<double> p_prime, const std::array<std::span<double>, 2>& velocity,
                 std::span<double> p_next);

    // The correction's parts timed apart (correction_times), on the arguments of
    // the last `correct`.
    status time_parts(correction_times& out);
    // The device seconds of one replay of the correction's graph, the crossings
    // inside it, on the arguments of the last `correct`.
    status time_graph(double& seconds);

    // The graph's shape for the corrections that follow (recorded again). Throws
    // std::invalid_argument for the option without the multigrid, and for a
    // shape other than the current one once a flow solve shares the corrector's
    // stream (`share_stream`): the flow solve's graph holds the form it was
    // built with (review 105 S8).
    void set_shape(shape form);
    shape current_shape() const;
    // The correction graph's nodes: outside the iteration's while node (it
    // counted), and in its body.
    std::int64_t nodes_outside() const;
    std::int64_t nodes_per_iteration() const;
    std::int64_t recordings() const;
    // For the tests: forgets the option's second graph, the state a second
    // recording that failed leaves (the first graph recorded, the second not).
    // The next correction records both again.
    void forget_second_recording();

    // The device's flow solve's hooks (prompt 105). `share_stream` makes the
    // correction enqueue on `owner`'s stream (device_resources::share_stream).
    // `resident` names the correction's own device arrays: its inputs u* and v*
    // (faces, m/s), the diagonals (faces) and p (cells, Pa), its outputs u, v
    // and the updated p, and the solve's words, read at `result_index`'s
    // indices. `add_resident` adds the correction's work to `graph`, a graph
    // the caller builds on the shared stream whose root is `root`: `part` 0 the
    // whole correction (the equation, the solve, the correction); under the
    // option, 1 its first part (the equation and the hierarchy to the coarsest
    // dense matrix, which crosses to the host with the solve's words) and 2 its
    // second (the pseudo-inverse and the status back, the solve, the
    // correction). `host_pseudo_inverse` is the CPU core's eigensolver between
    // the two, after the first part has finished; with `go` false it forms
    // nothing (the iteration failed before its correction). Throws
    // std::invalid_argument for a part that is not 0, 1 or 2, or for 1 or 2
    // without the option.
    struct resident_arrays {
        device_span star[2];
        device_span diagonal[2];
        device_span p;
        device_span velocity[2];
        device_span p_next;
        const std::int64_t* words = nullptr;
        // The faces' areas per unit depth, m: u's one per row of cells, v's one
        // per column (the CPU core's `area_`).
        const double* area[2] = {};
    };
    struct result_index {
        int status = 0;
        int iterations = 0;
        int products = 0;
        int capped = 0;
    };
    resident_arrays resident() const;
    static result_index result_words();
    status share_stream(const device_resources& owner);
    status add_resident(CUgraph_st* root, CUgraph_st* graph, int part);
    status host_pseudo_inverse(bool go);
    const host::corrector<2>& cpu() const;

    struct state;

private:
    explicit corrector(std::unique_ptr<state> s);
    std::unique_ptr<state> state_;
};

}  // namespace cfdcore::cuda::pressure
