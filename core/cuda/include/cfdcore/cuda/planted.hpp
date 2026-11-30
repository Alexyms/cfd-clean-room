// A planted iterative solve (Phase 6 step 7, prompt 100; ADR-018 F and G): the
// work the run object's graphs and device-side stops are shown on, before any
// stage of the solver is ported. It is not a stage of the solver.
//
// Damped Jacobi sweeps of a five-point system on a 2D cell field,
//
//   r = (b + sum_f G_f x_N) - a x,    x <- x + (omega r) / a,
//
// the neighbours summed east, west, north, south, a missing neighbour read as
// zero, r and the update zero in a SOLID cell, to the stop: every |r| at most
// `stop` (a NaN residual does not meet it), or `cap` sweeps. A sweep forms the
// residual of the iterate and the next iterate together; the solve returns the
// iterate whose residual met the stop, or the last one at the cap, as the CPU
// core's `scalar::jacobi` does.
//
// The per-cell arithmetic is written once, `residual` and `update` below,
// marked CFDCORE_SHARED, so that the CPU core's walker (planted.cpp, built by
// the host compiler under the core's flags) and the device's kernel
// (planted.cu) call one expression. The CPU core walks rows in blocks
// (lanes.hpp) and reads its stop as the OR of the cells' masks; the device runs
// one cell per thread with its own indexing and reads its stop from the
// maximum plan (reductions.hpp): `max_norm(r) <= stop`, which holds exactly when
// no cell's mask is set.

#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "cfdcore/cuda/reductions.hpp"
#include "cfdcore/cuda/run.hpp"
#include "cfdcore/lanes.hpp"
#include "cfdcore/layout.hpp"

namespace cfdcore::cuda::planted {

// One cell's residual (b + sum_f G_f x_N) - a x, the neighbour terms added east,
// west, north, south; +0.0 where `fluid` is not set. Units: b's.
CFDCORE_INLINE CFDCORE_SHARED double residual(double b, double a, double x, double g_west,
                                              double x_west, double g_east, double x_east,
                                              double g_south, double x_south, double g_north,
                                              double x_north, lanes::mask fluid) {
    double sum = g_east * x_east + g_west * x_west;
    sum = sum + g_north * x_north;
    sum = sum + g_south * x_south;
    return lanes::keep(fluid, (b + sum) - a * x);
}

// One cell's damped update x + (omega r) / a; +0.0 where `fluid` is not set.
CFDCORE_INLINE CFDCORE_SHARED double update(double x, double r, double a, double omega,
                                            lanes::mask fluid) {
    return lanes::keep(fluid, x + (omega * r) / a);
}

// Whether a residual fails the stop |r| <= stop: set for a NaN residual or a NaN
// stop.
CFDCORE_INLINE CFDCORE_SHARED lanes::mask outside(double r, double stop) {
    return lanes::mask_of(!(std::fabs(r) <= stop));
}

// A planted system on a 2D layout.
//
// b, a:   the right-hand side and the diagonal, cell fields
// g_x:    the conductances on the faces normal to direction 0, [ny, nx + 1]
// g_y:    those normal to direction 1, [ny + 1, nx]
// fluid:  set where a cell is solved, a cell field of masks (lanes.hpp)
// start:  the first iterate, a cell field
// omega:  the damping, dimensionless
// stop:   the bound on every |r|, b's unit
// cap:    the most sweeps; zero or negative allows none
struct system {
    std::vector<double> b;
    std::vector<double> a;
    std::vector<double> g_x;
    std::vector<double> g_y;
    std::vector<lanes::mask> fluid;
    std::vector<double> start;
    double omega = 0.8;
    double stop = 0.0;
    std::int64_t cap = 0;
};

// A system from a seed: conductances in [0.5, 1.5), the diagonal their sum
// times 1.2 to 1.6, b and the start in [0, 1), and about one cell in twenty
// SOLID, the stop and the cap as given.
system make_system(const layout::layout<2>& fields, std::uint64_t seed, double stop,
                   std::int64_t cap);

// What a solve took: sweeps (iterate updates), whether the stop held, and the
// residuals formed (on the device, the stop's kernel's runs): sweeps + 1 when
// the stop is read as soon as it is formed, more when a drive runs iterations
// past the stop, which leave the iterate as it is.
struct outcome {
    std::int64_t sweeps = 0;
    bool converged = false;
    std::int64_t evaluations = 0;
};

// The CPU core's solve: the shared expressions walked by rows in blocks, the
// stop the OR of the cells' masks. Writes the returned iterate to `x` and its
// residual to `r`; `spare` holds iterates while the solve runs. All three are
// cell fields, distinct, overlapping no array of `s`. Throws
// std::invalid_argument for arrays of the wrong length.
outcome solve_on_host(const layout::layout<2>& fields, const system& s, std::span<double> x,
                      std::span<double> r, std::span<double> spare);

// The device's solve on a run: the system's arrays, two iterates, the residual,
// the stop's state and the maximum plan, all carved at set-up, and a graph
// slot for the solve recorded as a CUDA graph.
class device_solve {
public:
    // The arena bytes it carves on `fields`.
    static std::size_t arena_bytes(const layout::layout<2>& fields);

    // Carves its arrays and plan from `run` (the arena must hold arena_bytes
    // more) and adds its graph slot. `out` is the plan's copy's status.
    device_solve(device_run<2>& run, status& out);

    // Copies the system's arrays, omega, the stop and the cap. Throws
    // std::invalid_argument for arrays of the wrong length.
    status upload(const system& s);

    // The solve from the cell field `start` into the cell field `out` (both the
    // run's, distinct, neither the solve's own), its residual left in
    // residual():
    //
    // solve_graph:    recorded once as a CUDA graph (re-recorded only when
    //                 `start` or `out` is another array) and replayed: a
    //                 conditional while node whose flag the stop's kernel sets
    //                 on the device; the host waits once, at the end
    // solve_host:     the same kernels launched by the host, which reads the
    //                 stop's flag after each sweep, waiting for it
    // solve_launched: the same kernels launched `evaluations` times (residuals
    //                 formed) with no read of the stop and one wait at the end;
    //                 the stop's kernel leaves the iterate as it is once the stop
    //                 holds, so it gives the others' result when `evaluations`
    //                 is at least their sweeps plus one
    status solve_graph(device_span start, device_span out, outcome& result);
    status solve_host(device_span start, device_span out, outcome& result);
    status solve_launched(device_span start, device_span out, std::int64_t evaluations,
                          outcome& result);

    // The residual of the iterate a solve returned, a cell field on the device.
    device_span residual() const { return r_; }
    // How many times the solve's graph was recorded.
    std::int64_t recordings() const;

private:
    status begin(device_span start);
    status iteration(bool in_graph);
    status finish_enqueue(device_span out);
    status read_state(outcome& result);

    device_run<2>* run_;
    std::size_t slot_;
    device_span b_, a_, g_x_, g_y_, x0_, x1_, r_, largest_;
    // omega and the stop, and the cap, on the device: a recorded graph reads
    // them there, so that a system uploaded after the recording is solved with
    // its own (a graph's kernel arguments are the values at its recording).
    device_span parameters_;
    device_words fluid_, state_, cap_;
    reduction_plan maximum_;
    // The conditional handle of the recorded graph (cudaGraphConditionalHandle).
    unsigned long long handle_ = 0;
};

}  // namespace cfdcore::cuda::planted
