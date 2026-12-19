// The steady solve's outer iteration resident on the device (Phase 6 step 7,
// prompt 105; ADR-018 A, C, F and K, 7): the CPU core's `flow::solver<2>`
// (cfdcore/flow.hpp) bit for bit, with every field and the stopping rule's window
// resident on the device from `start` to the solve's end.
//
// Per outer iteration, in the CPU core's order: the outlets' extrapolation; with
// the turbulence model, the effective viscosity and its refusals, the stencil's
// and the walls' viscosities and theirs; the momentum prediction (the device's
// predictor, prompt 104); the pressure correction (the device's corrector,
// prompt 103); with the model, the faces' and the conditions' checks, the
// k-epsilon step (turbulence.hpp), the eddy viscosity's relaxation and its
// largest change, and condition (e)'s scale, nu plus the median of nu_t over the
// FLUID cells by a radix selection; the cell centres and the velocity step; and
// the stopping rule (the velocity step's bound, or the error estimate's
// conditions (a) to (e): the window, the rate fit with its logarithms and its
// exponential by the device's form of the C library's (prompt 104) and its dot
// product in `reduce`'s order, the mass imbalance and its summary by the
// reduction plans). Each element's arithmetic is the CPU core's expression on the
// same operands and each sum in its order, so every field, record, count and
// status is the CPU core's.
//
// A chunk of outer iterations is one CUDA graph: an entry kernel, then a while
// node whose body is an outer iteration, its stop read on the device; the host
// waits once a chunk and reads the chunk's records. A failure ends the chunk where
// the CPU core's ends: every kernel after it in the iteration returns at once, and
// the prediction and the correction, which have no such word, run inside an IF
// node that the checks before them close. The numbers a failure names that the
// device does not form (the bad cells of k or eps, which condition failed) are
// formed after the chunk by the CPU core's own checks on the device's arrays.
// With the multigrid preconditioner (a correction with a coarsest level,
// pressure.hpp) an outer iteration is two graph launches with the CPU core's
// eigensolver between them, which forms the coarsest pseudo-inverse; with the
// Jacobi preconditioner a chunk is the one graph above, the conjugate gradients'
// while node nested in the outer iteration's. Once the solver is created the
// corrector refuses a change of its shape (`corrector::set_shape`), since the
// recorded graph holds it. The mass imbalance is formed with the corrector's density, as
// the CPU core's is (`corrector::mass_imbalance`), and the effective viscosity
// with the input's.
//
// Errors follow CLAUDE.md's convention: what the CPU core's solver refuses
// (`check`) is refused in its words; a CUDA error is a `cuda::status`.

#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

#include "cfdcore/cuda/momentum.hpp"
#include "cfdcore/cuda/pressure.hpp"
#include "cfdcore/cuda/run.hpp"
#include "cfdcore/cuda/turbulence.hpp"
#include "cfdcore/flow.hpp"
#include "cfdcore/walls.hpp"

namespace cfdcore::cuda::flow {

namespace host = cfdcore::flow;

namespace internal {
struct solver_state;
}

// The device modules a solve calls, each on the solve's grid, which must outlive
// it; the turbulence model and its boundary only for the coupled solve. The
// outlets are the CPU core's (their faces are copied). From the solver's creation
// on, the predictor and the corrector enqueue on the solver's stream.
struct modules {
    momentum::predictor* predictor = nullptr;
    pressure::corrector* corrector = nullptr;
    const cfdcore::walls::outlets<2>* outlets = nullptr;
    turbulence::model* model = nullptr;
    walls::boundary* walls = nullptr;
};

class solver {
public:
    // Why the modules and the input cannot make a solver on `g`, or an empty view
    // when they can: the CPU core's `check` on the CPU core's modules the device's
    // were made from, then a module of the device's on another grid.
    static std::string_view check(const grid::grid<2>& g, const modules& m,
                                  const host::flow_input<2>& input);

    // A solver on `g` (which must outlive it). Returns null with `out` set when
    // the device cannot hold it. Throws std::invalid_argument for what `check`
    // refuses, with its reason.
    static std::unique_ptr<solver> create(const grid::grid<2>& g, const modules& m,
                                          const host::flow_input<2>& input, status& out);

    ~solver();
    solver(const solver&) = delete;
    solver& operator=(const solver&) = delete;

    // Begins a solve (`host::solver::start`): the fields cross to the device, the
    // cell centres the first step is measured from are formed, and the rule
    // starts fresh. velocity: per component its faces, m/s; p: cells, Pa; k, eps
    // and nu_t: cells, when coupled, and empty otherwise. Throws
    // std::invalid_argument for a field of another length.
    status start(const std::array<std::span<const double>, 2>& velocity,
                 std::span<const double> p, std::span<const double> k,
                 std::span<const double> eps, std::span<const double> nu_t);

    // `host::solver::restore`: the window's and the hold count's checks are the CPU
    // core's rule's; an accepted window and count cross to the device.
    status restore(std::span<const double> steps, std::span<const double> viscosity_steps,
                   std::size_t held, cfdcore::stopping::restore_status& result);

    // `host::solver::run`: at most `records.size()` outer iterations, the first
    // numbered `first`, each one's record into `records`; the chunk's result into
    // `result` (its stage seconds are zero: the device's chunk is one graph, timed
    // whole in `device_seconds`).
    status run(std::int64_t first, std::span<host::iteration_record> records,
               host::chunk_result& result);

    // The resident fields read back: the faces of each component, p, and when
    // coupled k, eps and nu_t (each as long as the CPU core's).
    status fields(const std::array<std::span<double>, 2>& velocity, std::span<double> p,
                  std::span<double> k, std::span<double> eps, std::span<double> nu_t);

    // The rule's window read back, oldest first (empty under velocity_step).
    status window(std::vector<double>& steps, std::vector<double>& viscosity_steps);

    // The rule's hold count read back, the outer iterations in a row on which every
    // condition held (zero under velocity_step).
    status held(std::size_t& out);

    // The resident faces and eddy viscosity, for the march on the device
    // (march.hpp's `interval` with a run.hpp `flow_source`): device arrays valid
    // while the solver is.
    device_span velocity(int c) const;
    device_span eddy_viscosity() const;

    bool coupled() const;
    const cfdcore::stopping::rule* rule() const;
    const grid::grid<2>& mesh() const;

    // The stages' kernels alone, for the parity tests: each overwrites the
    // resident fields it reads, so a solve is begun again (`start`) after them.
    //
    // rule_calls: each call's velocity step (m/s), viscosity step (m^2/s) and
    //   condition (e)'s scale handed to the device's rule as an outer iteration
    //   hands them (after the scale's refusal, under the coupled solve), with the
    //   imbalance's summary the conditions (b) to (d) read where (a) and (e)
    //   hold; each call's readings and outcome. Throws std::invalid_argument under
    //   velocity_step.
    // viscosity_scale: nu plus the median of `nu_t` (cells) over the FLUID cells.
    // imbalance_summary: the faces' mass imbalance's summary (worst, absolute
    //   sum, signed sum), kg/s per unit depth.
    struct rule_call {
        double step = 0.0;
        double viscosity_step = 0.0;
        double nu_scale = 0.0;
        cfdcore::stopping::imbalance_summary found{};
        bool capped = false;    // the correction stopped at its cap
        bool converged = true;  // the k and eps solves converged
    };
    struct rule_outcome {
        cfdcore::stopping::reading reading{};
        bool refused = false;
        bool estimates = false;
        bool accepted = false;
    };
    status rule_calls(std::span<const rule_call> calls, std::vector<rule_outcome>& out);
    status viscosity_scale(std::span<const double> nu_t, double& out);
    status imbalance_summary(const std::array<std::span<const double>, 2>& velocity,
                             cfdcore::stopping::imbalance_summary& out);

    // For the tests: the outer iterations one graph launch holds, 2048 when
    // built, so that a test's chunk can span several launches. Throws
    // std::invalid_argument outside 1 to 2048.
    void set_chunk_capacity(std::size_t count);
    std::size_t chunk_capacity_of() const;

    // The last chunk's wall time, s, the host's launch and waits included; the
    // graph's recordings and nodes outside the outer loop and in its body.
    double chunk_seconds() const;
    std::int64_t recordings() const;
    std::int64_t nodes_outside() const;
    std::int64_t nodes_per_iteration() const;

private:
    explicit solver(std::unique_ptr<internal::solver_state> s);
    std::unique_ptr<internal::solver_state> state_;
};

}  // namespace cfdcore::cuda::flow
