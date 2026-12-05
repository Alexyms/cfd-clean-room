// The k-epsilon model and the wall functions on the device (Phase 6 step 7,
// prompt 105; ADR-018 C and K, 7): the CPU core's `turbulence::model<2>` and
// `walls::boundary<2>` (cfdcore/turbulence.hpp, cfdcore/walls.hpp) bit for bit,
// on two directions.
//
// What runs on the device, in the CPU core's order: the faces that carry air,
// the pseudo-time step and the volume fluxes, the corner gradients and the
// strain, the production and the decay of both variants (RNG's cube of eta by
// the device's form of the C library's pow, prompt 104), the advective fluxes by
// upwind or the UMIST-limited QUICK value with the vents' faces, the explicit
// fields, the conductances, each implicit solve by diagonal-preconditioned
// conjugate gradients with every dot product in `reduce::blocked_dot`'s order (a
// block per row of cells, the rows' sums added to 0.0 in order) and the stop
// confirmed on the true residual, its fallback to Jacobi from C* at the cap or a
// value at or below zero, the positivity test, and the end of the step; the
// boundary's wall viscosity, the wall cells' eps and production, the edges'
// tangential velocities and the inflow values. Each element's arithmetic is the
// CPU core's expression on the same operands, transcribed (ADR-018 G, option
// 2) or through the shared helpers of scalar_cells.hpp, under the build's flags
// (--fmad=false), and each sum in the CPU core's order, so every value, count
// and status is the CPU core's.
//
// One departure: the implicit solves form no leftover, so a step's
// `leftover` and `leftover_sums` stay zero. The CPU core's solve forms one for a
// caller that books it (the class step); the model's solves have no bound and
// nothing reads their leftover. Every other number of a solve, its conjugate
// gradients' restarts among them, is the CPU core's.
//
// Errors follow CLAUDE.md's convention. What the CPU core throws
// std::invalid_argument for (an array of another length, an input `check`
// refuses), these throw for too, by the CPU core's own checks; a CUDA error is
// a `cuda::status`.

#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "cfdcore/cuda/run.hpp"
#include "cfdcore/grid.hpp"
#include "cfdcore/turbulence.hpp"
#include "cfdcore/walls.hpp"

namespace cfdcore::cuda::turbulence {

namespace host = cfdcore::turbulence;

namespace internal {
struct model_state;
struct boundary_state;
}  // namespace internal

// The terms a step forms (`host::model::terms`), read back: cell fields.
struct terms_fields {
    std::vector<double> production;
    std::vector<double> rng_r;
    std::vector<double> growth_eps;
    std::vector<double> decay_k;
    std::vector<double> decay_eps;
};

class model {
public:
    // A model on the CPU core's model `cpu` (which must outlive it, with its
    // grid): every fixed array is the CPU core's, copied. Returns null with `out`
    // set when the device cannot hold it.
    static std::unique_ptr<model> create(const host::model<2>& cpu, status& out);

    ~model();
    model(const model&) = delete;
    model& operator=(const model&) = delete;

    // The blocks, each the CPU core's of the same name on the same arguments,
    // with the same units and shapes (turbulence.hpp): host arrays in, the call
    // on the device, host arrays out. Each throws std::invalid_argument for an
    // array of another length, as the CPU core's does.
    //
    // k, eps, nu_t: cell fields; velocity: per component its faces, m/s;
    // conditions: as `host::conditions` holds them; out: as the CPU core's.
    status eddy_viscosity(std::span<const double> k, std::span<const double> eps,
                          std::span<double> out);
    status corner_gradient(int c, std::span<const double> velocity, std::span<const double> low,
                           std::span<const double> high, std::span<double> out);
    status strain_squared(const std::array<std::span<const double>, 2>& velocity,
                          const host::conditions<2>& conditions, std::span<double> out);
    // The terms of the state, the faces and the conditions, read into `out`.
    status terms(const host::state& s, const std::array<std::span<const double>, 2>& velocity,
                 const host::conditions<2>& conditions, terms_fields& out);
    // The pseudo-time step of the faces into `dt` (a cell field), and whether a
    // non-SOLID cell moves (where none does, `dt` holds nothing of use).
    status pseudo_time_step(const std::array<std::span<const double>, 2>& velocity,
                            std::span<double> dt, bool& moves);
    // Step 1 of one quantity at the pseudo-time step of `velocity` (which this
    // call forms, as the binding's `advected` forms it first).
    status advected(const std::array<std::span<const double>, 2>& velocity,
                    std::span<const double> q,
                    const std::array<std::span<const double>, 2>& inflow, std::span<double> out);
    // Steps 1 and 2, the pseudo-time step and the terms formed first.
    status explicit_fields(const host::state& s,
                           const std::array<std::span<const double>, 2>& velocity,
                           const host::conditions<2>& conditions, std::span<double> k_star,
                           std::span<double> eps_star);
    // The conductances of `which` from nu_t: per direction, its faces.
    status conductances(host::quantity which, std::span<const double> nu_t,
                        const std::array<std::span<double>, 2>& out);
    // One step (`host::model::step`): k, eps and nu_t after it, and the step's
    // result; the bad cells of the quantity a status names are counted by the
    // CPU core's `find_bad` on the device's field, as the CPU core counts its
    // own. The caller's checks are the caller's, as the CPU core's are.
    status step(const host::state& s, const std::array<std::span<const double>, 2>& velocity,
                const host::conditions<2>& conditions, std::span<double> k, std::span<double> eps,
                std::span<double> nu_t, host::step_result& result);

    // The step graph's nodes outside its loops, and its recordings.
    std::int64_t nodes() const;
    std::int64_t recordings() const;

    // The CPU core's model it was made from.
    const host::model<2>& cpu() const;
    const grid::grid<2>& mesh() const;

    internal::model_state& internals() { return *state_; }

private:
    explicit model(std::unique_ptr<internal::model_state> s);
    std::unique_ptr<internal::model_state> state_;
};

}  // namespace cfdcore::cuda::turbulence

namespace cfdcore::cuda::walls {

namespace host = cfdcore::walls;

namespace internal {
using turbulence_state = cfdcore::cuda::turbulence::internal::boundary_state;
}

// The conditions of one step, read back (`host::boundary::conditions`'s arrays):
// the inflow values per direction (faces), each component's tangential velocity
// on its pair's low and high edge, eps at the wall cells and their production.
struct conditions_fields {
    std::array<std::vector<double>, 2> inflow_k;
    std::array<std::vector<double>, 2> inflow_eps;
    std::array<std::vector<double>, 2> low;
    std::array<std::vector<double>, 2> high;
    std::vector<double> eps_wall;
    std::vector<double> production;
};

class boundary {
public:
    // A boundary on the CPU core's boundary `cpu` (which must outlive it, with
    // its grid): every fixed array is the CPU core's, copied. Returns null with
    // `out` set when the device cannot hold it.
    static std::unique_ptr<boundary> create(const host::boundary<2>& cpu, status& out);

    ~boundary();
    boundary(const boundary&) = delete;
    boundary& operator=(const boundary&) = delete;

    // `host::boundary::wall_viscosity` on the device.
    //
    // k:         cells, m^2/s^2
    // elsewhere: per component's pair, the viscosity every other face of the
    //            wall stencil keeps, corners ((ny + 1) by (nx + 1)), Pa s
    // out:       output per component's pair, corners, Pa s
    // Throws std::invalid_argument for an array of another length.
    status wall_viscosity(std::span<const double> k,
                          const std::array<std::span<const double>, 2>& elsewhere,
                          const std::array<std::span<double>, 2>& out);

    // `host::boundary::conditions` on the device, read back into `out`.
    //
    // velocity: per component, its faces, m/s; k, eps: cells
    // Throws std::invalid_argument for an array of another length.
    status conditions(const std::array<std::span<const double>, 2>& velocity,
                      std::span<const double> k, std::span<const double> eps,
                      conditions_fields& out);

    // The CPU core's boundary it was made from.
    const host::boundary<2>& cpu() const;
    const grid::grid<2>& mesh() const;

    internal::turbulence_state& internals() { return *state_; }

private:
    explicit boundary(std::unique_ptr<internal::turbulence_state> s);
    std::unique_ptr<internal::turbulence_state> state_;
};

}  // namespace cfdcore::cuda::walls
