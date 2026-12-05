// The momentum predictor on the device (Phase 6 step 7, prompt 104; ADR-018 C
// and K, 7): the CPU core's `momentum::predictor<2>` (cfdcore/momentum.hpp) bit
// for bit, on two directions.
//
// What runs on the device, per component in the CPU core's order: the fluxes
// through the rows of cells (the conductance, with a viscosity field or the
// scalar path's, the mass flux, the coefficients it gives the unknowns on
// either side, the QUICK minus upwind flux with the obstacles' boundary form,
// and form b's stress flux) and through the rows of corners (the corner
// viscosity, from the harmonic means across the transverse faces and their
// mean along s, the wall stencil's viscosity where it is given, the
// conductance, the mass flux, the deferred correction with the domain edges'
// values and the obstacles' walls, the stress flux); the equations of every
// unknown (the neighbour coefficients, the diagonal, the domain edges'
// Dirichlet values and zero gradients, the source with the deferred
// correction, the stress source, the pressure and the relaxation term); and
// the under-relaxed Jacobi sweeps, a vent's faces kept. `stencil_viscosity` is
// the CPU core's too.
//
// Each element's arithmetic is the CPU core's expression on the same operands,
// transcribed (ADR-018 G, option 2), under the build's flags (--fmad=false):
// there is no sum over the field and no iteration count to decide, so every
// value is the CPU core's bit for bit. A call is one CUDA graph of a kernel
// per pass: for each component the cells', the corners' and the unknowns'
// kernels and one kernel a sweep.
//
// Errors follow CLAUDE.md's convention. What the CPU core throws
// std::invalid_argument for (an array of another length, an input `check`
// refuses, a component or slot there is not), these throw for too; a CUDA
// error is a `cuda::status`.

#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <span>

#include "cfdcore/cuda/run.hpp"
#include "cfdcore/grid.hpp"
#include "cfdcore/momentum.hpp"

namespace cfdcore::cuda::momentum {

namespace host = cfdcore::momentum;

// Which viscosities a call reads: the field (mu_eff) or air's, the wall
// stencil's (wall_mu) or the field's own. Each kind is its own graph.
struct viscosities {
    bool field = false;
    bool wall = false;
};

// The arrays a resident call reads and writes, carved when the predictor is
// created: the inputs u, v (their faces, m/s), p (cells, Pa), mu_eff (cells,
// Pa s) and the wall stencil's viscosity of u's and v's pairs (corners, Pa
// s); the outputs u*, v* and the two un-relaxed diagonals (faces). Layouts as
// the CPU core's (momentum.hpp).
struct resident_arrays {
    device_span u, v, p, mu_eff, wall_u, wall_v;
    device_span star_u, star_v, diagonal_u, diagonal_v;
};

class predictor {
public:
    // A predictor on `g` (which must outlive it) from what the CPU core's is
    // built from. Returns null with `out` set when the device cannot hold it.
    // Throws std::invalid_argument for an input the CPU core's `check` refuses.
    static std::unique_ptr<predictor> create(const grid::grid<2>& g,
                                             const host::predictor_input<2>& input, status& out);

    ~predictor();
    predictor(const predictor&) = delete;
    predictor& operator=(const predictor&) = delete;

    // `host::predictor::predict` on the device: the arguments cross to the
    // resident arrays (`upload`), the call's graph runs (`launch`), and u*, v*
    // and the diagonals cross back (`download`).
    //
    // velocity: per component, its faces, m/s (u: ny by nx + 1, v: ny + 1 by
    //           nx, row-major as momentum.hpp lays them out)
    // p:        the pressure, one value per cell, Pa
    // mu_eff:   the effective viscosity, one value per cell, Pa s; empty for
    //           air's. Its check (check_viscosity) is the caller's, as it is the
    //           CPU core's caller's
    // wall_mu:  per component's pair, the wall stencil's viscosity, one value
    //           per corner ((ny + 1) by (nx + 1)), Pa s; empty for both pairs
    //           for the field's own. Its check (check_wall_viscosity) is the
    //           caller's
    // star:     output, per component, u* and v*, the velocity's faces, m/s
    // diagonal: output, per component, the un-relaxed a_P of each face, kg/s
    //           per unit depth
    // The outputs overlap no input. Throws std::invalid_argument as the CPU
    // core's `predict` does, and for a wall viscosity given for one
    // component's pair and not the other's (the reference's `wall_mu` holds
    // both or is None).
    status predict(const std::array<std::span<const double>, 2>& velocity,
                   std::span<const double> p, std::span<const double> mu_eff,
                   const host::per_pair<std::span<const double>, 2>& wall_mu,
                   const std::array<std::span<double>, 2>& star,
                   const std::array<std::span<double>, 2>& diagonal);

    // One component's equations as the CPU core's `equations` leaves them.
    //
    // c:          the component, 0 or 1
    // velocity, p, mu_eff, wall_mu: as `predict` takes them
    // diagonal:   output, a_P, the component's faces, kg/s per unit depth
    // neighbours: output, the four neighbour coefficients (a_s+, a_s-, a_t+,
    //             a_t-), each the component's faces, kg/s per unit depth
    // source:     output, the component's faces, N per unit depth: what the
    //             sweeps read, at the unknowns; elsewhere it holds what the
    //             kernel left, as the CPU core's holds what its last call left
    // Throws std::invalid_argument for a component that is not 0 or 1, and as
    // `predict` does.
    status equations(int c, const std::array<std::span<const double>, 2>& velocity,
                     std::span<const double> p, std::span<const double> mu_eff,
                     const host::per_pair<std::span<const double>, 2>& wall_mu,
                     std::span<double> diagonal, const std::array<std::span<double>, 4>& neighbours,
                     std::span<double> source);

    // `host::predictor::stencil_viscosity` on the device.
    //
    // mu_eff: the effective viscosity, one value per cell, Pa s
    // out:    output, per component's pair, the stencil's viscosity at each
    //         corner ((ny + 1) by (nx + 1)), Pa s
    // Throws std::invalid_argument for an array of another length.
    status stencil_viscosity(std::span<const double> mu_eff,
                             const host::per_pair<std::span<double>, 2>& out);

    // The resident call, for a caller that keeps its arrays on the device (the
    // flow solve): `arrays` names the resident arrays; `upload` puts a call's
    // arguments on them (as `predict` takes them, waiting for the copies);
    // `launch` enqueues the graph of `kind` on them, without a crossing and
    // without a wait; `synchronize` waits for it, and a kernel's fault is
    // reported there; `download` reads u*, v* and the diagonals (as `predict`
    // writes them, waiting for the copies). The arena is not cleared when it
    // is carved: `launch` reads whatever the resident arrays hold, so u, v and
    // p must be uploaded (or written on the device) before the first launch,
    // and mu_eff and the wall viscosities before the first launch of a kind
    // that reads them. `upload` and `download` throw std::invalid_argument as
    // `predict` does.
    const resident_arrays& arrays() const;
    status upload(const std::array<std::span<const double>, 2>& velocity,
                  std::span<const double> p, std::span<const double> mu_eff,
                  const host::per_pair<std::span<const double>, 2>& wall_mu);
    status launch(viscosities kind);
    status synchronize();
    status download(const std::array<std::span<double>, 2>& star,
                    const std::array<std::span<double>, 2>& diagonal);

    // The device's flow solve's hooks (prompt 105). `share_stream` makes the
    // predictor enqueue on `owner`'s stream (device_resources::share_stream), so
    // that the flow's graph captures its work; `enqueue` and `enqueue_stencil`
    // put the resident call of `kind` and `stencil_viscosity` (from the resident
    // mu_eff into `stencil(c)`) on that stream, without a graph of its own and
    // without a wait; `stencil(c)` is component c's pair's stencil viscosity,
    // corners, Pa s; `wall_read(c)` the masks of the corners `check_wall_viscosity`
    // reads, and `solid` the grid's SOLID masks, one per cell, as words.
    status share_stream(const device_resources& owner);
    status enqueue(viscosities kind);
    status enqueue_stencil();
    device_span stencil(int c) const;
    const std::int64_t* wall_read(int c) const;
    const std::int64_t* solid() const;

    // The device seconds of one replay of the resident graph of `kind`, by
    // CUDA events (device_resources::device_seconds).
    status time_resident(viscosities kind, double& seconds);

    // The graph's nodes, and how many times each kind was recorded.
    std::int64_t nodes(viscosities kind) const;
    std::int64_t recordings(viscosities kind) const;

    // The CPU core's predictor built beside it from the same input.
    const host::predictor<2>& cpu() const;
    host::predictor<2>& cpu();
    const grid::grid<2>& mesh() const;

    struct state;

private:
    explicit predictor(std::unique_ptr<state> s);
    std::unique_ptr<state> state_;
};

}  // namespace cfdcore::cuda::momentum
