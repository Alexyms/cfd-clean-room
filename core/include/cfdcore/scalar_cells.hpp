// The class step's per-face and per-cell expressions of module `scalar`, shared
// by the CPU core's blocks and the device's kernels (ADR-018 G (1), prompt 101).
//
// Each helper is one face's or one cell's arithmetic, the reference's
// operations in the reference's order, marked CFDCORE_INLINE CFDCORE_SHARED:
// the CPU core's block functions (scalar.cpp) call them on a block's elements,
// and the device's kernels (core/cuda/src/transport.cu) one element per
// thread. A helper changes no operation of the block that calls it; moving an
// expression here changes where its text is, not what it computes.

#pragma once

#include "cfdcore/lanes.hpp"
#include "cfdcore/scalar.hpp"

#include <cmath>

namespace cfdcore::scalar {

// A line's boundary node at its low end: the inflow value where the boundary
// face's flux enters the domain (flux > 0), the adjacent cell's value
// otherwise. Units: the scalar's.
CFDCORE_INLINE CFDCORE_SHARED double low_boundary_node(double flux, double inflow, double cell) {
    return lanes::select(lanes::mask_of(flux > 0.0), inflow, cell);
}

// The same at the high end, where an entering flux is negative.
CFDCORE_INLINE CFDCORE_SHARED double high_boundary_node(double flux, double inflow, double cell) {
    return lanes::select(lanes::mask_of(flux < 0.0), inflow, cell);
}

// The upwind flux through an interior face: the volume flux f times the
// upstream cell's value, the low cell's where f > 0.
CFDCORE_INLINE CFDCORE_SHARED double upwind_face_flux(double f, double low, double high) {
    return f * lanes::select(lanes::mask_of(f > 0.0), low, high);
}

// The limited QUICK flux through an interior face (`advective_flux` without
// `upwind`). The upstream, downstream and far nodes are chosen by the flux's
// sign; QUICK's value is three products added left to right, the far node's
// first (`quick_face_values`); a far node inside a SOLID cell is read as the
// upstream value, for the far node and for QUICK's value alike; the clamp is
// `limited_face_value`.
//
// f:                        the face's volume flux
// low, high:                the cell values either side (nodes k, k + 1)
// below, above:             the far nodes (k - 1, k + 2), a boundary node
//                           where the line ends
// solid_below, solid_above: set where that far node is a SOLID cell
// wp0..wp2, wn0..wn2:       the face's QUICK weights (`quick_weights`)
CFDCORE_INLINE CFDCORE_SHARED double quick_face_flux(double f, double low, double high,
                                                     double below, double above,
                                                     lanes::mask solid_below,
                                                     lanes::mask solid_above, double wp0,
                                                     double wp1, double wp2, double wn0,
                                                     double wn1, double wn2) {
    const lanes::mask positive = lanes::mask_of(f > 0.0);
    const double c_c = lanes::select(positive, low, high);
    const double c_d = lanes::select(positive, high, low);
    const double far = lanes::select(positive, below, above);
    const double unlimited = lanes::select(positive, wp0, wn0) * far +
                             lanes::select(positive, wp1, wn1) * c_c +
                             lanes::select(positive, wp2, wn2) * c_d;
    // A far node inside an obstacle is read as the upstream value, the
    // zero-gradient rule a domain wall gets.
    const lanes::mask far_solid = (positive & solid_below) | (~positive & solid_above);
    const double c_up = lanes::select(far_solid, c_c, far);
    const double quick = lanes::select(far_solid, c_c, unlimited);
    return f * limited_face_value(c_up, c_c, c_d, quick);
}

// The flux through an equipment vent face (ADR-014 J), in place of the
// scheme's: the inflow value where the flux enters the room from the SOLID
// side, the room cell's where it leaves.
//
// interior:              the face's volume flux
// solid_low, solid_high: whether the cell on that side is SOLID
// inflow:                the face's inflow value
// c_low, c_high:         the cell values either side
CFDCORE_INLINE CFDCORE_SHARED double vent_face_flux(double interior, bool solid_low,
                                                    bool solid_high, double inflow, double c_low,
                                                    double c_high) {
    const bool entering = (solid_low && interior > 0.0) || (solid_high && interior < 0.0);
    const double room = solid_low ? c_high : c_low;
    return interior * (entering ? inflow : room);
}

// The implicit solve's stencil at one cell, `_neighbour_sum`'s terms added
// east, west (direction 0's high then low face), then each further direction's
// high then low face. `neighbour_terms` starts the sum; `add_neighbours` adds
// one further direction's two terms. Units: conductance times the field's.
CFDCORE_INLINE CFDCORE_SHARED double neighbour_terms(double g_east, double x_east, double g_west,
                                                     double x_west) {
    return g_east * x_east + g_west * x_west;
}
CFDCORE_INLINE CFDCORE_SHARED double add_neighbours(double sum, double g_high, double x_high,
                                                    double g_low, double x_low) {
    sum = sum + g_high * x_high;
    return sum + g_low * x_low;
}

// The residual r = (b + sum_f G_f x_N) - a_P x at a cell, +0.0 where `free`
// is not set (the cell is SOLID or held).
CFDCORE_INLINE CFDCORE_SHARED double stencil_residual(double b, double sum, double a_p, double x,
                                                      lanes::mask free) {
    return lanes::keep(free, (b + sum) - a_p * x);
}

// Whether a residual fails the stop: the reference's `np.abs(r).max() <= stop`
// holds exactly when no cell's mask is set (a NaN residual, or a NaN stop,
// sets it).
CFDCORE_INLINE CFDCORE_SHARED lanes::mask outside_stop(double r, double stop) {
    return lanes::mask_of(!(std::fabs(r) <= stop));
}

// The Jacobi update of a cell, x + r / a_P, +0.0 where the cell is SOLID.
CFDCORE_INLINE CFDCORE_SHARED double jacobi_next(double x, double r, double a_p,
                                                 lanes::mask fluid) {
    return lanes::keep(fluid, x + r / a_p);
}

// The implicit system's diagonal at a cell, V / dt + extra, and its right-hand
// side (V / dt) C*, from `over_dt` = V / dt. `extra` is the sum of the cell's
// face conductances and its sink, formed by the caller in the reference's
// order: direction 0's low then high face, each further direction's low then
// high face, then the sink.
CFDCORE_INLINE CFDCORE_SHARED double system_diagonal(double over_dt, double extra) {
    return over_dt + extra;
}
CFDCORE_INLINE CFDCORE_SHARED double system_rhs(double over_dt, double c_star) {
    return over_dt * c_star;
}

}  // namespace cfdcore::scalar
