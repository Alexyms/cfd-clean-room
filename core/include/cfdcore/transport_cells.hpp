// The class step's per-face and per-cell expressions of module `transport`,
// shared by the CPU core's blocks (transport.cpp) and the device's kernels
// (core/cuda/src/transport.cu): ADR-018 G (1), prompt 101. Each is one
// element's arithmetic, the reference's operations in the reference's order,
// marked CFDCORE_INLINE CFDCORE_SHARED.

#pragma once

#include "cfdcore/lanes.hpp"

namespace cfdcore::transport {

// Whether a double is finite: x - x is zero for a finite x and NaN otherwise.
CFDCORE_INLINE CFDCORE_SHARED bool is_finite(double x) { return x - x == 0.0; }

// The field a step starts from at one cell (`np.array(C_k, copy=True)`, then
// `c[self._solid] = 0.0`): the value, +0.0 where `fluid` is not set.
CFDCORE_INLINE CFDCORE_SHARED double start_value(lanes::mask fluid, double value) {
    return lanes::keep(fluid, value);
}

// The distance-weighted harmonic mean of two cell values at the face between
// them (`_harmonic_mean`), evaluated as `(d_low + d_high) low high / (d_low high
// + d_high low)` and zero where the denominator is not positive.
CFDCORE_INLINE CFDCORE_SHARED double harmonic_mean(double low, double high, double d_low,
                                                   double d_high) {
    const double denominator = d_low * high + d_high * low;
    const lanes::mask positive = lanes::mask_of(denominator > 0.0);
    const double safe = lanes::select(positive, denominator, 1.0);
    return lanes::select(positive, (d_low + d_high) * low * high / safe, 0.0);
}

// `_advecting_velocities` at one face: the air's velocity where the face
// carries a flux (`live`), less the class's settling velocity where `settles`
// (the vertical direction's marked faces), plus the drift where the face is
// interior between two non-SOLID cells (`inner`), in that order. The settling
// and the drift terms are left out where the caller has none (`vertical`,
// `drift` false), as the reference forms the sum. m/s.
CFDCORE_INLINE CFDCORE_SHARED double advecting_velocity(lanes::mask live, double face,
                                                        bool vertical, lanes::mask settles,
                                                        double settling, bool drift,
                                                        lanes::mask inner, double drift_value) {
    double velocity = lanes::select(live, face, 0.0);
    if (vertical) {
        velocity = velocity - lanes::select(settles, settling, 0.0);
    }
    if (drift) {
        velocity = velocity + lanes::select(inner, drift_value, 0.0);
    }
    return velocity;
}

// The conductance at one face: `D_B G`, or `(D_B + nu_f / Sc_t) G` with an
// eddy viscosity, G the conductance per unit diffusivity (m).
CFDCORE_INLINE CFDCORE_SHARED double face_conductance(bool turbulent, double diffusion,
                                                      double nu_face, double schmidt,
                                                      double unit) {
    return turbulent ? (diffusion + nu_face / schmidt) * unit : diffusion * unit;
}

// The divergence of the advective fluxes at a cell, the reference's
// `adv_u[:, 1:] - adv_u[:, :-1] + adv_v[1:, :] - adv_v[:-1, :]` left to right:
// direction 0's high face less its low (`divergence_start`), then each further
// direction's high face added and its low face taken away (`add_divergence`).
CFDCORE_INLINE CFDCORE_SHARED double divergence_start(double high0, double low0) {
    return high0 - low0;
}
CFDCORE_INLINE CFDCORE_SHARED double add_divergence(double divergence, double high, double low) {
    divergence = divergence + high;
    return divergence - low;
}

// The explicit update at a cell, `c - dt * divergence / volume`; the source's
// `+ dt * rate` is added by `add_source`; `start_value` puts the SOLID cells at
// zero after both.
CFDCORE_INLINE CFDCORE_SHARED double explicit_value(double c, double dt, double divergence,
                                                    double volume) {
    return c - dt * divergence / volume;
}
CFDCORE_INLINE CFDCORE_SHARED double add_source(double value, double dt_rate) {
    return value + dt_rate;
}

// The particles deposited through one face in a step (`_book_deposition`):
// the deposition per face times dt, times the sum of the two cells' values.
CFDCORE_INLINE CFDCORE_SHARED double deposition_term(double deposit_dt, double low, double high) {
    return deposit_dt * (low + high);
}

}  // namespace cfdcore::transport
