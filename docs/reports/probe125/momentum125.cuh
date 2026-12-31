// The arithmetic of one velocity face, shared by the one-grid program
// (flow125.cuh) and the cubes (blocks125.cu): a face reads its neighbours by the
// strides of a view, and the two forms differ in the view alone.

#pragma once

#include "device125.cuh"

#include <cstdint>

namespace probe {

constexpr double advection_factor = PROBE125_FAULT == 1 ? 0.9 : 1.0;
constexpr double viscosity_factor = PROBE125_FAULT == 2 ? 0.9 : 1.0;
PROBE_SHARED constexpr bool keeps_gradient(int d) { return !(PROBE125_FAULT == 3 && d == 1); }

// The velocity at the low faces of the cells, and the eddy viscosity at their
// centres. cs[d]: the offset to the next cell along d. fs[e][d]: the offset to
// the next face along d in the field of the faces normal to e.
template <class T>
struct velocity_view {
    const T* u[3];  // m/s
    const T* nu_t;  // m^2/s
    int cs[3];
    int fs[3][3];
};

// Bits of a cell's `faces` word, five for each direction d. The first is set where
// the cell's low face normal to d is solved for (both cells are fluid). The others
// say, for the two directions t = d + 1 and d + 2 (mod 3), low side then high,
// that no face lies beyond this one along t: a wall is half a cell away.
constexpr int faces_per_direction = 5;
PROBE_SHARED inline bool is_solved(unsigned faces, int d) {
    return (faces >> (faces_per_direction * d)) & 1u;
}
PROBE_SHARED inline bool at_wall(unsigned faces, int d, int s, int high) {
    return (faces >> (faces_per_direction * d + 1 + 2 * s + high)) & 1u;
}

// The last bit is set in the cells over a return. Air leaves through the floor
// there and takes its sideways velocity with it, so beyond the floor that velocity
// is read as the face's own, not as a wall's.
constexpr unsigned over_return = 1u << 15;

// The velocity along a wall at the point beyond it, over the velocity at the face:
// `slip`, or 1 below a cell over a return. t: the direction the wall lies in.
template <class T>
PROBE_SHARED T beyond_wall(unsigned faces, int t, int high, T slip) {
    return t == 2 && high == 0 && (faces & over_return) != 0 ? T(1) : slip;
}

// The acceleration of the low face normal to D of a cell by advection and
// viscosity, m/s^2: central differences of the momentum fluxes u_D u_t and of the
// stresses (nu + nu_t)(du_D/dx_t + du_t/dx_D), over the box centred on the face.
//
// c: the cell; b[e]: its low face in the field normal to e; faces: its word.
// nu: m^2/s. slip: the value beyond a wall over the value at the face, -1 for a
// wall the air sticks to and 1 for one it slides along. per_h: 1 / h, 1/m.
template <int D, class T>
PROBE_SHARED T acceleration(const velocity_view<T>& v, unsigned faces, int c, const int b[3], T nu,
                            T slip, T per_h) {
    constexpr T advection = T(advection_factor);
    const T* u = v.u[D];
    const int face = b[D];
    const int below = c - v.cs[D];
    const T here = u[face];
    const T ahead = u[face + v.fs[D][D]];
    const T behind = u[face - v.fs[D][D]];
    const T at_ahead = T(0.5) * (here + ahead);
    const T at_behind = T(0.5) * (here + behind);
    T sum = -advection * (at_ahead * at_ahead - at_behind * at_behind) +
            T(2) * per_h *
                ((nu + v.nu_t[c]) * (ahead - here) - (nu + v.nu_t[below]) * (here - behind));
    const T middle = v.nu_t[c] + v.nu_t[below];
    for (int s = 0; s < 2; ++s) {
        const int t = (D + 1 + s) % 3;
        const bool wall_low = at_wall(faces, D, s, 0);
        const bool wall_high = at_wall(faces, D, s, 1);
        const T low = wall_low ? beyond_wall(faces, t, 0, slip) * here : u[face - v.fs[D][t]];
        const T high = wall_high ? beyond_wall(faces, t, 1, slip) * here : u[face + v.fs[D][t]];
        // The velocity along t at the two edges: its faces either side of each.
        const T* w = v.u[t];
        const int edge = b[t];
        const T low_right = w[edge], low_left = w[edge - v.fs[t][D]];
        const T high_right = w[edge + v.fs[t][t]];
        const T high_left = w[edge + v.fs[t][t] - v.fs[t][D]];
        const T nu_low =
            nu + (wall_low ? T(0.5) * middle
                           : T(0.25) * (middle + v.nu_t[c - v.cs[t]] + v.nu_t[below - v.cs[t]]));
        const T nu_high =
            nu + (wall_high ? T(0.5) * middle
                            : T(0.25) * (middle + v.nu_t[c + v.cs[t]] + v.nu_t[below + v.cs[t]]));
        sum += -advection * T(0.25) *
                   ((high_right + high_left) * (here + high) - (low_right + low_left) * (here + low)) +
               per_h * (nu_high * ((high - here) + (high_right - high_left)) -
                        nu_low * ((here - low) + (low_right - low_left)));
    }
    return sum * per_h;
}

// One stage's numbers. The new velocity is u + dt (now H + before H_old) - share dt
// grad p, H the acceleration.
template <class T>
struct stage {
    T now, before;  // times dt, s
    T share;        // times dt, s
};

// Steps the low face normal to D of a cell to the predicted velocity `next` and
// keeps its acceleration in `history`. p: the last pressure over density, m^2/s^2.
// force: an acceleration to add, m/s^2.
template <int D, class T>
PROBE_SHARED void step_face(const velocity_view<T>& v, unsigned faces, int c, const int b[3], T nu,
                            T slip, T per_h, const stage<T>& s, const T* p, T force, T* next,
                            T* history) {
    if (!is_solved(faces, D)) return;
    const T a = acceleration<D>(v, faces, c, b, nu, slip, per_h) + force;
    const T gradient = keeps_gradient(D) ? per_h * (p[c] - p[c - v.cs[D]]) : T(0);
    next[b[D]] = v.u[D][b[D]] + (s.now * a + s.before * history[b[D]]) - s.share * gradient;
    history[b[D]] = a;
}

}  // namespace probe
