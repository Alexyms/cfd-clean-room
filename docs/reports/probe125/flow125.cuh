// A 3D incompressible flow on uniform cubic cells: velocities on the faces, a
// fractional step, an eddy viscosity from the strain, one carried quantity.
//
// Fields are held as the core holds them (core/include/cfdcore/layout.hpp):
// direction 0 the fastest, a cell field of n0 n1 n2 values and, for each
// direction, a field of the faces normal to it with one more entry that way. The
// velocities on the domain's own faces and on the solid boxes' are given and never
// change. T is the precision of every field.

#pragma once

#include "momentum125.cuh"
#include "pressure125.cuh"

#include <array>
#include <cmath>
#include <functional>

namespace probe {

enum class scheme { two_step, three_stage };

// The box, its cells and what bounds the air, in host memory.
struct geometry {
    std::array<int, 3> n;
    double h;                         // m
    std::vector<std::uint8_t> solid;  // per cell, may be empty (no box)
    std::array<std::vector<double>, 3> boundary;  // given face velocities, m/s; may be empty (0)

    int cells() const { return n[0] * n[1] * n[2]; }
    int cell(int i, int j, int k) const { return i + n[0] * (j + n[1] * k); }
    int face_stride(int e, int d) const {
        return d == 0 ? 1 : d == 1 ? n[0] + (e == 0) : (n[0] + (e == 0)) * (n[1] + (e == 1));
    }
    int face(int e, int i, int j, int k) const {
        return i + j * face_stride(e, 1) + k * face_stride(e, 2);
    }
    int face_count(int e) const { return cells() / n[e] * (n[e] + 1); }
    bool fluid(int i, int j, int k) const {
        if (i < 0 || j < 0 || k < 0 || i >= n[0] || j >= n[1] || k >= n[2]) return false;
        return solid.empty() || !solid[cell(i, j, k)];
    }

    // The `open` byte of every cell (pressure125.cuh).
    std::vector<std::uint8_t> open_bytes() const {
        std::vector<std::uint8_t> open(cells(), 0);
        each([&](int i, int j, int k, int c) {
            if (!fluid(i, j, k)) return;
            for (int d = 0; d < 3; ++d) {
                for (int high = 0; high < 2; ++high) {
                    const int s = high ? 1 : -1;
                    if (fluid(i + s * (d == 0), j + s * (d == 1), k + s * (d == 2))) {
                        open[c] |= std::uint8_t(1u << (2 * d + high));
                    }
                }
            }
        });
        return open;
    }

    // The `faces` word of every cell (momentum125.cuh).
    std::vector<std::uint16_t> face_words() const {
        std::vector<std::uint16_t> words(cells(), 0);
        each([&](int i, int j, int k, int c) {
            for (int d = 0; d < 3; ++d) {
                const int a[3] = {i, j, k};
                const int b[3] = {i - (d == 0), j - (d == 1), k - (d == 2)};
                if (!fluid(a[0], a[1], a[2]) || !fluid(b[0], b[1], b[2])) continue;
                unsigned bits = 1;
                for (int s = 0; s < 2; ++s) {
                    const int t = (d + 1 + s) % 3;
                    for (int high = 0; high < 2; ++high) {
                        const int step = high ? 1 : -1;
                        const int e[3] = {step * (t == 0), step * (t == 1), step * (t == 2)};
                        const bool face_there = fluid(a[0] + e[0], a[1] + e[1], a[2] + e[2]) ||
                                                fluid(b[0] + e[0], b[1] + e[1], b[2] + e[2]);
                        if (!face_there) bits |= 1u << (1 + 2 * s + high);
                    }
                }
                words[c] |= std::uint16_t(bits << (faces_per_direction * d));
            }
            if (k == 0 && !boundary[2].empty() && boundary[2][face(2, i, j, 0)] < 0.0) {
                words[c] |= std::uint16_t(over_return);
            }
        });
        return words;
    }

    template <class F>
    void each(F body) const {
        for (int k = 0, c = 0; k < n[2]; ++k) {
            for (int j = 0; j < n[1]; ++j) {
                for (int i = 0; i < n[0]; ++i, ++c) body(i, j, k, c);
            }
        }
    }
};

// The stages of a step of dt after one of dt_before (0 at the start, where the
// two-step scheme takes its first step alone).
template <class T>
std::vector<stage<T>> stages_of(scheme s, double dt, double dt_before) {
    if (s == scheme::two_step) {
        // Adams-Bashforth: 3/2 and -1/2 for equal steps.
        const double ratio = dt_before > 0.0 ? dt / dt_before : 0.0;
        return {{T(dt * (1.0 + 0.5 * ratio)), T(-dt * 0.5 * ratio), T(dt)}};
    }
    // Runge-Kutta 3 in Wray's low-storage form.
    return {{T(dt * 8.0 / 15.0), T(0), T(dt * 8.0 / 15.0)},
            {T(dt * 5.0 / 12.0), T(-dt * 17.0 / 60.0), T(dt * 2.0 / 15.0)},
            {T(dt * 3.0 / 4.0), T(-dt * 5.0 / 12.0), T(dt / 3.0)}};
}

// A body force: the acceleration along d at a point (m) and time (s), m/s^2.
struct no_force {
    PROBE_SHARED double operator()(int, double, double, double, double) const { return 0.0; }
};

// Seconds spent in each part of a step, filled where `flow::divide` is set.
struct parts {
    double momentum = 0, eddy = 0, pressure = 0, correction = 0;
};

struct step_report {
    int cycles = 0;          // multigrid cycles, all stages
    int most_cycles = 0;     // in one solve
    double residual = 0.0;   // the last solve's
};

struct room_state {
    double kinetic_energy;  // the mean of |u|^2 / 2 over the fluid cells, m^2/s^2
    double speed_sum;       // the largest, over the fluid cells, of the sum over the
                            // three directions of the larger face speed, m/s
};

struct mass_state {
    double largest;   // the largest net outflow of a fluid cell, m^3/s
    double absolute;  // the sum over the fluid cells of its size, m^3/s
};

template <class T>
struct flow {
    geometry g;
    int cells;
    double fluid_cells;
    int first_fluid;
    double nu;           // m^2/s
    double smagorinsky;  // the model's constant; 0 leaves it out
    T slip;
    scheme method = scheme::two_step;
    double rtol = 1e-4;
    double mean_divergence = 0.0;  // of the given face velocities, 1/s
    bool divide = false;
    double dt_before = 0.0;
    double time = 0.0;
    parts spent;

    array<T> u[3], next[3], history[3];
    array<T> nu_t, p, phi, c, c_next;
    array<std::uint16_t> faces;
    array<std::uint8_t> open, fluid;
    pressure_solver<T> solver;

    void build(const geometry& from, double viscosity, double model_constant, double wall_slip) {
        g = from;
        cells = g.cells();
        nu = viscosity;
        smagorinsky = model_constant;
        slip = T(wall_slip);
        for (int d = 0; d < 3; ++d) {
            for (array<T>* field : {&u[d], &next[d], &history[d]}) field->allocate(g.face_count(d));
        }
        for (array<T>* field : {&nu_t, &p, &phi, &c, &c_next}) field->allocate(cells);
        const auto open_bytes = g.open_bytes();
        std::vector<std::uint8_t> is_fluid(cells, 0);
        g.each([&](int i, int j, int k, int cell) { is_fluid[cell] = g.fluid(i, j, k); });
        fluid_cells = 0;
        for (auto f : is_fluid) fluid_cells += f;
        first_fluid = 0;
        while (!is_fluid[first_fluid]) ++first_fluid;
        faces.allocate(cells);
        faces.upload(g.face_words());
        open.allocate(cells);
        open.upload(open_bytes);
        fluid.allocate(cells);
        fluid.upload(is_fluid);
        solver.build(g.n, g.h, open_bytes, is_fluid);
        if (!g.boundary[0].empty()) set_velocity(g.boundary);
    }

    velocity_view<T> view() const {
        velocity_view<T> v;
        for (int e = 0; e < 3; ++e) {
            v.u[e] = u[e].data;
            v.cs[e] = e == 0 ? 1 : e == 1 ? g.n[0] : g.n[0] * g.n[1];
            for (int d = 0; d < 3; ++d) v.fs[e][d] = g.face_stride(e, d);
        }
        v.nu_t = nu_t.data;
        return v;
    }

    // A cell's position and its low faces' indices.
    struct locator {
        int n0, n1;
        int fs[3][3];
        PROBE_SHARED void operator()(int cell, int at[3], int b[3]) const {
            at[0] = cell % n0;
            const int row = cell / n0;
            at[1] = row % n1;
            at[2] = row / n1;
            for (int e = 0; e < 3; ++e) b[e] = at[0] + at[1] * fs[e][1] + at[2] * fs[e][2];
        }
    };
    locator locate() const {
        locator l{g.n[0], g.n[1], {}};
        for (int e = 0; e < 3; ++e) {
            for (int d = 0; d < 3; ++d) l.fs[e][d] = g.face_stride(e, d);
        }
        return l;
    }

    // Sets every face velocity, the given ones too, and starts the time schemes
    // again. The mean divergence the given faces leave (rounding, in a room whose
    // supply and returns balance) is what no pressure can remove.
    void set_velocity(const std::array<std::vector<double>, 3>& values) {
        for (int d = 0; d < 3; ++d) {
            const std::vector<T> rounded(values[d].begin(), values[d].end());
            u[d].upload(rounded);
            next[d].upload(rounded);
        }
        dt_before = 0.0;
        mean_divergence = net_outflow() / (fluid_cells * g.h * g.h * g.h);
    }

    // The net flow out through the domain's own faces, m^3/s, from the fields held.
    double net_outflow() const { return boundary_flow(1) - boundary_flow(-1); }

    // The flow through the domain's own faces, out of the room (sign 1) or into it
    // (sign -1), m^3/s.
    double boundary_flow(int sign) const {
        double total = 0.0;
        for (int d = 0; d < 3; ++d) {
            const std::vector<T> field = u[d].download();
            const int a = (d + 1) % 3, b = (d + 2) % 3;
            for (int m = 0; m < g.n[b]; ++m) {
                for (int l = 0; l < g.n[a]; ++l) {
                    int at[3];
                    at[a] = l;
                    at[b] = m;
                    at[d] = 0;
                    const double low = -double(field[g.face(d, at[0], at[1], at[2])]);
                    at[d] = g.n[d];
                    const double high = double(field[g.face(d, at[0], at[1], at[2])]);
                    total += std::max(0.0, sign * low) + std::max(0.0, sign * high);
                }
            }
        }
        return total * g.h * g.h;
    }

    // The Smagorinsky model: nu_t = (C h)^2 |S|, |S|^2 = 2 S_ij S_ij from the
    // velocities at the centres of the cell and its six neighbours.
    void eddy_viscosity() {
        const auto v = view();
        const auto where = locate();
        const auto* o = open.data;
        const auto* f = fluid.data;
        const auto* words = faces.data;
        const T per_h = T(1.0 / g.h), wall = slip;
        const T length2 = T(smagorinsky * g.h * smagorinsky * g.h);
        T* out = nu_t.data;
        for_each(cells, [=] __device__(int c) {
            if (!f[c]) return;
            int at[3], b[3];
            where(c, at, b);
            T gradient[3][3];
            for (int d = 0; d < 3; ++d) {
                const T* w = v.u[d];
                const int across = v.fs[d][d];
                const T centre = T(0.5) * (w[b[d]] + w[b[d] + across]);
                gradient[d][d] = per_h * (w[b[d] + across] - w[b[d]]);
                for (int s = 1; s < 3; ++s) {
                    const int t = (d + s) % 3;
                    const int low = b[d] - v.fs[d][t], high = b[d] + v.fs[d][t];
                    const T under = is_open(o[c], t, 0)
                                        ? T(0.5) * (w[low] + w[low + across])
                                        : beyond_wall(words[c], t, 0, wall) * centre;
                    const T over = is_open(o[c], t, 1) ? T(0.5) * (w[high] + w[high + across])
                                                       : wall * centre;
                    gradient[d][t] = T(0.5) * per_h * (over - under);
                }
            }
            T strain2 = 0;
            for (int d = 0; d < 3; ++d) {
                const int t = (d + 1) % 3;
                const T shear = gradient[d][t] + gradient[t][d];
                strain2 += T(2) * gradient[d][d] * gradient[d][d] + shear * shear;
            }
            out[c] = length2 * sqrt(strain2);
        });
    }

    // Advection, viscosity and the last pressure's gradient, explicit: u to `next`.
    template <class Force>
    void predict(const stage<T>& s, Force force) {
        const auto v = view();
        const auto where = locate();
        const auto* words = faces.data;
        const T* pressure = p.data;
        const T viscosity = T(viscosity_factor * nu), per_h = T(1.0 / g.h), wall = slip;
        const double h = g.h, now = time;
        T *n0 = next[0].data, *n1 = next[1].data, *n2 = next[2].data;
        T *h0 = history[0].data, *h1 = history[1].data, *h2 = history[2].data;
        for_each(cells, [=] __device__(int c) {
            const unsigned word = words[c];
            if (word == 0) return;
            int at[3], b[3];
            where(c, at, b);
            const double x = (at[0] + 0.5) * h, y = (at[1] + 0.5) * h, z = (at[2] + 0.5) * h;
            step_face<0>(v, word, c, b, viscosity, wall, per_h, s, pressure,
                         T(force(0, x - 0.5 * h, y, z, now)), n0, h0);
            step_face<1>(v, word, c, b, viscosity, wall, per_h, s, pressure,
                         T(force(1, x, y - 0.5 * h, z, now)), n1, h1);
            step_face<2>(v, word, c, b, viscosity, wall, per_h, s, pressure,
                         T(force(2, x, y, z - 0.5 * h, now)), n2, h2);
        });
        for (int d = 0; d < 3; ++d) u[d].swap(next[d]);
    }

    // The pressure's right side, minus the divergence over the stage's time, in the
    // solver's residual. Returns its 2-norm.
    double right_side(double dt) {
        const auto v = view();
        const auto where = locate();
        const auto* f = fluid.data;
        const T per_h = T(1.0 / g.h), per_dt = T(1.0 / dt), mean = T(mean_divergence);
        T* b = solver.r.data;
        const auto sum = reduce<1, sum_of>(cells, [=] __device__(int c, double* s) {
            if (!f[c]) return;
            int at[3], low[3];
            where(c, at, low);
            T divergence = 0;
            for (int d = 0; d < 3; ++d) {
                divergence += v.u[d][low[d] + v.fs[d][d]] - v.u[d][low[d]];
            }
            b[c] = -(divergence * per_h - mean) * per_dt;
            s[0] = double(b[c]) * double(b[c]);
        });
        return std::sqrt(sum.value[0]);
    }

    // Takes the correction's gradient from the velocity and adds the correction,
    // measured from the first fluid cell's, to the pressure.
    void correct(double dt) {
        const auto where = locate();
        const auto* words = faces.data;
        const auto* f = fluid.data;
        const T* e = phi.data;
        T* pressure = p.data;
        T *u0 = u[0].data, *u1 = u[1].data, *u2 = u[2].data;
        const T scale = T(dt / g.h);
        const int s1 = g.n[0], s2 = g.n[0] * g.n[1];
        const int reference = first_fluid;
        for_each(cells, [=] __device__(int c) {
            if (!f[c]) return;
            pressure[c] += e[c] - e[reference];
            int at[3], b[3];
            where(c, at, b);
            const unsigned word = words[c];
            if (is_solved(word, 0) && keeps_gradient(0)) u0[b[0]] -= scale * (e[c] - e[c - 1]);
            if (is_solved(word, 1) && keeps_gradient(1)) u1[b[1]] -= scale * (e[c] - e[c - s1]);
            if (is_solved(word, 2) && keeps_gradient(2)) u2[b[2]] -= scale * (e[c] - e[c - s2]);
        });
    }

    // Adds the time since `mark` to a part, where the parts are asked for.
    void book(double& part, double& mark) {
        if (!divide) return;
        wait_for_device();
        const double now = date_seconds();
        part += now - mark;
        mark = now;
    }

    template <class Force = no_force>
    step_report step(double dt, Force force = {}) {
        step_report report;
        double mark = date_seconds();
        const double start = time;
        double done = 0.0;
        if (smagorinsky > 0.0) eddy_viscosity();
        book(spent.eddy, mark);
        for (const stage<T>& s : stages_of<T>(method, dt, dt_before)) {
            predict(s, force);
            book(spent.momentum, mark);
            const double norm = right_side(double(s.share));
            const solve_result solved = solver.solve(phi.data, norm, rtol);
            report.cycles += solved.cycles;
            report.most_cycles = std::max(report.most_cycles, solved.cycles);
            report.residual = solved.residual;
            book(spent.pressure, mark);
            correct(double(s.share));
            book(spent.correction, mark);
            done += double(s.share);
            time = start + done;
        }
        time = start + dt;
        dt_before = dt;
        return report;
    }

    // One forward step of the carried quantity by the limited QUICK scheme
    // (core/include/cfdcore/scalar.hpp, limited_face_value), `inflow` its value in
    // air that enters. Stable for a Courant number of at most 1/2 (ADR-011 B).
    void carry(double dt, double inflow) {
        const auto v = view();
        const auto where = locate();
        const auto* o = open.data;
        const auto* f = fluid.data;
        const T* from = c.data;
        T* to = c_next.data;
        const T scale = T(dt / g.h), entering = T(inflow);
        for_each(cells, [=] __device__(int q) {
            if (!f[q]) return;
            int at[3], b[3];
            where(q, at, b);
            const unsigned bits = o[q];
            const T here = from[q];
            T sum = 0;
            for (int d = 0; d < 3; ++d) {
                const int s = v.cs[d];
                const T w_low = v.u[d][b[d]], w_high = v.u[d][b[d] + v.fs[d][d]];
                const bool low = is_open(bits, d, 0), high = is_open(bits, d, 1);
                // Beyond a wall the far value is the upstream cell's own.
                T into, out;
                if (low) {
                    const T side = from[q - s];
                    const T far = w_low > 0 ? (is_open(o[q - s], d, 0) ? from[q - 2 * s] : side)
                                            : (high ? from[q + s] : here);
                    into = w_low > 0 ? limited(far, side, here) : limited(far, here, side);
                } else {
                    into = w_low > 0 ? entering : here;
                }
                if (high) {
                    const T side = from[q + s];
                    const T far = w_high > 0
                                      ? (low ? from[q - s] : here)
                                      : (is_open(o[q + s], d, 1) ? from[q + 2 * s] : side);
                    out = w_high > 0 ? limited(far, here, side) : limited(far, side, here);
                } else {
                    out = w_high < 0 ? entering : here;
                }
                sum += w_high * out - w_low * into;
            }
            to[q] = here - scale * sum;
        });
        c.swap(c_next);
    }

    // The core's limited face value on uniform cells, multiplied through by the
    // difference across the face so that it divides by nothing:
    // c + 0.5 psi d with psi = max(0, min(2 a / d, (1 + 3 a / d) / 4, 2 q / d, 2)),
    // d = downstream - c, a = c - upstream, q = QUICK's value - c = (3 d + a) / 8.
    PROBE_SHARED static T limited(T upstream, T value, T downstream) {
        const T sign = downstream < value ? T(-1) : T(1);
        const T d = sign * (downstream - value), a = sign * (value - upstream);
        const T bound = T(2) * (a < d ? a : d);
        const T quarter = T(0.25) * (d + T(3) * a);
        const T quick = T(0.25) * (T(3) * d + a);
        T least = bound < quarter ? bound : quarter;
        least = least < quick ? least : quick;
        return value + (least > 0 ? T(0.5) * sign * least : T(0));
    }

    room_state state() const {
        const auto v = view();
        const auto where = locate();
        const auto* f = fluid.data;
        const auto energy = reduce<1, sum_of>(cells, [=] __device__(int q, double* s) {
            if (!f[q]) return;
            int at[3], b[3];
            where(q, at, b);
            for (int d = 0; d < 3; ++d) {
                const double w = 0.5 * (double(v.u[d][b[d]]) + double(v.u[d][b[d] + v.fs[d][d]]));
                s[0] += 0.5 * w * w;
            }
        });
        const auto speed = reduce<1, largest_of>(cells, [=] __device__(int q, double* s) {
            if (!f[q]) return;
            int at[3], b[3];
            where(q, at, b);
            for (int d = 0; d < 3; ++d) {
                const double low = fabs(double(v.u[d][b[d]]));
                const double high = fabs(double(v.u[d][b[d] + v.fs[d][d]]));
                s[0] += low > high ? low : high;
            }
        });
        return {energy.value[0] / fluid_cells, speed.value[0]};
    }

    // The mass check: the net outflow of every fluid cell, formed in double
    // precision from the velocities held.
    mass_state mass() const {
        const auto v = view();
        const auto where = locate();
        const auto* f = fluid.data;
        const double area = g.h * g.h;
        const auto largest = reduce<1, largest_of>(cells, [=] __device__(int q, double* s) {
            if (f[q]) s[0] = fabs(outflow_speed(v, where, q));
        });
        const auto absolute = reduce<1, sum_of>(cells, [=] __device__(int q, double* s) {
            if (f[q]) s[0] = fabs(outflow_speed(v, where, q));
        });
        return {largest.value[0] * area, absolute.value[0] * area};
    }

    // A cell's outward face speeds less its inward ones, m/s.
    PROBE_SHARED static double outflow_speed(const velocity_view<T>& v, const locator& where,
                                             int cell) {
        int at[3], b[3];
        where(cell, at, b);
        double out = 0.0;
        for (int d = 0; d < 3; ++d) {
            out += double(v.u[d][b[d] + v.fs[d][d]]) - double(v.u[d][b[d]]);
        }
        return out;
    }
};

}  // namespace probe
