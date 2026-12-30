// The gate of prompt 125, section 0: the program against exact solutions.
//
//   gate125 vortex    --cells n --orientation 0|1|2 --scheme ab2|rk3 --precision single|double
//   gate125 advection --cells n --scheme ... --precision ...
//   gate125 pressure  --cells 160|320|480 --rtol r --solver cg|mg --precision ...
//   gate125 time      --cells n --scheme ... --precision ...
//   gate125 carried   --cells n --precision ...
//
// The first three are the prompt's checks a, b and c; the last two are this
// probe's own, for the time schemes' order and the carried quantity. Each prints
// one record and appends it to the file of --out. The verdicts are drawn by
// tables125.py.

#include "flow125.cuh"
#include "options125.hpp"

#include <numbers>
#include <random>

using namespace probe;

namespace {

constexpr double pi = std::numbers::pi;

// Check b's flow and its own advection term, (u . grad) u, written from the
// formulas. Nothing here comes from the program's kernels.
struct three_way_flow {
    double nu;

    PROBE_SHARED double velocity(int d, double x, double y, double z, double t) const {
        const double decay = exp(-2.0 * nu * t);
        if (d == 0) return decay * sin(x) * (cos(y) - cos(z));
        if (d == 1) return decay * sin(y) * (cos(z) - cos(x));
        return decay * sin(z) * (cos(x) - cos(y));
    }
    PROBE_SHARED double operator()(int d, double x, double y, double z, double t) const {
        const double decay2 = exp(-4.0 * nu * t);
        const double u = sin(x) * (cos(y) - cos(z));
        const double v = sin(y) * (cos(z) - cos(x));
        const double w = sin(z) * (cos(x) - cos(y));
        if (d == 0) {
            return decay2 * (u * cos(x) * (cos(y) - cos(z)) - v * sin(x) * sin(y) +
                             w * sin(x) * sin(z));
        }
        if (d == 1) {
            return decay2 * (u * sin(y) * sin(x) + v * cos(y) * (cos(z) - cos(x)) -
                             w * sin(y) * sin(z));
        }
        return decay2 * (-u * sin(z) * sin(x) + v * sin(z) * sin(y) +
                         w * cos(z) * (cos(x) - cos(y)));
    }
};

using velocity_function = std::function<double(int, double, double, double)>;

std::array<std::vector<double>, 3> sample(const geometry& g, const velocity_function& f) {
    std::array<std::vector<double>, 3> values;
    for (int d = 0; d < 3; ++d) {
        values[d].resize(g.face_count(d));
        for (int k = 0; k < g.n[2] + (d == 2); ++k) {
            for (int j = 0; j < g.n[1] + (d == 1); ++j) {
                for (int i = 0; i < g.n[0] + (d == 0); ++i) {
                    const double x = (i + (d == 0 ? 0.0 : 0.5)) * g.h;
                    const double y = (j + (d == 1 ? 0.0 : 0.5)) * g.h;
                    const double z = (k + (d == 2 ? 0.0 : 0.5)) * g.h;
                    const int at[3] = {i, j, k};
                    // A wall's own faces are exactly zero, as sin(pi) is not.
                    const bool wall = at[d] == 0 || at[d] == g.n[d];
                    values[d][g.face(d, i, j, k)] = wall ? 0.0 : f(d, x, y, z);
                }
            }
        }
    }
    return values;
}

struct difference {
    double rms, largest;  // over the rms of `exact`
};

template <class T>
difference compare(const flow<T>& f, const std::array<std::vector<double>, 3>& exact) {
    double error = 0.0, size = 0.0, largest = 0.0;
    std::size_t count = 0;
    for (int d = 0; d < 3; ++d) {
        const std::vector<T> held = f.u[d].download();
        for (std::size_t m = 0; m < held.size(); ++m) {
            const double e = double(held[m]) - exact[d][m];
            error += e * e;
            size += exact[d][m] * exact[d][m];
            largest = std::max(largest, std::fabs(e));
            if (!(e == e)) largest = e;
        }
        count += held.size();
    }
    return {std::sqrt(error / size), largest / std::sqrt(size / double(count))};
}

scheme scheme_of(const options& o) {
    return o.text("scheme", "ab2") == "rk3" ? scheme::three_stage : scheme::two_step;
}

// Marches to end_time and records the difference from the exact flow there.
template <class T, class Force>
void march(flow<T>& f, double dt, double end_time, Force force, record& r) {
    const int steps = int(std::ceil(end_time / dt - 1e-9));
    const double even = end_time / steps;
    long cycles = 0;
    for (int s = 0; s < steps; ++s) cycles += f.step(even, force).cycles;
    r.add("dt", even);
    r.add("steps", steps);
    r.add("cycles_per_step", double(cycles) / steps);
}

template <class T>
void check_vortex(const options& o) {
    const int n = o.integer("cells", 32), first = o.integer("orientation", 0);
    const int second = (first + 1) % 3;
    const double nu = 0.1, end_time = 0.5;
    geometry g;
    g.n = {8, 8, 8};
    g.n[first] = g.n[second] = n;
    g.h = pi / n;
    flow<T> f;
    f.build(g, nu, 0.0, 1.0);
    f.method = scheme_of(o);
    f.rtol = o.number("rtol", sizeof(T) == 8 ? 1e-8 : 1e-5);
    const auto at_time = [&](double t) {
        const double decay = std::exp(-2.0 * nu * t);
        return sample(g, [=](int d, double x, double y, double z) {
            const double place[3] = {x, y, z};
            const double a = place[first], b = place[second];
            if (d == first) return decay * std::sin(a) * std::cos(b);
            if (d == second) return -decay * std::cos(a) * std::sin(b);
            return 0.0;
        });
    };
    f.set_velocity(at_time(0.0));
    record r(o, "gate125");
    // In proportion to the cell, up to the two-step scheme's viscous limit,
    // h^2 / (12 nu), which the finest single precision grids meet.
    march(f, std::min(0.02 * g.h, 0.8 * g.h * g.h / (12.0 * nu)), end_time, no_force{}, r);
    const difference e = compare(f, at_time(end_time));
    r.add("error_rms", e.rms);
    r.add("error_largest", e.largest);
    r.write(o);
}

template <class T>
void check_advection(const options& o) {
    const int n = o.integer("cells", 32);
    const double end_time = 0.5;
    const three_way_flow exact{0.01};
    geometry g;
    g.n = {n, n, n};
    g.h = pi / n;
    flow<T> f;
    f.build(g, exact.nu, 0.0, 1.0);
    f.method = scheme_of(o);
    f.rtol = o.number("rtol", sizeof(T) == 8 ? 1e-8 : 1e-5);
    const auto at_time = [&](double t) {
        return sample(g, [=](int d, double x, double y, double z) {
            return exact.velocity(d, x, y, z, t);
        });
    };
    f.set_velocity(at_time(0.0));
    record r(o, "gate125");
    march(f, 0.1 * g.h, end_time, exact, r);
    const difference e = compare(f, at_time(end_time));
    r.add("error_rms", e.rms);
    r.add("error_largest", e.largest);
    r.write(o);
}

// The same flow with no force, so that it changes, at a step, its half and its
// quarter: the differences fall by the scheme's order.
template <class T>
void check_time(const options& o) {
    const int n = o.integer("cells", 32);
    const three_way_flow start{0.01};
    geometry g;
    g.n = {n, n, n};
    g.h = pi / n;
    record r(o, "gate125");
    std::vector<std::array<std::vector<double>, 3>> ends;
    std::vector<double> differences;
    const int coarsest = int(std::ceil(1.0 / (0.15 * g.h)));
    for (const int steps : {coarsest, 2 * coarsest, 4 * coarsest}) {
        flow<T> f;
        f.build(g, start.nu, 0.0, 1.0);
        f.method = scheme_of(o);
        f.rtol = sizeof(T) == 8 ? 1e-10 : 1e-5;
        f.set_velocity(sample(g, [=](int d, double x, double y, double z) {
            return start.velocity(d, x, y, z, 0.0);
        }));
        for (int s = 0; s < steps; ++s) f.step(1.0 / steps);
        if (!ends.empty()) differences.push_back(compare(f, ends.back()).rms);
        std::array<std::vector<double>, 3> end;
        for (int d = 0; d < 3; ++d) {
            const std::vector<T> held = f.u[d].download();
            end[d].assign(held.begin(), held.end());
        }
        ends.push_back(std::move(end));
    }
    r.add_list("differences", differences);
    r.write(o);
}

// x = cos(pi x) cos(pi y) cos(pi z) on the room's 8 x 6 x 3 m without its boxes:
// no gradient at any wall, and waves 2 m long, the size of the room's machines.
template <class T>
void check_pressure(const options& o) {
    const int n = o.integer("cells", 160);
    geometry g;
    g.n = {n, n * 3 / 4, n * 3 / 8};
    g.h = 8.0 / n;
    const auto open = g.open_bytes();
    pressure_solver<T> solver;
    solver.conjugate = o.text("solver", "cg") == "cg";
    solver.build(g.n, g.h, open, std::vector<std::uint8_t>(g.cells(), 1));
    std::vector<double> exact(g.cells());
    std::vector<T> right(g.cells());
    double norm2 = 0.0;
    g.each([&](int i, int j, int k, int c) {
        exact[c] = std::cos(pi * (i + 0.5) * g.h) * std::cos(pi * (j + 0.5) * g.h) *
                   std::cos(pi * (k + 0.5) * g.h);
        right[c] = T(3.0 * pi * pi * exact[c]);
        norm2 += double(right[c]) * double(right[c]);
    });
    solver.r.upload(right);
    array<T> x;
    x.allocate(g.cells());
    const solve_result solved = solver.solve(x.data, std::sqrt(norm2), o.number("rtol", 1e-4));

    // The residual again, of the answer held, in double precision on the host.
    const std::vector<T> held = x.download();
    double mean = 0.0, residual2 = 0.0, error2 = 0.0, size2 = 0.0;
    for (const T value : held) mean += double(value);
    mean /= g.cells();
    const int stride[3] = {1, g.n[0], g.n[0] * g.n[1]};
    for (int c = 0; c < g.cells(); ++c) {
        double image = 0.0;
        for (int d = 0; d < 3; ++d) {
            if (is_open(open[c], d, 0)) image += double(held[c]) - double(held[c - stride[d]]);
            if (is_open(open[c], d, 1)) image += double(held[c]) - double(held[c + stride[d]]);
        }
        const double left = double(right[c]) - image / (g.h * g.h);
        residual2 += left * left;
        const double e = double(held[c]) - mean - exact[c];
        error2 += e * e;
        size2 += exact[c] * exact[c];
    }
    record r(o, "gate125");
    r.add("cycles", solved.cycles);
    r.add("residual_in_solve", solved.residual);
    r.add("residual_of_answer", std::sqrt(residual2 / norm2));
    r.add("error_rms", std::sqrt(error2 / size2));
    r.write(o);
}

// The limiter as the core writes it (core/include/cfdcore/scalar.hpp,
// limited_face_value), with its divisions.
double core_limited(double c_up, double c_c, double c_d) {
    const double quick = -c_up / 8.0 + 6.0 * c_c / 8.0 + 3.0 * c_d / 8.0;
    const double d_down = c_d - c_c;
    if (d_down == 0.0) return c_c;
    const double r = (c_c - c_up) / d_down;
    const double psi_quick = 2.0 * (quick - c_c) / d_down;
    const double low = std::min({2.0 * r, (1.0 + 3.0 * r) / 4.0, psi_quick, 2.0});
    return c_c + 0.5 * std::max(0.0, low) * d_down;
}

// The vortex's velocity, held still, carrying a function of its stream function:
// every air path keeps its value, so the exact answer is the start.
template <class T>
void check_carried(const options& o) {
    const int n = o.integer("cells", 32);
    geometry g;
    g.n = {n, n, 8};
    g.h = pi / n;
    flow<T> f;
    f.build(g, 0.0, 0.0, 1.0);
    f.set_velocity(sample(g, [](int d, double x, double y, double) {
        if (d == 0) return std::sin(x) * std::cos(y);
        if (d == 1) return -std::cos(x) * std::sin(y);
        return 0.0;
    }));
    std::vector<T> start(g.cells());
    g.each([&](int i, int j, int, int c) {
        start[c] = T(std::sin((i + 0.5) * g.h) * std::sin((j + 0.5) * g.h));
    });
    f.c.upload(start);
    const int steps = int(std::ceil(1.0 / (0.25 * g.h)));
    for (int s = 0; s < steps; ++s) f.carry(1.0 / steps, 0.0);
    const std::vector<T> end = f.c.download();
    double error2 = 0.0, size2 = 0.0, before = 0.0, after = 0.0, least = 1e30, most = -1e30;
    for (int c = 0; c < g.cells(); ++c) {
        const double e = double(end[c]) - double(start[c]);
        error2 += e * e;
        size2 += double(start[c]) * double(start[c]);
        before += double(start[c]);
        after += double(end[c]);
        least = std::min(least, double(end[c]));
        most = std::max(most, double(end[c]));
    }
    std::mt19937_64 random(125);
    std::uniform_real_distribution<double> uniform(-1.0, 1.0);
    double limiter = 0.0;
    for (int m = 0; m < 1000000; ++m) {
        const double a = uniform(random), b = uniform(random), c = uniform(random);
        limiter = std::max(limiter, std::fabs(flow<double>::limited(a, b, c) -
                                              core_limited(a, b, c)));
    }
    record r(o, "gate125");
    r.add("steps", steps);
    r.add("error_rms", std::sqrt(error2 / size2));
    r.add("total_change", after / before - 1.0);
    r.add("least", least);
    r.add("most", most);
    r.add("limiter_difference", limiter);
    r.write(o);
}

template <class T>
int run(const options& o) {
    if (o.mode == "vortex") check_vortex<T>(o);
    else if (o.mode == "advection") check_advection<T>(o);
    else if (o.mode == "pressure") check_pressure<T>(o);
    else if (o.mode == "time") check_time<T>(o);
    else if (o.mode == "carried") check_carried<T>(o);
    else return 2;
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    const options o(argc, argv);
    const int status = o.text("precision", "single") == "double" ? run<double>(o) : run<float>(o);
    if (status == 2) std::fprintf(stderr, "gate125: no mode '%s'\n", o.mode.c_str());
    return status;
}
