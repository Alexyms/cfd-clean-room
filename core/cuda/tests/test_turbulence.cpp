// The k-epsilon model and the wall functions on the device (turbulence.hpp;
// prompt 105, CTest label `cuda`) against the CPU core's on planted rooms: every
// block of a step of both variants, by upwind and by UMIST, with obstacles and
// vents; the step whole, its solves converging, at their cap and leaving a value
// at or below zero, each falling back; a positivity failure; and the boundary's
// conditions and wall viscosity with walls moving and resting, an inlet, an
// exhaust and an obstacle beside the edge. Rooms built from the configuration,
// prompt 94's captured calls and the small rooms of every row length are the
// parity module's (tests/test_core_cuda_turbulence.py).
//
// "Equal" is the 64 bits equal, or both values NaNs (ADR-018 C).

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <random>
#include <span>
#include <vector>

#include "cfdcore/cuda/turbulence.hpp"
#include "cfdcore/turbulence.hpp"
#include "cfdcore/walls.hpp"
#include "device_tests.hpp"

namespace {

using cfdcore::cuda::status;
namespace host = cfdcore::turbulence;
namespace host_walls = cfdcore::walls;
namespace device = cfdcore::cuda::turbulence;
namespace device_walls = cfdcore::cuda::walls;

// Entries that differ in their bits, a pair of NaNs equal.
std::size_t differ(std::span<const double> a, std::span<const double> b) {
    if (a.size() != b.size()) {
        return a.size() + b.size();
    }
    std::size_t n = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        n += !(std::isnan(a[i]) && std::isnan(b[i])) &&
             cuda_tests::bits(a[i]) != cuda_tests::bits(b[i]);
    }
    return n;
}

// An axis of cells of the given widths: its faces, centres and the distances
// between neighbouring centres (the first and the last to the faces).
struct axis {
    explicit axis(const std::vector<double>& w) : widths(w) {
        for (const double x : w) {
            centres.push_back(faces.back() + 0.5 * x);
            faces.push_back(faces.back() + x);
        }
        between.push_back(centres.front() - faces.front());
        for (std::size_t i = 1; i < w.size(); ++i) {
            between.push_back(centres[i] - centres[i - 1]);
        }
        between.push_back(faces.back() - centres.back());
    }
    std::vector<double> faces{0.0};
    std::vector<double> centres;
    std::vector<double> widths;
    std::vector<double> between;
};

std::vector<double> stretched(std::size_t n, double first, double ratio) {
    std::vector<double> w(n);
    double x = first;
    for (double& v : w) {
        v = x;
        x *= ratio;
    }
    return w;
}

// A bool array a span can view.
struct flags {
    explicit flags(std::size_t n, bool value = false) : size(n), data(new bool[n]) {
        std::fill(data.get(), data.get() + n, value);
    }
    std::span<const bool> span() const { return {data.get(), size}; }
    bool& operator[](std::size_t i) { return data[i]; }
    std::size_t size;
    std::unique_ptr<bool[]> data;
};

constexpr host::constants standard{0.09, 1.44, 1.92, 1.0, 1.3, false, 0.0, 0.0};
constexpr host::constants rng_variant{0.0845, 1.42, 1.68, 0.7194, 0.7194, true, 4.38, 0.012};

// A stretched room of 11 by 7 cells with an obstacle of two cells, one beside
// the bottom edge, vents on u's faces beside the obstacle where asked, random
// fields over decades and drawn conditions.
struct room {
    room(host::constants variant, bool upwind, bool vents, std::int64_t max_iter, double tol,
         std::uint32_t seed)
        : x(stretched(11, 0.1, 1.07)), y(stretched(7, 0.13, 0.95)), nx(11), ny(7),
          types(nx * ny, 0), vent_u((nx + 1) * ny), vent_v(nx * (ny + 1)), held(nx * ny),
          given(nx * ny) {
        for (const std::size_t c : solid) {
            types[c] = 1;
        }
        if (vents) {
            // u's faces either side of the obstacle's cells (row 0, cells 4 and 5;
            // row 3, cell 7).
            vent_u[0 * (nx + 1) + 4] = true;
            vent_u[3 * (nx + 1) + 8] = true;
        }
        g = std::make_unique<cfdcore::grid::grid<2>>(
            cfdcore::grid::grid_input<2>{.faces = {x.faces, y.faces},
                                         .centres = {x.centres, y.centres},
                                         .cell_type = types,
                                         .solid = 1});
        host::model_input<2> input;
        input.cell_widths = {x.widths, y.widths};
        input.face_widths = {x.between, y.between};
        if (vents) {
            input.vents = {vent_u.span(), vent_v.span()};
        }
        input.variant = variant;
        input.cfl = 0.25;
        input.upwind = upwind;
        input.max_iter = max_iter;
        input.tol = tol;
        input.nu = 1.5e-5;
        cpu = std::make_unique<host::model<2>>(*g, input);
        std::mt19937_64 draw(seed);
        std::uniform_real_distribution<double> unit(0.0, 1.0);
        const auto decades = [&](double low, double high) {
            return std::pow(10.0, low + (high - low) * unit(draw));
        };
        const std::size_t n = nx * ny;
        u.resize((nx + 1) * ny);
        v.resize(nx * (ny + 1));
        for (double& a : u) {
            a = (unit(draw) - 0.4) * decades(-3.0, 0.0);
        }
        for (double& a : v) {
            a = (unit(draw) - 0.6) * decades(-3.0, 0.0);
        }
        k.resize(n);
        eps.resize(n);
        nu_t.resize(n);
        eps_wall.resize(n);
        production.resize(n);
        for (std::size_t c = 0; c < n; ++c) {
            const bool is_solid = types[c] == 1;
            k[c] = is_solid ? 0.0 : decades(-6.0, 0.0);
            eps[c] = is_solid ? 0.0 : decades(-6.0, 1.0);
            nu_t[c] = is_solid ? 0.0 : decades(-7.0, -2.0);
            held[c] = !is_solid && unit(draw) < 0.3;
            given[c] = !is_solid && unit(draw) < 0.3;
            eps_wall[c] = decades(-5.0, 1.0);
            production[c] = unit(draw) < 0.1 ? 0.0 : decades(-5.0, 1.0);
        }
        for (auto* in : {&in_k_u, &in_eps_u}) {
            in->resize(u.size());
            for (double& a : *in) {
                a = decades(-5.0, 0.0);
            }
        }
        for (auto* in : {&in_k_v, &in_eps_v}) {
            in->resize(v.size());
            for (double& a : *in) {
                a = decades(-5.0, 0.0);
            }
        }
        for (auto* edge : {&bottom, &top}) {
            edge->resize(nx + 1);
            for (double& a : *edge) {
                a = unit(draw) - 0.5;
            }
        }
        for (auto* edge : {&left, &right}) {
            edge->resize(ny + 1);
            for (double& a : *edge) {
                a = unit(draw) - 0.5;
            }
        }
    }

    host::conditions<2> conditions() const {
        host::conditions<2> c;
        c.inflow_k = {in_k_u, in_k_v};
        c.inflow_eps = {in_eps_u, in_eps_v};
        c.low[0][0] = bottom;
        c.high[0][0] = top;
        c.low[1][0] = left;
        c.high[1][0] = right;
        c.eps_held = held.span();
        c.eps_wall = eps_wall;
        c.production_given = given.span();
        c.production = production;
        return c;
    }
    host::state state() const { return {k, eps, nu_t}; }
    std::array<std::span<const double>, 2> velocity() const { return {u, v}; }

    const std::vector<std::size_t> solid{4, 5, 3 * 11 + 7};
    axis x, y;
    std::size_t nx, ny;
    std::vector<std::int32_t> types;
    flags vent_u, vent_v, held, given;
    std::unique_ptr<cfdcore::grid::grid<2>> g;
    std::unique_ptr<host::model<2>> cpu;
    std::vector<double> u, v, k, eps, nu_t, in_k_u, in_k_v, in_eps_u, in_eps_v;
    std::vector<double> bottom, top, left, right, eps_wall, production;
};

std::unique_ptr<device::model> device_of(const room& r) {
    status s;
    auto m = device::model::create(*r.cpu, s);
    EXPECT_TRUE(s.ok()) << s.message;
    return m;
}

class DeviceTurbulence : public ::testing::TestWithParam<std::tuple<bool, bool, bool>> {
protected:
    void SetUp() override { REQUIRE_DEVICE(); }
};

// Every block of a step on planted inputs: the pseudo-time step, the strain, the
// eddy viscosity, both corner gradients, the terms, the advected and explicit
// fields and both quantities' conductances.
TEST_P(DeviceTurbulence, EveryBlockEqualsTheCpuCores) {
    const auto [use_rng, upwind, vents] = GetParam();
    room r(use_rng ? rng_variant : standard, upwind, vents, 500, 1e-12, 105);
    auto m = device_of(r);
    const std::size_t n = r.nx * r.ny;
    const auto c = r.conditions();
    std::vector<double> want(n), got(n);

    ASSERT_TRUE(r.cpu->pseudo_time_step(r.velocity()));
    bool moves = false;
    ASSERT_TRUE(m->pseudo_time_step(r.velocity(), got, moves).ok());
    EXPECT_TRUE(moves);
    EXPECT_EQ(differ(r.cpu->time_step(), got), 0u) << "dt";

    r.cpu->strain_squared(r.velocity(), c, want);
    ASSERT_TRUE(m->strain_squared(r.velocity(), c, got).ok());
    EXPECT_EQ(differ(want, got), 0u) << "strain";

    r.cpu->eddy_viscosity(r.k, r.eps, want);
    ASSERT_TRUE(m->eddy_viscosity(r.k, r.eps, got).ok());
    EXPECT_EQ(differ(want, got), 0u) << "eddy viscosity";

    const std::size_t corners = (r.nx + 1) * (r.ny + 1);
    std::vector<double> want_corners(corners), got_corners(corners);
    r.cpu->corner_gradient(0, 0, r.u, r.bottom, r.top, want_corners);
    ASSERT_TRUE(m->corner_gradient(0, r.u, r.bottom, r.top, got_corners).ok());
    EXPECT_EQ(differ(want_corners, got_corners), 0u) << "du/dy";
    r.cpu->corner_gradient(1, 0, r.v, r.left, r.right, want_corners);
    ASSERT_TRUE(m->corner_gradient(1, r.v, r.left, r.right, got_corners).ok());
    EXPECT_EQ(differ(want_corners, got_corners), 0u) << "dv/dx";

    r.cpu->terms(r.state(), r.velocity(), c);
    device::terms_fields t;
    ASSERT_TRUE(m->terms(r.state(), r.velocity(), c, t).ok());
    EXPECT_EQ(differ(r.cpu->production(), t.production), 0u) << "production";
    EXPECT_EQ(differ(r.cpu->rng_r(), t.rng_r), 0u) << "R";
    EXPECT_EQ(differ(r.cpu->growth_eps(), t.growth_eps), 0u) << "eps's growth";
    EXPECT_EQ(differ(r.cpu->decay_k(), t.decay_k), 0u) << "k's decay";
    EXPECT_EQ(differ(r.cpu->decay_eps(), t.decay_eps), 0u) << "eps's decay";
    if (use_rng) {
        EXPECT_TRUE(std::any_of(t.rng_r.begin(), t.rng_r.end(), [](double a) { return a > 0.0; }));
        EXPECT_TRUE(std::any_of(t.rng_r.begin(), t.rng_r.end(), [](double a) { return a < 0.0; }));
    }

    std::vector<double> want_eps(n), got_eps(n);
    ASSERT_TRUE(r.cpu->pseudo_time_step(r.velocity()));
    r.cpu->advected(r.k, {r.in_k_u, r.in_k_v}, want);
    ASSERT_TRUE(m->advected(r.velocity(), r.k, {r.in_k_u, r.in_k_v}, got).ok());
    EXPECT_EQ(differ(want, got), 0u) << "k advected";

    r.cpu->terms(r.state(), r.velocity(), c);
    r.cpu->pseudo_time_step(r.velocity());
    r.cpu->explicit_fields(r.state(), c, want, want_eps);
    ASSERT_TRUE(m->explicit_fields(r.state(), r.velocity(), c, got, got_eps).ok());
    EXPECT_EQ(differ(want, got), 0u) << "k*";
    EXPECT_EQ(differ(want_eps, got_eps), 0u) << "eps*";

    for (const host::quantity q : {host::quantity::k, host::quantity::eps}) {
        std::vector<double> wu((r.nx + 1) * r.ny), wv(r.nx * (r.ny + 1));
        std::vector<double> gu(wu.size()), gv(wv.size());
        r.cpu->conductances(q, r.nu_t, {wu, wv});
        ASSERT_TRUE(m->conductances(q, r.nu_t, {gu, gv}).ok());
        EXPECT_EQ(differ(wu, gu) + differ(wv, gv), 0u) << "conductances";
    }
}

// The step whole, its fields and its solves' numbers.
void expect_step(const room& r, device::model& m) {
    const std::size_t n = r.nx * r.ny;
    std::vector<double> wk(n), we(n), wn(n), gk(n), ge(n), gn(n);
    const host::step_result want =
        r.cpu->step(r.state(), r.velocity(), r.conditions(), wk, we, wn);
    host::step_result got;
    ASSERT_TRUE(m.step(r.state(), r.velocity(), r.conditions(), gk, ge, gn, got).ok());
    ASSERT_EQ(want.status, got.status);
    for (int q = 0; q < 2; ++q) {
        EXPECT_EQ(want.solves[q].iterations, got.solves[q].iterations) << q;
        EXPECT_EQ(want.solves[q].restarts, got.solves[q].restarts) << q;
        EXPECT_EQ(want.solves[q].converged, got.solves[q].converged) << q;
        EXPECT_EQ(want.solves[q].fallbacks, got.solves[q].fallbacks) << q;
        EXPECT_EQ(want.solves[q].fallback_sweeps, got.solves[q].fallback_sweeps) << q;
    }
    EXPECT_EQ(differ(wk, gk), 0u) << "k";
    EXPECT_EQ(differ(we, ge), 0u) << "eps";
    if (want.status == host::step_status::ok) {
        EXPECT_EQ(differ(wn, gn), 0u) << "nu_t";
    } else {
        EXPECT_EQ(want.bad.count, got.bad.count);
        EXPECT_EQ(want.bad.first, got.bad.first);
        EXPECT_EQ(cuda_tests::bits(want.bad.value), cuda_tests::bits(got.bad.value));
        EXPECT_EQ(cuda_tests::bits(want.bad.least), cuda_tests::bits(got.bad.least));
    }
}

TEST_P(DeviceTurbulence, AStepEqualsTheCpuCores) {
    const auto [use_rng, upwind, vents] = GetParam();
    room r(use_rng ? rng_variant : standard, upwind, vents, 500, 1e-12, 205);
    auto m = device_of(r);
    expect_step(r, *m);
}

INSTANTIATE_TEST_SUITE_P(VariantsSchemesVents, DeviceTurbulence,
                         ::testing::Combine(::testing::Bool(), ::testing::Bool(),
                                            ::testing::Bool()));

TEST(DeviceTurbulenceSolves, ASolveAtItsCapFallsBackAsTheCpuCores) {
    REQUIRE_DEVICE();
    for (std::int64_t cap : {1, 2, 5}) {
        room r(standard, true, false, cap, 1e-13, 305);
        auto m = device_of(r);
        const std::size_t n = r.nx * r.ny;
        std::vector<double> a(n), b(n), c(n);
        const auto want = r.cpu->step(r.state(), r.velocity(), r.conditions(), a, b, c);
        EXPECT_EQ(want.solves[0].fallbacks + want.solves[1].fallbacks, 2) << cap;
        expect_step(r, *m);
    }
}

TEST(DeviceTurbulenceSolves, AnIterateAtOrBelowZeroFallsBackAsTheCpuCores) {
    REQUIRE_DEVICE();
    int fell = 0;
    for (std::uint32_t seed = 0; seed < 40 && fell < 2; ++seed) {
        room r(standard, true, false, 500, 0.1, 405 + seed);
        // Neighbours decades apart under a strong diffusion and no growth.
        std::mt19937_64 draw(seed);
        std::uniform_real_distribution<double> unit(0.0, 1.0);
        for (std::size_t c = 0; c < r.k.size(); ++c) {
            if (r.types[c] == 0) {
                r.k[c] = std::pow(10.0, -6.0 + 8.0 * unit(draw));
                r.eps[c] = std::pow(10.0, -10.0 + 10.0 * unit(draw));
                r.nu_t[c] = std::pow(10.0, -3.0 + 4.0 * unit(draw));
                r.given[c] = true;
                r.production[c] = 0.0;
            }
        }
        auto m = device_of(r);
        const std::size_t n = r.nx * r.ny;
        std::vector<double> a(n), b(n), c(n);
        const auto want = r.cpu->step(r.state(), r.velocity(), r.conditions(), a, b, c);
        for (int q = 0; q < 2; ++q) {
            fell += want.solves[q].fallbacks == 1 && want.solves[q].iterations < 500;
        }
        expect_step(r, *m);
    }
    EXPECT_GT(fell, 0);
}

TEST(DeviceTurbulenceSolves, APositivityFailureIsTheCpuCores) {
    REQUIRE_DEVICE();
    // A Courant number far above one: the explicit field goes negative.
    room r(standard, true, false, 500, 1e-10, 505);
    std::vector<double> widths_x = r.x.widths;
    std::vector<double> widths_y = r.y.widths;
    host::model_input<2> input;
    input.cell_widths = {widths_x, widths_y};
    input.face_widths = {r.x.between, r.y.between};
    input.variant = standard;
    input.cfl = 40.0;
    input.upwind = true;
    input.max_iter = 500;
    input.tol = 1e-10;
    input.nu = 1.5e-5;
    r.cpu = std::make_unique<host::model<2>>(*r.g, input);
    auto m = device_of(r);
    const std::size_t n = r.nx * r.ny;
    std::vector<double> a(n), b(n), c(n);
    const auto want = r.cpu->step(r.state(), r.velocity(), r.conditions(), a, b, c);
    EXPECT_NE(want.status, host::step_status::ok);
    expect_step(r, *m);
}

// ---------------------------------------------------------------------------
// The boundary

// A room of 9 by 6 cells, walls on every edge but an inlet on the left edge's
// lower half and an outlet's open faces on the right's upper half, a lid moving
// along the top, an obstacle of two cells beside the bottom edge and an exhaust
// on its face.
struct walled_room {
    static constexpr std::size_t nx = 9;
    static constexpr std::size_t ny = 6;

    walled_room() : types(nx * ny, 0) {
        types[3] = types[4] = 1;
        g = std::make_unique<cfdcore::grid::grid<2>>(
            cfdcore::grid::grid_input<2>{.faces = {x.faces, y.faces},
                                         .centres = {x.centres, y.centres},
                                         .cell_type = types,
                                         .solid = 1});
        for (int e = 0; e < 4; ++e) {
            const std::size_t n = e < 2 ? nx : ny;
            cells.emplace_back(n, true);
            corners.emplace_back(n + 1, true);
            known.emplace_back(n + 1, true);
            value.emplace_back(n + 1, 0.0);
        }
        // The lid (the top edge, u's pair's high side) moves.
        for (double& a : value[1]) {
            a = 0.7;
        }
        // The left edge's lower half admits air; the right's upper half is open.
        for (std::size_t j = 0; j < 3; ++j) {
            cells[2][j] = false;
            inlets.push_back({0, j * (nx + 1), 0.05, 0.4, 0.02, y.widths[j]});
        }
        for (std::size_t j = 3; j < ny; ++j) {
            cells[3][j] = false;
            corners[3][j] = false;
            known[3][j] = false;
        }
        exhausts.push_back({0, 0 * (nx + 1) + 5});
        u.resize((nx + 1) * ny);
        v.resize(nx * (ny + 1));
        std::mt19937_64 draw(605);
        std::uniform_real_distribution<double> unit(0.0, 1.0);
        for (double& a : u) {
            a = unit(draw) - 0.3;
        }
        for (double& a : v) {
            a = unit(draw) - 0.6;
        }
        k.resize(nx * ny);
        eps.resize(nx * ny);
        for (std::size_t c = 0; c < nx * ny; ++c) {
            k[c] = types[c] == 1 ? 0.0 : std::pow(10.0, -8.0 + 7.0 * unit(draw));
            eps[c] = types[c] == 1 ? 0.0 : std::pow(10.0, -6.0 + 6.0 * unit(draw));
        }
        host_walls::boundary_input<2> in;
        in.wall_cells_low = {cells[2].span(), cells[0].span()};
        in.wall_cells_high = {cells[3].span(), cells[1].span()};
        in.wall_corners_low[0][0] = corners[0].span();
        in.wall_corners_high[0][0] = corners[1].span();
        in.wall_corners_low[1][0] = corners[2].span();
        in.wall_corners_high[1][0] = corners[3].span();
        in.low[0][0] = {known[0].span(), value[0], 0.5};
        in.high[0][0] = {known[1].span(), value[1], 0.5};
        in.low[1][0] = {known[2].span(), value[2], 0.5};
        in.high[1][0] = {known[3].span(), value[3], 0.5};
        in.edge_inlets = inlets;
        in.exhausts = exhausts;
        in.c_mu = 0.09;
        in.rho = 1.2;
        in.nu = 1.5e-5;
        in.law = {0.41, 9.793, host_walls::log_law_floor(0.41, 9.793).y};
        cpu = std::make_unique<host_walls::boundary<2>>(*g, in);
    }

    axis x{stretched(nx, 0.2, 1.1)};
    axis y{stretched(ny, 0.15, 0.9)};
    std::vector<std::int32_t> types;
    std::unique_ptr<cfdcore::grid::grid<2>> g;
    std::vector<flags> cells, corners, known;
    std::vector<std::vector<double>> value;
    std::vector<host_walls::inlet_face> inlets;
    std::vector<host_walls::exhaust_face> exhausts;
    std::unique_ptr<host_walls::boundary<2>> cpu;
    std::vector<double> u, v, k, eps;
};

TEST(DeviceWalls, TheConditionsEqualTheCpuCores) {
    REQUIRE_DEVICE();
    walled_room r;
    status s;
    auto w = device_walls::boundary::create(*r.cpu, s);
    ASSERT_TRUE(s.ok()) << s.message;
    const auto want = r.cpu->conditions({r.u, r.v}, r.k, r.eps);
    device_walls::conditions_fields got;
    ASSERT_TRUE(w->conditions({r.u, r.v}, r.k, r.eps, got).ok());
    for (int d = 0; d < 2; ++d) {
        EXPECT_EQ(differ(want.inflow_k[d], got.inflow_k[d]), 0u) << d;
        EXPECT_EQ(differ(want.inflow_eps[d], got.inflow_eps[d]), 0u) << d;
        EXPECT_EQ(differ(want.low[d][0], got.low[d]), 0u) << d;
        EXPECT_EQ(differ(want.high[d][0], got.high[d]), 0u) << d;
    }
    EXPECT_EQ(differ(want.eps_wall, got.eps_wall), 0u);
    EXPECT_EQ(differ(want.production, got.production), 0u);
    EXPECT_TRUE(std::any_of(got.production.begin(), got.production.end(),
                            [](double a) { return a > 0.0; }));
}

TEST(DeviceWalls, TheWallViscosityEqualsTheCpuCores) {
    REQUIRE_DEVICE();
    walled_room r;
    status s;
    auto w = device_walls::boundary::create(*r.cpu, s);
    ASSERT_TRUE(s.ok()) << s.message;
    const std::size_t corners = (r.nx + 1) * (r.ny + 1);
    std::vector<double> eu(corners), ev(corners), wu(corners), wv(corners), gu(corners),
        gv(corners);
    for (std::size_t i = 0; i < corners; ++i) {
        eu[i] = 1.8e-5 + 1e-7 * static_cast<double>(i);
        ev[i] = 2.1e-5 - 1e-8 * static_cast<double>(i);
    }
    cfdcore::momentum::per_pair<std::span<const double>, 2> elsewhere{};
    elsewhere[0][0] = eu;
    elsewhere[1][0] = ev;
    cfdcore::momentum::per_pair<std::span<double>, 2> out{};
    out[0][0] = wu;
    out[1][0] = wv;
    r.cpu->wall_viscosity(r.k, elsewhere, out);
    ASSERT_TRUE(w->wall_viscosity(r.k, {eu, ev}, {gu, gv}).ok());
    EXPECT_EQ(differ(wu, gu) + differ(wv, gv), 0u);
    EXPECT_NE(differ(eu, gu), 0u) << "some face takes the wall function's value";
}

TEST(DeviceWalls, AnArrayOfAnotherLengthIsRefused) {
    REQUIRE_DEVICE();
    walled_room r;
    status s;
    auto w = device_walls::boundary::create(*r.cpu, s);
    ASSERT_TRUE(s.ok());
    std::vector<double> short_k(r.k.size() - 1);
    device_walls::conditions_fields got;
    EXPECT_THROW((void)w->conditions({r.u, r.v}, short_k, r.eps, got), std::invalid_argument);
    room m(standard, true, false, 500, 1e-12, 1);
    auto model = device_of(m);
    std::vector<double> out(m.k.size() + 1);
    EXPECT_THROW((void)model->eddy_viscosity(m.k, m.eps, out), std::invalid_argument);
}

}  // namespace
