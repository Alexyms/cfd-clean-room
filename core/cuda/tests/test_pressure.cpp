// The pressure correction on the device against the CPU core's (prompt 103):
// every block bit for bit on planted inputs (the equation with outlets, a closed
// domain, SOLID cells and faces without a diagonal; the hierarchy's levels with
// odd sides and both of its stops; the coarsest pseudo-inverse, formed by the
// CPU core's eigensolver on the host between two launches, and its status where
// it does not converge; the V-cycle; the conjugate gradients at the
// cap, at a stop met at equality and with a zero right-hand side, under both
// preconditioners; the projection and the pin; the correction), and the
// refusals. Labelled `cuda`; each test skips where no device is found.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "cfdcore/cuda/pressure.hpp"
#include "cfdcore/dense.hpp"
#include "cfdcore/grid.hpp"
#include "cfdcore/multigrid.hpp"
#include "cfdcore/pressure.hpp"
#include "device_tests.hpp"

namespace {

namespace device = cfdcore::cuda::pressure;
using cfdcore::layout::layout;
using cfdcore::multigrid::build_status;
using cfdcore::multigrid::hierarchy;
using cfdcore::multigrid::keys;
using cfdcore::multigrid::system;
using cfdcore::pressure::corrector;
using cfdcore::pressure::corrector_input;
using cfdcore::pressure::preconditioner;
using cfdcore::pressure::solve_keys;
using cfdcore::pressure::solve_result;
using cfdcore::pressure::solve_status;
using cuda_tests::bits;
using cuda_tests::bits_differing;

constexpr std::int32_t fluid_type = 0;
constexpr std::int32_t solid_type = 1;
constexpr std::int32_t edge_type = 2;
constexpr double nan_value = std::numeric_limits<double>::quiet_NaN();
constexpr double infinity = std::numeric_limits<double>::infinity();

double hashed(std::size_t i) {
    std::uint64_t z = 0x9e3779b97f4a7c15ULL * (i + 1);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z ^= z >> 31;
    return static_cast<double>(z >> 11) * 0x1.0p-53;
}

keys level_keys(std::int64_t coarsest = 4, std::int64_t sweeps = 1) {
    keys k;
    k.coarsest_cells = coarsest;
    k.sweeps = sweeps;
    k.weight = 2.0 / 3.0;
    k.dominance_tolerance = 1e-12;
    k.rcond = 1e-15;
    return k;
}

void expect_bits(const std::vector<double>& device_values, const std::vector<double>& host,
                 const char* what) {
    ASSERT_EQ(device_values.size(), host.size()) << what;
    std::size_t first = host.size();
    for (std::size_t i = 0; i < host.size(); ++i) {
        if (bits(device_values[i]) != bits(host[i])) {
            first = i;
            break;
        }
    }
    EXPECT_EQ(bits_differing(device_values, host), 0u)
        << what << ": first at " << first << ", device "
        << (first < host.size() ? device_values[first] : 0.0) << ", CPU core "
        << (first < host.size() ? host[first] : 0.0);
}

void expect_same(const solve_result& d, const solve_result& h, const char* what) {
    EXPECT_EQ(d.status, h.status) << what;
    EXPECT_EQ(d.iterations, h.iterations) << what;
    EXPECT_EQ(d.products, h.products) << what;
    EXPECT_EQ(d.reached_cap, h.reached_cap) << what;
    EXPECT_EQ(bits(d.residual_norm), bits(h.residual_norm)) << what;
}

#define DEVICE_OK(expr)                                                         \
    do {                                                                        \
        const cfdcore::cuda::status s_ = (expr);                                \
        ASSERT_TRUE(s_.ok()) << s_.call << " " << s_.error << " " << s_.message; \
    } while (false)

// A bool array a span can view.
struct flags {
    explicit flags(std::size_t n) : size(n), values(new bool[n]) {
        std::fill(values.get(), values.get() + n, false);
    }
    std::span<const bool> span() const { return {values.get(), size}; }
    std::size_t size;
    std::unique_ptr<bool[]> values;
};

// A room of nx by ny cells (the CPU core's test of the corrector): its widths,
// types, the edges' outlets (left, right, bottom, top), the predicted velocities
// and diagonals and the pressure.
struct room {
    room(std::vector<double> dx_, std::vector<double> dy_)
        : nx(dx_.size()),
          ny(dy_.size()),
          dx(std::move(dx_)),
          dy(std::move(dy_)),
          types(nx * ny, fluid_type) {
        outlets.emplace_back(ny);
        outlets.emplace_back(ny);
        outlets.emplace_back(nx);
        outlets.emplace_back(nx);
        u.assign(ny * (nx + 1), 0.0);
        v.assign((ny + 1) * nx, 0.0);
        a_u = u;
        a_v = v;
        p.assign(nx * ny, 0.0);
    }

    std::size_t cell(std::size_t j, std::size_t i) const { return j * nx + i; }
    std::size_t u_face(std::size_t j, std::size_t i) const { return j * (nx + 1) + i; }
    std::size_t v_face(std::size_t j, std::size_t i) const { return j * nx + i; }

    cfdcore::grid::grid<2> grid() const {
        const auto axis = [](const std::vector<double>& widths) {
            std::pair<std::vector<double>, std::vector<double>> out{{0.0}, {}};
            for (const double w : widths) {
                out.second.push_back(out.first.back() + 0.5 * w);
                out.first.push_back(out.first.back() + w);
            }
            return out;
        };
        const auto x = axis(dx);
        const auto y = axis(dy);
        return cfdcore::grid::grid<2>({.faces = {x.first, y.first},
                                       .centres = {x.second, y.second},
                                       .cell_type = types,
                                       .solid = solid_type});
    }

    corrector_input<2> input() const {
        corrector_input<2> in;
        in.cell_widths = {dx, dy};
        in.outlet_low = {outlets[0].span(), outlets[2].span()};
        in.outlet_high = {outlets[1].span(), outlets[3].span()};
        in.fluid = fluid_type;
        in.rho = 1.2;
        in.alpha = 0.3;
        in.rtol = rtol;
        in.floor = floor;
        in.max_iter = max_iter;
        in.method = method;
        in.levels = level_keys(coarsest, sweeps);
        return in;
    }

    // Diagonals at every face two open cells share, velocities everywhere but on
    // the faces of SOLID cells and the domain's edges; an edge face's velocity
    // and diagonal planted too where `edges` (an outlet's, an inlet's).
    void plant(bool edges = true) {
        const auto solid = [&](std::size_t j, std::size_t i) {
            return types[cell(j, i)] == solid_type;
        };
        for (std::size_t j = 0; j < ny; ++j) {
            for (std::size_t i = 0; i <= nx; ++i) {
                const bool edge = i == 0 || i == nx;
                const bool open = edge ? edges && !solid(j, i == 0 ? 0 : nx - 1)
                                       : !solid(j, i) && !solid(j, i - 1);
                if (open) {
                    u[u_face(j, i)] = hashed(u_face(j, i)) - 0.5;
                    a_u[u_face(j, i)] = 0.5 + hashed(5000 + u_face(j, i));
                }
            }
        }
        for (std::size_t j = 0; j <= ny; ++j) {
            for (std::size_t i = 0; i < nx; ++i) {
                const bool edge = j == 0 || j == ny;
                const bool open = edge ? edges && !solid(j == 0 ? 0 : ny - 1, i)
                                       : !solid(j, i) && !solid(j - 1, i);
                if (open) {
                    v[v_face(j, i)] = hashed(9000 + v_face(j, i)) - 0.5;
                    a_v[v_face(j, i)] = 0.5 + hashed(13000 + v_face(j, i));
                }
            }
        }
        for (std::size_t i = 0; i < p.size(); ++i) {
            p[i] = hashed(17000 + i);
        }
    }

    std::size_t nx, ny;
    std::vector<double> dx, dy;
    std::vector<std::int32_t> types;
    std::vector<flags> outlets;
    std::vector<double> u, v, a_u, a_v, p;
    preconditioner method = preconditioner::multigrid;
    double rtol = 1e-10;
    double floor = 0.0;
    std::int64_t max_iter = 500;
    std::int64_t coarsest = 4;
    std::int64_t sweeps = 1;
};

std::vector<double> widths(std::size_t n, std::size_t seed) {
    std::vector<double> out(n);
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = 0.5 + hashed(seed + i);
    }
    return out;
}

// The planted rooms: outlets on each edge alone and on all, a closed room,
// SOLID cells, faces without a diagonal (a vent's, whose velocity is held), odd
// and even sides, a side of one cell.
struct case_room {
    const char* name;
    room r;
};

std::vector<case_room> rooms() {
    std::vector<case_room> out;
    const auto with = [&](const char* name, std::size_t nx, std::size_t ny, auto&& change) {
        room r(widths(nx, 3 * nx), widths(ny, 5 * ny + 1));
        change(r);
        out.push_back({name, std::move(r)});
    };
    with("outlet left", 17, 9, [](room& r) {
        r.outlets[0].values[4] = true;
        r.plant();
    });
    with("outlet right", 16, 9, [](room& r) {
        r.outlets[1].values[0] = r.outlets[1].values[8] = true;
        r.plant();
    });
    with("outlet bottom", 13, 11, [](room& r) {
        r.outlets[2].values[5] = true;
        r.plant();
    });
    with("outlet top, SOLID", 21, 14, [](room& r) {
        r.outlets[3].values[0] = r.outlets[3].values[20] = true;
        r.types[r.cell(4, 4)] = r.types[r.cell(4, 5)] = r.types[r.cell(10, 18)] = solid_type;
        r.plant();
    });
    with("every edge", 37, 17, [](room& r) {
        for (std::size_t j = 0; j < r.ny; j += 3) {
            r.outlets[0].values[j] = r.outlets[1].values[j] = true;
        }
        for (std::size_t i = 1; i < r.nx; i += 4) {
            r.outlets[2].values[i] = r.outlets[3].values[i] = true;
        }
        r.types[r.cell(8, 20)] = solid_type;
        r.plant();
    });
    with("closed, SOLID", 11, 7, [](room& r) {
        r.types[r.cell(0, 0)] = r.types[r.cell(3, 5)] = solid_type;
        r.plant(false);
        r.u[r.u_face(4, 0)] = 0.3;  // a leaking wall
    });
    // Large enough that the mean's pairwise tree is several leaves deep, with a
    // count of cells with an equation that is not a round number.
    with("closed, large", 97, 53, [](room& r) {
        for (std::size_t c = 5; c < r.types.size(); c += 41) {
            r.types[c] = solid_type;
        }
        r.plant(false);
        r.v[r.v_face(0, 30)] = 0.2;  // a leaking floor
    });
    with("closed, edge cells", 12, 9, [](room& r) {
        std::fill(r.types.begin(), r.types.begin() + 8, edge_type);
        r.types[8] = solid_type;
        r.plant(false);
    });
    with("vents (faces without a diagonal)", 23, 13, [](room& r) {
        r.outlets[1].values[6] = true;
        r.plant();
        for (const std::size_t j : {2u, 3u, 4u}) {
            r.a_u[r.u_face(j, 7)] = 0.0;
            r.u[r.u_face(j, 7)] = 0.25;
        }
        r.a_v[r.v_face(6, 11)] = 0.0;
        r.v[r.v_face(6, 11)] = -0.4;
        // An outlet beside a face without a diagonal borrows nothing.
        r.a_u[r.u_face(6, r.nx - 1)] = 0.0;
    });
    with("one row", 9, 1, [](room& r) {
        r.outlets[1].values[0] = true;
        r.plant();
    });
    with("one column", 1, 8, [](room& r) {
        r.outlets[3].values[0] = true;
        r.plant();
    });
    with("odd, many levels", 45, 29, [](room& r) {
        r.outlets[0].values[3] = r.outlets[1].values[25] = true;
        for (std::size_t c = 0; c < r.types.size(); c += 37) {
            r.types[c] = solid_type;
        }
        r.plant();
    });
    return out;
}

// A five-point system on a layout: random couplings across the faces between open
// cells, about one cell in eleven SOLID on a grid of more than twenty, and with
// `open` a term added to the first cells' diagonals (test_multigrid.cpp's `fill`).
void fill(system<2>& s, std::size_t seed, bool open) {
    const auto& fields = *s.fields;
    const std::size_t n = fields.cell_count();
    const auto solid = [&](std::size_t i) { return n > 20 && hashed(seed + 7 * i) < 1.0 / 11.0; };
    for (int d = 0; d < 2; ++d) {
        const std::size_t stride = fields.cell_stride(d);
        for (std::size_t i = 0; i < n; ++i) {
            if ((i / stride) % fields.cells(d) + 1 < fields.cells(d) && !solid(i) &&
                !solid(i + stride)) {
                const double c = 0.2 + hashed(seed + 1000 * static_cast<std::size_t>(d + 1) + i);
                s.high[d][i] = c;
                s.low[d][i + stride] = c;
            }
        }
    }
    for (std::size_t i = 0; i < n; ++i) {
        s.centre[i] = (s.high[0][i] + s.low[0][i]) + (s.high[1][i] + s.low[1][i]);
    }
    if (open) {
        for (std::size_t i = 0; i < std::min<std::size_t>(3, n); ++i) {
            s.centre[i] += s.centre[i] > 0.0 ? 0.7 : 0.0;
        }
    }
}

std::vector<double> field(std::size_t n, std::size_t seed) {
    std::vector<double> out(n);
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = hashed(seed + i) - 0.5;
    }
    return out;
}

// The planted systems' shapes: odd sides (a group one cell wide), coarsening
// stopped by the cell count and by a side of one cell.
const std::vector<std::pair<std::size_t, std::size_t>> shapes{
    {7, 4}, {9, 5}, {16, 8}, {17, 9}, {33, 3}, {40, 1}, {3, 40}, {64, 17}, {80, 30}, {101, 7}};

std::unique_ptr<device::solver> device_solver(const layout<2>& fields, bool multigrid,
                                              const keys& k, device::shape form = {}) {
    cfdcore::cuda::status st;
    auto s = device::solver::create(fields, multigrid, k, st, form);
    EXPECT_TRUE(st.ok()) << st.message;
    return s;
}

// ---------------------------------------------------------------------------
// The equation and the correction

TEST(DevicePressureEquation, EqualsTheCPUCoresOnEveryRoom) {
    REQUIRE_DEVICE();
    for (auto& [name, r] : rooms()) {
        for (const auto method : {preconditioner::jacobi, preconditioner::multigrid}) {
            r.method = method;
            const auto g = r.grid();
            corrector<2> host(g, r.input());
            cfdcore::cuda::status st;
            auto dev = device::corrector::create(g, r.input(), st);
            ASSERT_TRUE(st.ok()) << name;
            EXPECT_EQ(dev->needs_pin(), host.needs_pin()) << name;
            EXPECT_EQ(dev->pin_cell(), host.pin_cell()) << name;
            host.assemble({r.a_u, r.a_v});
            DEVICE_OK(dev->assemble({r.a_u, r.a_v}));
            system<2> s(g.fields());
            DEVICE_OK(dev->equation(s));
            const auto& h = host.equation();
            expect_bits(s.centre, h.centre, name);
            for (int d = 0; d < 2; ++d) {
                expect_bits(s.high[d], h.high[d], name);
                expect_bits(s.low[d], h.low[d], name);
                const auto expected = host.face_d(d);
                std::vector<double> got(expected.size());
                DEVICE_OK(dev->face_d(d, got));
                expect_bits(got, std::vector<double>(expected.begin(), expected.end()), name);
            }
            std::vector<double> f_host(r.p.size()), f_device(r.p.size(), nan_value);
            host.right_hand_side({r.u, r.v}, f_host);
            DEVICE_OK(dev->right_hand_side({r.u, r.v}, f_device));
            expect_bits(f_device, f_host, name);
        }
    }
}

// The correction by a given p': the pin's shift and own update on a closed
// domain, the velocities and the pressure.
TEST(DevicePressureEquation, TheCorrectionByAGivenPPrimeEqualsTheCPUCores) {
    REQUIRE_DEVICE();
    for (auto& [name, r] : rooms()) {
        const auto g = r.grid();
        corrector<2> host(g, r.input());
        cfdcore::cuda::status st;
        auto dev = device::corrector::create(g, r.input(), st);
        ASSERT_TRUE(st.ok());
        host.assemble({r.a_u, r.a_v});
        DEVICE_OK(dev->assemble({r.a_u, r.a_v}));
        std::vector<double> given = field(r.p.size(), 404);
        std::vector<double> hp = given, dp = given;
        std::vector<double> hu(r.u.size()), hv(r.v.size()), hn(r.p.size());
        std::vector<double> du(r.u.size()), dv(r.v.size()), dn(r.p.size());
        host.apply({r.u, r.v}, r.p, hp, {hu, hv}, hn);
        DEVICE_OK(dev->apply({r.u, r.v}, r.p, dp, {du, dv}, dn));
        expect_bits(du, hu, name);
        expect_bits(dv, hv, name);
        expect_bits(dn, hn, name);
        expect_bits(dp, hp, name);
    }
}

TEST(DevicePressureCorrection, EqualsTheCPUCoresOnEveryRoomUnderBothPreconditioners) {
    REQUIRE_DEVICE();
    for (auto& [name, r] : rooms()) {
        for (const auto method : {preconditioner::jacobi, preconditioner::multigrid}) {
            for (const std::int64_t sweeps : {1, 2}) {
                r.method = method;
                r.sweeps = sweeps;
                const auto g = r.grid();
                corrector<2> host(g, r.input());
                cfdcore::cuda::status st;
                auto dev = device::corrector::create(g, r.input(), st);
                ASSERT_TRUE(st.ok());
                std::vector<double> hu(r.u.size()), hv(r.v.size()), hn(r.p.size()),
                    hp(r.p.size());
                std::vector<double> du(r.u.size(), nan_value), dv(r.v.size(), nan_value),
                    dn(r.p.size(), nan_value), dp(r.p.size(), nan_value);
                const solve_result h =
                    host.correct({r.u, r.v}, {r.a_u, r.a_v}, r.p, {hu, hv}, hn, hp);
                const solve_result d =
                    dev->correct({r.u, r.v}, {r.a_u, r.a_v}, r.p, {du, dv}, dn, dp);
                ASSERT_TRUE(dev->last_status().ok()) << dev->last_status().message;
                ASSERT_EQ(h.status, solve_status::ok) << name;
                expect_same(d, h, name);
                EXPECT_GT(h.iterations, 0) << name;
                expect_bits(du, hu, name);
                expect_bits(dv, hv, name);
                expect_bits(dn, hn, name);
                expect_bits(dp, hp, name);
                // Again on the same graph, without p': the same fields.
                std::vector<double> eu(r.u.size()), ev(r.v.size()), en(r.p.size());
                const solve_result again =
                    dev->correct({r.u, r.v}, {r.a_u, r.a_v}, r.p, {eu, ev}, en, {});
                expect_same(again, h, name);
                expect_bits(eu, hu, name);
                expect_bits(en, hn, name);
                EXPECT_EQ(dev->recordings(), 1) << name;
            }
        }
    }
}

// The cap, and every shape of the V-cycle's block: the same bits.
TEST(DevicePressureCorrection, AtTheCapAndInEveryShapeOfTheCycle) {
    REQUIRE_DEVICE();
    for (auto& [name, r] : rooms()) {
        r.max_iter = 2;
        r.rtol = 0.0;
        const auto g = r.grid();
        corrector<2> host(g, r.input());
        std::vector<double> hu(r.u.size()), hv(r.v.size()), hn(r.p.size()), hp(r.p.size());
        const solve_result h = host.correct({r.u, r.v}, {r.a_u, r.a_v}, r.p, {hu, hv}, hn, hp);
        ASSERT_TRUE(h.reached_cap) << name;
        for (const std::size_t block : {0u, 16u, 64u, 300u, 100000u}) {
            cfdcore::cuda::status st;
            auto dev = device::corrector::create(g, r.input(), st, device::shape{block});
            ASSERT_TRUE(st.ok());
            std::vector<double> du(r.u.size()), dv(r.v.size()), dn(r.p.size()), dp(r.p.size());
            const solve_result d = dev->correct({r.u, r.v}, {r.a_u, r.a_v}, r.p, {du, dv}, dn, dp);
            expect_same(d, h, name);
            expect_bits(du, hu, name);
            expect_bits(dv, hv, name);
            expect_bits(dn, hn, name);
            expect_bits(dp, hp, name);
        }
    }
}

// The shape changed on a corrector records its graph again, with the same bits.
TEST(DevicePressureCorrection, AChangeOfShapeRecordsTheGraphAgain) {
    REQUIRE_DEVICE();
    auto rs = rooms();
    room& r = rs[6].r;  // closed, large: many levels and the projection
    const auto g = r.grid();
    corrector<2> host(g, r.input());
    std::vector<double> hu(r.u.size()), hv(r.v.size()), hn(r.p.size()), hp(r.p.size());
    const solve_result h = host.correct({r.u, r.v}, {r.a_u, r.a_v}, r.p, {hu, hv}, hn, hp);
    cfdcore::cuda::status st;
    auto dev = device::corrector::create(g, r.input(), st);
    ASSERT_TRUE(st.ok());
    for (const device::shape form :
         {device::shape{0}, device::shape{1000}, device::shape{50}, device::shape{600}}) {
        dev->set_shape(form);
        EXPECT_EQ(dev->current_shape().block_cells, form.block_cells);
        std::vector<double> du(r.u.size()), dv(r.v.size()), dn(r.p.size()), dp(r.p.size());
        expect_same(dev->correct({r.u, r.v}, {r.a_u, r.a_v}, r.p, {du, dv}, dn, dp), h, "shape");
        expect_bits(dn, hn, "shape");
        expect_bits(dp, hp, "shape");
    }
    EXPECT_EQ(dev->recordings(), 4);
}

TEST(DevicePressureCorrector, RefusesWhatTheCPUCoreRefuses) {
    REQUIRE_DEVICE();
    room r(widths(5, 1), widths(4, 2));
    r.plant();
    const auto g = r.grid();
    const auto refused = [&](auto&& change) {
        corrector_input<2> in = r.input();
        change(in);
        cfdcore::cuda::status st;
        EXPECT_THROW((void)device::corrector::create(g, in, st), std::invalid_argument);
    };
    const std::vector<double> four(4, 1.0);
    refused([&](auto& in) { in.cell_widths[0] = four; });
    for (const double bad : {0.0, nan_value, infinity}) {
        refused([&](auto& in) { in.rho = bad; });
        refused([&](auto& in) { in.alpha = bad; });
    }
    const flags three(3);
    refused([&](auto& in) { in.outlet_low[0] = three.span(); });
    refused([](auto& in) { in.rtol = 1.0; });
    refused([](auto& in) { in.floor = -1.0; });
    refused([](auto& in) { in.max_iter = 0; });
    refused([](auto& in) { in.levels.sweeps = 0; });
    refused([](auto& in) { in.levels.coarsest_cells = 0; });
    {
        // Under jacobi there is no coarsest level: a correction is one graph, the
        // flow solve's part 0, and there is no host step; with the multigrid two
        // parts and the host step between them.
        corrector_input<2> in = r.input();
        in.method = preconditioner::jacobi;
        cfdcore::cuda::status st;
        auto jacobi = device::corrector::create(g, in, st);
        ASSERT_TRUE(st.ok());
        EXPECT_FALSE(jacobi->has_coarsest());
        EXPECT_THROW((void)jacobi->add_resident(nullptr, nullptr, 1), std::invalid_argument);
        EXPECT_THROW((void)jacobi->add_resident(nullptr, nullptr, 2), std::invalid_argument);
        EXPECT_THROW((void)jacobi->host_pseudo_inverse(true), std::invalid_argument);
        in.method = preconditioner::multigrid;
        auto multigrid = device::corrector::create(g, in, st);
        ASSERT_TRUE(st.ok());
        EXPECT_TRUE(multigrid->has_coarsest());
        EXPECT_THROW((void)multigrid->add_resident(nullptr, nullptr, 0), std::invalid_argument);
        for (const int part : {-1, 3}) {
            EXPECT_THROW((void)multigrid->add_resident(nullptr, nullptr, part),
                         std::invalid_argument);
        }
    }
    cfdcore::cuda::status st;
    auto dev = device::corrector::create(g, r.input(), st);
    ASSERT_TRUE(st.ok());
    std::vector<double> u = r.u, v = r.v, p = r.p, pp = r.p;
    std::vector<double> bad_u(u.size() + 1), bad_v(v.size() - 1), bad_p(p.size() + 1);
    EXPECT_THROW((void)dev->assemble({bad_u, r.a_v}), std::invalid_argument);
    EXPECT_THROW((void)dev->correct({r.u, r.v}, {bad_u, r.a_v}, r.p, {u, v}, p, pp),
                 std::invalid_argument);
    EXPECT_THROW((void)dev->correct({r.u, bad_v}, {r.a_u, r.a_v}, r.p, {u, v}, p, pp),
                 std::invalid_argument);
    EXPECT_THROW((void)dev->correct({r.u, r.v}, {r.a_u, r.a_v}, bad_p, {u, v}, p, pp),
                 std::invalid_argument);
    EXPECT_THROW((void)dev->correct({r.u, r.v}, {r.a_u, r.a_v}, r.p, {bad_u, v}, p, pp),
                 std::invalid_argument);
    EXPECT_THROW((void)dev->correct({r.u, r.v}, {r.a_u, r.a_v}, r.p, {u, v}, bad_p, pp),
                 std::invalid_argument);
    EXPECT_THROW((void)dev->correct({r.u, r.v}, {r.a_u, r.a_v}, r.p, {u, v}, p, bad_p),
                 std::invalid_argument);
    EXPECT_THROW((void)dev->right_hand_side({r.u, r.v}, bad_p), std::invalid_argument);
    EXPECT_THROW((void)dev->face_d(2, u), std::invalid_argument);
}

// A diagonal planted not dominant, and one planted to divide by zero: the CPU
// core's statuses, the counts with them.
TEST(DevicePressureCorrection, TheStatusesAreTheCPUCores) {
    REQUIRE_DEVICE();
    room r(widths(9, 1), widths(6, 2));
    r.outlets[1].values[2] = true;
    r.plant();
    // Not dominant: a coupling larger than the diagonal can hold, through d.
    const auto g = r.grid();
    {
        corrector<2> host(g, r.input());
        cfdcore::cuda::status st;
        auto dev = device::corrector::create(g, r.input(), st);
        ASSERT_TRUE(st.ok());
        // A negative diagonal on one face: d is zero there, and the face is a
        // wall to the equation.
        r.a_u[r.u_face(3, 4)] = -1.0;
        std::vector<double> hu(r.u.size()), hv(r.v.size()), hn(r.p.size()), hp(r.p.size());
        std::vector<double> du(r.u.size()), dv(r.v.size()), dn(r.p.size()), dp(r.p.size());
        const solve_result h = host.correct({r.u, r.v}, {r.a_u, r.a_v}, r.p, {hu, hv}, hn, hp);
        const solve_result d = dev->correct({r.u, r.v}, {r.a_u, r.a_v}, r.p, {du, dv}, dn, dp);
        expect_same(d, h, "negative diagonal");
        expect_bits(dn, hn, "negative diagonal");
    }
    // A planted system not dominant, through the solver.
    const layout<2> fields({9, 5});
    system<2> s(fields);
    fill(s, 3, true);
    s.centre[22] = 0.5 * s.centre[22];
    std::vector<double> f = field(45, 7);
    cfdcore::pressure::solver<2> host_cg(fields, true, level_keys());
    std::vector<double> hx(45), dx(45);
    solve_keys k;
    k.rtol = 1e-10;
    k.max_iter = 100;
    k.method = preconditioner::multigrid;
    const solve_result h = host_cg.solve(s, f, k, hx);
    ASSERT_EQ(h.status, solve_status::not_dominant);
    auto dev = device_solver(fields, true, level_keys());
    DEVICE_OK(dev->load(s));
    solve_result d;
    DEVICE_OK(dev->solve(f, k, false, dx, d));
    expect_same(d, h, "not dominant");
    // p . A p of zero: a right-hand side the operator cannot see.
    const layout<2> two({2, 1});
    system<2> pair(two);
    pair.centre = {1.0, 1.0};
    pair.high[0] = {1.0, 0.0};
    pair.low[0] = {0.0, 1.0};
    cfdcore::pressure::solver<2> host_pair(two, false, level_keys());
    solve_keys jacobi = k;
    jacobi.method = preconditioner::jacobi;
    std::vector<double> ones{1.0, 1.0}, x2(2), y2(2);
    const solve_result hz = host_pair.solve(pair, ones, jacobi, x2);
    ASSERT_EQ(hz.status, solve_status::division_by_zero);
    auto dev_pair = device_solver(two, false, level_keys());
    DEVICE_OK(dev_pair->load(pair));
    solve_result dz;
    DEVICE_OK(dev_pair->solve(ones, jacobi, false, y2, dz));
    expect_same(dz, hz, "p . A p of zero");
    // r . z of zero at the second iteration.
    pair.centre = {1.0e150, 1.0e150};
    pair.high[0] = {1.0e300, 0.0};
    pair.low[0] = {0.0, 1.0e300};
    jacobi.rtol = 0.0;
    std::vector<double> tiny{1.0e-100, 1.0e-100};
    const solve_result hr = host_pair.solve(pair, tiny, jacobi, x2);
    ASSERT_EQ(hr.status, solve_status::division_by_zero);
    ASSERT_EQ(hr.iterations, 1);
    DEVICE_OK(dev_pair->load(pair));
    DEVICE_OK(dev_pair->solve(tiny, jacobi, false, y2, dz));
    expect_same(dz, hr, "r . z of zero");
}

// ---------------------------------------------------------------------------
// The operator, the hierarchy and the V-cycle

TEST(DeviceMultigrid, TheOperatorEqualsTheCPUCores) {
    REQUIRE_DEVICE();
    std::size_t seed = 0;
    for (const auto& [nx, ny] : shapes) {
        const layout<2> fields({nx, ny});
        system<2> s(fields);
        ++seed;
        fill(s, seed, seed % 2 == 0);
        auto dev = device_solver(fields, true, level_keys());
        DEVICE_OK(dev->load(s));
        std::vector<double> x = field(nx * ny, 900 + seed);
        x[0] = -0.0;
        std::vector<double> host(nx * ny), got(nx * ny);
        const std::vector<double> zeros(nx, 0.0);
        cfdcore::multigrid::apply_operator<2>(s, zeros, x, host);
        DEVICE_OK(dev->apply_operator(x, got));
        expect_bits(got, host, "A x");
    }
}

TEST(DeviceMultigrid, EveryLevelTheMatrixTheInverseAndTheCycleEqualTheCPUCores) {
    REQUIRE_DEVICE();
    std::size_t seed = 100;
    for (const auto& [nx, ny] : shapes) {
        for (const std::int64_t coarsest : {1, 4, 64}) {
            for (const std::int64_t sweeps : {1, 2, 3}) {
                const layout<2> fields({nx, ny});
                system<2> s(fields);
                ++seed;
                fill(s, seed, seed % 3 != 0);
                const keys k = level_keys(coarsest, sweeps);
                hierarchy<2> host(fields, k);
                ASSERT_EQ(host.build(s), build_status::ok);
                for (const std::size_t block : {0u, 8u, 40u, 1000000u}) {
                    auto dev = device_solver(fields, true, k, {block});
                    DEVICE_OK(dev->load(s));
                    build_status built{};
                    DEVICE_OK(dev->build(built));
                    ASSERT_EQ(built, build_status::ok);
                    ASSERT_EQ(dev->levels(), host.levels());
                    for (std::size_t l = 0; l < host.levels(); ++l) {
                        const system<2>& hs = host.level_system(l);
                        system<2> ds(*hs.fields);
                        std::vector<double> smoother;
                        DEVICE_OK(dev->level(l, ds, smoother));
                        expect_bits(ds.centre, hs.centre, "centre");
                        for (int d = 0; d < 2; ++d) {
                            expect_bits(ds.high[d], hs.high[d], "high");
                            expect_bits(ds.low[d], hs.low[d], "low");
                        }
                        const auto hm = host.smoother(l);
                        expect_bits(smoother, std::vector<double>(hm.begin(), hm.end()),
                                    "smoother");
                    }
                    std::vector<double> matrix, inverse;
                    DEVICE_OK(dev->coarsest(matrix, inverse));
                    const auto hm = host.coarsest_matrix();
                    const auto hi = host.coarsest_inverse();
                    expect_bits(matrix, std::vector<double>(hm.begin(), hm.end()), "matrix");
                    expect_bits(inverse, std::vector<double>(hi.begin(), hi.end()), "inverse");
                    const std::vector<double> r = field(nx * ny, 300 + seed);
                    std::vector<double> hz(nx * ny), dz(nx * ny, nan_value);
                    host.cycle(r, hz);
                    DEVICE_OK(dev->cycle(r, dz));
                    expect_bits(dz, hz, "cycle");
                }
            }
        }
    }
}

TEST(DeviceMultigrid, AFinestSystemThatIsNotDominantIsRefused) {
    REQUIRE_DEVICE();
    for (const auto& [nx, ny] : {std::pair<std::size_t, std::size_t>{9, 5}, {2, 2}, {40, 1}}) {
        const layout<2> fields({nx, ny});
        system<2> s(fields);
        fill(s, 11, true);
        s.centre[nx * ny / 2] *= 0.5;
        hierarchy<2> host(fields, level_keys());
        ASSERT_EQ(host.build(s), build_status::not_dominant);
        auto dev = device_solver(fields, true, level_keys());
        DEVICE_OK(dev->load(s));
        build_status built{};
        DEVICE_OK(dev->build(built));
        EXPECT_EQ(built, build_status::not_dominant);
        const std::vector<double> r(nx * ny);
        std::vector<double> z(nx * ny);
        EXPECT_THROW((void)dev->cycle(r, z), std::invalid_argument);
    }
}

TEST(DeviceMultigrid, ProgrammingErrorsThrow) {
    REQUIRE_DEVICE();
    const layout<2> fields({9, 5});
    const layout<2> other({8, 5});
    cfdcore::cuda::status st;
    keys bad = level_keys();
    bad.weight = 0.0;
    EXPECT_THROW((void)device::solver::create(fields, true, bad, st), std::invalid_argument);
    bad = level_keys();
    bad.rcond = -1.0;
    EXPECT_THROW((void)device::solver::create(fields, true, bad, st), std::invalid_argument);
    const layout<2> wide({device::solver::max_row + 1, 1});
    EXPECT_THROW((void)device::solver::create(wide, false, level_keys(), st),
                 std::invalid_argument);
    auto dev = device_solver(fields, false, level_keys());
    system<2> elsewhere(other);
    EXPECT_THROW((void)dev->load(elsewhere), std::invalid_argument);
    build_status built{};
    EXPECT_THROW((void)dev->build(built), std::invalid_argument);
    std::vector<double> f(45, 1.0), x(45), wrong(44);
    solve_keys k;
    k.rtol = 1e-8;
    k.max_iter = 10;
    k.method = preconditioner::multigrid;
    solve_result result;
    EXPECT_THROW((void)dev->solve(f, k, false, x, result), std::invalid_argument);
    k.method = preconditioner::jacobi;
    EXPECT_THROW((void)dev->solve(wrong, k, false, x, result), std::invalid_argument);
    EXPECT_THROW((void)dev->solve(f, k, false, wrong, result), std::invalid_argument);
    k.max_iter = 0;
    EXPECT_THROW((void)dev->solve(f, k, false, x, result), std::invalid_argument);
    k.max_iter = 10;
    k.rtol = 1.0;
    EXPECT_THROW((void)dev->solve(f, k, false, x, result), std::invalid_argument);
    k.rtol = 0.0;
    k.floor = nan_value;
    EXPECT_THROW((void)dev->solve(f, k, false, x, result), std::invalid_argument);
}

// ---------------------------------------------------------------------------
// The pseudo-inverse

// The host step forms the coarsest pseudo-inverse at the keys' cutoff, not the
// default's (review 108 S4): at cutoffs of 0, 1e-6, 1e-3 and 0.5 the build's
// status, the inverse and a cycle are the CPU core's at the same cutoff. The
// guard: on the planted systems the cutoff changes the CPU core's inverse, so a
// cutoff fixed at 1e-15 cannot pass.
TEST(DeviceMultigrid, TheCoarsestInverseAtEveryCutoffIsTheCPUCores) {
    REQUIRE_DEVICE();
    std::size_t seed = 500;
    std::size_t changed = 0;
    for (const auto& [nx, ny] : shapes) {
        for (const bool open : {false, true}) {
            for (const std::int64_t coarsest : {4, 64}) {
                const layout<2> fields({nx, ny});
                system<2> s(fields);
                ++seed;
                fill(s, seed, open);
                hierarchy<2> by_default(fields, level_keys(coarsest));
                const build_status default_status = by_default.build(s);
                for (const double rcond : {0.0, 1e-6, 1e-3, 0.5}) {
                    keys k = level_keys(coarsest);
                    k.rcond = rcond;
                    hierarchy<2> host(fields, k);
                    const build_status hb = host.build(s);
                    auto dev = device_solver(fields, true, k);
                    DEVICE_OK(dev->load(s));
                    build_status built{};
                    DEVICE_OK(dev->build(built));
                    ASSERT_EQ(built, hb) << nx << "x" << ny << " at " << rcond;
                    if (hb != build_status::ok) {
                        continue;
                    }
                    const auto hi = host.coarsest_inverse();
                    const std::vector<double> inverse_here(hi.begin(), hi.end());
                    if (default_status == build_status::ok) {
                        const auto di = by_default.coarsest_inverse();
                        changed += bits_differing(inverse_here,
                                                  std::vector<double>(di.begin(), di.end())) > 0;
                    }
                    std::vector<double> matrix, inverse;
                    DEVICE_OK(dev->coarsest(matrix, inverse));
                    expect_bits(inverse, inverse_here, "inverse");
                    const std::vector<double> r = field(nx * ny, 700 + seed);
                    std::vector<double> hz(nx * ny), dz(nx * ny, nan_value);
                    host.cycle(r, hz);
                    DEVICE_OK(dev->cycle(r, dz));
                    expect_bits(dz, hz, "cycle");
                }
            }
        }
    }
    EXPECT_GT(changed, 0u);
}

// ---------------------------------------------------------------------------
// The conjugate gradients

solve_keys keys_of(preconditioner method, double rtol, double floor, std::int64_t cap) {
    solve_keys k;
    k.rtol = rtol;
    k.floor = floor;
    k.max_iter = cap;
    k.method = method;
    return k;
}

// The CPU core's solve and the device's on one planted system.
void expect_solve(const system<2>& s, const std::vector<double>& f, const solve_keys& k,
                  bool project, device::solver& dev, const keys& levels, const char* what,
                  solve_result* out = nullptr) {
    const auto& fields = *s.fields;
    cfdcore::pressure::solver<2> host(fields, true, levels);
    std::vector<std::size_t> storage(fields.cell_count());
    solve_keys hk = k;
    if (project) {
        hk.project = cfdcore::pressure::cells_with_equation(s.centre, storage);
    }
    std::vector<double> hx(fields.cell_count(), nan_value), dx(fields.cell_count(), nan_value);
    const solve_result h = host.solve(s, f, hk, hx);
    solve_result d;
    DEVICE_OK(dev.solve(f, k, project, dx, d));
    expect_same(d, h, what);
    if (h.status == solve_status::ok) {
        expect_bits(dx, hx, what);
    }
    if (out != nullptr) {
        *out = h;
    }
}

TEST(DevicePressureConjugateGradient, EqualsTheCPUCoresUnderBothPreconditioners) {
    REQUIRE_DEVICE();
    std::size_t seed = 700;
    for (const auto& [nx, ny] : shapes) {
        for (const bool open : {false, true}) {
            const layout<2> fields({nx, ny});
            system<2> s(fields);
            fill(s, ++seed, open);
            std::vector<double> f = field(nx * ny, 40 + seed);
            for (std::size_t i = 0; i < f.size(); ++i) {
                f[i] = s.centre[i] > 0.0 ? f[i] : 0.0;
            }
            const keys levels = level_keys(4, 1);
            auto dev = device_solver(fields, true, levels);
            DEVICE_OK(dev->load(s));
            for (const auto method : {preconditioner::jacobi, preconditioner::multigrid}) {
                for (const bool project : {false, true}) {
                    expect_solve(s, f, keys_of(method, 1e-10, 0.0, 400), project, *dev, levels,
                                 "solve");
                }
            }
        }
    }
}

// A closed system scaled by 1e155: dominant, but its coarsest dense matrix's
// eigenvalues lie so far apart that the rotations' difference squared overflows,
// so the CPU core's eigensolver does not converge. The build's status and a
// multigrid solve's are the CPU core's, the host's step passing the status on.
TEST(DeviceMultigrid, ACoarsestLevelThatDoesNotConvergeIsTheCPUCoresStatus) {
    REQUIRE_DEVICE();
    int not_converged = 0;
    std::size_t seed = 900;
    for (const auto& [nx, ny] : shapes) {
        for (const std::int64_t coarsest : {4, 64}) {
            const layout<2> fields({nx, ny});
            system<2> s(fields);
            fill(s, ++seed, false);
            for (auto* a : {&s.centre, &s.high[0], &s.low[0], &s.high[1], &s.low[1]}) {
                for (double& x : *a) {
                    x *= 1e155;
                }
            }
            const keys k = level_keys(coarsest, 1);
            hierarchy<2> host(fields, k);
            const build_status h = host.build(s);
            not_converged += h == build_status::not_converged ? 1 : 0;
            auto dev = device_solver(fields, true, k);
            DEVICE_OK(dev->load(s));
            build_status built{};
            DEVICE_OK(dev->build(built));
            EXPECT_EQ(built, h) << nx << "x" << ny;
            std::vector<double> f = field(nx * ny, 60 + seed);
            for (std::size_t i = 0; i < f.size(); ++i) {
                f[i] = s.centre[i] > 0.0 ? f[i] : 0.0;
            }
            expect_solve(s, f, keys_of(preconditioner::multigrid, 1e-10, 0.0, 400), false, *dev, k,
                         "not converged");
        }
    }
    // The guard: the planted systems reach the status the host's step passes on.
    EXPECT_GT(not_converged, 0);
}

// At its cap (each count from one), at a floor met at equality, and with a zero
// right-hand side.
TEST(DevicePressureConjugateGradient, TheCapTheStopAtEqualityAndAZeroRightHandSide) {
    REQUIRE_DEVICE();
    const layout<2> fields({17, 9});
    system<2> s(fields);
    fill(s, 31, true);
    const std::vector<double> f = field(17 * 9, 61);
    const keys levels = level_keys();
    auto dev = device_solver(fields, true, levels);
    DEVICE_OK(dev->load(s));
    for (const auto method : {preconditioner::jacobi, preconditioner::multigrid}) {
        int equal = 0;
        for (std::int64_t cap = 1; cap <= 8; ++cap) {
            solve_result capped;
            expect_solve(s, f, keys_of(method, 0.0, 0.0, cap), false, *dev, levels, "cap",
                         &capped);
            EXPECT_TRUE(capped.reached_cap);
            EXPECT_EQ(capped.products, cap + 1);
            // The floor at the true residual the cap left: met at equality where
            // the recursion's residual meets it at the same iteration.
            solve_result at;
            expect_solve(s, f, keys_of(method, 0.0, capped.residual_norm, 400), false, *dev,
                         levels, "floor", &at);
            if (!at.reached_cap && at.iterations == cap &&
                at.residual_norm == capped.residual_norm) {
                ++equal;
            }
        }
        EXPECT_GT(equal, 0) << "no stop met at equality";
        solve_result zero;
        expect_solve(s, std::vector<double>(17 * 9, 0.0), keys_of(method, 1e-10, 0.0, 400), false,
                     *dev, levels, "zero", &zero);
        EXPECT_EQ(zero.iterations, 0);
        std::vector<double> x(17 * 9, nan_value);
        solve_result d;
        DEVICE_OK(dev->solve(std::vector<double>(17 * 9, 0.0), keys_of(method, 1e-10, 0.0, 400),
                             false, x, d));
        EXPECT_EQ(x, std::vector<double>(17 * 9, 0.0));
    }
}

// The preconditioner's one application, the closed domain's projection among
// them (`prepare` and `precondition`).
TEST(DevicePressureConjugateGradient, ThePreconditionerEqualsTheCPUCores) {
    REQUIRE_DEVICE();
    std::size_t seed = 900;
    for (const auto& [nx, ny] : shapes) {
        const layout<2> fields({nx, ny});
        system<2> s(fields);
        fill(s, ++seed, false);
        const std::vector<double> r = field(nx * ny, 20 + seed);
        const keys levels = level_keys();
        auto dev = device_solver(fields, true, levels);
        DEVICE_OK(dev->load(s));
        for (const auto method : {preconditioner::jacobi, preconditioner::multigrid}) {
            for (const bool project : {false, true}) {
                cfdcore::pressure::solver<2> host(fields, true, levels);
                std::vector<std::size_t> storage(nx * ny);
                solve_keys k = keys_of(method, 1e-8, 0.0, 10);
                solve_keys hk = k;
                if (project) {
                    hk.project = cfdcore::pressure::cells_with_equation(s.centre, storage);
                }
                ASSERT_EQ(host.prepare(s, hk), solve_status::ok);
                std::vector<double> hz(nx * ny), dz(nx * ny, nan_value);
                host.precondition(r, hz);
                solve_status prepared{};
                DEVICE_OK(dev->precondition(k, project, r, dz, prepared));
                EXPECT_EQ(prepared, solve_status::ok);
                expect_bits(dz, hz, "precondition");
            }
        }
    }
}

// ---------------------------------------------------------------------------
// The restart after a missed confirmation (prompt 103b, test B1)

// A stop is confirmed on the true residual; where the recursion's residual met
// the level and the true one did not, the direction restarts from the true
// residual and the confirmation counts as a product. Tolerances at the edge of
// double precision reach the branch (the CPU core's module takes them down to
// 1e-16); a solve that missed has products beyond its iterations and one.
struct endings {
    int stopped_after_a_miss = 0;
    int capped_after_a_miss = 0;

    void count(const solve_result& r) {
        if (r.status == solve_status::ok && r.products - r.iterations - 1 > 0) {
            ++(r.reached_cap ? capped_after_a_miss : stopped_after_a_miss);
        }
    }
};

TEST(DevicePressureConjugateGradient, TheRestartAfterAMissedConfirmationEqualsTheCPUCores) {
    REQUIRE_DEVICE();
    endings seen;
    std::size_t seed = 1200;
    for (const auto& [nx, ny] : shapes) {
        for (const bool open : {false, true}) {
            const layout<2> fields({nx, ny});
            system<2> s(fields);
            fill(s, ++seed, open);
            std::vector<double> f = field(nx * ny, 40 + seed);
            for (std::size_t i = 0; i < f.size(); ++i) {
                f[i] = s.centre[i] > 0.0 ? f[i] : 0.0;
            }
            const keys levels = level_keys(4, 1);
            auto dev = device_solver(fields, true, levels);
            DEVICE_OK(dev->load(s));
            for (const auto method : {preconditioner::jacobi, preconditioner::multigrid}) {
                for (const double rtol : {1e-14, 1e-15, 1e-16}) {
                    for (const std::int64_t cap : {400, 12}) {
                        solve_result h;
                        expect_solve(s, f, keys_of(method, rtol, 0.0, cap), !open, *dev, levels,
                                     "restart", &h);
                        seen.count(h);
                    }
                }
            }
        }
    }
    // The guard: the solves above reach the branch, ending at a stop and at the
    // cap, so that a restart or a count of the products that is wrong fails them.
    EXPECT_GT(seen.stopped_after_a_miss, 0);
    EXPECT_GT(seen.capped_after_a_miss, 0);
}

// The corrector in each form of its graph (one graph under jacobi, two with the
// host's eigensolver between them under the multigrid), on the planted rooms.
TEST(DevicePressureCorrection, TheRestartAfterAMissedConfirmationEqualsTheCPUCoresInBothForms) {
    REQUIRE_DEVICE();
    endings seen[2];
    for (auto& [name, r] : rooms()) {
        for (const auto method : {preconditioner::jacobi, preconditioner::multigrid}) {
            for (const double rtol : {1e-14, 1e-15, 1e-16}) {
                for (const std::int64_t cap : {400, 12}) {
                    r.method = method;
                    r.rtol = rtol;
                    r.floor = 0.0;
                    r.max_iter = cap;
                    const auto g = r.grid();
                    corrector<2> host(g, r.input());
                    std::vector<double> hu(r.u.size()), hv(r.v.size()), hn(r.p.size()),
                        hp(r.p.size());
                    const solve_result h =
                        host.correct({r.u, r.v}, {r.a_u, r.a_v}, r.p, {hu, hv}, hn, hp);
                    cfdcore::cuda::status st;
                    auto dev = device::corrector::create(g, r.input(), st);
                    ASSERT_TRUE(st.ok());
                    std::vector<double> du(r.u.size()), dv(r.v.size()), dn(r.p.size()),
                        dp(r.p.size());
                    const solve_result d =
                        dev->correct({r.u, r.v}, {r.a_u, r.a_v}, r.p, {du, dv}, dn, dp);
                    expect_same(d, h, name);
                    if (h.status == solve_status::ok) {
                        expect_bits(du, hu, name);
                        expect_bits(dv, hv, name);
                        expect_bits(dn, hn, name);
                        expect_bits(dp, hp, name);
                    }
                    seen[method == preconditioner::multigrid ? 1 : 0].count(h);
                }
            }
        }
    }
    for (const endings& form : seen) {
        EXPECT_GT(form.stopped_after_a_miss, 0);
        EXPECT_GT(form.capped_after_a_miss, 0);
    }
}

// ---------------------------------------------------------------------------
// The eigensolver's status, and a second graph that was not recorded
// (prompt 103b, review S2 and S4; the host's eigensolver's status is the CPU
// core's own, and its pseudo-inverse's parity tests are the CPU core's)

// Momentum diagonals of 1e-155: the coarsest matrix's entries overflow the
// rotations, and the correction ends as the CPU core's does, the host's step
// passing the eigensolver's status to the second graph.
TEST(DevicePressureCorrection, ACoarsestLevelThatDoesNotConvergeEndsAsTheCPUCoresDoes) {
    REQUIRE_DEVICE();
    int not_converged = 0;
    for (auto& [name, r] : rooms()) {
        for (double& a : r.a_u) {
            a *= 1e-155;
        }
        for (double& a : r.a_v) {
            a *= 1e-155;
        }
        r.method = preconditioner::multigrid;
        const auto g = r.grid();
        corrector<2> host(g, r.input());
        std::vector<double> hu(r.u.size()), hv(r.v.size()), hn(r.p.size()), hp(r.p.size());
        const solve_result h = host.correct({r.u, r.v}, {r.a_u, r.a_v}, r.p, {hu, hv}, hn, hp);
        not_converged += h.status == solve_status::not_converged ? 1 : 0;
        cfdcore::cuda::status st;
        auto dev = device::corrector::create(g, r.input(), st);
        ASSERT_TRUE(st.ok());
        std::vector<double> du(r.u.size()), dv(r.v.size()), dn(r.p.size()), dp(r.p.size());
        const solve_result d = dev->correct({r.u, r.v}, {r.a_u, r.a_v}, r.p, {du, dv}, dn, dp);
        ASSERT_TRUE(dev->last_status().ok()) << name;
        expect_same(d, h, name);
    }
    // The guard: the planted rooms reach the status the device is to share.
    EXPECT_GT(not_converged, 0);
}

// With the multigrid a correction makes two graphs. A second recording that fails
// leaves the first current and the second not; the next correction must record
// both, not replay a graph that was never made.
TEST(DevicePressureCorrection, ASecondGraphThatWasNotRecordedIsRecordedAgain) {
    REQUIRE_DEVICE();
    auto rs = rooms();
    room& r = rs[6].r;  // closed, large: many levels, the projection
    const auto g = r.grid();
    corrector<2> host(g, r.input());
    std::vector<double> hu(r.u.size()), hv(r.v.size()), hn(r.p.size()), hp(r.p.size());
    const solve_result h = host.correct({r.u, r.v}, {r.a_u, r.a_v}, r.p, {hu, hv}, hn, hp);
    cfdcore::cuda::status st;
    auto dev = device::corrector::create(g, r.input(), st);
    ASSERT_TRUE(st.ok());
    ASSERT_TRUE(dev->has_coarsest());
    std::vector<double> du(r.u.size()), dv(r.v.size()), dn(r.p.size()), dp(r.p.size());
    expect_same(dev->correct({r.u, r.v}, {r.a_u, r.a_v}, r.p, {du, dv}, dn, dp), h, "first");
    EXPECT_EQ(dev->recordings(), 1);
    dev->forget_second_recording();
    std::vector<double> eu(r.u.size()), ev(r.v.size()), en(r.p.size()), ep(r.p.size());
    const solve_result again = dev->correct({r.u, r.v}, {r.a_u, r.a_v}, r.p, {eu, ev}, en, ep);
    ASSERT_TRUE(dev->last_status().ok()) << dev->last_status().message;
    expect_same(again, h, "after");
    expect_bits(eu, hu, "after");
    expect_bits(ev, hv, "after");
    expect_bits(en, hn, "after");
    expect_bits(ep, hp, "after");
    EXPECT_EQ(dev->recordings(), 2);
    // And a graph that is current is not recorded again.
    dev->correct({r.u, r.v}, {r.a_u, r.a_v}, r.p, {eu, ev}, en, ep);
    EXPECT_EQ(dev->recordings(), 2);
}

// time_graph replays a whole correction: with the multigrid both graphs and the
// host's step between them (test 108 S5). Its outputs on the device, written
// over with NaN before it runs, are the correction's again, so that a
// time_graph that launched the first graph alone would leave them NaN.
TEST(DevicePressureCorrection, TimeGraphReplaysTheWholeCorrection) {
    REQUIRE_DEVICE();
    std::size_t with_coarsest = 0;
    for (auto& [name, r] : rooms()) {
        for (const auto method : {preconditioner::jacobi, preconditioner::multigrid}) {
            r.method = method;
            r.sweeps = 1;
            const auto g = r.grid();
            cfdcore::cuda::status st;
            auto dev = device::corrector::create(g, r.input(), st);
            ASSERT_TRUE(st.ok());
            with_coarsest += dev->has_coarsest();
            std::vector<double> du(r.u.size()), dv(r.v.size()), dn(r.p.size()), dp(r.p.size());
            (void)dev->correct({r.u, r.v}, {r.a_u, r.a_v}, r.p, {du, dv}, dn, dp);
            ASSERT_TRUE(dev->last_status().ok()) << dev->last_status().message;
            const auto res = dev->resident();
            auto io = cfdcore::cuda::device_resources::create(
                cfdcore::cuda::device_resources::carve_bytes(1), st);
            ASSERT_TRUE(st.ok()) << st.message;
            DEVICE_OK(io->upload(res.velocity[0], std::vector<double>(du.size(), nan_value)));
            DEVICE_OK(io->upload(res.velocity[1], std::vector<double>(dv.size(), nan_value)));
            DEVICE_OK(io->upload(res.p_next, std::vector<double>(dn.size(), nan_value)));
            double seconds = -1.0;
            DEVICE_OK(dev->time_graph(seconds));
            EXPECT_GT(seconds, 0.0) << name;
            std::vector<double> gu(du.size()), gv(dv.size()), gn(dn.size());
            DEVICE_OK(io->download(res.velocity[0], gu));
            DEVICE_OK(io->download(res.velocity[1], gv));
            DEVICE_OK(io->download(res.p_next, gn));
            expect_bits(gu, du, name);
            expect_bits(gv, dv, name);
            expect_bits(gn, dn, name);
        }
    }
    // The guard: the rooms reach the form with two graphs.
    EXPECT_GT(with_coarsest, 0u);
}

}  // namespace
