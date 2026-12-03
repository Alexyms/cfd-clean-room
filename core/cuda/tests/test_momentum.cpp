// The momentum predictor on the device (momentum.hpp; prompt 104, CTest label
// `cuda`): every output of `predict`, `equations` and `stencil_viscosity` bit
// for bit the CPU core's, on planted rooms: the scalar path, a viscosity
// field, a field with the wall stencil's viscosity and the wall's alone; walls
// at rest and a moving lid; zero-gradient edges; obstacles (one cell, a block,
// one on a domain edge, two a cell apart); vent faces the sweeps keep; one
// sweep and several; grids from 2x2 up, widths uniform and stretched. Prompt
// 92's captured calls are compared in the parity module
// (tests/test_core_cuda_momentum.py) and the probe.
//
// "Equal" is the 64 bits equal, or both values NaNs (ADR-018 C, the rule of
// round 1 of prompt 103): a SOLID cell's viscosity is planted as a NaN, which
// no unknown reads.

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "cfdcore/cuda/momentum.hpp"
#include "cfdcore/grid.hpp"
#include "cfdcore/momentum.hpp"
#include "device_tests.hpp"

namespace {

namespace device = cfdcore::cuda::momentum;
using cfdcore::cuda::status;
using cfdcore::momentum::per_pair;
using cfdcore::momentum::predictor;
using cfdcore::momentum::predictor_input;
using cuda_tests::bits;

constexpr std::int32_t fluid_type = 0;
constexpr std::int32_t solid_type = 1;

double hashed(std::size_t i, std::uint64_t stream) {
    std::uint64_t z = 0x9e3779b97f4a7c15ULL * (i + 1) + 0x632be59bd9b4e019ULL * stream;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z ^= z >> 31;
    return static_cast<double>(z >> 11) * 0x1.0p-53;
}

// The obstacles a room holds.
enum class obstacles { none, cell, block, on_edge, two_apart };

// What a planted room is: its size, its widths, its edges and its obstacles.
struct plan {
    std::size_t nx = 6;
    std::size_t ny = 5;
    bool stretched = false;
    double lid = 0.0;            // the top edge's tangential speed, m/s
    bool zero_gradient = false;  // the right edge and part of the top a pressure outlet
    obstacles solid = obstacles::none;
    bool held = false;  // vent faces the sweeps keep
    std::int64_t sweeps = 3;
    double alpha = 0.5;
};

// One edge's condition, its arrays held (a span of bool needs bool storage).
struct edge {
    std::unique_ptr<bool[]> known;
    std::vector<double> value;
    std::size_t n = 0;
    double distance = 0.0;
    edge(std::size_t count, double wall_distance)
        : known(new bool[count]), value(count, 0.0), n(count), distance(wall_distance) {
        for (std::size_t i = 0; i < n; ++i) {
            known[i] = true;
        }
    }
    cfdcore::momentum::edge_condition condition() const {
        return {std::span<const bool>(known.get(), n), value, distance};
    }
};

// A planted room, the CPU core's predictor and the device's, and a call's
// arguments.
struct room {
    plan at;
    std::vector<double> x, xc, y, yc, dx, dy, dx_face, dy_face;
    std::vector<std::int32_t> types;
    std::unique_ptr<edge> bottom, top, left, right;
    std::unique_ptr<bool[]> held_u, held_v;
    std::unique_ptr<cfdcore::grid::grid<2>> mesh;
    predictor_input<2> input;
    std::unique_ptr<predictor<2>> cpu;
    std::unique_ptr<device::predictor> gpu;
    std::vector<double> u, v, p, mu_eff, wall_u, wall_v;

    explicit room(plan p_) : at(p_) {
        const std::size_t nx = at.nx;
        const std::size_t ny = at.ny;
        const auto axis = [&](std::size_t n, double length, std::vector<double>& faces,
                              std::vector<double>& centres, std::vector<double>& widths,
                              std::vector<double>& face_widths, std::uint64_t stream) {
            faces.assign(n + 1, 0.0);
            for (std::size_t i = 0; i < n; ++i) {
                const double w = at.stretched ? 0.6 + 0.8 * hashed(i, stream) : 1.0;
                faces[i + 1] = faces[i] + w * length / static_cast<double>(n);
            }
            centres.assign(n, 0.0);
            widths.assign(n, 0.0);
            for (std::size_t i = 0; i < n; ++i) {
                centres[i] = 0.5 * (faces[i] + faces[i + 1]);
                widths[i] = faces[i + 1] - faces[i];
            }
            face_widths.assign(n + 1, 0.0);
            face_widths[0] = centres[0] - faces[0];
            for (std::size_t i = 1; i < n; ++i) {
                face_widths[i] = centres[i] - centres[i - 1];
            }
            face_widths[n] = faces[n] - centres[n - 1];
        };
        axis(nx, 8.0, x, xc, dx, dx_face, 11);
        axis(ny, 3.0, y, yc, dy, dy_face, 12);
        types.assign(nx * ny, fluid_type);
        const auto solid = [&](std::size_t i, std::size_t j) { types[j * nx + i] = solid_type; };
        switch (at.solid) {
            case obstacles::none:
                break;
            case obstacles::cell:
                solid(nx / 2, ny / 2);
                break;
            case obstacles::block:
                for (std::size_t j = ny / 3; j < ny / 3 + 3; ++j) {
                    for (std::size_t i = nx / 3; i < nx / 3 + 4; ++i) {
                        solid(i, j);
                    }
                }
                break;
            case obstacles::on_edge:
                solid(nx / 2, 0);
                solid(nx / 2 + 1, 0);
                solid(0, ny / 2);
                break;
            case obstacles::two_apart:
                solid(nx / 2, ny / 2);
                solid(nx / 2 + 2, ny / 2);
                solid(nx / 2 + 1, ny / 2 + 2);
                break;
        }
        bottom = std::make_unique<edge>(nx + 1, dy[0] / 2);
        top = std::make_unique<edge>(nx + 1, dy[ny - 1] / 2);
        left = std::make_unique<edge>(ny + 1, dx[0] / 2);
        right = std::make_unique<edge>(ny + 1, dx[nx - 1] / 2);
        for (std::size_t i = 0; i <= nx; ++i) {
            top->value[i] = at.lid;
        }
        if (at.zero_gradient) {
            for (std::size_t j = 0; j <= ny; ++j) {
                right->known[j] = j % 3 != 0;
            }
            for (std::size_t i = nx / 2; i <= nx; ++i) {
                top->known[i] = false;
                top->value[i] = 0.0;
            }
            left->value[ny / 2] = 0.3;
        }
        held_u.reset(new bool[ny * (nx + 1)]());
        held_v.reset(new bool[(ny + 1) * nx]());
        if (at.held) {
            for (std::size_t k = 0; k < ny * (nx + 1); k += 7) {
                held_u[k] = true;
            }
            for (std::size_t k = 3; k < (ny + 1) * nx; k += 5) {
                held_v[k] = true;
            }
        }
        const cfdcore::grid::grid_input<2> g{
            .faces = {x, y}, .centres = {xc, yc}, .cell_type = types, .solid = solid_type};
        mesh = std::make_unique<cfdcore::grid::grid<2>>(g);
        input.cell_widths = {dx, dy};
        input.face_widths = {dx_face, dy_face};
        input.low[0][0] = bottom->condition();
        input.low[1][0] = left->condition();
        input.high[0][0] = top->condition();
        input.high[1][0] = right->condition();
        if (at.held) {
            input.held = {std::span<const bool>(held_u.get(), ny * (nx + 1)),
                          std::span<const bool>(held_v.get(), (ny + 1) * nx)};
        }
        input.rho = 1.2;
        input.mu = 1.8e-5;
        input.alpha = at.alpha;
        input.sweeps = at.sweeps;
        cpu = std::make_unique<predictor<2>>(*mesh, input);
        status s;
        gpu = device::predictor::create(*mesh, input, s);
        EXPECT_TRUE(s.ok()) << s.message;

        // Velocities of both signs, the edges' faces among them; the pressure;
        // a viscosity field, NaN in the SOLID cells, which no unknown reads; a
        // wall viscosity at every corner.
        u.resize(ny * (nx + 1));
        v.resize((ny + 1) * nx);
        for (std::size_t k = 0; k < u.size(); ++k) {
            u[k] = hashed(k, 1) - 0.4;
        }
        for (std::size_t k = 0; k < v.size(); ++k) {
            v[k] = hashed(k, 2) - 0.6;
        }
        p.resize(nx * ny);
        mu_eff.resize(nx * ny);
        for (std::size_t k = 0; k < p.size(); ++k) {
            p[k] = 3.0 * hashed(k, 3);
            mu_eff[k] = types[k] == solid_type ? std::nan("") : 1.8e-5 + 1e-3 * hashed(k, 4);
        }
        wall_u.resize((nx + 1) * (ny + 1));
        wall_v.resize(wall_u.size());
        for (std::size_t k = 0; k < wall_u.size(); ++k) {
            wall_u[k] = 1.8e-5 + 2e-3 * hashed(k, 5);
            wall_v[k] = 1.8e-5 + 2e-3 * hashed(k, 6);
        }
    }

    std::span<const double> field(device::viscosities kind) const {
        return kind.field ? std::span<const double>(mu_eff) : std::span<const double>();
    }
    per_pair<std::span<const double>, 2> walls(device::viscosities kind) const {
        if (!kind.wall) {
            return {};
        }
        return {{{std::span<const double>(wall_u)}, {std::span<const double>(wall_v)}}};
    }
};

// How many entries differ, the NaN rule applied, and the first one.
struct difference {
    std::size_t count = 0;
    std::string first;
};

difference differing(std::span<const double> want, std::span<const double> got,
                     const std::vector<bool>* where = nullptr) {
    difference d;
    for (std::size_t i = 0; i < want.size(); ++i) {
        if (where != nullptr && !(*where)[i]) {
            continue;
        }
        if (std::isnan(want[i]) && std::isnan(got[i])) {
            continue;
        }
        if (bits(want[i]) != bits(got[i])) {
            if (d.count == 0) {
                std::ostringstream text;
                text << std::hexfloat << "at " << i << ": CPU core " << want[i] << ", device "
                     << got[i];
                d.first = text.str();
            }
            ++d.count;
        }
    }
    return d;
}

#define EXPECT_SAME(what, want, got, ...)                                              \
    do {                                                                               \
        const difference d = differing(want, got __VA_OPT__(, ) __VA_ARGS__);          \
        EXPECT_EQ(d.count, 0u) << what << ": " << d.count << " differ, first " << d.first; \
    } while (false)

const device::viscosities kinds[] = {{false, false}, {true, false}, {true, true}, {false, true}};

std::string name_of(device::viscosities kind) {
    return std::string(kind.field ? "field" : "air") + (kind.wall ? "+wall" : "");
}

// predict on both sides, every output compared.
void expect_predict_equal(room& r, device::viscosities kind) {
    std::array<std::vector<double>, 2> star_cpu, star_gpu, diag_cpu, diag_gpu;
    for (int c = 0; c < 2; ++c) {
        const std::size_t n = c == 0 ? r.u.size() : r.v.size();
        star_cpu[c].assign(n, -1.0);
        diag_cpu[c].assign(n, -1.0);
        star_gpu[c].assign(n, -2.0);
        diag_gpu[c].assign(n, -2.0);
    }
    r.cpu->predict({r.u, r.v}, r.p, r.field(kind), r.walls(kind), {star_cpu[0], star_cpu[1]},
                   {diag_cpu[0], diag_cpu[1]});
    const status s = r.gpu->predict({r.u, r.v}, r.p, r.field(kind), r.walls(kind),
                                    {star_gpu[0], star_gpu[1]}, {diag_gpu[0], diag_gpu[1]});
    ASSERT_TRUE(s.ok()) << s.message;
    const std::string kind_name = name_of(kind);
    EXPECT_SAME(kind_name + " u*", star_cpu[0], star_gpu[0]);
    EXPECT_SAME(kind_name + " v*", star_cpu[1], star_gpu[1]);
    EXPECT_SAME(kind_name + " a_P of u", diag_cpu[0], diag_gpu[0]);
    EXPECT_SAME(kind_name + " a_P of v", diag_cpu[1], diag_gpu[1]);
}

// equations on both sides: the diagonal and the four neighbour coefficients
// everywhere, the source at the unknowns.
void expect_equations_equal(room& r, device::viscosities kind) {
    for (int c = 0; c < 2; ++c) {
        const std::size_t n = c == 0 ? r.u.size() : r.v.size();
        std::vector<double> diag_cpu(n), diag_gpu(n), source(n);
        std::array<std::vector<double>, 4> neighbours;
        for (auto& a : neighbours) {
            a.assign(n, 0.0);
        }
        r.cpu->equations(c, {r.u, r.v}, r.p, r.field(kind), r.walls(kind), diag_cpu);
        const status s = r.gpu->equations(c, {r.u, r.v}, r.p, r.field(kind), r.walls(kind),
                                          diag_gpu,
                                          {neighbours[0], neighbours[1], neighbours[2],
                                           neighbours[3]},
                                          source);
        ASSERT_TRUE(s.ok()) << s.message;
        const std::string what = name_of(kind) + " component " + std::to_string(c);
        EXPECT_SAME(what + " a_P", diag_cpu, diag_gpu);
        for (int which = 0; which < 4; ++which) {
            EXPECT_SAME(what + " neighbour " + std::to_string(which),
                        r.cpu->neighbour(which).first(n), neighbours[which]);
        }
        std::vector<bool> unknown(n);
        for (std::size_t f = 0; f < n; ++f) {
            unknown[f] = r.cpu->setup(c).unknown[f] != 0;
        }
        EXPECT_SAME(what + " source", r.cpu->source().first(n), source, &unknown);
    }
}

void expect_stencil_equal(room& r) {
    const std::size_t n = r.wall_u.size();
    std::vector<double> cpu_u(n), cpu_v(n), gpu_u(n), gpu_v(n);
    r.cpu->stencil_viscosity(r.mu_eff, {{{std::span<double>(cpu_u)}, {std::span<double>(cpu_v)}}});
    const status s = r.gpu->stencil_viscosity(
        r.mu_eff, {{{std::span<double>(gpu_u)}, {std::span<double>(gpu_v)}}});
    ASSERT_TRUE(s.ok()) << s.message;
    EXPECT_SAME("stencil of u", cpu_u, gpu_u);
    EXPECT_SAME("stencil of v", cpu_v, gpu_v);
}

void expect_all_equal(const plan& at) {
    room r(at);
    ASSERT_NE(r.gpu, nullptr);
    for (const auto kind : kinds) {
        expect_predict_equal(r, kind);
        expect_equations_equal(r, kind);
    }
    expect_stencil_equal(r);
}

class DeviceMomentum : public ::testing::Test {
protected:
    void SetUp() override { REQUIRE_DEVICE(); }
};

TEST_F(DeviceMomentum, ABoxWithWallsAtRestIsTheCpuCoresBitForBit) {
    expect_all_equal({.nx = 6, .ny = 5});
}

TEST_F(DeviceMomentum, AStretchedRoomWithAMovingLidIsTheCpuCoresBitForBit) {
    expect_all_equal({.nx = 13, .ny = 9, .stretched = true, .lid = 1.25, .sweeps = 4});
}

TEST_F(DeviceMomentum, ZeroGradientEdgesAreTheCpuCoresBitForBit) {
    expect_all_equal({.nx = 11, .ny = 8, .stretched = true, .lid = -0.5, .zero_gradient = true});
}

TEST_F(DeviceMomentum, ObstaclesAreTheCpuCoresBitForBit) {
    for (const auto solid :
         {obstacles::cell, obstacles::block, obstacles::on_edge, obstacles::two_apart}) {
        SCOPED_TRACE(static_cast<int>(solid));
        expect_all_equal({.nx = 14, .ny = 11, .stretched = true, .lid = 0.7, .solid = solid});
    }
}

TEST_F(DeviceMomentum, VentFacesTheSweepsKeepAreTheCpuCoresBitForBit) {
    expect_all_equal({.nx = 12, .ny = 10, .stretched = true, .zero_gradient = true,
                      .solid = obstacles::block, .held = true, .sweeps = 5});
}

TEST_F(DeviceMomentum, OneSweepAndManyAreTheCpuCoresBitForBit) {
    for (const std::int64_t sweeps : {1, 2, 3, 10, 11}) {
        SCOPED_TRACE(sweeps);
        expect_all_equal({.nx = 9, .ny = 7, .stretched = true, .lid = 1.0,
                          .solid = obstacles::two_apart, .held = true, .sweeps = sweeps,
                          .alpha = 0.7});
    }
}

TEST_F(DeviceMomentum, SmallGridsAreTheCpuCoresBitForBit) {
    for (const auto& [nx, ny] : {std::pair<std::size_t, std::size_t>{2, 2},
                                {3, 2},
                                {2, 3},
                                {3, 3},
                                {4, 3},
                                {5, 4}}) {
        SCOPED_TRACE(std::to_string(nx) + "x" + std::to_string(ny));
        expect_all_equal({.nx = nx, .ny = ny, .stretched = true, .lid = 0.4, .sweeps = 2,
                          .alpha = 1.0});
    }
}

TEST_F(DeviceMomentum, ALargerRoomIsTheCpuCoresBitForBit) {
    expect_all_equal({.nx = 80, .ny = 30, .stretched = true, .lid = 0.3, .zero_gradient = true,
                      .solid = obstacles::block, .held = true, .sweeps = 10});
}

// The resident call: arguments uploaded, a launch and a download give the CPU
// core's values on new arguments, and each kind's graph is recorded once,
// since the resident arrays do not move.
TEST_F(DeviceMomentum, TheResidentCallIsTheCpuCoresAndEachGraphIsRecordedOnce) {
    room r({.nx = 10, .ny = 8, .stretched = true, .lid = 1.0, .solid = obstacles::cell,
            .sweeps = 3});
    const device::viscosities kind{true, true};
    for (int repeat = 0; repeat < 3; ++repeat) {
        for (std::size_t k = 0; k < r.u.size(); ++k) {
            r.u[k] = hashed(k, 20 + repeat) - 0.5;
        }
        std::vector<double> cpu_u(r.u.size()), cpu_v(r.v.size()), cpu_au(r.u.size()),
            cpu_av(r.v.size());
        r.cpu->predict({r.u, r.v}, r.p, r.field(kind), r.walls(kind), {cpu_u, cpu_v},
                       {cpu_au, cpu_av});
        ASSERT_TRUE(r.gpu->upload({r.u, r.v}, r.p, r.field(kind), r.walls(kind)).ok());
        ASSERT_TRUE(r.gpu->launch(kind).ok());
        ASSERT_TRUE(r.gpu->synchronize().ok());
        std::vector<double> gpu_u(r.u.size()), gpu_v(r.v.size()), gpu_au(r.u.size()),
            gpu_av(r.v.size());
        ASSERT_TRUE(r.gpu->download({gpu_u, gpu_v}, {gpu_au, gpu_av}).ok());
        EXPECT_SAME("u*", cpu_u, gpu_u);
        EXPECT_SAME("v*", cpu_v, gpu_v);
        EXPECT_SAME("a_P of u", cpu_au, gpu_au);
        EXPECT_SAME("a_P of v", cpu_av, gpu_av);
    }
    EXPECT_EQ(r.gpu->recordings(kind), 1);
    EXPECT_EQ(r.gpu->recordings({false, false}), 0);
    // Two components, three passes and three sweeps each.
    EXPECT_EQ(r.gpu->nodes(kind), 12);
    double seconds = 0.0;
    ASSERT_TRUE(r.gpu->time_resident(kind, seconds).ok());
    EXPECT_GT(seconds, 0.0);
}

TEST_F(DeviceMomentum, EveryCallRefusesWhatTheCpuCoreRefuses) {
    room r({.nx = 5, .ny = 4});
    std::vector<double> short_u(r.u.size() - 1);
    std::vector<double> star_u(r.u.size()), star_v(r.v.size()), a_u(r.u.size()), a_v(r.v.size());
    EXPECT_THROW(r.gpu->predict({short_u, r.v}, r.p, {}, {}, {star_u, star_v}, {a_u, a_v}),
                 std::invalid_argument);
    std::vector<double> short_p(r.p.size() + 1);
    EXPECT_THROW(r.gpu->predict({r.u, r.v}, short_p, {}, {}, {star_u, star_v}, {a_u, a_v}),
                 std::invalid_argument);
    EXPECT_THROW(r.gpu->predict({r.u, r.v}, r.p, short_p, {}, {star_u, star_v}, {a_u, a_v}),
                 std::invalid_argument);
    std::vector<double> short_star(r.u.size() + 2);
    EXPECT_THROW(r.gpu->predict({r.u, r.v}, r.p, {}, {}, {short_star, star_v}, {a_u, a_v}),
                 std::invalid_argument);
    // A wall viscosity for one pair alone.
    const per_pair<std::span<const double>, 2> one{
        {{std::span<const double>(r.wall_u)}, {std::span<const double>()}}};
    EXPECT_THROW(r.gpu->predict({r.u, r.v}, r.p, {}, one, {star_u, star_v}, {a_u, a_v}),
                 std::invalid_argument);
    std::array<std::vector<double>, 4> nb;
    for (auto& a : nb) {
        a.assign(r.u.size(), 0.0);
    }
    std::vector<double> source(r.u.size());
    EXPECT_THROW(r.gpu->equations(2, {r.u, r.v}, r.p, {}, {}, a_u, {nb[0], nb[1], nb[2], nb[3]},
                                  source),
                 std::invalid_argument);
    // The CPU core's check of the input is the device's.
    predictor_input<2> bad = r.input;
    bad.sweeps = 0;
    status s;
    EXPECT_THROW(device::predictor::create(*r.mesh, bad, s), std::invalid_argument);
    bad = r.input;
    bad.alpha = 1.5;
    EXPECT_THROW(device::predictor::create(*r.mesh, bad, s), std::invalid_argument);
}

}  // namespace
