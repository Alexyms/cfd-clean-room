// The steady solve's outer iteration on the device (flow.hpp; prompt 105, CTest
// label `cuda`) against the CPU core's `flow::solver<2>` on a lid-driven box:
// laminar and under a fixed eddy viscosity, by the velocity step and by the error
// estimate, the multigrid (an outer iteration in two launches, the CPU core's
// eigensolver forming the coarsest pseudo-inverse between them) and the Jacobi
// preconditioner (a chunk in one graph), chunks of one and of many iterations,
// a capped correction, a restored window and a solve begun again; every record,
// the chunk's result and the fields bit for bit. The coupled solve, the planted
// failures and the scenario rooms are the parity module's
// (tests/test_core_cuda_flow.py).

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "cfdcore/cuda/flow.hpp"
#include "cfdcore/cuda/momentum.hpp"
#include "cfdcore/cuda/pressure.hpp"
#include "cfdcore/flow.hpp"
#include "device_tests.hpp"

namespace {

using cfdcore::cuda::status;
namespace host = cfdcore::flow;
namespace device = cfdcore::cuda::flow;

struct flags {
    explicit flags(std::size_t n, bool value = false) : size(n), data(new bool[n]) {
        std::fill(data.get(), data.get() + n, value);
    }
    std::span<const bool> span() const { return {data.get(), size}; }
    std::size_t size;
    std::unique_ptr<bool[]> data;
};

struct edge {
    edge(std::size_t n, double speed, double distance)
        : known(n, true), value(n, speed), wall_distance(distance) {}
    cfdcore::momentum::edge_condition condition() const {
        return {known.span(), value, wall_distance};
    }
    flags known;
    std::vector<double> value;
    double wall_distance;
};

// A box of 9 by 7 cells, closed, its top wall moving; stretched widths.
struct box {
    static constexpr std::size_t nx = 9;
    static constexpr std::size_t ny = 7;

    explicit box(bool multigrid, std::int64_t pressure_cap = 400)
        : types(nx * ny, 0), bottom(nx + 1, 0.0, 0.5), top(nx + 1, 1.0, 0.5),
          left(ny + 1, 0.0, 0.5), right(ny + 1, 0.0, 0.5), closed_x(ny), closed_y(nx) {
        const auto axis = [](std::size_t n, double first, double ratio, std::vector<double>& faces,
                             std::vector<double>& centres, std::vector<double>& widths,
                             std::vector<double>& between) {
            double x = first;
            faces.assign(1, 0.0);
            for (std::size_t i = 0; i < n; ++i) {
                widths.push_back(x);
                centres.push_back(faces.back() + 0.5 * x);
                faces.push_back(faces.back() + x);
                x *= ratio;
            }
            between.push_back(centres.front() - faces.front());
            for (std::size_t i = 1; i < n; ++i) {
                between.push_back(centres[i] - centres[i - 1]);
            }
            between.push_back(faces.back() - centres.back());
        };
        axis(nx, 0.1, 1.08, faces_x, centres_x, widths_x, between_x);
        axis(ny, 0.12, 0.93, faces_y, centres_y, widths_y, between_y);
        g = std::make_unique<cfdcore::grid::grid<2>>(
            cfdcore::grid::grid_input<2>{.faces = {faces_x, faces_y},
                                         .centres = {centres_x, centres_y},
                                         .cell_type = types,
                                         .solid = 1});
        cfdcore::momentum::predictor_input<2> p{};
        p.cell_widths = {widths_x, widths_y};
        p.face_widths = {between_x, between_y};
        p.low[0][0] = bottom.condition();
        p.high[0][0] = top.condition();
        p.low[1][0] = left.condition();
        p.high[1][0] = right.condition();
        p.rho = 1.0;
        p.mu = 0.01;
        p.alpha = 0.6;
        p.sweeps = 2;
        predictor_input = p;
        cfdcore::pressure::corrector_input<2> c{};
        c.cell_widths = {widths_x, widths_y};
        c.outlet_low = {closed_x.span(), closed_y.span()};
        c.outlet_high = {closed_x.span(), closed_y.span()};
        c.fluid = 0;
        c.rho = 1.0;
        c.alpha = 0.4;
        c.rtol = 1e-10;
        c.floor = 0.0;
        c.max_iter = pressure_cap;
        c.method = multigrid ? cfdcore::pressure::preconditioner::multigrid
                             : cfdcore::pressure::preconditioner::jacobi;
        c.levels = {.coarsest_cells = 8,
                    .sweeps = 1,
                    .weight = 2.0 / 3.0,
                    .dominance_tolerance = 1e-12,
                    .rcond = 1e-15};
        corrector_input = c;
        cpu_predictor = std::make_unique<cfdcore::momentum::predictor<2>>(*g, p);
        cpu_corrector = std::make_unique<cfdcore::pressure::corrector<2>>(*g, c);
        outlets = std::make_unique<cfdcore::walls::outlets<2>>(
            *g, std::array<std::span<const bool>, 2>{closed_x.span(), closed_y.span()},
            std::array<std::span<const bool>, 2>{closed_x.span(), closed_y.span()});
    }

    host::flow_input<2> input(host::stop_rule rule) const {
        host::flow_input<2> in{};
        in.mu = 0.01;
        in.rho = 1.0;
        in.nu = 0.01;
        in.alpha_turbulence = 1.0;
        in.residual_scale = 1.0;
        in.rule = rule;
        in.convergence_tol = 1e-7;
        in.keys = {.velocity_scale = 1.0,
                   .flux_scale = 1.0,
                   .iteration_error_tol = 1e-5,
                   .mass_imbalance_tol = 1e-8,
                   .viscosity_condition = false,
                   .window = 12,
                   .version_without_e = 3,
                   .version_with_e = 5,
                   // More than one, so that the hold's count is carried across the
                   // chunks and the graph launches as the CPU core carries it.
                   .hold = 4};
        return in;
    }

    std::vector<double> faces_x, centres_x, widths_x, between_x;
    std::vector<double> faces_y, centres_y, widths_y, between_y;
    std::vector<std::int32_t> types;
    std::unique_ptr<cfdcore::grid::grid<2>> g;
    edge bottom, top, left, right;
    flags closed_x, closed_y;
    cfdcore::momentum::predictor_input<2> predictor_input{};
    cfdcore::pressure::corrector_input<2> corrector_input{};
    std::unique_ptr<cfdcore::momentum::predictor<2>> cpu_predictor;
    std::unique_ptr<cfdcore::pressure::corrector<2>> cpu_corrector;
    std::unique_ptr<cfdcore::walls::outlets<2>> outlets;
};

std::uint64_t bits(double x) { return cuda_tests::bits(x); }

bool same(double a, double b) { return (std::isnan(a) && std::isnan(b)) || bits(a) == bits(b); }

void expect_records(const std::vector<host::iteration_record>& a,
                    const std::vector<host::iteration_record>& b, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) {
        EXPECT_TRUE(same(a[i].residual, b[i].residual)) << i;
        EXPECT_TRUE(same(a[i].step, b[i].step)) << i;
        EXPECT_TRUE(same(a[i].viscosity_step, b[i].viscosity_step)) << i;
        EXPECT_TRUE(same(a[i].rule.estimate, b[i].rule.estimate)) << i;
        EXPECT_TRUE(same(a[i].rule.viscosity_estimate, b[i].rule.viscosity_estimate)) << i;
        EXPECT_TRUE(same(a[i].rule.nu_scale, b[i].rule.nu_scale)) << i;
        EXPECT_EQ(a[i].pressure_iterations, b[i].pressure_iterations) << i;
        EXPECT_EQ(a[i].pressure_products, b[i].pressure_products) << i;
        EXPECT_EQ(a[i].reached_cap, b[i].reached_cap) << i;
    }
}

// The same solve by the CPU core and by the device, in chunks of `chunk`, to the
// stop or `total` iterations; every record, result and field compared.
struct pair_of_solves {
    pair_of_solves(box& b, host::flow_input<2> in) {
        status s;
        predictor = cfdcore::cuda::momentum::predictor::create(*b.g, b.predictor_input, s);
        EXPECT_TRUE(s.ok()) << s.message;
        corrector = cfdcore::cuda::pressure::corrector::create(*b.g, b.corrector_input, s);
        EXPECT_TRUE(s.ok()) << s.message;
        cpu = std::make_unique<host::solver<2>>(
            *b.g,
            host::modules<2>{.predictor = b.cpu_predictor.get(),
                             .corrector = b.cpu_corrector.get(),
                             .outlets = b.outlets.get()},
            in);
        dev = device::solver::create(
            *b.g, {.predictor = predictor.get(), .corrector = corrector.get(), .outlets = b.outlets.get()},
            in, s);
        EXPECT_TRUE(s.ok()) << s.message;
        const std::size_t f0 = box::ny * (box::nx + 1);
        const std::size_t f1 = (box::ny + 1) * box::nx;
        u.assign(f0, 0.0);
        v.assign(f1, 0.0);
        p.assign(box::nx * box::ny, 0.0);
    }

    void start() {
        cpu->start({u, v}, p, {}, {}, {});
        ASSERT_TRUE(dev->start({u, v}, p, {}, {}, {}).ok());
    }

    // Returns the iterations run.
    std::int64_t run(std::int64_t total, std::int64_t chunk) {
        std::int64_t done = 0;
        while (done < total) {
            const auto n = static_cast<std::size_t>(std::min(chunk, total - done));
            std::vector<host::iteration_record> a(n), b(n);
            const host::chunk_result ra = cpu->run(done, a);
            host::chunk_result rb;
            EXPECT_TRUE(dev->run(done, b, rb).ok());
            EXPECT_EQ(ra.outer, rb.outer);
            EXPECT_EQ(ra.stopped, rb.stopped);
            EXPECT_EQ(ra.failure.kind, rb.failure.kind);
            expect_records(a, b, static_cast<std::size_t>(std::min(ra.outer, rb.outer)));
            done += ra.outer;
            if (ra.stopped || ra.failure.kind != host::failure::none ||
                ra.outer < static_cast<std::int64_t>(n)) {
                stopped = ra.stopped;
                break;
            }
        }
        expect_fields();
        return done;
    }

    void expect_fields() {
        std::vector<double> du(u.size()), dv(v.size()), dp(p.size());
        ASSERT_TRUE(dev->fields({du, dv}, dp, {}, {}, {}).ok());
        EXPECT_EQ(cuda_tests::bits_differing({cpu->velocity(0).begin(), cpu->velocity(0).end()}, du),
                  0u);
        EXPECT_EQ(cuda_tests::bits_differing({cpu->velocity(1).begin(), cpu->velocity(1).end()}, dv),
                  0u);
        EXPECT_EQ(cuda_tests::bits_differing({cpu->pressure().begin(), cpu->pressure().end()}, dp),
                  0u);
    }

    std::unique_ptr<cfdcore::cuda::momentum::predictor> predictor;
    std::unique_ptr<cfdcore::cuda::pressure::corrector> corrector;
    std::unique_ptr<host::solver<2>> cpu;
    std::unique_ptr<device::solver> dev;
    std::vector<double> u, v, p;
    bool stopped = false;
};

class DeviceFlow : public ::testing::TestWithParam<std::tuple<bool, bool>> {
protected:
    void SetUp() override { REQUIRE_DEVICE(); }
};

TEST_P(DeviceFlow, ASolveEqualsTheCpuCoresChunkByChunk) {
    const auto [multigrid, estimate] = GetParam();
    box b(multigrid);
    pair_of_solves s(b, b.input(estimate ? host::stop_rule::error_estimate
                                         : host::stop_rule::velocity_step));
    // The multigrid's corrector has a coarsest level: its outer iterations are
    // two launches with the host's eigensolver between them.
    EXPECT_EQ(s.corrector->has_coarsest(), multigrid);
    s.start();
    s.run(7, 1);
    s.run(800, 97);
    EXPECT_TRUE(s.stopped);
    // Begun again from rest: the rule fresh, the same bits.
    s.start();
    s.run(300, 300);
}

// (multigrid, error estimate).
INSTANTIATE_TEST_SUITE_P(PreconditionerRule, DeviceFlow,
                         ::testing::Values(std::tuple{true, false}, std::tuple{true, true},
                                           std::tuple{false, false}, std::tuple{false, true}));

TEST(DeviceFlowSolve, UnderAFixedViscosityEqualsTheCpuCores) {
    REQUIRE_DEVICE();
    box b(true);
    host::flow_input<2> in = b.input(host::stop_rule::error_estimate);
    std::vector<double> mu_eff(box::nx * box::ny);
    for (std::size_t i = 0; i < mu_eff.size(); ++i) {
        mu_eff[i] = 0.01 * (1.0 + 0.3 * std::sin(0.7 * static_cast<double>(i)));
    }
    in.mode = host::viscosity_mode::fixed;
    in.mu_eff = mu_eff;
    pair_of_solves s(b, in);
    s.start();
    s.run(600, 64);
}

TEST(DeviceFlowSolve, ACappedCorrectionDoesNotStopTheVelocityStep) {
    REQUIRE_DEVICE();
    box b(false, 2);
    host::flow_input<2> in = b.input(host::stop_rule::velocity_step);
    in.convergence_tol = 1e3;
    pair_of_solves s(b, in);
    s.start();
    EXPECT_EQ(s.run(20, 20), 20);
    EXPECT_FALSE(s.stopped);
}

// Rule version 6 (AUD-20): under the error estimate too, an iteration whose
// correction reached its cap does not count toward the hold, on the device as on
// the CPU core, however loose the tolerances.
TEST(DeviceFlowSolve, ACappedCorrectionDoesNotStopTheErrorEstimate) {
    REQUIRE_DEVICE();
    box b(false, 2);
    host::flow_input<2> in = b.input(host::stop_rule::error_estimate);
    in.keys.iteration_error_tol = 1e3;
    in.keys.mass_imbalance_tol = 1e3;
    in.keys.hold = 1;
    pair_of_solves s(b, in);
    s.start();
    EXPECT_EQ(s.run(40, 13), 40);
    EXPECT_FALSE(s.stopped);
    std::size_t held = 7;
    ASSERT_TRUE(s.dev->held(held).ok());
    EXPECT_EQ(held, 0u);
    EXPECT_EQ(s.cpu->rule()->held(), 0u);
}

TEST(DeviceFlowSolve, ARestoredWindowContinuesAsTheCpuCores) {
    REQUIRE_DEVICE();
    box b(true);
    pair_of_solves s(b, b.input(host::stop_rule::error_estimate));
    s.start();
    const std::vector<double> window{1e-3, 6e-4, 3e-4, 1.5e-4, 8e-5};
    // A count beyond the hold is refused before anything crosses.
    cfdcore::stopping::restore_status got{};
    ASSERT_TRUE(s.dev->restore(window, {}, 4, got).ok());
    EXPECT_EQ(got, cfdcore::stopping::restore_status::held_range);
    EXPECT_EQ(s.cpu->restore(window, {}, 4), cfdcore::stopping::restore_status::held_range);
    // A window and a count part of the way through the hold.
    EXPECT_EQ(s.cpu->restore(window, {}, 2), cfdcore::stopping::restore_status::ok);
    ASSERT_TRUE(s.dev->restore(window, {}, 2, got).ok());
    EXPECT_EQ(got, cfdcore::stopping::restore_status::ok);
    std::size_t held = 0;
    ASSERT_TRUE(s.dev->held(held).ok());
    EXPECT_EQ(held, 2u);
    s.run(800, 50);
    std::vector<double> steps, viscosity;
    ASSERT_TRUE(s.dev->window(steps, viscosity).ok());
    const auto cpu_steps = s.cpu->rule()->steps();
    ASSERT_EQ(steps.size(), cpu_steps.size());
    for (std::size_t i = 0; i < steps.size(); ++i) {
        EXPECT_EQ(bits(steps[i]), bits(cpu_steps[i])) << i;
    }
    ASSERT_TRUE(s.dev->held(held).ok());
    EXPECT_EQ(held, s.cpu->rule()->held());
    // A rule that has stepped refuses a window, as the CPU core's.
    ASSERT_TRUE(s.dev->restore(window, {}, 0, got).ok());
    EXPECT_EQ(got, cfdcore::stopping::restore_status::already_stepped);
}

TEST(DeviceFlowSolve, RefusesWhatTheCpuCoreRefuses) {
    REQUIRE_DEVICE();
    box b(true);
    status s;
    auto predictor = cfdcore::cuda::momentum::predictor::create(*b.g, b.predictor_input, s);
    auto corrector = cfdcore::cuda::pressure::corrector::create(*b.g, b.corrector_input, s);
    const device::modules m{.predictor = predictor.get(), .corrector = corrector.get(),
                            .outlets = b.outlets.get()};
    host::flow_input<2> in = b.input(host::stop_rule::velocity_step);
    EXPECT_TRUE(device::solver::check(*b.g, m, in).empty());
    in.residual_scale = -1.0;
    EXPECT_FALSE(device::solver::check(*b.g, m, in).empty());
    EXPECT_THROW((void)device::solver::create(*b.g, m, in, s), std::invalid_argument);
    in = b.input(host::stop_rule::error_estimate);
    in.keys.window = 5000;
    EXPECT_FALSE(device::solver::check(*b.g, m, in).empty());
    device::modules missing = m;
    missing.outlets = nullptr;
    EXPECT_FALSE(device::solver::check(*b.g, missing, b.input(host::stop_rule::velocity_step))
                     .empty());
}

}  // namespace
