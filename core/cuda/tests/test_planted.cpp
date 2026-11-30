// The planted solve (planted.hpp; prompt 100, CTest label `cuda`): the graph's
// solve with its stop read on the device, the host-driven solve and the CPU
// core's, at the same sweep count with the same bits; the stop at the first
// sweep and at the cap; a graph replayed and one recorded again.

#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

#include "cfdcore/cuda/planted.hpp"
#include "cfdcore/cuda/run.hpp"
#include "cfdcore/layout.hpp"
#include "device_tests.hpp"

namespace {

using cfdcore::cuda::device_run;
using cfdcore::cuda::device_span;
using cfdcore::cuda::status;
using cfdcore::cuda::planted::device_solve;
using cfdcore::cuda::planted::outcome;
using cfdcore::cuda::planted::system;
using cuda_tests::bits_differing;

// A run holding a solve, a start field and three output fields.
struct bench {
    cfdcore::layout::layout<2> fields;
    std::unique_ptr<device_run<2>> run;
    std::unique_ptr<device_solve> solve;
    device_span start, out, other, third;

    explicit bench(std::array<std::size_t, 2> cells) : fields(cells) {
        status s;
        run = device_run<2>::create(
            fields, device_solve::arena_bytes(fields) + 4 * device_run<2>::cell_field_bytes(fields),
            s);
        EXPECT_TRUE(s.ok()) << s.message;
        solve = std::make_unique<device_solve>(*run, s);
        EXPECT_TRUE(s.ok()) << s.message;
        start = run->cell_field();
        out = run->cell_field();
        other = run->cell_field();
        third = run->cell_field();
    }

    std::vector<double> read(device_span field) {
        std::vector<double> host(field.size);
        EXPECT_TRUE(run->download(field, host).ok());
        return host;
    }
};

// What one solve gave.
struct solved {
    outcome result;
    std::vector<double> field;
    std::vector<double> residual;
};

solved on_host(const cfdcore::layout::layout<2>& fields, const system& s) {
    const std::size_t n = fields.cell_count();
    solved out;
    out.field.resize(n);
    out.residual.resize(n);
    std::vector<double> spare(n);
    out.result = cfdcore::cuda::planted::solve_on_host(fields, s, out.field, out.residual, spare);
    return out;
}

enum class drive { graph, host, launched };

solved on_device(bench& b, const system& s, drive how, device_span into,
                 std::int64_t evaluations = 0) {
    EXPECT_TRUE(b.solve->upload(s).ok());
    EXPECT_TRUE(b.run->upload(b.start, s.start).ok());
    solved out;
    status st;
    switch (how) {
        case drive::graph:
            st = b.solve->solve_graph(b.start, into, out.result);
            break;
        case drive::host:
            st = b.solve->solve_host(b.start, into, out.result);
            break;
        case drive::launched:
            st = b.solve->solve_launched(b.start, into, evaluations, out.result);
            break;
    }
    EXPECT_TRUE(st.ok()) << st.call << ": " << st.message;
    out.field = b.read(into);
    out.residual = b.read(b.solve->residual());
    return out;
}

void expect_same(const solved& a, const solved& b, const char* what) {
    EXPECT_EQ(a.result.sweeps, b.result.sweeps) << what;
    EXPECT_EQ(a.result.evaluations, b.result.evaluations) << what;
    EXPECT_EQ(a.result.converged, b.result.converged) << what;
    EXPECT_EQ(bits_differing(a.field, b.field), 0u) << what;
    EXPECT_EQ(bits_differing(a.residual, b.residual), 0u) << what;
}

// Prediction (b): on 320x120 and on grids whose rows end inside a block, the
// three solves stop at one sweep count with every bit of the field and the
// residual equal.
TEST(CudaPlanted, TheGraphTheHostDrivenAndTheCpuSolvesAgreeBitForBit) {
    REQUIRE_DEVICE();
    for (const auto cells : {std::array<std::size_t, 2>{320, 120},
                             std::array<std::size_t, 2>{13, 7}, std::array<std::size_t, 2>{1, 9},
                             std::array<std::size_t, 2>{9, 1}}) {
        bench b(cells);
        const system s = cfdcore::cuda::planted::make_system(b.fields, 100, 1e-10, 10000);
        const solved cpu = on_host(b.fields, s);
        ASSERT_TRUE(cpu.result.converged);
        // The stop read as soon as it is formed: one residual more than sweeps.
        EXPECT_EQ(cpu.result.evaluations, cpu.result.sweeps + 1);
        if (cells[0] == 320) {
            // A solve with sweeps enough to tell one late stop from another.
            EXPECT_GT(cpu.result.sweeps, 20);
        }
        expect_same(on_device(b, s, drive::graph, b.out), cpu, "graph");
        expect_same(on_device(b, s, drive::host, b.out), cpu, "host-driven");
        expect_same(on_device(b, s, drive::launched, b.out, cpu.result.sweeps + 1), cpu,
                    "launched");
        // Launched past the stop: the iterate stays, the extra residuals counted.
        solved past = on_device(b, s, drive::launched, b.out, cpu.result.sweeps + 4);
        EXPECT_EQ(past.result.evaluations, cpu.result.sweeps + 4);
        past.result.evaluations = cpu.result.evaluations;
        expect_same(past, cpu, "launched past the stop");
    }
}

// The stop at the first sweep: the start's residual meets it, no sweep is
// made, and the field returned is the start.
TEST(CudaPlanted, AStopAtTheFirstSweepReturnsTheStart) {
    REQUIRE_DEVICE();
    bench b({40, 30});
    const system s = cfdcore::cuda::planted::make_system(b.fields, 7, 1e300, 50);
    const solved cpu = on_host(b.fields, s);
    EXPECT_EQ(cpu.result.sweeps, 0);
    EXPECT_TRUE(cpu.result.converged);
    EXPECT_EQ(bits_differing(cpu.field, s.start), 0u);
    expect_same(on_device(b, s, drive::graph, b.out), cpu, "graph");
    expect_same(on_device(b, s, drive::host, b.out), cpu, "host-driven");
}

// The stop at the cap: a stop no residual meets, the cap's sweeps made and the
// solve not converged, on all three; and a cap of zero allows none.
TEST(CudaPlanted, AStopAtTheCapIsTheCapsSweepsUnconverged) {
    REQUIRE_DEVICE();
    bench b({40, 30});
    for (const std::int64_t cap : {std::int64_t{7}, std::int64_t{0}}) {
        const system s = cfdcore::cuda::planted::make_system(b.fields, 8, 0.0, cap);
        const solved cpu = on_host(b.fields, s);
        EXPECT_EQ(cpu.result.sweeps, cap);
        EXPECT_FALSE(cpu.result.converged);
        expect_same(on_device(b, s, drive::graph, b.out), cpu, "graph");
        expect_same(on_device(b, s, drive::host, b.out), cpu, "host-driven");
    }
}

// A NaN in the right-hand side: no residual meets the stop, so every drive runs
// to the cap.
TEST(CudaPlanted, ANanResidualNeverMeetsTheStop) {
    REQUIRE_DEVICE();
    bench b({20, 10});
    system s = cfdcore::cuda::planted::make_system(b.fields, 9, 1e-6, 12);
    for (std::size_t i = 0; i < s.fluid.size(); ++i) {
        if (s.fluid[i] != 0) {
            s.b[i] = std::numeric_limits<double>::quiet_NaN();
            break;
        }
    }
    const solved cpu = on_host(b.fields, s);
    EXPECT_EQ(cpu.result.sweeps, 12);
    EXPECT_FALSE(cpu.result.converged);
    expect_same(on_device(b, s, drive::graph, b.out), cpu, "graph");
    expect_same(on_device(b, s, drive::host, b.out), cpu, "host-driven");
}

// A graph replayed twice on its arrays gives the same bits, and is recorded
// once.
TEST(CudaPlanted, AGraphReplayedTwiceGivesTheSameBits) {
    REQUIRE_DEVICE();
    bench b({320, 120});
    const system s = cfdcore::cuda::planted::make_system(b.fields, 11, 1e-10, 10000);
    const solved first = on_device(b, s, drive::graph, b.out);
    const solved second = on_device(b, s, drive::graph, b.out);
    expect_same(first, second, "replayed");
    EXPECT_EQ(b.solve->recordings(), 1);
    EXPECT_GT(first.result.sweeps, 0);
}

// The solve into another output field is recorded again: the new field holds
// the solve and the old one is left as the first solve wrote it.
TEST(CudaPlanted, AGraphIsRecordedAgainWhenItsOutputMoves) {
    REQUIRE_DEVICE();
    bench b({60, 40});
    const system s = cfdcore::cuda::planted::make_system(b.fields, 12, 1e-10, 10000);
    const solved cpu = on_host(b.fields, s);
    const solved first = on_device(b, s, drive::graph, b.out);
    expect_same(first, cpu, "first output");
    system shifted = s;
    for (double& x : shifted.start) {
        x = 1.0 - x;
    }
    const solved moved_cpu = on_host(b.fields, shifted);
    ASSERT_TRUE(b.run->upload(b.other, std::vector<double>(b.fields.cell_count(), -7.0)).ok());
    const solved moved = on_device(b, shifted, drive::graph, b.other);
    expect_same(moved, moved_cpu, "second output");
    EXPECT_EQ(b.solve->recordings(), 2);
    EXPECT_EQ(bits_differing(b.read(b.out), cpu.field), 0u);
}

// A caller's programming errors: fields of the wrong length, start and out the
// same field, a system of another layout.
TEST(CudaPlanted, ProgrammingErrorsThrow) {
    REQUIRE_DEVICE();
    bench b({8, 6});
    const system s = cfdcore::cuda::planted::make_system(b.fields, 1, 1e-8, 10);
    ASSERT_TRUE(b.solve->upload(s).ok());
    outcome result;
    EXPECT_THROW(b.solve->solve_graph(b.start, b.start, result), std::invalid_argument);
    EXPECT_THROW(b.solve->solve_host({b.start.data, 47}, b.out, result), std::invalid_argument);
    const cfdcore::layout::layout<2> other({6, 8});
    const system wrong = cfdcore::cuda::planted::make_system(other, 1, 1e-8, 10);
    std::vector<double> x(48), r(48), spare(48);
    EXPECT_THROW(cfdcore::cuda::planted::solve_on_host(b.fields, wrong, x, r, spare),
                 std::invalid_argument);
    system short_b = s;
    short_b.b.pop_back();
    EXPECT_THROW(cfdcore::cuda::planted::solve_on_host(b.fields, short_b, x, r, spare),
                 std::invalid_argument);
}

}  // namespace
