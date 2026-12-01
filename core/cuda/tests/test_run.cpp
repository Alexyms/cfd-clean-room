// The device's run object (run.hpp; prompt 100, CTest label `cuda`): the
// layout on the device, the round trip of fields, the arena returned when the
// run ends, the graphs' record and replay, and the error convention.

#include <gtest/gtest.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

#include "cfdcore/cuda/planted.hpp"
#include "cfdcore/cuda/reductions.hpp"
#include "cfdcore/cuda/run.hpp"
#include "cfdcore/layout.hpp"
#include "device_tests.hpp"

namespace {

using cfdcore::cuda::device_resources;
using cfdcore::cuda::device_run;
using cfdcore::cuda::device_span;
using cfdcore::cuda::status;
using cfdcore::cuda::status_code;
using cuda_tests::bits;
using cuda_tests::bits_differing;

constexpr std::size_t mib = std::size_t{1} << 20;

// Doubles whose every bit pattern matters: random bits over every exponent,
// with zeros of both signs, NaNs with payloads, infinities and subnormals.
std::vector<double> every_kind(std::size_t n, std::uint64_t seed) {
    std::mt19937_64 engine(seed);
    std::vector<double> out(n);
    for (double& x : out) {
        x = std::bit_cast<double>(engine());
    }
    const double specials[] = {0.0,
                               -0.0,
                               std::numeric_limits<double>::infinity(),
                               -std::numeric_limits<double>::infinity(),
                               std::bit_cast<double>(std::uint64_t{0x7ff8000000001234}),
                               std::bit_cast<double>(std::uint64_t{0xfff0000000000001}),
                               0x1p-1074,
                               -0x1p-1060};
    for (std::size_t k = 0; k < std::size(specials) && k < n; ++k) {
        out[k * (n / std::size(specials))] = specials[k];
    }
    return out;
}

template <int D>
std::unique_ptr<device_run<D>> run_on(const cfdcore::layout::layout<D>& fields,
                                      std::size_t arena) {
    status s;
    auto run = device_run<D>::create(fields, arena, s);
    EXPECT_TRUE(s.ok()) << s.call << ": " << s.message;
    return run;
}

// A cell field and each face field cross to the device and back with every bit
// kept: the device's arrays hold the host's values in the host's order.
TEST(CudaRun, AFieldRoundTripsBitForBit) {
    REQUIRE_DEVICE();
    const cfdcore::layout::layout<2> fields({320, 120});
    auto run = run_on(fields, 8 * mib);
    ASSERT_NE(run, nullptr);
    const device_span cell = run->cell_field();
    const device_span faces[] = {run->face_field(0), run->face_field(1)};
    EXPECT_EQ(cell.size, fields.cell_count());
    EXPECT_EQ(faces[0].size, fields.face_count(0));
    EXPECT_EQ(faces[1].size, fields.face_count(1));
    const auto values = every_kind(fields.cell_count(), 1);
    ASSERT_TRUE(run->upload(cell, values).ok());
    std::vector<double> back(values.size());
    ASSERT_TRUE(run->download(cell, back).ok());
    EXPECT_EQ(bits_differing(back, values), 0u);
    for (int d = 0; d < 2; ++d) {
        const auto face_values = every_kind(fields.face_count(d), 10 + d);
        ASSERT_TRUE(run->upload(faces[d], face_values).ok());
        std::vector<double> face_back(face_values.size());
        ASSERT_TRUE(run->download(faces[d], face_back).ok());
        EXPECT_EQ(bits_differing(face_back, face_values), 0u) << "direction " << d;
    }
    // The carves are disjoint: the cell field still holds its values.
    ASSERT_TRUE(run->download(cell, back).ok());
    EXPECT_EQ(bits_differing(back, values), 0u);
}

// What an index means on the device, from the run's strides, against what it
// means on the host, read from the layout's own lines: each cell's position
// along each direction, its high neighbour and its low face. The host's side is
// walked line by line (layout::lines, cell_stride, face_stride), not computed
// from device_layout, so that strides swapped between directions show.
template <int D>
void expect_same_indexing(const cfdcore::layout::layout<D>& fields) {
    auto run = run_on(fields, 4 * mib);
    ASSERT_NE(run, nullptr);
    const std::size_t n = fields.cell_count();
    const auto out = run->carve_words(3 * D * n);
    ASSERT_TRUE(cuda_tests::index_map(*run, out).ok());
    std::vector<double> raw(3 * D * n);
    ASSERT_TRUE(run->download(device_span{reinterpret_cast<double*>(out.data), out.size}, raw).ok());
    std::vector<std::int64_t> device(raw.size());
    for (std::size_t i = 0; i < raw.size(); ++i) {
        device[i] = std::bit_cast<std::int64_t>(raw[i]);
    }
    std::vector<std::int64_t> host(3 * D * n, -1);
    for (int d = 0; d < D; ++d) {
        for (const auto& line : fields.lines(d)) {
            for (std::size_t m = 0; m < fields.cells(d); ++m) {
                const std::size_t cell = line.cell + m * fields.cell_stride(d);
                const bool last = m + 1 == fields.cells(d);
                host[(3 * d) * n + cell] = static_cast<std::int64_t>(m);
                host[(3 * d + 1) * n + cell] =
                    static_cast<std::int64_t>(last ? n : cell + fields.cell_stride(d));
                host[(3 * d + 2) * n + cell] =
                    static_cast<std::int64_t>(line.face + m * fields.face_stride(d));
            }
        }
    }
    std::size_t differ = 0;
    for (std::size_t i = 0; i < host.size(); ++i) {
        differ += host[i] != device[i];
    }
    EXPECT_EQ(differ, 0u);
}

TEST(CudaRun, AnIndexMeansTheSameCellOnTheDevice) {
    REQUIRE_DEVICE();
    expect_same_indexing(cfdcore::layout::layout<2>({320, 120}));
    expect_same_indexing(cfdcore::layout::layout<2>({7, 5}));
    expect_same_indexing(cfdcore::layout::layout<2>({1, 6}));
    expect_same_indexing(cfdcore::layout::layout<2>({6, 1}));
    expect_same_indexing(cfdcore::layout::layout<1>({13}));
}

// The device's free memory, from the runtime.
std::size_t free_memory() {
    std::size_t free_bytes = 0;
    std::size_t total = 0;
    EXPECT_TRUE(cfdcore::cuda::device_memory(free_bytes, total).ok());
    return free_bytes;
}

// A run made, used and ended: fields, a reduction plan, a graph recorded and
// replayed.
void use_a_run(std::size_t& free_while_alive) {
    const cfdcore::layout::layout<2> fields({320, 120});
    auto run = run_on(fields, 64 * mib);
    ASSERT_NE(run, nullptr);
    const device_span a = run->cell_field();
    const device_span out = run->carve(1);
    status s;
    const cfdcore::cuda::reduction_plan plan(*run, cfdcore::cuda::reduction::pairwise_sum,
                                             fields.cell_count(), 0, s);
    ASSERT_TRUE(s.ok());
    ASSERT_TRUE(run->upload(a, std::vector<double>(fields.cell_count(), 1.0)).ok());
    const std::size_t slot = run->add_graph();
    const device_span key[] = {a, out};
    ASSERT_TRUE(run->record(slot, key, [&] { return plan.enqueue(*run, a, {}, out); }).ok());
    ASSERT_TRUE(run->replay(slot).ok());
    ASSERT_TRUE(run->synchronize().ok());
    free_while_alive = free_memory();
}

// Prediction (e): the device's free memory after a run ends is what it was
// before the run was made. One run is made and ended first, so that the
// runtime's own first allocations (its context, a stream's) fall outside.
TEST(CudaRun, TheRunsMemoryIsReturnedWhenItEnds) {
    REQUIRE_DEVICE();
    std::size_t alive = 0;
    use_a_run(alive);
    const std::size_t before = free_memory();
    use_a_run(alive);
    const std::size_t after = free_memory();
    // The run held its arena while it lived, so the measure can see one.
    EXPECT_LE(alive + 64 * mib, before);
    EXPECT_EQ(after, before);
}

// A run as a step makes it, on a small grid: the planted solve with its graph
// recorded on three keys, which frees the two earlier graphs as they are
// replaced, and a sum's graph recorded on two. The run ends with the call.
void use_a_solving_run(std::array<std::size_t, 2> cells) {
    using cfdcore::cuda::planted::device_solve;
    using cfdcore::cuda::planted::outcome;
    const cfdcore::layout::layout<2> fields(cells);
    const std::size_t n = fields.cell_count();
    status s;
    auto run = device_run<2>::create(
        fields,
        device_solve::arena_bytes(fields) + 3 * device_run<2>::cell_field_bytes(fields) +
            cfdcore::cuda::reduction_plan::arena_bytes(cfdcore::cuda::reduction::pairwise_sum, n) +
            2 * device_resources::carve_bytes(1),
        s);
    ASSERT_TRUE(s.ok()) << s.call << ": " << s.message;
    device_solve solve(*run, s);
    ASSERT_TRUE(s.ok());
    const device_span start = run->cell_field();
    const device_span out = run->cell_field();
    const device_span other = run->cell_field();
    const cfdcore::cuda::reduction_plan sum(*run, cfdcore::cuda::reduction::pairwise_sum, n, 0,
                                            s);
    ASSERT_TRUE(s.ok());
    const device_span first = run->carve(1);
    const device_span second = run->carve(1);
    const auto system = cfdcore::cuda::planted::make_system(fields, 5, 1e-6, 20);
    ASSERT_TRUE(solve.upload(system).ok());
    ASSERT_TRUE(run->upload(start, system.start).ok());
    outcome result;
    ASSERT_TRUE(solve.solve_graph(start, out, result).ok());
    ASSERT_TRUE(solve.solve_graph(start, other, result).ok());
    ASSERT_TRUE(solve.solve_graph(out, other, result).ok());
    ASSERT_EQ(solve.recordings(), 3);
    const std::size_t slot = run->add_graph();
    for (const device_span to : {first, second}) {
        const device_span key[] = {start, to};
        ASSERT_TRUE(run->record(slot, key, [&] { return sum.enqueue(*run, start, {}, to); }).ok());
        ASSERT_TRUE(run->replay(slot).ok());
    }
    ASSERT_EQ(run->recordings(slot), 2);
    ASSERT_TRUE(run->synchronize().ok());
}

// Prediction (e) over many runs: the free memory is measured in steps of the
// driver's granularity, so a leak of one graph, one earlier graph left when a
// slot is recorded again, or one stream, which one run does not show, is a
// step or more across three hundred. The first three runs, one per grid, are
// made before the reading, so that the runtime's own first allocations fall
// outside it.
TEST(CudaRun, ManyRunsLeaveNoDeviceMemoryBehind) {
    REQUIRE_DEVICE();
    const std::array<std::size_t, 2> grids[] = {{40, 30}, {80, 30}, {160, 60}};
    for (const auto& cells : grids) {
        use_a_solving_run(cells);
    }
    const std::size_t before = free_memory();
    for (int k = 0; k < 300; ++k) {
        use_a_solving_run(grids[k % 3]);
        if (::testing::Test::HasFatalFailure()) {
            return;
        }
    }
    EXPECT_EQ(free_memory(), before);
}

// A graph is recorded once on a key and replayed; work recorded on other
// arrays is recorded again, and its replay writes where the new key says.
TEST(CudaRun, AGraphIsRecordedAgainWhenItsArraysMove) {
    REQUIRE_DEVICE();
    const cfdcore::layout::layout<2> fields({40, 30});
    auto run = run_on(fields, 4 * mib);
    ASSERT_NE(run, nullptr);
    const device_span a = run->cell_field();
    const device_span b = run->cell_field();
    const device_span first = run->carve(1);
    const device_span second = run->carve(1);
    status s;
    const cfdcore::cuda::reduction_plan plan(*run, cfdcore::cuda::reduction::pairwise_sum,
                                             fields.cell_count(), 0, s);
    ASSERT_TRUE(s.ok());
    ASSERT_TRUE(run->upload(a, std::vector<double>(fields.cell_count(), 1.0)).ok());
    ASSERT_TRUE(run->upload(b, std::vector<double>(fields.cell_count(), 2.0)).ok());
    ASSERT_TRUE(run->upload(first, std::vector<double>{-1.0}).ok());
    ASSERT_TRUE(run->upload(second, std::vector<double>{-1.0}).ok());
    const std::size_t slot = run->add_graph();
    const auto sum_into = [&](device_span from, device_span to) {
        const device_span key[] = {from, to};
        return run->record(slot, key, [&] { return plan.enqueue(*run, from, {}, to); });
    };
    ASSERT_TRUE(sum_into(a, first).ok());
    ASSERT_TRUE(sum_into(a, first).ok());
    EXPECT_EQ(run->recordings(slot), 1);
    ASSERT_TRUE(run->replay(slot).ok());
    ASSERT_TRUE(sum_into(b, second).ok());
    EXPECT_EQ(run->recordings(slot), 2);
    ASSERT_TRUE(run->replay(slot).ok());
    std::vector<double> got(1);
    ASSERT_TRUE(run->download(first, got).ok());
    EXPECT_EQ(got[0], 1200.0);
    ASSERT_TRUE(run->download(second, got).ok());
    EXPECT_EQ(got[0], 2400.0);
}

// The key reads every array of the work, not the last one or the first: an
// input that moves while the output stays is recorded again, as is an output
// that moves while the input stays, and a replay writes only where its key
// says. The sums differ by input (1,200 against 2,400), so a replay of the
// graph recorded on the old input shows.
TEST(CudaRun, AGraphIsRecordedAgainWhenOnlyOneOfItsArraysMoves) {
    REQUIRE_DEVICE();
    const cfdcore::layout::layout<2> fields({40, 30});
    auto run = run_on(fields, 4 * mib);
    ASSERT_NE(run, nullptr);
    const device_span a = run->cell_field();
    const device_span b = run->cell_field();
    const device_span out = run->carve(1);
    const device_span other = run->carve(1);
    status s;
    const cfdcore::cuda::reduction_plan plan(*run, cfdcore::cuda::reduction::pairwise_sum,
                                             fields.cell_count(), 0, s);
    ASSERT_TRUE(s.ok());
    ASSERT_TRUE(run->upload(a, std::vector<double>(fields.cell_count(), 1.0)).ok());
    ASSERT_TRUE(run->upload(b, std::vector<double>(fields.cell_count(), 2.0)).ok());
    const std::size_t slot = run->add_graph();
    const auto sum_into = [&](device_span from, device_span to) {
        // The result is cleared first: a graph that replays on arrays it was not
        // recorded for leaves this one as it was, or writes the other one.
        EXPECT_TRUE(run->upload(out, std::vector<double>{-1.0}).ok());
        EXPECT_TRUE(run->upload(other, std::vector<double>{-1.0}).ok());
        const device_span key[] = {from, to};
        EXPECT_TRUE(run->record(slot, key, [&] { return plan.enqueue(*run, from, {}, to); }).ok());
        EXPECT_TRUE(run->replay(slot).ok());
        std::vector<double> got(2);
        EXPECT_TRUE(run->download(out, std::span<double>(got).first(1)).ok());
        EXPECT_TRUE(run->download(other, std::span<double>(got).last(1)).ok());
        return got;
    };
    auto got = sum_into(a, out);
    EXPECT_EQ(run->recordings(slot), 1);
    EXPECT_EQ(got, (std::vector<double>{1200.0, -1.0}));
    // The input alone moves, the output stays.
    got = sum_into(b, out);
    EXPECT_EQ(run->recordings(slot), 2);
    EXPECT_EQ(got, (std::vector<double>{2400.0, -1.0}));
    // The output alone moves, the input stays.
    got = sum_into(b, other);
    EXPECT_EQ(run->recordings(slot), 3);
    EXPECT_EQ(got, (std::vector<double>{-1.0, 2400.0}));
    // The input alone moves again, the output as the last recording had it.
    got = sum_into(a, other);
    EXPECT_EQ(run->recordings(slot), 4);
    EXPECT_EQ(got, (std::vector<double>{-1.0, 1200.0}));
    // The same key again is the same graph.
    got = sum_into(a, other);
    EXPECT_EQ(run->recordings(slot), 4);
    EXPECT_EQ(got, (std::vector<double>{-1.0, 1200.0}));
}

// An exception thrown inside a recording, the work's own or a plan's refusal,
// ends the capture: the stream is usable, no graph is held, and the slot
// records on the next call. Without the end the next wait returns the runtime's
// error 900 (the stream is capturing).
TEST(CudaRun, AnExceptionInsideARecordingEndsTheCapture) {
    REQUIRE_DEVICE();
    const cfdcore::layout::layout<2> fields({40, 30});
    auto run = run_on(fields, 4 * mib);
    ASSERT_NE(run, nullptr);
    const device_span a = run->cell_field();
    const device_span out = run->carve(1);
    status s;
    const cfdcore::cuda::reduction_plan plan(*run, cfdcore::cuda::reduction::pairwise_sum,
                                             fields.cell_count(), 0, s);
    ASSERT_TRUE(s.ok());
    ASSERT_TRUE(run->upload(a, std::vector<double>(fields.cell_count(), 1.0)).ok());
    const std::size_t slot = run->add_graph();
    const device_span key[] = {a, out};
    // A plan's refusal: an array of another length.
    const device_span short_a{a.data, a.size - 1};
    EXPECT_THROW(run->record(slot, key, [&] { return plan.enqueue(*run, short_a, {}, out); }),
                 std::invalid_argument);
    EXPECT_TRUE(run->synchronize().ok());
    EXPECT_EQ(run->recordings(slot), 0);
    EXPECT_THROW(run->replay(slot), std::invalid_argument);
    // Another kind of exception, after the work enqueued a kernel.
    EXPECT_THROW(run->record(slot, key,
                             [&]() -> status {
                                 EXPECT_TRUE(plan.enqueue(*run, a, {}, out).ok());
                                 throw std::runtime_error("the work failed");
                             }),
                 std::runtime_error);
    EXPECT_TRUE(run->synchronize().ok());
    EXPECT_EQ(run->recordings(slot), 0);
    // The run goes on: the same slot records and replays.
    ASSERT_TRUE(run->record(slot, key, [&] { return plan.enqueue(*run, a, {}, out); }).ok());
    EXPECT_EQ(run->recordings(slot), 1);
    ASSERT_TRUE(run->replay(slot).ok());
    std::vector<double> got(1);
    ASSERT_TRUE(run->download(out, got).ok());
    EXPECT_EQ(got[0], 1200.0);
}

double host_seconds_of(const std::function<void()>& work) {
    const auto t0 = std::chrono::steady_clock::now();
    work();
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// device_seconds is the device's clock across the work: a kernel that holds the
// stream for 20 ms of the device's timer reads at least 20 ms and no more than
// the host's clock saw around the call.
TEST(CudaRun, DeviceSecondsReadsTheDevicesClockAcrossTheWork) {
    REQUIRE_DEVICE();
    auto run = run_on(cfdcore::layout::layout<2>({8, 8}), mib);
    ASSERT_NE(run, nullptr);
    ASSERT_TRUE(run->synchronize().ok());
    for (int k = 0; k < 3; ++k) {
        double seconds = -1.0;
        status s;
        const auto spin = [&] { return cuda_tests::spin(*run, 20'000'000); };
        const double host =
            host_seconds_of([&] { s = run->device_seconds(spin, seconds); });
        ASSERT_TRUE(s.ok()) << s.call << ": " << s.message;
        EXPECT_GE(seconds, 0.020);
        // The two clocks agree to well within a millisecond over 20.
        EXPECT_LE(seconds, host + 1e-3);
        EXPECT_LT(seconds, 0.5);
    }
}

// The host's wait inside the work is inside the interval, as the header says:
// work that enqueues nothing and sleeps 30 ms on the host reads about 30 ms. The
// bound is 25: WSL2's monotonic clock, which times the sleep, runs fast against
// the device's (up to 3 per cent in test 86's measurement), and the interval
// starts when the device takes the start event, which can come after the host
// has begun to sleep. On 2026-12-01 the test read 27.7 ms in one run of five,
// under the 28 ms bound it had before (prompt 102's report).
TEST(CudaRun, DeviceSecondsIncludesTheHostsWaitInsideTheWork) {
    REQUIRE_DEVICE();
    auto run = run_on(cfdcore::layout::layout<2>({8, 8}), mib);
    ASSERT_NE(run, nullptr);
    ASSERT_TRUE(run->synchronize().ok());
    double seconds = -1.0;
    const status s = run->device_seconds(
        [&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
            return status{};
        },
        seconds);
    ASSERT_TRUE(s.ok()) << s.call << ": " << s.message;
    EXPECT_GE(seconds, 0.025);
    EXPECT_LT(seconds, 0.5);
}

// Work that fails: its status is returned, the seconds are left as they were,
// and the run goes on (the events are destroyed on every path).
TEST(CudaRun, DeviceSecondsLeavesTheSecondsWhenTheWorkFails) {
    REQUIRE_DEVICE();
    auto run = run_on(cfdcore::layout::layout<2>({8, 8}), mib);
    ASSERT_NE(run, nullptr);
    double seconds = -1.0;
    const status s = run->device_seconds([&] { return cuda_tests::refused(*run); }, seconds);
    EXPECT_EQ(s.code, status_code::device_error);
    EXPECT_EQ(s.call, "empty_kernel");
    EXPECT_EQ(seconds, -1.0);
    EXPECT_TRUE(run->synchronize().ok());
    ASSERT_TRUE(
        run->device_seconds([&] { return cuda_tests::spin(*run, 1'000'000); }, seconds).ok());
    EXPECT_GE(seconds, 0.001);
}

// The device's memory exhausted is a run condition: a status, no run, no throw.
TEST(CudaRun, AnArenaTheDeviceCannotGiveIsAStatus) {
    REQUIRE_DEVICE();
    status s;
    const cfdcore::layout::layout<2> fields({8, 8});
    auto run = device_run<2>::create(fields, std::size_t{1} << 44, s);
    EXPECT_EQ(run, nullptr);
    EXPECT_EQ(s.code, status_code::out_of_memory);
    EXPECT_EQ(s.error, 2);  // cudaErrorMemoryAllocation
    EXPECT_FALSE(s.message.empty());
    EXPECT_EQ(s.call, "cudaMalloc");
}

// A launch the runtime refuses is a status, not an exception, and the run goes
// on: the refusal is not sticky.
TEST(CudaRun, ARefusedLaunchIsAStatus) {
    REQUIRE_DEVICE();
    auto run = run_on(cfdcore::layout::layout<2>({8, 8}), mib);
    ASSERT_NE(run, nullptr);
    const status s = cuda_tests::refused(*run);
    EXPECT_EQ(s.code, status_code::device_error);
    // CUDA 13.3 reports a block larger than the device allows as
    // cudaErrorInvalidValue (1), not cudaErrorInvalidConfiguration (9).
    EXPECT_NE(s.error, 0);
    EXPECT_FALSE(s.message.empty());
    EXPECT_EQ(s.call, "empty_kernel");
    EXPECT_TRUE(run->synchronize().ok());
}

// A kernel's fault is reported at the next synchronisation as a status, and the
// run ends without throwing. The fault poisons the process's context, so it
// runs in a child of its own (gtest's threadsafe death test re-runs the binary).
TEST(CudaRunDeathTest, AKernelsFaultIsAStatusAtTheNextSynchronisation) {
    REQUIRE_DEVICE();
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT(
        {
            {
                auto run = run_on(cfdcore::layout::layout<2>({8, 8}), mib);
                if (run == nullptr || !cuda_tests::fault(*run).ok()) {
                    std::exit(3);
                }
                const status s = run->synchronize();
                if (s.code != status_code::device_error || s.error != 700 ||
                    s.call != "cudaStreamSynchronize") {
                    std::exit(4);
                }
            }
            std::exit(0);
        },
        ::testing::ExitedWithCode(0), "");
}

// A caller's programming errors are exceptions, before any CUDA call.
TEST(CudaRun, ProgrammingErrorsThrow) {
    REQUIRE_DEVICE();
    const cfdcore::layout::layout<2> fields({8, 8});
    auto run = run_on(fields, device_resources::carve_bytes(64) * 2);
    ASSERT_NE(run, nullptr);
    const device_span cell = run->cell_field();
    EXPECT_THROW(run->upload(cell, std::vector<double>(63)), std::invalid_argument);
    std::vector<double> longer(65);
    EXPECT_THROW(run->download(cell, longer), std::invalid_argument);
    EXPECT_THROW(run->face_field(2), std::invalid_argument);
    EXPECT_THROW(run->face_field(-1), std::invalid_argument);
    (void)run->cell_field();
    EXPECT_THROW(run->cell_field(), std::invalid_argument);  // the arena is spent
    EXPECT_THROW(run->replay(0), std::invalid_argument);     // no slot added
    const std::size_t slot = run->add_graph();
    EXPECT_THROW(run->replay(slot), std::invalid_argument);  // nothing recorded
    status s;
    EXPECT_THROW(device_resources::create(0, s), std::invalid_argument);
    std::vector<std::int64_t> many(device_resources::pinned_words + 1);
    EXPECT_THROW(run->download_words({nullptr, many.size()}, many), std::invalid_argument);
}

// The word copies refuse a host array of another length, and the length is
// read before the pinned buffer's limit (a copy of 4 words from a device array
// of 5 passes the limit and must still be refused), and a face field's size is
// asked for a direction of the layout only.
TEST(CudaRun, TheWordCopiesAndTheFaceSizeRefuseWhatTheyCannotMean) {
    REQUIRE_DEVICE();
    const cfdcore::layout::layout<2> fields({8, 8});
    auto run = run_on(fields, mib);
    ASSERT_NE(run, nullptr);
    const cfdcore::cuda::device_words words = run->carve_words(5);
    EXPECT_THROW(run->upload_words(words, std::vector<std::int64_t>(4)), std::invalid_argument);
    EXPECT_THROW(run->upload_words(words, std::vector<std::int64_t>(6)), std::invalid_argument);
    std::vector<std::int64_t> host(4);
    EXPECT_THROW(run->download_words(words, host), std::invalid_argument);
    host.assign(6, 0);
    EXPECT_THROW(run->download_words(words, host), std::invalid_argument);
    // The right lengths cross.
    ASSERT_TRUE(run->upload_words(words, std::vector<std::int64_t>{1, 2, 3, 4, 5}).ok());
    host.assign(5, 0);
    ASSERT_TRUE(run->download_words(words, host).ok());
    EXPECT_EQ(host, (std::vector<std::int64_t>{1, 2, 3, 4, 5}));
    EXPECT_THROW(device_run<2>::face_field_bytes(fields, 2), std::invalid_argument);
    EXPECT_THROW(device_run<2>::face_field_bytes(fields, -1), std::invalid_argument);
    EXPECT_EQ(device_run<2>::face_field_bytes(fields, 0),
              device_resources::carve_bytes(fields.face_count(0)));
    EXPECT_EQ(device_run<2>::face_field_bytes(fields, 1),
              device_resources::carve_bytes(fields.face_count(1)));
}

}  // namespace
