// The device's reduction plans (reductions.hpp; prompt 100, CTest label
// `cuda`): each plan bit for bit the host's `reduce` on planted arrays, the
// plan run inside a CUDA graph and its result read back from the device.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "cfdcore/cuda/reductions.hpp"
#include "cfdcore/cuda/run.hpp"
#include "cfdcore/reduce.hpp"
#include "device_tests.hpp"

namespace {

using cfdcore::cuda::device_resources;
using cfdcore::cuda::device_span;
using cfdcore::cuda::reduction;
using cfdcore::cuda::reduction_plan;
using cfdcore::cuda::status;
using cuda_tests::bits;

// Terms that cancel: mixed signs over twelve decades, so that the order of the
// additions shows in the last bits (prompt 98's planted reductions).
std::vector<double> cancelling(std::size_t n, std::uint64_t seed) {
    std::mt19937_64 engine(seed);
    std::uniform_real_distribution<double> exponent(-6.0, 6.0);
    std::uniform_int_distribution<int> sign(0, 1);
    std::vector<double> out(n);
    for (double& x : out) {
        x = (sign(engine) ? -1.0 : 1.0) * std::pow(10.0, exponent(engine));
    }
    return out;
}

// The planted arrays of a length: cancelling terms, and the same with special
// values planted at fixed places. Each case names itself.
struct planted {
    std::string name;
    std::vector<double> a;
    std::vector<double> b;
};

std::vector<planted> arrays_of(std::size_t n) {
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::bit_cast<double>(std::uint64_t{0xfff8000000004321});
    std::vector<planted> out;
    out.push_back({"cancelling", cancelling(n, 1000 + n), cancelling(n, 5000 + n)});
    auto zeros = out[0];
    zeros.name = "zeros of both signs";
    for (std::size_t i = 0; i < n; ++i) {
        zeros.a[i] = i % 2 ? -0.0 : 0.0;
        zeros.b[i] = i % 3 ? -0.0 : 0.0;
    }
    out.push_back(zeros);
    auto negative_zeros = out[0];
    negative_zeros.name = "negative zeros";
    negative_zeros.a.assign(n, -0.0);
    negative_zeros.b.assign(n, 1.0);
    out.push_back(negative_zeros);
    auto subnormal = out[0];
    subnormal.name = "subnormals";
    for (std::size_t i = 0; i < n; ++i) {
        subnormal.a[i] = (i % 2 ? -1.0 : 1.0) * 0x1p-1060 * static_cast<double>(i % 17 + 1);
        subnormal.b[i] = 0x1p-3 * static_cast<double>(i % 5 + 1);
    }
    out.push_back(subnormal);
    auto with_nan = out[0];
    with_nan.name = "a NaN";
    with_nan.a[n / 2] = nan;
    out.push_back(with_nan);
    auto with_inf = out[0];
    with_inf.name = "an infinity";
    with_inf.a[n - 1] = -inf;
    out.push_back(with_inf);
    if (n >= 2) {
        auto both = out[0];
        both.name = "infinities of both signs";
        both.a[0] = inf;
        both.a[n - 1] = -inf;
        out.push_back(both);
    }
    return out;
}

// The host's value of a plan.
double host_value(reduction kind, const std::vector<double>& a, const std::vector<double>& b,
                  std::size_t block) {
    switch (kind) {
        case reduction::pairwise_sum:
            return cfdcore::reduce::pairwise_sum(a);
        case reduction::blocked_dot:
            return cfdcore::reduce::blocked_dot(a, b, block);
        case reduction::norm:
            return std::sqrt(cfdcore::reduce::blocked_dot(a, a, block));
        case reduction::max_norm:
            return cfdcore::reduce::max_norm(a);
    }
    return 0.0;
}

const char* name_of(reduction kind) {
    switch (kind) {
        case reduction::pairwise_sum:
            return "pairwise_sum";
        case reduction::blocked_dot:
            return "blocked_dot";
        case reduction::norm:
            return "norm";
        case reduction::max_norm:
            return "max_norm";
    }
    return "";
}

// Every plan of every length in `lengths` under the blocks given, each run
// inside a graph recorded on its arrays and replayed; returns the cases whose
// bits differ from the host's, named, and counts the cases compared. A length's
// arrays and plans are carved from a run of their own.
std::vector<std::string> differing(const std::vector<std::size_t>& lengths, bool every_block,
                                   std::size_t& compared) {
    std::vector<std::string> out;
    const reduction kinds[] = {reduction::pairwise_sum, reduction::blocked_dot, reduction::norm,
                               reduction::max_norm};
    for (const std::size_t n : lengths) {
        std::vector<std::size_t> blocks = {n};
        if (every_block) {
            blocks.insert(blocks.end(), {1, 7, 8, 17, 128, 129});
        }
        // The plans of this length: each kind, and each block where it reads one.
        std::vector<std::pair<reduction, std::size_t>> cases;
        std::size_t bytes = 3 * device_resources::carve_bytes(n) + 256;
        for (const reduction kind : kinds) {
            const bool blocked = kind == reduction::blocked_dot || kind == reduction::norm;
            for (const std::size_t block : blocks) {
                if (blocked || block == blocks[0]) {
                    cases.emplace_back(kind, block);
                    bytes += reduction_plan::arena_bytes(kind, n, block);
                }
                if (!blocked) {
                    break;
                }
            }
        }
        status s;
        auto run = device_resources::create(bytes, s);
        EXPECT_TRUE(s.ok()) << s.message;
        if (run == nullptr) {
            out.push_back("no run for " + std::to_string(n));
            continue;
        }
        const device_span a = run->carve(n);
        const device_span b = run->carve(n);
        const device_span result = run->carve(1);
        std::vector<reduction_plan> plans;
        plans.reserve(cases.size());
        for (const auto& [kind, block] : cases) {
            plans.emplace_back(*run, kind, n, block, s);
            EXPECT_TRUE(s.ok()) << s.message;
        }
        const std::size_t slot = run->add_graph();
        for (const auto& p : arrays_of(n)) {
            EXPECT_TRUE(run->upload(a, p.a).ok());
            EXPECT_TRUE(run->upload(b, p.b).ok());
            for (std::size_t k = 0; k < plans.size(); ++k) {
                const reduction_plan& plan = plans[k];
                // The key names the plan too, so that each plan's graph is its own.
                const device_span key[] = {a, b, result, {nullptr, k}};
                const status recorded =
                    run->record(slot, key, [&] { return plan.enqueue(*run, a, b, result); });
                EXPECT_TRUE(recorded.ok()) << recorded.message;
                EXPECT_TRUE(run->replay(slot).ok());
                std::vector<double> got(1);
                EXPECT_TRUE(run->download(result, got).ok());
                const double want = host_value(plan.kind(), p.a, p.b, cases[k].second);
                ++compared;
                if (bits(got[0]) != bits(want)) {
                    out.push_back(std::string(name_of(plan.kind())) + " of " +
                                  std::to_string(n) + " (" + p.name + ", block " +
                                  std::to_string(cases[k].second) + "): device " +
                                  std::to_string(got[0]) + ", host " + std::to_string(want));
                }
            }
        }
    }
    return out;
}

// Prediction (a), the lengths 1 to 300 under every block: across the first
// block's 8 and the pairwise sum's 128, and the splits above it.
TEST(CudaReductions, EveryPlanIsTheHostsOnEveryLengthTo300) {
    REQUIRE_DEVICE();
    std::vector<std::size_t> lengths;
    for (std::size_t n = 1; n <= 300; ++n) {
        lengths.push_back(n);
    }
    std::size_t compared = 0;
    const auto bad = differing(lengths, true, compared);
    EXPECT_GT(compared, 300u * 7u * 15u);
    EXPECT_TRUE(bad.empty()) << bad.size() << " differ; the first: " << bad.front();
}

// Prediction (a), lengths about the pairwise sum's boundaries above 300 and the
// four grids' cell counts, under every block (a row's among them for the grids).
TEST(CudaReductions, EveryPlanIsTheHostsAboutTheBoundariesAndOnTheGrids) {
    REQUIRE_DEVICE();
    std::vector<std::size_t> lengths;
    for (const std::size_t at : {std::size_t{511}, std::size_t{512}, std::size_t{1024},
                                 std::size_t{1032}, std::size_t{4096}, std::size_t{65536}}) {
        lengths.insert(lengths.end(), {at - 1, at, at + 1});
    }
    lengths.insert(lengths.end(), {2400, 9600, 38400, 153600});
    std::size_t compared = 0;
    const auto bad = differing(lengths, true, compared);
    EXPECT_GT(compared, 0u);
    EXPECT_TRUE(bad.empty()) << bad.size() << " differ; the first: " << bad.front();
}

// The blocked dot product by rows of a 320x120 field, the block the CPU core's
// conjugate gradients take, outside a graph too.
TEST(CudaReductions, TheDotProductByRowsIsTheHostsOutsideAGraph) {
    REQUIRE_DEVICE();
    status s;
    auto run = device_resources::create(std::size_t{1} << 24, s);
    ASSERT_TRUE(s.ok());
    const std::size_t n = 320 * 120;
    const auto a = cancelling(n, 320);
    const auto b = cancelling(n, 120);
    const device_span da = run->carve(n);
    const device_span db = run->carve(n);
    const device_span out = run->carve(1);
    const reduction_plan plan(*run, reduction::blocked_dot, n, 320, s);
    ASSERT_TRUE(s.ok());
    EXPECT_EQ(plan.blocks(), 120u);
    ASSERT_TRUE(run->upload(da, a).ok());
    ASSERT_TRUE(run->upload(db, b).ok());
    ASSERT_TRUE(plan.enqueue(*run, da, db, out).ok());
    std::vector<double> got(1);
    ASSERT_TRUE(run->download(out, got).ok());
    EXPECT_EQ(bits(got[0]), bits(cfdcore::reduce::blocked_dot(a, b, 320)));
    // The control: the rows' order matters to the last bits of these terms.
    double reversed = 0.0;
    for (std::size_t row = 120; row-- > 0;) {
        reversed += cfdcore::reduce::block_dot(std::span<const double>(a).subspan(row * 320, 320),
                                               std::span<const double>(b).subspan(row * 320, 320));
    }
    EXPECT_NE(bits(reversed), bits(got[0]));
}

// Each plan's graph is recorded again when one array of its key moves, the
// others staying: an input alone, the second input alone, the result alone,
// each read against the host's value on the arrays the call named. The key has
// the shape `differing` gives it (the arrays, then the plan's index), so that a
// key that reads its last entry alone sees none of the moves. Arrays of one
// length hold different values, so a graph replayed on the arrays it was
// recorded on gives another value.
TEST(CudaReductions, EachPlansGraphIsRecordedAgainWhenOneArrayOfItsKeyMoves) {
    REQUIRE_DEVICE();
    const std::size_t n = 1000;
    const std::size_t block = 40;
    const reduction kinds[] = {reduction::pairwise_sum, reduction::blocked_dot, reduction::norm,
                               reduction::max_norm};
    for (std::size_t index = 0; index < std::size(kinds); ++index) {
        const reduction kind = kinds[index];
        status s;
        const std::size_t bytes =
            6 * device_resources::carve_bytes(n) + 256 + reduction_plan::arena_bytes(kind, n, block);
        auto run = device_resources::create(bytes, s);
        ASSERT_TRUE(s.ok()) << s.message;
        const device_span a[] = {run->carve(n), run->carve(n)};
        const device_span b[] = {run->carve(n), run->carve(n)};
        const device_span out[] = {run->carve(1), run->carve(1)};
        const reduction_plan plan(*run, kind, n, block, s);
        ASSERT_TRUE(s.ok());
        const std::vector<double> a_values[] = {cancelling(n, 11), cancelling(n, 12)};
        const std::vector<double> b_values[] = {cancelling(n, 21), cancelling(n, 22)};
        for (int k = 0; k < 2; ++k) {
            ASSERT_TRUE(run->upload(a[k], a_values[k]).ok());
            ASSERT_TRUE(run->upload(b[k], b_values[k]).ok());
        }
        const std::size_t slot = run->add_graph();
        // The values of the two results differ across the three moves that follow.
        EXPECT_NE(bits(host_value(kind, a_values[0], b_values[0], block)),
                  bits(host_value(kind, a_values[1], b_values[0], block)))
            << name_of(kind);
        std::int64_t recorded = 0;
        // (which a, which b, which result), from the last call's key.
        const auto call = [&](int i, int j, int k, bool moved) {
            ASSERT_TRUE(run->upload(out[0], std::vector<double>{-1.0}).ok());
            ASSERT_TRUE(run->upload(out[1], std::vector<double>{-1.0}).ok());
            const device_span key[] = {a[i], b[j], out[k], {nullptr, index}};
            const status recorded_now = run->record(
                slot, key, [&] { return plan.enqueue(*run, a[i], b[j], out[k]); });
            ASSERT_TRUE(recorded_now.ok()) << recorded_now.message;
            recorded += moved ? 1 : 0;
            EXPECT_EQ(run->recordings(slot), recorded)
                << name_of(kind) << " with a" << i << ", b" << j << ", out" << k;
            ASSERT_TRUE(run->replay(slot).ok());
            std::vector<double> got(1), untouched(1);
            ASSERT_TRUE(run->download(out[k], got).ok());
            ASSERT_TRUE(run->download(out[1 - k], untouched).ok());
            EXPECT_EQ(bits(got[0]), bits(host_value(kind, a_values[i], b_values[j], block)))
                << name_of(kind) << " with a" << i << ", b" << j << ", out" << k;
            EXPECT_EQ(bits(untouched[0]), bits(-1.0))
                << name_of(kind) << ": the other result was written";
        };
        call(0, 0, 0, true);   // the first recording
        call(0, 0, 0, false);  // the same key
        call(1, 0, 0, true);   // the first input alone moves
        call(1, 1, 0, true);   // the second input alone moves
        call(1, 1, 1, true);   // the result alone moves
        call(0, 1, 1, true);   // the first input alone, again, with the result as it was
        call(0, 0, 1, true);   // the second input alone, again
        if (::testing::Test::HasFatalFailure()) {
            return;
        }
    }
}

// An empty array: +0.0 from every plan, as the host's.
TEST(CudaReductions, AnEmptyArrayIsPositiveZero) {
    REQUIRE_DEVICE();
    status s;
    auto run = device_resources::create(1 << 16, s);
    ASSERT_TRUE(s.ok());
    const device_span out = run->carve(1);
    for (const reduction kind : {reduction::pairwise_sum, reduction::blocked_dot, reduction::norm,
                                 reduction::max_norm}) {
        const reduction_plan plan(*run, kind, 0, 4, s);
        ASSERT_TRUE(s.ok());
        ASSERT_TRUE(run->upload(out, std::vector<double>{-1.0}).ok());
        ASSERT_TRUE(plan.enqueue(*run, {nullptr, 0}, {nullptr, 0}, out).ok());
        std::vector<double> got(1);
        ASSERT_TRUE(run->download(out, got).ok());
        EXPECT_EQ(bits(got[0]), bits(0.0)) << name_of(kind);
    }
}

// A caller's programming errors: a block of 0, arrays of another length, no
// room for the result, an arena too small.
TEST(CudaReductions, ProgrammingErrorsThrow) {
    REQUIRE_DEVICE();
    status s;
    auto run = device_resources::create(1 << 16, s);
    ASSERT_TRUE(s.ok());
    EXPECT_THROW(reduction_plan(*run, reduction::blocked_dot, 10, 0, s), std::invalid_argument);
    EXPECT_THROW(reduction_plan::arena_bytes(reduction::norm, 10, 0), std::invalid_argument);
    const reduction_plan plan(*run, reduction::blocked_dot, 10, 4, s);
    const device_span ten = run->carve(10);
    const device_span nine{ten.data, 9};
    const device_span out = run->carve(1);
    EXPECT_THROW(plan.enqueue(*run, nine, ten, out), std::invalid_argument);
    EXPECT_THROW(plan.enqueue(*run, ten, nine, out), std::invalid_argument);
    EXPECT_THROW(plan.enqueue(*run, ten, ten, {out.data, 0}), std::invalid_argument);
    auto small = device_resources::create(256, s);
    ASSERT_TRUE(s.ok());
    EXPECT_THROW(reduction_plan(*small, reduction::pairwise_sum, 100000, 0, s),
                 std::invalid_argument);
}

}  // namespace
