// The device form of the C library's log, exp and pow (elementary.hpp; prompt
// 104, CTest label `cuda`), bit for bit the CPU core's `elementary` functions,
// which call this machine's C library, on planted arguments and on random ones
// over the whole exponent range. Prompt 98's captured arguments and the 10^8
// random arguments a function are compared in the probe
// (docs/reports/probe104/), whose inputs are records, not files of the
// repository.
//
// "Equal" is the 64 bits equal, or both values NaNs: the device writes its own
// NaN where the host writes another (ADR-018 C, round 1 of prompt 103). The
// NaN pairs are counted apart, so that the rule hides nothing.

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "cfdcore/cuda/elementary.hpp"
#include "cfdcore/cuda/run.hpp"
#include "cfdcore/elementary.hpp"
#include "device_tests.hpp"

namespace {

using cfdcore::cuda::device_resources;
using cfdcore::cuda::device_span;
using cfdcore::cuda::status;
using cfdcore::cuda::elementary::function;
using cuda_tests::bits;

constexpr double inf = std::numeric_limits<double>::infinity();
constexpr double qnan = std::numeric_limits<double>::quiet_NaN();
constexpr double snan = std::numeric_limits<double>::signaling_NaN();
constexpr double tiny = std::numeric_limits<double>::denorm_min();
constexpr double smallest = std::numeric_limits<double>::min();
constexpr double largest = std::numeric_limits<double>::max();

double from_bits(std::uint64_t b) { return std::bit_cast<double>(b); }

// The arguments of one comparison; y is empty but for power.
struct arguments {
    std::vector<double> x;
    std::vector<double> y;
    void add(double a) { x.push_back(a); }
    void add(double a, double b) {
        x.push_back(a);
        y.push_back(b);
    }
};

// What a comparison found.
struct outcome {
    std::size_t values = 0;
    std::size_t differ = 0;
    std::size_t nan_pairs = 0;
    std::string first;
};

// The C library's values, as the CPU core calls it.
std::vector<double> on_host(function f, const arguments& a) {
    std::vector<double> out(a.x.size());
    for (std::size_t i = 0; i < a.x.size(); ++i) {
        switch (f) {
            case function::log:
                out[i] = cfdcore::elementary::log(a.x[i]);
                break;
            case function::exp:
                out[i] = cfdcore::elementary::exp(a.x[i]);
                break;
            case function::power:
                out[i] = cfdcore::elementary::power(a.x[i], a.y[i]);
                break;
        }
    }
    return out;
}

// The device form's values; with `library` CUDA's own functions instead.
std::vector<double> on_device(function f, const arguments& a, bool library = false) {
    const std::size_t n = a.x.size();
    status s;
    auto run = device_resources::create(3 * device_resources::carve_bytes(n), s);
    EXPECT_TRUE(s.ok()) << s.message;
    const device_span x = run->carve(n);
    const device_span y = f == function::power ? run->carve(n) : device_span{};
    const device_span out = run->carve(n);
    EXPECT_TRUE(run->upload(x, a.x).ok());
    if (f == function::power) {
        EXPECT_TRUE(run->upload(y, a.y).ok());
    }
    if (library) {
        const int which = f == function::log ? 0 : f == function::exp ? 1 : 2;
        EXPECT_TRUE(cuda_tests::cuda_library(*run, which, x, y, out).ok());
    } else {
        EXPECT_TRUE(cfdcore::cuda::elementary::evaluate(*run, f, x, y, out).ok());
    }
    std::vector<double> got(n);
    EXPECT_TRUE(run->download(out, got).ok());
    return got;
}

outcome compare(function f, const arguments& a, bool library = false) {
    const std::vector<double> want = on_host(f, a);
    const std::vector<double> got = on_device(f, a, library);
    outcome o;
    o.values = want.size();
    for (std::size_t i = 0; i < want.size(); ++i) {
        if (std::isnan(want[i]) && std::isnan(got[i])) {
            ++o.nan_pairs;
            continue;
        }
        if (bits(want[i]) != bits(got[i])) {
            if (o.differ == 0) {
                std::ostringstream text;
                text << std::hexfloat << "x " << a.x[i];
                if (!a.y.empty()) {
                    text << ", y " << a.y[i];
                }
                text << ": C library " << want[i] << ", device " << got[i];
                o.first = text.str();
            }
            ++o.differ;
        }
    }
    return o;
}

// A generator of 64-bit words, the same sequence on every machine (splitmix64).
struct words {
    std::uint64_t state;
    std::uint64_t next() {
        std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    // A double whose exponent field is uniform over [low, high], with a uniform
    // mantissa and sign.
    double over(unsigned low, unsigned high) {
        const std::uint64_t w = next();
        const std::uint64_t exponent = low + (next() % (high - low + 1));
        return from_bits((w & 0x800fffffffffffffULL) | (exponent << 52));
    }
};

// Values about v: v itself and its neighbours up to `steps` units either side.
void around(arguments& a, double v, int steps) {
    double up = v;
    double down = v;
    a.add(v);
    for (int k = 0; k < steps; ++k) {
        up = std::nextafter(up, inf);
        down = std::nextafter(down, -inf);
        a.add(up);
        a.add(down);
    }
}

// The specials every function is handed.
std::vector<double> specials() {
    return {0.0,
            -0.0,
            tiny,
            -tiny,
            2 * tiny,
            from_bits(0x000fffffffffffffULL),
            -from_bits(0x000fffffffffffffULL),
            from_bits(0x0008000000000001ULL),
            smallest,
            -smallest,
            std::nextafter(smallest, 0.0),
            std::nextafter(smallest, inf),
            largest,
            -largest,
            1.0,
            -1.0,
            inf,
            -inf,
            qnan,
            -qnan,
            snan,
            from_bits(0x7ff8000000000123ULL),
            from_bits(0xfff4000000000001ULL),
            from_bits(0x7ff0000000000001ULL)};
}

class Elementary : public ::testing::Test {
protected:
    void SetUp() override { REQUIRE_DEVICE(); }
};

#define EXPECT_EQUAL_TO_C_LIBRARY(f, a)                                                   \
    do {                                                                                  \
        const outcome o = compare(f, a);                                                  \
        EXPECT_EQ(o.differ, 0u) << o.differ << " of " << o.values << " differ; first "   \
                                << o.first;                                               \
        EXPECT_GT(o.values, 0u);                                                          \
    } while (false)

// ---------------------------------------------------------------------------
// log

TEST_F(Elementary, LogEqualsTheCLibraryOnPlantedArguments) {
    arguments a;
    for (double v : specials()) {
        a.add(v);
    }
    // One and its neighbours, and the edges of the band about one that the
    // logarithm forms by its own polynomial.
    around(a, 1.0, 2000);
    around(a, 1.0 - 0x1p-4, 50);
    around(a, 1.0 + 0x1.09p-4, 50);
    // Every power of two, the subnormal ones among them, and the subnormals'
    // and the normals' edges.
    for (int e = -1074; e <= 1023; ++e) {
        around(a, std::ldexp(1.0, e), 2);
    }
    // The edges of every subinterval of the table, about each octave's.
    for (std::uint64_t i = 0; i < 128; ++i) {
        for (std::uint64_t octave : {0x3fe6000000000000ULL, 0x0016000000000000ULL,
                                     0x7fe6000000000000ULL - (1ULL << 52)}) {
            around(a, from_bits(octave + (i << 45)), 3);
        }
    }
    // The negatives, which are invalid.
    for (double v : {-1e-300, -0.5, -2.0, -1e300}) {
        a.add(v);
    }
    EXPECT_EQUAL_TO_C_LIBRARY(function::log, a);
}

TEST_F(Elementary, LogEqualsTheCLibraryOnRandomArgumentsOverEveryExponent) {
    words w{104};
    arguments a;
    for (int i = 0; i < (1 << 21); ++i) {
        a.add(w.over(0, 2047));
    }
    // Most of the turbulence model's arguments lie a few decades about one.
    for (int i = 0; i < (1 << 20); ++i) {
        a.add(std::fabs(w.over(1023 - 40, 1023 + 40)));
    }
    EXPECT_EQUAL_TO_C_LIBRARY(function::log, a);
}

// ---------------------------------------------------------------------------
// exp

TEST_F(Elementary, ExpEqualsTheCLibraryOnPlantedArguments) {
    arguments a;
    for (double v : specials()) {
        a.add(v);
    }
    // The bounds of the tiny arguments, of the special case and of the
    // overflow and the underflow, and their neighbours.
    for (double v : {0x1p-54, -0x1p-54, 512.0, -512.0, 1024.0, -1024.0, 709.782712893384,
                     -708.3964185322641, -745.1332191019411, -745.1332191019412,
                     -744.4400719213812, 0.5, -0.5, 1.0, -1.0, 2.0, 10.0, -10.0}) {
        around(a, v, 20);
    }
    // The special case's range densely, where the result is subnormal or
    // near the overflow.
    for (double v = -745.2; v <= -700.0; v += 0.0037) {
        a.add(v);
    }
    for (double v = 700.0; v <= 709.8; v += 0.0007) {
        a.add(v);
    }
    // Multiples of ln2/128, where the table's index turns over.
    for (int k = -137000; k <= 131100; k += 37) {
        around(a, k * 0x1.62e42fefa39efp-8, 1);
    }
    EXPECT_EQUAL_TO_C_LIBRARY(function::exp, a);
}

TEST_F(Elementary, ExpEqualsTheCLibraryOnRandomArgumentsOverEveryExponent) {
    words w{1104};
    arguments a;
    for (int i = 0; i < (1 << 21); ++i) {
        a.add(w.over(0, 2047));
    }
    // The finite results' range, |x| up to 1024.
    for (int i = 0; i < (1 << 21); ++i) {
        a.add(w.over(1023 - 60, 1023 + 9));
    }
    EXPECT_EQUAL_TO_C_LIBRARY(function::exp, a);
}

// ---------------------------------------------------------------------------
// pow

TEST_F(Elementary, PowEqualsTheCLibraryOnPlantedPairs) {
    arguments a;
    std::vector<double> bases = specials();
    for (double v : {2.0, 0.5, 10.0, -2.0, -0.5, -3.0, 3.0, 0.1, -0.1, 7.5, 1e-9, 3e8}) {
        bases.push_back(v);
    }
    std::vector<double> exponents = specials();
    for (double v : {2.0, -2.0, 3.0, -3.0, 0.5, -0.5, 1.5, -1.5, 0.25, 5.0, 11.0, -2.5, 0x1p-70,
                     -0x1p-70, 0x1p-65, 0x1p64, -0x1p64, 0x1p63, std::nextafter(0x1p63, 0.0),
                     0x1p52 + 1.0, 0x1p53, 1e308, -1e308, 1023.0, -1074.0}) {
        exponents.push_back(v);
    }
    for (double x : bases) {
        for (double y : exponents) {
            a.add(x, y);
        }
    }
    // Negative bases with integer exponents, odd and even.
    for (double x = -10.0; x <= -0.1; x += 0.0731) {
        for (double y : {-3.0, -2.0, -1.0, 1.0, 2.0, 3.0, 5.0, 11.0, 4.0}) {
            a.add(x, y);
        }
    }
    // Results near the overflow and in the subnormal range, where the
    // special case scales them.
    for (double y = 1020.0; y <= 1024.0; y += 0.0013) {
        a.add(2.0, y);
        a.add(-2.0, std::round(y));
    }
    for (double y = -1080.0; y <= -1018.0; y += 0.0071) {
        a.add(2.0, y);
        a.add(0.5, -y);
        a.add(-2.0, std::round(y) + 1.0);
    }
    // Subnormal bases.
    for (int e = -1074; e < -1022; ++e) {
        for (double y : {0.5, 0.25, 1.5, -0.5, 1e-3, 3.0}) {
            a.add(std::ldexp(1.0, e) * 1.3, y);
        }
    }
    EXPECT_EQUAL_TO_C_LIBRARY(function::power, a);
}

// The model's exponents (ADR-017 G): the cubes of the wall functions and RNG,
// k^1.5, a speed's square and c_mu^0.25, on bases over the whole range the
// model meets, 1e-12 to 1e8.
TEST_F(Elementary, PowEqualsTheCLibraryOnTheModelsExponentsOverItsRange) {
    arguments a;
    for (double y : {3.0, 1.5, 2.0, 0.25}) {
        for (double x = 1e-12; x < 1e8; x *= 1.000731) {
            a.add(x, y);
        }
    }
    EXPECT_EQUAL_TO_C_LIBRARY(function::power, a);
}

TEST_F(Elementary, PowEqualsTheCLibraryOnRandomPairs) {
    words w{2104};
    arguments a;
    // Bases over every exponent, exponents over a band about one.
    for (int i = 0; i < (1 << 21); ++i) {
        a.add(w.over(0, 2047), w.over(1023 - 12, 1023 + 9));
    }
    // Both over every exponent.
    for (int i = 0; i < (1 << 19); ++i) {
        a.add(w.over(0, 2047), w.over(0, 2047));
    }
    // The cube of random bases over every exponent.
    for (int i = 0; i < (1 << 20); ++i) {
        a.add(w.over(0, 2047), 3.0);
    }
    EXPECT_EQUAL_TO_C_LIBRARY(function::power, a);
}

// ---------------------------------------------------------------------------
// The tests can fail

// CUDA's own functions differ from the C library's on these sets (prompt 98's
// T8 by one unit in the last place), so equal results above are not sets too
// easy to tell anything apart.
TEST_F(Elementary, TheSetsTellCudasOwnFunctionsFromTheCLibrarys) {
    arguments logs;
    arguments exps;
    arguments cubes;
    words w{3104};
    for (int i = 0; i < (1 << 18); ++i) {
        logs.add(std::fabs(w.over(1023 - 40, 1023 + 40)));
        exps.add(w.over(1023 - 60, 1023 + 9));
        cubes.add(std::fabs(w.over(1023 - 40, 1023 + 26)), 3.0);
    }
    EXPECT_GT(compare(function::log, logs, true).differ, 0u);
    EXPECT_GT(compare(function::exp, exps, true).differ, 0u);
    EXPECT_GT(compare(function::power, cubes, true).differ, 0u);
}

TEST_F(Elementary, TheComparisonCountsPairsOfNansApart) {
    // The device's log(-1) is a NaN of the device's and the host's another; a
    // pair of NaNs is counted apart.
    arguments a;
    a.add(-1.0);
    a.add(2.0);
    const outcome o = compare(function::log, a);
    EXPECT_EQ(o.nan_pairs, 1u);
    EXPECT_EQ(o.differ, 0u);
}

TEST(ElementaryRefusal, ArraysOfDifferentLengthsAreRefused) {
    REQUIRE_DEVICE();
    status s;
    auto run = device_resources::create(4 * device_resources::carve_bytes(4), s);
    ASSERT_TRUE(s.ok());
    const device_span x = run->carve(4);
    const device_span y = run->carve(4);
    const device_span out = run->carve(4);
    const device_span short_out{out.data, 3};
    using cfdcore::cuda::elementary::evaluate;
    EXPECT_THROW(evaluate(*run, function::log, x, {}, short_out), std::invalid_argument);
    EXPECT_THROW(evaluate(*run, function::log, x, y, out), std::invalid_argument);
    EXPECT_THROW(evaluate(*run, function::power, x, {}, out), std::invalid_argument);
    EXPECT_THROW(evaluate(*run, function::power, x, device_span{y.data, 3}, out),
                 std::invalid_argument);
    EXPECT_TRUE(evaluate(*run, function::exp, device_span{}, {}, device_span{}).ok());
}

}  // namespace
