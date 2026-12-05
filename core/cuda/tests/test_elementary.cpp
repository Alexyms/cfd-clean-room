// The device form of the C library's log, exp and pow (elementary.hpp; prompt
// 104, CTest label `cuda`), bit for bit the CPU core's `elementary` functions,
// which call this machine's C library, on planted arguments and on random ones
// over the whole exponent range. Prompt 98's captured arguments and the 10^8
// random arguments a function are compared in the probe
// (docs/reports/probe104/), whose inputs are records, not files of the
// repository. Prompt 105 adds test 104's constructed and dense sets and the
// count of the fused instructions on both sides.
//
// "Equal" is the 64 bits equal, or both values NaNs: the device writes its own
// NaN where the host writes another (ADR-018 C, round 1 of prompt 103). The
// NaN pairs are counted apart, so that the rule hides nothing.

#include <dlfcn.h>
#include <gtest/gtest.h>
#include <unistd.h>

#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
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
// Sets that pin what drawn arguments rarely reach (test 104, S1; prompt 105's
// section 0): the logarithm's band about one, the exponential's shift at its
// ties, the power's early return for huge exponents and bases near one. Each
// tells the device form from one planted at a rule or a fusion site that the
// sets above pass (docs/reports/phase6_device_flow.md, section 0).

// log's band about one, which its own polynomial forms: arguments uniform over
// its doubles. The band's two edges move under a plant of either by a small
// fraction of it, and three of the polynomial's fusions and the final one
// (`y = fma(poly, r3, lo)`) change some hundreds of these results.
TEST_F(Elementary, LogEqualsTheCLibraryDenselyOverItsBandAboutOne) {
    constexpr std::uint64_t low = 0x3fee000000000000ULL;
    constexpr std::uint64_t high = 0x3ff1090000000000ULL;
    words w{5104};
    arguments a;
    for (int i = 0; i < (1 << 24); ++i) {
        a.add(from_bits(low + w.next() % (high - low)));
    }
    EXPECT_EQUAL_TO_C_LIBRARY(function::log, a);
}

// Arguments of the band on which the polynomial's outer fusion, `poly =
// fma(r3, middle, ...)`, decides the last bit: the 22 that a device form with
// it left apart got wrong among about 10^9 drawn over the band (prompt 105,
// results/builder105/search306.txt), each with its neighbours.
TEST_F(Elementary, LogEqualsTheCLibraryWhereThePolynomialsOuterFusionDecides) {
    constexpr std::uint64_t decided[] = {
        0x3ff101765e3c92bbULL, 0x3ff1004969e65ec7ULL, 0x3fee79dc908e78b3ULL,
        0x3ff0e5e7d3f9d1deULL, 0x3ff0db6547396a71ULL, 0x3ff0ef17461a9497ULL,
        0x3ff0f54483f1a0ddULL, 0x3fee6ad43a46e0dfULL, 0x3fef1b9ed76762d4ULL,
        0x3fee4c2555d52f09ULL, 0x3fee30085ffb8793ULL, 0x3fee5e48d4e1adffULL,
        0x3fee2b1e11157b66ULL, 0x3fee21d5a27f0ef1ULL, 0x3ff0ecf5ef0eb4a4ULL,
        0x3fee82d00ffcf38bULL, 0x3fee68fc2dbcec3fULL, 0x3ff10297c9f570eeULL,
        0x3fee25d51280dc6aULL, 0x3ff0fa532fbb4e60ULL, 0x3fee03a54325db0fULL,
        0x3fee7ada307fdb6aULL,
    };
    arguments a;
    for (std::uint64_t b : decided) {
        around(a, from_bits(b), 4);
    }
    EXPECT_EQUAL_TO_C_LIBRARY(function::log, a);
}

// exp's ties: every x near (n + 1/2) ln2 / 128 whose product with 128 / ln2,
// rounded, is exactly n + 1/2 while the exact product is not. The fused shift
// `kd = fma(InvLn2N, x, Shift)` rounds the exact product and an unfused one the
// rounded product, so the two take different table entries on them; so does a
// constant of N / ln2 one unit off in its last place.
std::vector<double> exp_ties() {
    constexpr double inv_ln2_n = 0x1.71547652b82fep7;
    std::vector<double> out;
    for (long n = -137700; n <= 131200; ++n) {
        const double half = static_cast<double>(n) + 0.5;
        double x = half / inv_ln2_n;
        for (int k = 0; k < 12; ++k) {
            x = std::nextafter(x, -inf);
        }
        for (int k = 0; k < 25; ++k, x = std::nextafter(x, inf)) {
            const volatile double product = inv_ln2_n * x;
            if (product == half && std::fma(inv_ln2_n, x, -half) != 0.0) {
                out.push_back(x);
            }
        }
    }
    return out;
}

TEST_F(Elementary, ExpEqualsTheCLibraryOnTheShiftsTies) {
    arguments a;
    for (double x : exp_ties()) {
        a.add(x);
    }
    EXPECT_GT(a.x.size(), 200000u);
    EXPECT_EQUAL_TO_C_LIBRARY(function::exp, a);
}

// The same ties reached through pow: base 2, whose logarithm pow forms as ln 2
// to the nearest double, and each y whose product with it is one of exp's ties.
TEST_F(Elementary, PowEqualsTheCLibraryOnTheShiftsTies) {
    constexpr double ln2 = 0x1.62e42fefa39efp-1;
    arguments a;
    for (double target : exp_ties()) {
        double y = target / ln2;
        for (int k = 0; k < 6; ++k) {
            y = std::nextafter(y, -inf);
        }
        for (int k = 0; k < 13; ++k, y = std::nextafter(y, inf)) {
            const volatile double product = y * ln2;
            if (product == target) {
                a.add(2.0, y);
            }
        }
    }
    EXPECT_GT(a.x.size(), 100000u);
    EXPECT_EQUAL_TO_C_LIBRARY(function::power, a);
}

// The bases nearest one with |y| from 2^59 to 2^66, about the bound from which
// pow returns early for a huge exponent (2^63): a bound moved to 2^62 replaces
// tens of thousands of these finite results by zero or an infinity.
TEST_F(Elementary, PowEqualsTheCLibraryOnBasesNearestOneWithHugeExponents) {
    words w{6104};
    arguments a;
    for (int i = 0; i < (1 << 21); ++i) {
        const double step = (w.next() & 1) != 0 ? 0x1p-52 : -0x1p-53;
        const double x = 1.0 + step * static_cast<double>(1 + w.next() % 6);
        a.add(x, std::fabs(w.over(0x43a, 0x440)) * ((w.next() & 1) != 0 ? 1.0 : -1.0));
    }
    EXPECT_EQUAL_TO_C_LIBRARY(function::power, a);
}

// Bases near one, 1 + r with |r| from 2^-54 to 2^-1, and y = t / log(x) with t
// over the finite results' range: where pow's low part `lo = fma(ar3, p, ...)`
// decides the last bit of some hundreds of results.
TEST_F(Elementary, PowEqualsTheCLibraryOnBasesNearOneWithFiniteResults) {
    words w{7104};
    arguments a;
    for (int i = 0; i < (1 << 23); ++i) {
        double x = 1.0;
        while (x == 1.0) {
            const double r = std::fabs(w.over(1023 - 54, 1023 - 1));
            x = (w.next() & 1) != 0 ? 1.0 + r : 1.0 - r;
        }
        const double t = -745.0 + 1455.0 * (static_cast<double>(w.next() >> 11) * 0x1p-53);
        a.add(x, t / cfdcore::elementary::log(x));
    }
    EXPECT_EQUAL_TO_C_LIBRARY(function::power, a);
}

// ---------------------------------------------------------------------------
// The fused multiply-adds, counted (review 104 S2; prompt 105's section 0)
//
// The device form fuses where this machine's C library fuses: an explicit
// `__fma_rn` at each fused instruction of the library's FMA variants and every
// other operation rounded on its own (phase6_device_elementary.md, T3). These
// tests count both, so that a fusion moved by an edit or by a compiler fails a
// test. The device's count is the DFMA instructions of each evaluate kernel in
// this executable's SASS, less those of the divisions it holds (log's invalid
// operation; pow's and its reciprocal 1 / x^2), counted in two kernels of
// test_kernels.cu under the same flags. The library's count is the fused
// instructions (vfmadd, vfmsub, vfnmadd, vfnmsub on doubles) reachable from the
// entry of the variant this process calls, which the wrapper's PLT slot names.

// The counts of record: glibc 2.39's FMA variants on this machine (prompt
// 104's T3).
constexpr int recorded_log = 23;
constexpr int recorded_exp = 9;
constexpr int recorded_pow = 21;

// A command's standard output, or empty when it cannot run.
std::string output_of(const std::string& command) {
    std::string out;
    FILE* pipe = ::popen(command.c_str(), "r");
    if (pipe == nullptr) {
        return out;
    }
    char buffer[4096];
    std::size_t got = 0;
    while ((got = std::fread(buffer, 1, sizeof buffer, pipe)) > 0) {
        out.append(buffer, got);
    }
    ::pclose(pipe);
    return out;
}

// The variant of `name` this process calls: the library's file and the
// variant's offset in it, or an empty file where it is not found.
struct variant {
    std::string file;
    std::uintptr_t offset = 0;
};

variant variant_of(const char* name) {
    variant out;
    void* handle = ::dlopen("libm.so.6", RTLD_NOW);
    if (handle == nullptr) {
        return out;
    }
    const auto* wrapper = static_cast<const unsigned char*>(::dlsym(handle, name));
    Dl_info info{};
    if (wrapper == nullptr || ::dladdr(wrapper, &info) == 0) {
        return out;
    }
    const auto base = reinterpret_cast<std::uintptr_t>(info.dli_fbase);
    // The wrapper's jump to a PLT entry (endbr64, then jmp *disp(%rip)) within
    // its first 0x40 bytes, and the slot the entry reads.
    for (int at = 0; at < 0x40; ++at) {
        const unsigned char* p = wrapper + at;
        if (p[0] != 0xe9 && p[0] != 0xe8) {
            continue;
        }
        std::int32_t rel = 0;
        std::memcpy(&rel, p + 1, sizeof rel);
        const auto target = reinterpret_cast<std::uintptr_t>(p + 5) + static_cast<std::intptr_t>(rel);
        if (target <= base || target - base >= 0x20000) {
            continue;
        }
        const auto* e = reinterpret_cast<const unsigned char*>(target);
        if (e[0] != 0xf3 || e[1] != 0x0f || e[2] != 0x1e || e[3] != 0xfa || e[4] != 0xff ||
            e[5] != 0x25) {
            continue;
        }
        std::int32_t disp = 0;
        std::memcpy(&disp, e + 6, sizeof disp);
        const std::uintptr_t slot = target + 10 + static_cast<std::intptr_t>(disp);
        std::uintptr_t entry = 0;
        std::memcpy(&entry, reinterpret_cast<const void*>(slot), sizeof entry);
        out.file = info.dli_fname;
        out.offset = entry - base;
        return out;
    }
    return out;
}

// The fused instructions reachable from a variant's entry, following its
// branches inside the 4 KiB after it and stopping at a return or a jump out:
// the variants share their pages with other functions and hold no symbol, so
// what is reachable is what is theirs.
int library_fused(const variant& v) {
    std::ostringstream command;
    command << CFDCORE_OBJDUMP << " -d --no-show-raw-insn --start-address=0x" << std::hex
            << v.offset << " --stop-address=0x" << v.offset + 0x1000 << " " << v.file;
    const std::string text = output_of(command.str());
    std::map<std::uintptr_t, std::pair<std::string, std::string>> code;
    std::istringstream lines(text);
    std::string line;
    const std::regex instruction(R"(^\s+([0-9a-f]+):\s+(\S+)\s*(.*)$)");
    std::smatch m;
    while (std::getline(lines, line)) {
        if (std::regex_match(line, m, instruction)) {
            code[std::stoull(m[1].str(), nullptr, 16)] = {m[2].str(), m[3].str()};
        }
    }
    const std::regex fused(R"(^vf(n?)m(add|sub)\d{3}sd$)");
    std::set<std::uintptr_t> seen;
    std::vector<std::uintptr_t> todo{v.offset};
    int count = 0;
    while (!todo.empty()) {
        auto at = code.find(todo.back());
        todo.pop_back();
        while (at != code.end() && seen.insert(at->first).second) {
            const std::string& op = at->second.first;
            if (std::regex_match(op, fused)) {
                ++count;
            }
            if (op == "ret" || op == "ud2" || op == "hlt") {
                break;
            }
            if (op[0] == 'j') {
                const std::string& operand = at->second.second;
                if (!operand.empty() && std::isxdigit(static_cast<unsigned char>(operand[0]))) {
                    const std::uintptr_t target = std::stoull(operand, nullptr, 16);
                    if (code.contains(target)) {
                        todo.push_back(target);
                    }
                }
                if (op == "jmp") {
                    break;
                }
            }
            ++at;
        }
    }
    return count;
}

// The DFMA instructions of each kernel in this executable's SASS, by the
// kernel's mangled name.
std::map<std::string, int> device_dfma() {
    // This process's executable, resolved here: the shell `popen` starts would
    // read /proc/self as its own.
    char self[4096] = {};
    const ssize_t length = ::readlink("/proc/self/exe", self, sizeof self - 1);
    if (length <= 0) {
        return {};
    }
    const std::string text =
        output_of(std::string(CFDCORE_CUOBJDUMP) + " -sass '" + std::string(self, length) + "'");
    std::map<std::string, int> out;
    std::istringstream lines(text);
    std::string line;
    std::string kernel;
    const std::regex function(R"(Function : (\S+))");
    const std::regex dfma(R"(/\*[0-9a-f]{4}\*/\s+(@!?P\d\s+)?DFMA\b)");
    std::smatch m;
    while (std::getline(lines, line)) {
        if (std::regex_search(line, m, function)) {
            kernel = m[1].str();
            out[kernel] = 0;
        } else if (!kernel.empty() && std::regex_search(line, dfma)) {
            ++out[kernel];
        }
    }
    return out;
}

// The count of the one kernel whose name holds `tag`, or -1 where none or
// several do.
int count_of(const std::map<std::string, int>& counts, const std::string& tag) {
    int found = -1;
    for (const auto& [name, count] : counts) {
        if (name.find(tag) != std::string::npos) {
            if (found >= 0) {
                return -1;
            }
            found = count;
        }
    }
    return found;
}

struct fused_counts {
    int log = -1;
    int exp = -1;
    int pow = -1;
};

fused_counts device_fused() {
    const std::map<std::string, int> counts = device_dfma();
    const int division = count_of(counts, "fused_division_kernel");
    const int reciprocal = count_of(counts, "fused_reciprocal_kernel");
    fused_counts out;
    if (division < 0 || reciprocal < 0) {
        return out;
    }
    const int log = count_of(counts, "evaluate_kernelILNS1_8functionE0E");
    const int exp = count_of(counts, "evaluate_kernelILNS1_8functionE1E");
    const int pow = count_of(counts, "evaluate_kernelILNS1_8functionE2E");
    out.log = log < 0 ? -1 : log - division;
    out.exp = exp;
    out.pow = pow < 0 ? -1 : pow - division - reciprocal;
    return out;
}

fused_counts library_counts() {
    fused_counts out;
    for (auto [name, to] : {std::pair{"log", &out.log}, std::pair{"exp", &out.exp},
                            std::pair{"pow", &out.pow}}) {
        const variant v = variant_of(name);
        *to = v.file.empty() ? -1 : library_fused(v);
    }
    return out;
}

// The installed library still fuses as it did when the device form was
// written; where it does not, this test names the function, and the device
// form is the old library's (ADR-018 D: compared on the machine of record).
TEST_F(Elementary, TheInstalledCLibraryFusesAsRecorded) {
    const fused_counts library = library_counts();
    EXPECT_EQ(library.log, recorded_log)
        << "the installed C library's log variant now holds " << library.log
        << " fused instructions, not the recorded " << recorded_log;
    EXPECT_EQ(library.exp, recorded_exp)
        << "the installed C library's exp variant now holds " << library.exp
        << " fused instructions, not the recorded " << recorded_exp;
    EXPECT_EQ(library.pow, recorded_pow)
        << "the installed C library's pow variant now holds " << library.pow
        << " fused instructions, not the recorded " << recorded_pow;
}

TEST_F(Elementary, TheDeviceFormFusesAsTheCLibraryDoes) {
    const fused_counts device = device_fused();
    const fused_counts library = library_counts();
    EXPECT_EQ(device.log, library.log) << "log: device " << device.log;
    EXPECT_EQ(device.exp, library.exp) << "exp: device " << device.exp;
    EXPECT_EQ(device.pow, library.pow) << "pow: device " << device.pow;
    EXPECT_EQ(device.log, recorded_log);
    EXPECT_EQ(device.exp, recorded_exp);
    EXPECT_EQ(device.pow, recorded_pow);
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
