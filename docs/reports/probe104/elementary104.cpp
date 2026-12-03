// Prompt 104's comparison of the device form of log, exp and pow with this
// machine's C library (docs/reports/phase6_device_elementary.md, section 1;
// prediction (a)). The host's values are the CPU core's `elementary` functions,
// the C library as the CPU core calls it; the device's are
// cfdcore::cuda::elementary::evaluate, the device form.
//
//   elementary104 captured NAME FUNCTION X.bin [Y.bin]
//   elementary104 random SET COUNT SEED
//
// captured: one of prompt 98's captured sets (raw float64 files).
// random:   COUNT arguments of SET drawn by splitmix64 from SEED, a chunk of
//           2^24 at a time: log_all and exp_all (every exponent field, sign and
//           mantissa uniform), log_positive (the same, positive), exp_finite
//           (|x| from 2^-60 to 2^10, where exp's result is finite and not 1),
//           pow_band (the base over every exponent field, the exponent's from
//           2^-12 to 2^4, both signs), pow_all (both over every exponent field)
//           and pow_cube, pow_three_halves, pow_square, pow_quarter (bases over
//           every exponent field, the model's exponents 3, 1.5, 2 and 0.25).
//
// Prints one JSON object: the values, those that differ, the pairs of NaNs (equal
// by ADR-018 C's rule), the C library's results by class, and the first five
// differences with their arguments' and results' bits.

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

#include "cfdcore/cuda/elementary.hpp"
#include "cfdcore/cuda/run.hpp"
#include "cfdcore/elementary.hpp"

namespace {

using cfdcore::cuda::device_resources;
using cfdcore::cuda::device_span;
using cfdcore::cuda::status;
using cfdcore::cuda::elementary::function;

constexpr std::size_t chunk = std::size_t{1} << 24;

std::uint64_t bits(double x) { return std::bit_cast<std::uint64_t>(x); }
double from_bits(std::uint64_t b) { return std::bit_cast<double>(b); }

struct words {
    std::uint64_t state;
    std::uint64_t next() {
        std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    double over(unsigned low, unsigned high, bool positive = false) {
        std::uint64_t w = next() & 0x800fffffffffffffULL;
        if (positive) {
            w &= 0x000fffffffffffffULL;
        }
        const std::uint64_t exponent = low + (next() % (high - low + 1));
        return from_bits(w | (exponent << 52));
    }
};

struct tally {
    std::size_t values = 0;
    std::size_t differ = 0;
    std::size_t nan_pairs = 0;
    std::size_t normal = 0, subnormal = 0, zero = 0, infinite = 0, nan = 0;
    std::vector<std::string> first;
};

void fail(const status& s, const char* what) {
    if (!s.ok()) {
        std::fprintf(stderr, "%s: %s (%d) %s\n", what, s.call.c_str(), s.error, s.message.c_str());
        std::exit(2);
    }
}

double host_value(function f, double x, double y) {
    switch (f) {
        case function::log:
            return cfdcore::elementary::log(x);
        case function::exp:
            return cfdcore::elementary::exp(x);
        case function::power:
            break;
    }
    return cfdcore::elementary::power(x, y);
}

void compare(device_resources& run, device_span dx, device_span dy, device_span dout,
             function f, const std::vector<double>& x, const std::vector<double>& y,
             tally& t) {
    const std::size_t n = x.size();
    const device_span sx{dx.data, n};
    const device_span sy{dy.data, f == function::power ? n : 0};
    const device_span so{dout.data, n};
    fail(run.upload(sx, x), "upload x");
    if (f == function::power) {
        fail(run.upload(sy, y), "upload y");
    }
    fail(cfdcore::cuda::elementary::evaluate(run, f, sx, sy, so), "evaluate");
    std::vector<double> got(n);
    fail(run.download(so, got), "download");
    for (std::size_t i = 0; i < n; ++i) {
        const double want = host_value(f, x[i], f == function::power ? y[i] : 0.0);
        switch (std::fpclassify(want)) {
            case FP_NORMAL:
                ++t.normal;
                break;
            case FP_SUBNORMAL:
                ++t.subnormal;
                break;
            case FP_ZERO:
                ++t.zero;
                break;
            case FP_INFINITE:
                ++t.infinite;
                break;
            default:
                ++t.nan;
                break;
        }
        ++t.values;
        if (std::isnan(want) && std::isnan(got[i])) {
            ++t.nan_pairs;
            continue;
        }
        if (bits(want) != bits(got[i])) {
            if (t.first.size() < 5) {
                char text[256];
                std::snprintf(text, sizeof text,
                              "{\"x\": \"%016llx\", \"y\": \"%016llx\", \"c_library\": "
                              "\"%016llx\", \"device\": \"%016llx\"}",
                              static_cast<unsigned long long>(bits(x[i])),
                              static_cast<unsigned long long>(
                                  f == function::power ? bits(y[i]) : 0),
                              static_cast<unsigned long long>(bits(want)),
                              static_cast<unsigned long long>(bits(got[i])));
                t.first.emplace_back(text);
            }
            ++t.differ;
        }
    }
}

std::vector<double> read(const char* path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        std::fprintf(stderr, "cannot read %s\n", path);
        std::exit(2);
    }
    const std::streamsize bytes = in.tellg();
    std::vector<double> out(static_cast<std::size_t>(bytes) / sizeof(double));
    in.seekg(0);
    in.read(reinterpret_cast<char*>(out.data()), bytes);
    return out;
}

function function_of(std::string_view name) {
    if (name == "log") {
        return function::log;
    }
    if (name == "exp") {
        return function::exp;
    }
    if (name == "pow") {
        return function::power;
    }
    std::fprintf(stderr, "no function %s\n", std::string(name).c_str());
    std::exit(2);
}

void print(std::string_view kind, std::string_view name, std::string_view f, const tally& t,
           double seconds) {
    std::printf(
        "{\"kind\": \"%s\", \"set\": \"%s\", \"function\": \"%s\", \"values\": %zu, "
        "\"differ\": %zu, \"nan_pairs\": %zu, \"results\": {\"normal\": %zu, \"subnormal\": "
        "%zu, \"zero\": %zu, \"infinite\": %zu, \"nan\": %zu}, \"seconds\": %.3f, \"first\": [",
        std::string(kind).c_str(), std::string(name).c_str(), std::string(f).c_str(), t.values,
        t.differ, t.nan_pairs, t.normal, t.subnormal, t.zero, t.infinite, t.nan, seconds);
    for (std::size_t k = 0; k < t.first.size(); ++k) {
        std::printf("%s%s", k == 0 ? "" : ", ", t.first[k].c_str());
    }
    std::printf("]}\n");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: elementary104 captured NAME FUNCTION X.bin [Y.bin] | random SET COUNT SEED\n");
        return 2;
    }
    status s;
    auto run = device_resources::create(3 * device_resources::carve_bytes(chunk), s);
    fail(s, "create");
    const device_span dx = run->carve(chunk), dy = run->carve(chunk), dout = run->carve(chunk);
    const std::string_view kind = argv[1];
    tally t;
    const auto started = std::chrono::steady_clock::now();
    if (kind == "captured") {
        const function f = function_of(argv[3]);
        const std::vector<double> x = read(argv[4]);
        const std::vector<double> y = argc > 5 ? read(argv[5]) : std::vector<double>{};
        for (std::size_t at = 0; at < x.size(); at += chunk) {
            const std::size_t end = std::min(x.size(), at + chunk);
            const std::vector<double> cx(x.begin() + static_cast<std::ptrdiff_t>(at),
                                         x.begin() + static_cast<std::ptrdiff_t>(end));
            std::vector<double> cy;
            if (f == function::power) {
                cy.assign(y.begin() + static_cast<std::ptrdiff_t>(at),
                          y.begin() + static_cast<std::ptrdiff_t>(end));
            }
            compare(*run, dx, dy, dout, f, cx, cy, t);
        }
        const double seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        print(kind, argv[2], argv[3], t, seconds);
        return 0;
    }
    if (kind != "random" || argc != 5) {
        std::fprintf(stderr, "usage: elementary104 random SET COUNT SEED\n");
        return 2;
    }
    const std::string_view set = argv[2];
    const std::size_t count = std::strtoull(argv[3], nullptr, 10);
    words w{std::strtoull(argv[4], nullptr, 10)};
    function f = function::power;
    std::string_view fname = "pow";
    if (set.starts_with("log")) {
        f = function::log;
        fname = "log";
    } else if (set.starts_with("exp")) {
        f = function::exp;
        fname = "exp";
    }
    std::vector<double> x;
    std::vector<double> y;
    for (std::size_t done = 0; done < count;) {
        const std::size_t n = std::min(chunk, count - done);
        x.resize(n);
        y.resize(f == function::power ? n : 0);
        for (std::size_t i = 0; i < n; ++i) {
            if (set == "log_all" || set == "exp_all") {
                x[i] = w.over(0, 2047);
            } else if (set == "log_positive") {
                x[i] = w.over(0, 2047, true);
            } else if (set == "exp_finite") {
                x[i] = w.over(1023 - 60, 1023 + 9);
            } else if (set == "pow_band") {
                x[i] = w.over(0, 2047);
                y[i] = w.over(1023 - 12, 1023 + 3);
            } else if (set == "pow_all") {
                x[i] = w.over(0, 2047);
                y[i] = w.over(0, 2047);
            } else if (set == "pow_cube" || set == "pow_three_halves" || set == "pow_square" ||
                       set == "pow_quarter") {
                x[i] = w.over(0, 2047);
                y[i] = set == "pow_cube" ? 3.0
                       : set == "pow_three_halves" ? 1.5
                       : set == "pow_square" ? 2.0
                                             : 0.25;
            } else {
                std::fprintf(stderr, "no set %s\n", std::string(set).c_str());
                return 2;
            }
        }
        compare(*run, dx, dy, dout, f, x, y, t);
        done += n;
    }
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    print(kind, set, fname, t, seconds);
    return 0;
}
