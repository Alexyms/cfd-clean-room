// Prompt 98, item 3: parity on the device, measured (docs/reports/phase6_cuda_design.md).
//
//   parity98 MANIFEST OUT.json
//
// The host side, built by the host compiler under the core's flags and linked
// with the CPU core, compares each device result with the CPU core's on the same
// inputs, bit for bit. The device side (kernels98.cu) is linked in one of two
// builds, named in the output: the core's CUDA flags (--fmad=false) or nvcc's
// default contraction (--fmad=true).
//
// MANIFEST has one set per line, its arrays raw little-endian float64 files:
//
//   faces NAME N C_UP C_C C_D QUICK REFERENCE   the reference's arguments and result
//   function NAME log|pow|exp N X [Y]           the arguments the reference handed
//   reduce NAME N ROW A B                       two arrays and a block length
//
// Planted sets are added by the program itself: face values with ties, signed
// zeros, a zero downstream difference, NaN and infinities; reductions of every
// length from 1 to 300 under several blocks, and of the four grids' cell counts
// by rows, whose terms cancel. The four grids' reductions are also timed: the
// fixed order, CUB's DeviceReduce::Sum and a tree of warp shuffles.

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "cfdcore/elementary.hpp"
#include "cfdcore/reduce.hpp"
#include "cfdcore/scalar.hpp"
#include "kernels98.hpp"

namespace {

std::vector<double> read_doubles(const std::string& path, std::size_t n) {
    std::ifstream file(path, std::ios::binary);
    std::vector<double> out(n);
    file.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(n * sizeof(double)));
    if (!file || file.peek() != std::char_traits<char>::eof()) {
        std::fprintf(stderr, "parity98: %s does not hold %zu doubles\n", path.c_str(), n);
        std::exit(1);
    }
    return out;
}

bool same_bits(double a, double b) {
    return std::bit_cast<std::uint64_t>(a) == std::bit_cast<std::uint64_t>(b);
}

// A difference in units in the last place of the CPU core's value: the gap to
// the next double above its magnitude.
double ulps(double device, double host) {
    if (same_bits(device, host)) {
        return 0.0;
    }
    if (!std::isfinite(device) || !std::isfinite(host)) {
        return std::numeric_limits<double>::infinity();
    }
    const double magnitude = std::fabs(host);
    const double gap = std::nextafter(magnitude, std::numeric_limits<double>::infinity()) - magnitude;
    return std::fabs(device - host) / gap;
}

// The comparison of two arrays: how many differ in any bit, and by how many units.
struct comparison {
    std::size_t values = 0;
    std::size_t differ = 0;
    std::size_t one_ulp = 0;
    std::size_t two_ulps = 0;
    std::size_t more = 0;
    double largest_ulps = 0.0;
    std::size_t first_index = 0;
    double first_device = 0.0;
    double first_host = 0.0;
};

comparison compare(const std::vector<double>& device, const std::vector<double>& host) {
    comparison c;
    c.values = host.size();
    for (std::size_t i = 0; i < host.size(); ++i) {
        const double u = ulps(device[i], host[i]);
        if (u == 0.0) {
            continue;
        }
        if (c.differ == 0) {
            c.first_index = i;
            c.first_device = device[i];
            c.first_host = host[i];
        }
        ++c.differ;
        if (u <= 1.0) {
            ++c.one_ulp;
        } else if (u <= 2.0) {
            ++c.two_ulps;
        } else {
            ++c.more;
        }
        c.largest_ulps = std::max(c.largest_ulps, u);
    }
    return c;
}

std::string number(double x) {
    if (std::isnan(x)) {
        return "\"nan\"";
    }
    if (std::isinf(x)) {
        return x > 0 ? "\"inf\"" : "\"-inf\"";
    }
    char buffer[64];
    std::snprintf(buffer, sizeof buffer, "%.17g", x);
    return buffer;
}

std::string json(const comparison& c) {
    std::ostringstream s;
    s << "\"values\": " << c.values << ", \"differ\": " << c.differ << ", \"one_ulp\": " << c.one_ulp
      << ", \"two_ulps\": " << c.two_ulps << ", \"more\": " << c.more
      << ", \"largest_ulps\": " << number(c.largest_ulps);
    if (c.differ > 0) {
        s << ", \"first\": {\"index\": " << c.first_index << ", \"device\": " << number(c.first_device)
          << ", \"host\": " << number(c.first_host) << "}";
    }
    return s.str();
}

std::vector<std::string> results;

void faces_set(const std::string& name, const std::vector<double>& up, const std::vector<double>& cc,
               const std::vector<double>& cd, const std::vector<double>& quick,
               const std::vector<double>* reference) {
    const std::size_t n = up.size();
    std::vector<double> host(n), device(n);
    cfdcore::scalar::limited_face_values(up, cc, cd, quick, host);
    probe98::limited_face_values(up, cc, cd, quick, device);
    std::ostringstream s;
    s << "{\"kind\": \"faces\", \"name\": \"" << name << "\", " << json(compare(device, host));
    if (reference != nullptr) {
        // The CPU core against the reference's own result, which the capture kept:
        // the capture's check, zero by the parity module's tests.
        s << ", \"core_against_reference_differ\": " << compare(host, *reference).differ;
    }
    s << "}";
    results.push_back(s.str());
}

void function_set(const std::string& name, const std::string& kind, const std::vector<double>& x,
                  const std::vector<double>& y) {
    const std::size_t n = x.size();
    std::vector<double> host(n), device(n);
    probe98::function f = probe98::function::log;
    for (std::size_t i = 0; i < n; ++i) {
        if (kind == "log") {
            host[i] = cfdcore::elementary::log(x[i]);
        } else if (kind == "pow") {
            host[i] = cfdcore::elementary::power(x[i], y[i]);
            f = probe98::function::pow;
        } else {
            host[i] = cfdcore::elementary::exp(x[i]);
            f = probe98::function::exp;
        }
    }
    probe98::elementary(f, x, y, device);
    results.push_back("{\"kind\": \"function\", \"name\": \"" + name + "\", \"function\": \"" + kind +
                      "\", " + json(compare(device, host)) + "}");
}

// One array pair under one block: the fixed-order dot product and the pairwise
// sum of `a`, each against the CPU core's.
void reduce_set(const std::string& name, const std::vector<double>& a, const std::vector<double>& b,
                std::size_t row, bool timed) {
    const double host_dot = cfdcore::reduce::blocked_dot(a, b, row);
    const double host_sum = cfdcore::reduce::pairwise_sum(a);
    const double device_dot = probe98::fixed_order(probe98::plan_of(a.size(), row), a, b);
    const double device_sum = probe98::fixed_order(probe98::plan_of(a.size(), a.size()), a, {});
    std::ostringstream s;
    s << "{\"kind\": \"reduce\", \"name\": \"" << name << "\", \"n\": " << a.size()
      << ", \"row\": " << row << ", \"dot_same\": " << (same_bits(device_dot, host_dot) ? "true" : "false")
      << ", \"sum_same\": " << (same_bits(device_sum, host_sum) ? "true" : "false")
      << ", \"host_dot\": " << number(host_dot) << ", \"device_dot\": " << number(device_dot)
      << ", \"host_sum\": " << number(host_sum) << ", \"device_sum\": " << number(device_sum);
    if (timed) {
        const auto fixed_dot = probe98::time_fixed_order(probe98::plan_of(a.size(), row), a, b);
        const auto fixed_sum = probe98::time_fixed_order(probe98::plan_of(a.size(), a.size()), a, {});
        const auto cub = probe98::time_cub_sum(a);
        const auto tree = probe98::time_tree_dot(a, b);
        s << ", \"seconds\": {\"fixed_dot\": " << number(fixed_dot.seconds)
          << ", \"fixed_sum\": " << number(fixed_sum.seconds) << ", \"cub_sum\": " << number(cub.seconds)
          << ", \"tree_dot\": " << number(tree.seconds) << "}"
          << ", \"graph_seconds\": {\"fixed_dot\": " << number(fixed_dot.graph_seconds)
          << ", \"fixed_sum\": " << number(fixed_sum.graph_seconds)
          << ", \"cub_sum\": " << number(cub.graph_seconds)
          << ", \"tree_dot\": " << number(tree.graph_seconds) << "}"
          << ", \"timed_results_same\": {\"fixed_dot\": "
          << (same_bits(fixed_dot.result, host_dot) ? "true" : "false")
          << ", \"fixed_sum\": " << (same_bits(fixed_sum.result, host_sum) ? "true" : "false")
          << ", \"cub_sum\": " << (same_bits(cub.result, host_sum) ? "true" : "false")
          << ", \"tree_dot\": " << (same_bits(tree.result, host_dot) ? "true" : "false") << "}"
          << ", \"tree_relative\": {\"cub_sum\": "
          << number(std::fabs(cub.result - host_sum) / std::fabs(host_sum))
          << ", \"tree_dot\": " << number(std::fabs(tree.result - host_dot) / std::fabs(host_dot))
          << "}";
    }
    s << "}";
    results.push_back(s.str());
}

// Terms that cancel: mixed signs over twelve decades, so that the order of the
// additions shows in the last bits.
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

void planted_faces() {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    const std::vector<double> special = {0.0, -0.0, 1.0, -1.0, 0.5, 2.0, 1e-300, -1e-300, 1e300, nan, inf, -inf};
    std::vector<double> up, cc, cd, quick;
    // Every combination of the special values, which holds the ties, the signed
    // zeros, the zero downstream difference and the non-finite values.
    for (double a : special) {
        for (double b : special) {
            for (double c : special) {
                for (double d : special) {
                    up.push_back(a);
                    cc.push_back(b);
                    cd.push_back(c);
                    quick.push_back(d);
                }
            }
        }
    }
    faces_set("planted special values", up, cc, cd, quick, nullptr);
    std::mt19937_64 engine(98);
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    const std::size_t n = 1 << 20;
    up.assign(n, 0.0);
    cc.assign(n, 0.0);
    cd.assign(n, 0.0);
    quick.assign(n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        up[i] = unit(engine);
        cc[i] = unit(engine);
        cd[i] = unit(engine);
        // QUICK's value between the cells', as a smooth field gives it.
        quick[i] = cc[i] + (cd[i] - cc[i]) * (0.375 + 0.25 * unit(engine));
    }
    faces_set("planted random fields", up, cc, cd, quick, nullptr);
}

void planted_reductions() {
    for (std::size_t n = 1; n <= 300; ++n) {
        const auto a = cancelling(n, 1000 + n);
        const auto b = cancelling(n, 5000 + n);
        for (std::size_t row : {std::size_t{1}, std::size_t{7}, std::size_t{8}, std::size_t{17},
                                std::size_t{128}, std::size_t{129}, n}) {
            reduce_set("planted length " + std::to_string(n), a, b, row, false);
        }
    }
    const std::pair<std::size_t, std::size_t> grids[] = {{80, 30}, {160, 60}, {320, 120}, {640, 240}};
    for (const auto& [nx, ny] : grids) {
        const auto a = cancelling(nx * ny, nx);
        const auto b = cancelling(nx * ny, ny);
        reduce_set("planted " + std::to_string(nx) + "x" + std::to_string(ny), a, b, nx, true);
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: parity98 MANIFEST OUT.json\n");
        return 1;
    }
    std::ifstream manifest(argv[1]);
    std::string line;
    while (std::getline(manifest, line)) {
        std::istringstream in(line);
        std::string kind, name;
        in >> kind >> name;
        if (kind.empty()) {
            continue;
        }
        if (kind == "faces") {
            std::size_t n = 0;
            std::string p[5];
            in >> n >> p[0] >> p[1] >> p[2] >> p[3] >> p[4];
            const auto reference = read_doubles(p[4], n);
            faces_set(name, read_doubles(p[0], n), read_doubles(p[1], n), read_doubles(p[2], n),
                      read_doubles(p[3], n), &reference);
        } else if (kind == "function") {
            std::string f, px, py;
            std::size_t n = 0;
            in >> f >> n >> px >> py;
            const auto x = read_doubles(px, n);
            function_set(name, f, x, py.empty() ? std::vector<double>(n, 0.0) : read_doubles(py, n));
        } else if (kind == "reduce") {
            std::size_t n = 0, row = 0;
            std::string pa, pb;
            in >> n >> row >> pa >> pb;
            reduce_set(name, read_doubles(pa, n), read_doubles(pb, n), row, true);
        } else {
            std::fprintf(stderr, "parity98: unknown set %s\n", kind.c_str());
            return 1;
        }
    }
    planted_faces();
    planted_reductions();
    std::ofstream out(argv[2]);
    out << "{\"build\": \"" << probe98::build_name() << "\", \"sets\": [\n";
    for (std::size_t i = 0; i < results.size(); ++i) {
        out << " " << results[i] << (i + 1 < results.size() ? ",\n" : "\n");
    }
    out << "]}\n";
    return 0;
}
