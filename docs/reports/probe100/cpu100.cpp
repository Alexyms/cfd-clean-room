// Prompt 100: the CPU core's kernels timed, built against one tree of the core
// (CMakeLists.txt's CPU100_CORE), so that the same program measures the core
// before the shared mark (CFDCORE_SHARED) and after it in one session.
//
//   cpu100 FACES_DIR OUT.json
//
// The kernels: scalar::limited_face_values on T7's 763,600 captured faces
// (lanes::select through np_minimum and np_maximum), and scalar::implicit_step
// by Jacobi on a 320x120 system (lanes::keep in every sweep). Each is timed by
// the host's steady clock, the median of repeats after a warm-up; its result's
// bits are hashed, so that the two builds' results can be compared.

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "cfdcore/layout.hpp"
#include "cfdcore/scalar.hpp"

namespace {

std::vector<double> read_doubles(const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        std::fprintf(stderr, "cpu100: cannot read %s\n", path.c_str());
        std::exit(1);
    }
    const auto bytes = static_cast<std::size_t>(file.tellg());
    std::vector<double> out(bytes / sizeof(double));
    file.seekg(0);
    file.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(bytes));
    return out;
}

// FNV-1a over the values' bits.
std::uint64_t hash_of(const std::vector<double>& values) {
    std::uint64_t h = 1469598103934665603ULL;
    for (const double v : values) {
        h ^= std::bit_cast<std::uint64_t>(v);
        h *= 1099511628211ULL;
    }
    return h;
}

template <typename Work>
std::vector<double> timed(Work&& work, int repeats) {
    for (int k = 0; k < 3; ++k) {
        work();
    }
    std::vector<double> out;
    for (int k = 0; k < repeats; ++k) {
        const auto t0 = std::chrono::steady_clock::now();
        work();
        const auto t1 = std::chrono::steady_clock::now();
        out.push_back(std::chrono::duration<double>(t1 - t0).count());
    }
    return out;
}

std::string times(std::vector<double> t) {
    std::sort(t.begin(), t.end());
    std::ostringstream s;
    s.precision(6);
    s << "[";
    for (std::size_t i = 0; i < t.size(); ++i) {
        s << (i ? ", " : "") << t[i];
    }
    s << "]";
    return s.str();
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: cpu100 FACES_DIR OUT.json\n");
        return 1;
    }
    const std::string dir = argv[1];
    const auto up = read_doubles(dir + "/faces_c_up.bin");
    const auto cc = read_doubles(dir + "/faces_c_c.bin");
    const auto cd = read_doubles(dir + "/faces_c_d.bin");
    const auto quick = read_doubles(dir + "/faces_quick.bin");
    std::vector<double> faces(up.size());
    const auto face_times =
        timed([&] { cfdcore::scalar::limited_face_values(up, cc, cd, quick, faces); }, 31);

    // A 320x120 implicit solve by Jacobi: conductances in [0.5, 1.5), a unit
    // volume, dt 0.01, a sink, one cell in twenty SOLID.
    const cfdcore::layout::layout<2> fields({320, 120});
    const std::size_t n = fields.cell_count();
    std::mt19937_64 engine(100);
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    std::vector<double> c_star(n), volume(n, 6.25e-4), sink(n);
    std::vector<double> g0(fields.face_count(0)), g1(fields.face_count(1));
    for (double& g : g0) {
        g = 0.5 + unit(engine);
    }
    for (double& g : g1) {
        g = 0.5 + unit(engine);
    }
    const auto solid = std::make_unique<bool[]>(n);
    for (std::size_t i = 0; i < n; ++i) {
        c_star[i] = unit(engine);
        sink[i] = 0.01 * unit(engine);
        solid[i] = unit(engine) < 0.05;
    }
    cfdcore::scalar::implicit_input<2> in{};
    in.c_star = c_star;
    in.volume = volume;
    in.dt = 0.01;
    in.conductance = {std::span<const double>(g0), std::span<const double>(g1)};
    in.sink = sink;
    in.solid = std::span<const bool>(solid.get(), n);
    in.tol = 1e-10;
    in.max_iter = 200;
    in.method = cfdcore::scalar::implicit_method::jacobi;
    cfdcore::scalar::implicit_scratch<2> scratch(fields);
    std::vector<double> out(n);
    cfdcore::scalar::implicit_result result;
    const auto solve_times =
        timed([&] { cfdcore::scalar::implicit_step(in, scratch, out, result); }, 31);

    std::ofstream file(argv[2]);
    file << "{\"kind\": \"cpu\", \"faces\": " << faces.size()
         << ", \"faces_hash\": \"" << std::hex << hash_of(faces) << std::dec
         << "\", \"faces_seconds\": " << times(face_times)
         << ", \"jacobi_sweeps\": " << result.iterations
         << ", \"jacobi_hash\": \"" << std::hex << hash_of(out) << std::dec
         << "\", \"jacobi_seconds\": " << times(solve_times) << "}\n";
    return file ? 0 : 1;
}
