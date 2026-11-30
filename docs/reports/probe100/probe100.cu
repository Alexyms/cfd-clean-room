// Prompt 100's device probe (docs/reports/phase6_device_run.md), built by
// docs/reports/probe100/CMakeLists.txt against the core with CFD_CORE_CUDA ON,
// under the core's CUDA flags.
//
//   probe100 faces DIR OUT.json   (d) the shared face value on T7's captured faces
//   probe100 reductions OUT.json  (a) the plans on planted arrays, and their time
//   probe100 solve OUT.json       (b), (c) the planted solve three ways and the CPU's
//   probe100 memory OUT.json      (e) the device's free memory about a run
//
// Every comparison is by bits: the sign of a zero and a NaN's payload count.
// Device times are CUDA events on the run's stream (device_resources::
// device_seconds), the median of repeats, the least and the largest beside it,
// read on a device that has been busy: after the device has idled, the first
// fraction of a second runs the graph about 1.5 times slower (prompt 100b), so
// every timing is preceded by a busy spell, and the solve's by two seconds of
// all three ways in turn.

#include <cuda_runtime.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <functional>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "cfdcore/cuda/faces.hpp"
#include "cfdcore/cuda/planted.hpp"
#include "cfdcore/cuda/reductions.hpp"
#include "cfdcore/cuda/run.hpp"
#include "cfdcore/reduce.hpp"
#include "cfdcore/scalar.hpp"
#include "kernels98.hpp"

namespace {

using cfdcore::cuda::device_resources;
using cfdcore::cuda::device_run;
using cfdcore::cuda::device_span;
using cfdcore::cuda::reduction;
using cfdcore::cuda::reduction_plan;
using cfdcore::cuda::status;

void need(const status& s, const char* what) {
    if (!s.ok()) {
        std::fprintf(stderr, "probe100: %s: %s: %s\n", what, s.call.c_str(), s.message.c_str());
        std::exit(2);
    }
}

std::uint64_t bits(double x) { return std::bit_cast<std::uint64_t>(x); }

std::size_t differing(const std::vector<double>& a, const std::vector<double>& b) {
    std::size_t count = a.size() == b.size() ? 0 : 1;
    for (std::size_t i = 0; i < a.size() && i < b.size(); ++i) {
        count += bits(a[i]) != bits(b[i]);
    }
    return count;
}

// The median, least and largest of some times, as JSON.
std::string spread(std::vector<double> t) {
    std::sort(t.begin(), t.end());
    std::ostringstream s;
    s.precision(6);
    s << "{\"median\": " << t[t.size() / 2] << ", \"least\": " << t.front()
      << ", \"largest\": " << t.back() << ", \"repeats\": " << t.size() << "}";
    return s.str();
}

std::string number(double x) {
    std::ostringstream s;
    s.precision(17);
    s << x;
    return s.str();
}

void write(const char* path, const std::string& text) {
    std::ofstream out(path);
    out << text;
    if (!out) {
        std::fprintf(stderr, "probe100: cannot write %s\n", path);
        std::exit(1);
    }
}

std::vector<double> read_doubles(const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        std::fprintf(stderr, "probe100: cannot read %s\n", path.c_str());
        std::exit(1);
    }
    const auto bytes = static_cast<std::size_t>(file.tellg());
    std::vector<double> out(bytes / sizeof(double));
    file.seekg(0);
    file.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(bytes));
    return out;
}

// ---------------------------------------------------------------------------
// (d) The face value

struct face_set {
    std::string name;
    std::vector<double> up, cc, cd, quick, reference;
};

std::vector<double> shared_on_device(const face_set& f) {
    const std::size_t n = f.up.size();
    status s;
    auto run = device_resources::create(5 * device_resources::carve_bytes(n), s);
    need(s, "run");
    const device_span up = run->carve(n), cc = run->carve(n), cd = run->carve(n),
                      quick = run->carve(n), out = run->carve(n);
    need(run->upload(up, f.up), "upload");
    need(run->upload(cc, f.cc), "upload");
    need(run->upload(cd, f.cd), "upload");
    need(run->upload(quick, f.quick), "upload");
    need(cfdcore::cuda::limited_face_values(*run, up, cc, cd, quick, out), "face values");
    std::vector<double> got(n);
    need(run->download(out, got), "download");
    return got;
}

std::string face_record(const face_set& f) {
    const std::size_t n = f.up.size();
    const std::vector<double> shared = shared_on_device(f);
    std::vector<double> transcribed(n);
    probe98::limited_face_values(f.up, f.cc, f.cd, f.quick, transcribed);
    std::vector<double> cpu(n);
    cfdcore::scalar::limited_face_values(f.up, f.cc, f.cd, f.quick, cpu);
    std::size_t nan = 0;
    std::size_t negative_zero = 0;
    for (const double x : cpu) {
        nan += x != x;
        negative_zero += x == 0.0 && std::signbit(x);
    }
    std::ostringstream s;
    s << "{\"name\": \"" << f.name << "\", \"faces\": " << n
      << ", \"shared_vs_transcription\": " << differing(shared, transcribed)
      << ", \"shared_vs_cpu\": " << differing(shared, cpu)
      << ", \"transcription_vs_cpu\": " << differing(transcribed, cpu)
      << ", \"transcription_build\": \"" << probe98::build_name() << "\""
      << ", \"cpu_nan\": " << nan << ", \"cpu_negative_zero\": " << negative_zero;
    if (!f.reference.empty()) {
        s << ", \"cpu_vs_reference\": " << differing(cpu, f.reference);
    }
    s << "}";
    return s.str();
}

int faces(const std::string& dir, const char* out) {
    face_set captured{"T7 captured faces",           read_doubles(dir + "/faces_c_up.bin"),
                      read_doubles(dir + "/faces_c_c.bin"), read_doubles(dir + "/faces_c_d.bin"),
                      read_doubles(dir + "/faces_quick.bin"),
                      read_doubles(dir + "/faces_reference.bin")};
    face_set special{"planted special values", {}, {}, {}, {}, {}};
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    const double values[] = {0.0, -0.0, 1.0, -1.0, 0.5, 2.0, 1e-300, -1e-300, 1e300, nan, inf, -inf};
    for (double a : values) {
        for (double b : values) {
            for (double c : values) {
                for (double d : values) {
                    special.up.push_back(a);
                    special.cc.push_back(b);
                    special.cd.push_back(c);
                    special.quick.push_back(d);
                }
            }
        }
    }
    face_set smooth{"planted random fields", {}, {}, {}, {}, {}};
    std::mt19937_64 engine(98);
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    for (std::size_t i = 0; i < (std::size_t{1} << 20); ++i) {
        smooth.up.push_back(unit(engine));
        smooth.cc.push_back(unit(engine));
        smooth.cd.push_back(unit(engine));
        smooth.quick.push_back(smooth.cc.back() +
                               (smooth.cd.back() - smooth.cc.back()) * (0.375 + 0.25 * unit(engine)));
    }
    std::ostringstream s;
    s << "{\"kind\": \"faces\", \"sets\": [\n " << face_record(captured) << ",\n "
      << face_record(special) << ",\n " << face_record(smooth) << "\n]}\n";
    write(out, s.str());
    return 0;
}

// ---------------------------------------------------------------------------
// (a) The reduction plans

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

struct planted_pair {
    const char* name;
    std::vector<double> a, b;
};

// The planted arrays of the CTest test (test_reductions.cpp), made the same way.
std::vector<planted_pair> arrays_of(std::size_t n) {
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::bit_cast<double>(std::uint64_t{0xfff8000000004321});
    std::vector<planted_pair> out;
    out.push_back({"cancelling", cancelling(n, 1000 + n), cancelling(n, 5000 + n)});
    planted_pair zeros = out[0];
    zeros.name = "zeros of both signs";
    for (std::size_t i = 0; i < n; ++i) {
        zeros.a[i] = i % 2 ? -0.0 : 0.0;
        zeros.b[i] = i % 3 ? -0.0 : 0.0;
    }
    out.push_back(zeros);
    planted_pair negative = out[0];
    negative.name = "negative zeros";
    negative.a.assign(n, -0.0);
    negative.b.assign(n, 1.0);
    out.push_back(negative);
    planted_pair subnormal = out[0];
    subnormal.name = "subnormals";
    for (std::size_t i = 0; i < n; ++i) {
        subnormal.a[i] = (i % 2 ? -1.0 : 1.0) * 0x1p-1060 * static_cast<double>(i % 17 + 1);
        subnormal.b[i] = 0x1p-3 * static_cast<double>(i % 5 + 1);
    }
    out.push_back(subnormal);
    planted_pair with_nan = out[0];
    with_nan.name = "a NaN";
    with_nan.a[n / 2] = nan;
    out.push_back(with_nan);
    planted_pair with_inf = out[0];
    with_inf.name = "an infinity";
    with_inf.a[n - 1] = -inf;
    out.push_back(with_inf);
    if (n >= 2) {
        planted_pair both = out[0];
        both.name = "infinities of both signs";
        both.a[0] = inf;
        both.a[n - 1] = -inf;
        out.push_back(both);
    }
    return out;
}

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

constexpr reduction kinds[] = {reduction::pairwise_sum, reduction::blocked_dot, reduction::norm,
                               reduction::max_norm};

// A tree reduction for the times: each thread's terms grid-stride, then the
// block's by warp shuffles, then the blocks' partials by one block the same
// way (prompt 98's tree dot product); the maximum's with a NaN kept.
template <reduction K>
__device__ double combine(double x, double y) {
    if constexpr (K == reduction::max_norm) {
        return (y > x || y != y) ? y : x;
    } else {
        return x + y;
    }
}

template <reduction K>
__device__ double block_tree(double v) {
    __shared__ double warp_values[32];
    for (int offset = 16; offset > 0; offset /= 2) {
        v = combine<K>(v, __shfl_down_sync(0xffffffffu, v, offset));
    }
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    if (lane == 0) {
        warp_values[warp] = v;
    }
    __syncthreads();
    v = threadIdx.x < blockDim.x / 32 ? warp_values[lane] : 0.0;
    if (warp == 0) {
        for (int offset = 16; offset > 0; offset /= 2) {
            v = combine<K>(v, __shfl_down_sync(0xffffffffu, v, offset));
        }
    }
    return v;
}

template <reduction K>
__global__ void tree_partials(const double* a, const double* b, std::size_t n, double* partials) {
    double v = 0.0;
    for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        double t = a[i];
        if constexpr (K == reduction::blocked_dot) {
            t = a[i] * b[i];
        } else if constexpr (K == reduction::norm) {
            t = a[i] * a[i];
        } else if constexpr (K == reduction::max_norm) {
            t = fabs(a[i]);
        }
        v = combine<K>(v, t);
    }
    v = block_tree<K>(v);
    if (threadIdx.x == 0) {
        partials[blockIdx.x] = v;
    }
}

template <reduction K>
__global__ void tree_final(const double* partials, int count, double* result) {
    double v = 0.0;
    for (int i = threadIdx.x; i < count; i += blockDim.x) {
        v = combine<K>(v, partials[i]);
    }
    v = block_tree<K>(v);
    if (threadIdx.x == 0) {
        *result = K == reduction::norm ? sqrt(v) : v;
    }
}

template <reduction K>
void enqueue_tree(device_resources& run, device_span a, device_span b, device_span partials,
                  device_span out) {
    const int blocks = static_cast<int>(partials.size);
    tree_partials<K><<<blocks, 256, 0, run.stream()>>>(a.data, b.data, a.size, partials.data);
    tree_final<K><<<1, 256, 0, run.stream()>>>(partials.data, blocks, out.data);
}

void tree(reduction kind, device_resources& run, device_span a, device_span b,
          device_span partials, device_span out) {
    switch (kind) {
        case reduction::pairwise_sum:
            enqueue_tree<reduction::pairwise_sum>(run, a, b, partials, out);
            break;
        case reduction::blocked_dot:
            enqueue_tree<reduction::blocked_dot>(run, a, b, partials, out);
            break;
        case reduction::norm:
            enqueue_tree<reduction::norm>(run, a, b, partials, out);
            break;
        case reduction::max_norm:
            enqueue_tree<reduction::max_norm>(run, a, b, partials, out);
            break;
    }
}

// The seconds of one call of `enqueue` inside a graph of `batch` calls,
// the graph replayed after a warm-up: per repeat, the replay's seconds over
// the batch.
std::vector<double> graph_seconds(device_resources& run, std::size_t slot,
                                  std::span<const device_span> key,
                                  const std::function<status()>& enqueue) {
    const int batch = 200;
    need(run.record(slot, key,
                    [&] {
                        for (int i = 0; i < batch; ++i) {
                            const status s = enqueue();
                            if (!s.ok()) {
                                return s;
                            }
                        }
                        return status{};
                    }),
         "record");
    for (int i = 0; i < 3; ++i) {
        need(run.replay(slot), "warm-up");
    }
    need(run.synchronize(), "warm-up");
    // Hold the device busy before reading it (prompt 100b): the first fraction of
    // a second after it has idled runs slower than the steady state.
    const auto busy_from = std::chrono::steady_clock::now();
    while (std::chrono::duration<double>(std::chrono::steady_clock::now() - busy_from).count() <
           0.25) {
        need(run.replay(slot), "warm-up");
        need(run.synchronize(), "warm-up");
    }
    std::vector<double> out;
    for (int r = 0; r < 11; ++r) {
        double seconds = 0.0;
        need(run.device_seconds([&] { return run.replay(slot); }, seconds), "time");
        out.push_back(seconds / batch);
    }
    return out;
}

int reductions(const char* out) {
    std::ostringstream s;
    s << "{\"kind\": \"reductions\", \"planted\": [\n";
    // The planted arrays: lengths 1 to 300 and about the boundaries above it.
    std::vector<std::size_t> lengths;
    for (std::size_t n = 1; n <= 300; ++n) {
        lengths.push_back(n);
    }
    for (const std::size_t at : {std::size_t{511}, std::size_t{512}, std::size_t{1024},
                                 std::size_t{1032}, std::size_t{4096}, std::size_t{65536}}) {
        lengths.insert(lengths.end(), {at - 1, at, at + 1});
    }
    lengths.insert(lengths.end(), {2400, 9600, 38400, 153600});
    std::size_t compared[4] = {};
    std::size_t differ[4] = {};
    std::string first[4];
    std::size_t lengths_compared = 0;
    for (const std::size_t n : lengths) {
        ++lengths_compared;
        std::vector<std::size_t> blocks = {n, 1, 7, 8, 17, 128, 129};
        std::size_t bytes = 3 * device_resources::carve_bytes(n) + 256;
        std::vector<std::pair<reduction, std::size_t>> cases;
        for (const reduction kind : kinds) {
            const bool blocked = kind == reduction::blocked_dot || kind == reduction::norm;
            for (const std::size_t block : blocks) {
                cases.emplace_back(kind, block);
                bytes += reduction_plan::arena_bytes(kind, n, block);
                if (!blocked) {
                    break;
                }
            }
        }
        status st;
        auto run = device_resources::create(bytes, st);
        need(st, "run");
        const device_span a = run->carve(n), b = run->carve(n), result = run->carve(1);
        std::vector<reduction_plan> plans;
        for (const auto& [kind, block] : cases) {
            plans.emplace_back(*run, kind, n, block, st);
            need(st, "plan");
        }
        const std::size_t slot = run->add_graph();
        for (const auto& p : arrays_of(n)) {
            need(run->upload(a, p.a), "upload");
            need(run->upload(b, p.b), "upload");
            for (std::size_t k = 0; k < plans.size(); ++k) {
                const device_span key[] = {a, b, result, {nullptr, k}};
                need(run->record(slot, key, [&] { return plans[k].enqueue(*run, a, b, result); }),
                     "record");
                need(run->replay(slot), "replay");
                std::vector<double> got(1);
                need(run->download(result, got), "download");
                const int kind = static_cast<int>(plans[k].kind());
                const double want = host_value(plans[k].kind(), p.a, p.b, cases[k].second);
                ++compared[kind];
                if (bits(got[0]) != bits(want)) {
                    if (differ[kind]++ == 0) {
                        first[kind] = std::to_string(n) + " " + p.name + " block " +
                                      std::to_string(cases[k].second);
                    }
                }
            }
        }
    }
    for (int k = 0; k < 4; ++k) {
        s << " {\"plan\": \"" << name_of(kinds[k]) << "\", \"compared\": " << compared[k]
          << ", \"differ\": " << differ[k] << ", \"first\": \"" << first[k] << "\"}"
          << (k < 3 ? ",\n" : "\n");
    }
    s << "], \"lengths\": " << lengths_compared << ", \"times\": [\n";
    // The times: each plan inside a graph against the tree, on the four grids,
    // the blocked forms by rows.
    const std::pair<std::size_t, std::size_t> grids[] = {{80, 30}, {160, 60}, {320, 120}, {640, 240}};
    bool first_row = true;
    for (const auto& [nx, ny] : grids) {
        const std::size_t n = nx * ny;
        for (const reduction kind : kinds) {
            status st;
            const std::size_t bytes = 4 * device_resources::carve_bytes(n) +
                                      device_resources::carve_bytes(256) +
                                      reduction_plan::arena_bytes(kind, n, nx);
            auto run = device_resources::create(bytes, st);
            need(st, "run");
            const device_span a = run->carve(n), b = run->carve(n), plan_out = run->carve(1),
                              tree_out = run->carve(1), partials = run->carve(256);
            const reduction_plan plan(*run, kind, n, nx, st);
            need(st, "plan");
            const auto av = cancelling(n, nx);
            const auto bv = cancelling(n, ny);
            need(run->upload(a, av), "upload");
            need(run->upload(b, bv), "upload");
            const std::size_t slot = run->add_graph();
            const device_span plan_key[] = {a, b, plan_out};
            const auto plan_times = graph_seconds(*run, slot, plan_key, [&] {
                return plan.enqueue(*run, a, b, plan_out);
            });
            const device_span tree_key[] = {a, b, tree_out, partials};
            const auto tree_times = graph_seconds(*run, slot, tree_key, [&] {
                tree(kind, *run, a, b, partials, tree_out);
                return cfdcore::cuda::status{};
            });
            std::vector<double> got(1), tree_got(1);
            need(run->download(plan_out, got), "download");
            need(run->download(tree_out, tree_got), "download");
            const double want = host_value(kind, av, bv, nx);
            s << (first_row ? " " : ",\n ") << "{\"grid\": \"" << nx << "x" << ny
              << "\", \"plan\": \"" << name_of(kind) << "\", \"leaves\": " << plan.leaves()
              << ", \"nodes\": " << plan.nodes() << ", \"blocks\": " << plan.blocks()
              << ", \"plan_seconds\": " << spread(plan_times)
              << ", \"tree_seconds\": " << spread(tree_times)
              << ", \"plan_bitwise\": " << (bits(got[0]) == bits(want) ? "true" : "false")
              << ", \"tree_bitwise\": " << (bits(tree_got[0]) == bits(want) ? "true" : "false")
              << ", \"tree_relative\": "
              << number(want == 0.0 ? 0.0 : std::fabs(tree_got[0] - want) / std::fabs(want))
              << "}";
            first_row = false;
        }
    }
    s << "\n]}\n";
    write(out, s.str());
    return 0;
}

// ---------------------------------------------------------------------------
// (b), (c) The planted solve

// The device is held busy this long before any time is read. After it has
// idled, its first fraction of a second runs the graph's solve at about 1.5
// times its steady time per iteration (prompt 100b, test 100's B2: 38.8 us in
// the first record, which timed inside that window, against 25 us after it).
// Every timing of the device is read on a device that has been busy.
constexpr double warm_seconds = 2.0;
// The rounds of the timed solves: each round times a batch of every way, the
// three ways in an order rotated from round to round, so that no way is always
// first or last after the device has been busy.
constexpr int rounds = 9;
constexpr int batch = 11;

int solve(const char* out) {
    const cfdcore::layout::layout<2> fields({320, 120});
    const std::size_t n = fields.cell_count();
    const auto s = cfdcore::cuda::planted::make_system(fields, 100, 1e-10, 10000);
    // The CPU core's solve, timed by the host's clock.
    std::vector<double> x(n), r(n), spare(n);
    cfdcore::cuda::planted::outcome cpu{};
    std::vector<double> cpu_times;
    for (int k = 0; k < 14; ++k) {
        const auto t0 = std::chrono::steady_clock::now();
        cpu = cfdcore::cuda::planted::solve_on_host(fields, s, x, r, spare);
        const auto t1 = std::chrono::steady_clock::now();
        if (k >= 3) {
            cpu_times.push_back(std::chrono::duration<double>(t1 - t0).count());
        }
    }
    const double evaluations = static_cast<double>(cpu.sweeps + 1);
    status st;
    auto run = device_run<2>::create(
        fields,
        cfdcore::cuda::planted::device_solve::arena_bytes(fields) +
            2 * device_run<2>::cell_field_bytes(fields),
        st);
    need(st, "run");
    cfdcore::cuda::planted::device_solve device(*run, st);
    need(st, "solve");
    const device_span start = run->cell_field();
    const device_span into = run->cell_field();
    need(device.upload(s), "upload");
    need(run->upload(start, s.start), "upload");
    const char* names[] = {"graph", "host each iteration", "host launches, one wait"};
    const auto once = [&](int way, cfdcore::cuda::planted::outcome& result) -> status {
        switch (way) {
            case 0:
                return device.solve_graph(start, into, result);
            case 1:
                return device.solve_host(start, into, result);
            default:
                return device.solve_launched(start, into, cpu.sweeps + 1, result);
        }
    };
    // The device's first fraction of a second, read as the first record read it:
    // blocks of the graph's solves from the first call on, before the device is
    // held busy. The idle state's cost is the first blocks against the busy
    // median below.
    std::vector<double> cold_medians;
    std::vector<double> cold_starts;
    {
        const auto begin = std::chrono::steady_clock::now();
        for (int block = 0; block < 5; ++block) {
            cold_starts.push_back(
                std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count());
            std::vector<double> times;
            for (int k = 0; k < batch; ++k) {
                double seconds = 0.0;
                cfdcore::cuda::planted::outcome result{};
                need(run->device_seconds([&] { return once(0, result); }, seconds), "cold");
                times.push_back(seconds / evaluations);
            }
            std::sort(times.begin(), times.end());
            cold_medians.push_back(times[times.size() / 2]);
        }
    }
    // Hold the device busy, all three ways in turn, before anything else is timed.
    const auto warm_begin = std::chrono::steady_clock::now();
    int warm_solves = 0;
    double warmed = 0.0;
    while (warmed < warm_seconds) {
        for (int way = 0; way < 3; ++way) {
            cfdcore::cuda::planted::outcome result{};
            need(once(way, result), "warm-up");
            ++warm_solves;
        }
        warmed =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - warm_begin).count();
    }
    // Each way's seconds per iteration (a residual formed) over a whole solve, by
    // the device's clock, in rounds; its outcome and bits against the CPU's after
    // each batch.
    std::vector<double> solves[3];
    std::vector<double> round_medians[3];
    std::vector<int> positions[3];
    std::size_t field_differ[3] = {};
    std::size_t residual_differ[3] = {};
    cfdcore::cuda::planted::outcome last[3] = {};
    for (int round = 0; round < rounds; ++round) {
        for (int position = 0; position < 3; ++position) {
            const int way = (round + position) % 3;
            std::vector<double> times;
            for (int k = 0; k < batch; ++k) {
                double seconds = 0.0;
                cfdcore::cuda::planted::outcome result{};
                need(run->device_seconds([&] { return once(way, result); }, seconds), "time");
                times.push_back(seconds / evaluations);
                last[way] = result;
            }
            std::vector<double> field(n), residual(n);
            need(run->download(into, field), "download");
            need(run->download(device.residual(), residual), "download");
            field_differ[way] += differing(field, x);
            residual_differ[way] += differing(residual, r);
            solves[way].insert(solves[way].end(), times.begin(), times.end());
            std::sort(times.begin(), times.end());
            round_medians[way].push_back(times[times.size() / 2]);
            positions[way].push_back(position);
        }
    }
    const auto list = [](const auto& values) {
        std::ostringstream text;
        text.precision(6);
        text << "[";
        for (std::size_t k = 0; k < values.size(); ++k) {
            text << (k ? ", " : "") << values[k];
        }
        text << "]";
        return text.str();
    };
    std::ostringstream rows;
    for (int way = 0; way < 3; ++way) {
        rows << (way ? ",\n " : " ") << "{\"way\": \"" << names[way]
             << "\", \"sweeps\": " << last[way].sweeps
             << ", \"evaluations\": " << last[way].evaluations
             << ", \"converged\": " << (last[way].converged ? "true" : "false")
             << ", \"field_differ\": " << field_differ[way]
             << ", \"residual_differ\": " << residual_differ[way]
             << ", \"seconds_per_iteration\": " << spread(solves[way])
             << ", \"round_medians\": " << list(round_medians[way])
             << ", \"positions\": " << list(positions[way])
             << ", \"solves\": " << list(solves[way]) << "}";
    }
    for (double& t : cpu_times) {
        t /= evaluations;
    }
    std::ostringstream text;
    text << "{\"kind\": \"solve\", \"grid\": \"320x120\", \"stop\": " << number(s.stop)
         << ", \"omega\": " << number(s.omega) << ", \"cpu_sweeps\": " << cpu.sweeps
         << ", \"cpu_converged\": " << (cpu.converged ? "true" : "false")
         << ", \"cpu_evaluations\": " << cpu.evaluations
         << ", \"recordings\": " << device.recordings()
         << ", \"cold\": {\"block_medians\": " << list(cold_medians)
         << ", \"block_starts\": " << list(cold_starts) << "}"
         << ", \"warm\": {\"seconds\": " << number(warmed) << ", \"solves\": " << warm_solves
         << "}, \"rounds\": " << rounds << ", \"batch\": " << batch
         << ", \"cpu_seconds_per_iteration\": " << spread(cpu_times) << ", \"ways\": [\n"
         << rows.str() << "\n]}\n";
    write(out, text.str());
    return 0;
}

// ---------------------------------------------------------------------------
// (e) The memory

std::size_t free_memory() {
    std::size_t free_bytes = 0;
    std::size_t total = 0;
    need(cfdcore::cuda::device_memory(free_bytes, total), "memory");
    return free_bytes;
}

// A run as the CTest test makes it, on 320x120: the planted solve with its plan,
// its graph recorded and replayed, and a sum's plan. Returns the free memory
// while it lives.
std::size_t one_run() {
    const cfdcore::layout::layout<2> fields({320, 120});
    status st;
    auto run = device_run<2>::create(
        fields,
        cfdcore::cuda::planted::device_solve::arena_bytes(fields) +
            2 * device_run<2>::cell_field_bytes(fields) +
            reduction_plan::arena_bytes(reduction::pairwise_sum, fields.cell_count()),
        st);
    need(st, "run");
    cfdcore::cuda::planted::device_solve device(*run, st);
    need(st, "solve");
    const reduction_plan sum(*run, reduction::pairwise_sum, fields.cell_count(), 0, st);
    need(st, "plan");
    const device_span start = run->cell_field();
    const device_span into = run->cell_field();
    const auto s = cfdcore::cuda::planted::make_system(fields, 3, 1e-10, 10000);
    need(device.upload(s), "upload");
    need(run->upload(start, s.start), "upload");
    cfdcore::cuda::planted::outcome result{};
    need(device.solve_graph(start, into, result), "solve");
    return free_memory();
}

int memory(const char* out) {
    one_run();
    std::ostringstream s;
    s << "{\"kind\": \"memory\", \"runs\": [\n";
    for (int k = 0; k < 5; ++k) {
        const std::size_t before = free_memory();
        const std::size_t alive = one_run();
        const std::size_t after = free_memory();
        s << (k ? ",\n " : " ") << "{\"before\": " << before << ", \"alive\": " << alive
          << ", \"after\": " << after << "}";
    }
    s << "\n]}\n";
    write(out, s.str());
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string command = argc > 1 ? argv[1] : "";
    if (command == "faces" && argc == 4) {
        return faces(argv[2], argv[3]);
    }
    if (command == "reductions" && argc == 3) {
        return reductions(argv[2]);
    }
    if (command == "solve" && argc == 3) {
        return solve(argv[2]);
    }
    if (command == "memory" && argc == 3) {
        return memory(argv[2]);
    }
    std::fprintf(stderr,
                 "usage: probe100 faces DIR OUT | reductions OUT | solve OUT | memory OUT\n");
    return 1;
}
