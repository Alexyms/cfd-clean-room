// The steady solve's outer iteration resident on the device (flow.hpp).
//
// Each kernel below is one stage of the CPU core's outer iteration
// (core/src/flow.cpp, stopping.cpp), one element per thread, the element's
// expression transcribed from the CPU core's block named beside it. A stage
// that fails sets the iteration's `failed` word, which every later kernel of the
// iteration reads first; the prediction and the correction, the device modules
// of prompts 103 and 104, have no such word and run inside an IF node that the
// checks before them close.

#include "cfdcore/cuda/flow.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "cfdcore/cuda/reductions.hpp"
#include "cfdcore/lanes.hpp"
#include "cfdcore/reduce.hpp"
#include "cfdcore/scalar.hpp"
#include "elementary.cuh"
#include "run_internal.cuh"
#include "turbulence_internal.cuh"

namespace cfdcore::cuda::flow::internal {

using lanes::mask;
namespace tin = turbulence::internal;
namespace pin = pressure::internal;

// The chunk's words, by index.
enum chunk_word : int {
    c_n,          // the outer iteration within the chunk
    c_max,        // the chunk's outer iterations at most
    c_outer,      // the outer iterations the chunk completed
    c_stopped,    // the rule stopped the solve
    c_failed,     // the iteration failed: every later kernel of it returns at once
    c_failure,    // the failure's kind (host::failure's number)
    c_component,  // a wall viscosity's component
    c_pressure,   // the pressure solve's status
    c_go,         // the prediction runs
    c_estimates,  // (a) and, with it on, (e) hold: the imbalance is read
    c_recorded,   // the rule has recorded a step
    c_count,      // the velocity steps in the window
    c_nu_count,   // the viscosity steps in the window
    c_held,       // the outer iterations in a row on which every condition held
    f_eddy_nf,    // flags formed by ORs, reset each iteration
    f_eddy_neg,
    f_mu_nf,
    f_mu_np,
    f_wall_nf0,
    f_wall_np0,
    f_wall_nf1,
    f_wall_np1,
    f_faces_nf,
    f_conditions,
    f_nan0,  // a component's change, or the eddy viscosity's, is NaN
    f_nan1,
    f_nan_nu,
    m_change0,  // the largest changes' bits
    m_change1,
    m_change_nu,
    chunk_word_count
};
enum chunk_real : int { x_nu_scale, chunk_real_count };

// A record's reals and words per outer iteration, by index.
enum record_real : int { r_residual, r_step, r_viscosity_step, r_estimate, r_viscosity_estimate,
                         r_nu_scale, record_real_count };
enum record_word : int { q_iterations, q_products, q_capped, q_k_fallbacks, q_eps_fallbacks,
                         q_converged, record_word_count };

// What a kernel of the outer iteration reads. Plain data, passed by value.
struct flow_view {
    std::size_t nx = 0;
    std::size_t ny = 0;
    std::size_t n = 0;
    std::size_t f0 = 0;
    std::size_t f1 = 0;
    std::size_t corners = 0;
    bool coupled = false;
    bool error_estimate = false;
    bool viscosity_condition = false;
    double mu = 0.0;
    double rho = 0.0;
    // The corrector's density, which the CPU core's mass imbalance reads
    // (`corrector::mass_imbalance`); the flow input's `rho` is the effective
    // viscosity's.
    double imbalance_rho = 0.0;
    double nu = 0.0;
    double alpha = 0.0;
    double keep = 0.0;
    double residual_scale = 0.0;
    double convergence_tol = 0.0;
    // The rule's keys and window.
    std::int64_t window = 0;
    double velocity_scale = 0.0;
    double flux_scale = 0.0;
    double iteration_tol = 0.0;
    double mass_tol = 0.0;
    double abscissa_square = 0.0;
    std::int64_t hold = 0;
    const double* abscissa = nullptr;
    double* steps = nullptr;
    double* nu_steps = nullptr;
    // The resident fields and the step's.
    double* u = nullptr;
    double* v = nullptr;
    double* p = nullptr;
    double* k = nullptr;
    double* eps = nullptr;
    double* nu_t = nullptr;
    double* centres[2] = {};
    double* k_next = nullptr;
    double* eps_next = nullptr;
    double* nu_t_step = nullptr;
    double* nu_t_next = nullptr;
    const mask* live = nullptr;  // non-SOLID cells, which the residual and (e)'s scale read
    const std::int64_t* live_cells = nullptr;
    std::size_t live_count = 0;
    // The outlets' copies, per direction.
    const std::int64_t* copy_to[2] = {};
    const std::int64_t* copy_from[2] = {};
    std::size_t copies[2] = {};
    // The predictor's arrays.
    double* mu_eff = nullptr;
    const double* stencil[2] = {};
    double* wall[2] = {};
    const std::int64_t* wall_read[2] = {};
    const std::int64_t* solid = nullptr;
    // The corrector's arrays and words.
    const double* corrected[2] = {};
    const double* p_next = nullptr;
    const std::int64_t* pressure_words = nullptr;
    int w_status = 0;
    int w_iterations = 0;
    int w_products = 0;
    int w_capped = 0;
    const double* area[2] = {};
    // The step's words and the conditions' arrays and checks.
    const std::int64_t* step_words = nullptr;
    const std::int64_t* solve_words[2] = {};
    tin::conditions_view conditions;
    const std::int64_t* checked[2][2] = {};  // the domain's faces and the vents', per direction
    std::size_t checked_count[2][2] = {};
    // The imbalance and its summary (worst, absolute sum, signed sum).
    double* imbalance = nullptr;
    double* magnitude = nullptr;
    const double* summary = nullptr;
    // The chunk.
    std::int64_t* words = nullptr;
    double* reals = nullptr;
    double* record_reals = nullptr;
    std::int64_t* record_words = nullptr;
    cudaGraphConditionalHandle outer = 0;
    cudaGraphConditionalHandle go = 0;
};

namespace {

constexpr double largest_double = 1.7976931348623157e308;
constexpr unsigned median_threads = 1024;
constexpr unsigned rule_threads = 128;

__device__ __forceinline__ std::size_t thread_index() {
    return static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
}
__device__ __forceinline__ std::size_t thread_stride() {
    return static_cast<std::size_t>(gridDim.x) * blockDim.x;
}
__device__ __forceinline__ bool first_thread() { return blockIdx.x == 0 && threadIdx.x == 0; }
__device__ __forceinline__ std::uint64_t bits_of(double x) {
    return CFDCORE_BIT_CAST(std::uint64_t, x);
}
__device__ __forceinline__ double double_of(std::uint64_t b) { return CFDCORE_BIT_CAST(double, b); }
__device__ __forceinline__ double quiet_nan() { return double_of(0x7ff8000000000000ULL); }
__device__ __forceinline__ double infinity() { return double_of(0x7ff0000000000000ULL); }

// A warp's OR of a flag and its maximum of a key, then one atomic a warp, the
// vote and the shuffles over the whole warp, a lane past the last element with
// the identity (false, key 0); as turbulence.cu's (prompt 105b).
__device__ __forceinline__ void or_flag(std::int64_t* word, bool flag) {
    const unsigned any = __ballot_sync(0xffffffffu, flag);
    if (any != 0 && (threadIdx.x % 32) == 0) {
        atomicOr(reinterpret_cast<unsigned long long*>(word), 1ull);
    }
}
__device__ __forceinline__ void max_bits(std::int64_t* word, unsigned long long key) {
    for (int offset = 16; offset > 0; offset /= 2) {
        const unsigned long long other = __shfl_down_sync(0xffffffffu, key, offset);
        key = other > key ? other : key;
    }
    if ((threadIdx.x % 32) == 0) {
        atomicMax(reinterpret_cast<unsigned long long*>(word), key);
    }
}

__device__ __forceinline__ bool failed(const flow_view& f) { return f.words[c_failed] != 0; }

__device__ __forceinline__ void fail(const flow_view& f, host::failure kind) {
    f.words[c_failed] = 1;
    f.words[c_failure] = static_cast<std::int64_t>(kind);
}

__device__ __forceinline__ double* record_reals_of(const flow_view& f) {
    return f.record_reals + f.words[c_n] * record_real_count;
}
__device__ __forceinline__ std::int64_t* record_words_of(const flow_view& f) {
    return f.record_words + f.words[c_n] * record_word_count;
}

// `positive_and_finite`.
__device__ __forceinline__ bool positive_and_finite(double x) {
    return x <= largest_double && x > 0.0;
}

// ---------------------------------------------------------------------------
// The chunk's ends

__global__ void entry_kernel(flow_view f, bool loop) {
    std::int64_t* w = f.words;
    w[c_n] = 0;
    w[c_outer] = 0;
    w[c_stopped] = 0;
    w[c_failed] = 0;
    w[c_failure] = 0;
    w[c_component] = 0;
    w[c_pressure] = 0;
    if (loop) {
        cudaGraphSetConditional(f.outer, w[c_max] > 0 ? 1u : 0u);
    }
}

// An outer iteration's record as `run` starts it, and its flags reset.
__global__ void begin_kernel(flow_view f) {
    std::int64_t* w = f.words;
    double* r = record_reals_of(f);
    std::int64_t* q = record_words_of(f);
    r[r_residual] = 0.0;
    r[r_step] = 0.0;
    for (int k = r_viscosity_step; k < record_real_count; ++k) {
        r[k] = quiet_nan();
    }
    for (int k = 0; k < record_word_count; ++k) {
        q[k] = 0;
    }
    q[q_converged] = 1;
    w[c_failed] = 0;
    w[c_go] = 1;
    w[c_estimates] = 0;
    for (int k = f_eddy_nf; k < chunk_word_count; ++k) {
        w[k] = 0;
    }
}

// The iteration's end: (b) to (d) on the imbalance's summary where (a) and (e)
// held with the iteration's solves converged, the hold's count, and the stop
// once the count reaches the hold (rule version 6); the outer count and the
// loop's condition.
__global__ void end_kernel(flow_view f, bool loop) {
    std::int64_t* w = f.words;
    bool more = false;
    if (w[c_failed] == 0) {
        if (f.error_estimate) {
            bool all = false;
            if (w[c_estimates] != 0) {
                const double worst = f.summary[0];
                const double absolute = f.summary[1];
                const double signed_sum = f.summary[2];
                all = worst < f.mass_tol && absolute / f.flux_scale < f.iteration_tol &&
                      std::fabs(signed_sum) < f.mass_tol;
            }
            w[c_held] = all ? w[c_held] + 1 : 0;
            if (w[c_held] >= f.hold) {
                w[c_stopped] = 1;
            }
        }
        w[c_outer] = w[c_n] + 1;
        if (w[c_stopped] == 0) {
            w[c_n] = w[c_n] + 1;
            more = w[c_n] < w[c_max];
        }
    }
    if (loop) {
        cudaGraphSetConditional(f.outer, more ? 1u : 0u);
    }
}

// ---------------------------------------------------------------------------
// The prediction's inputs and its checks

// The outlets' faces (`outlets::extrapolate`): each takes the face inward of it.
__global__ void outlets_kernel(flow_view f) {
    for (std::size_t t = thread_index(); t < f.copies[0] + f.copies[1]; t += thread_stride()) {
        const int d = t < f.copies[0] ? 0 : 1;
        const std::size_t i = d == 0 ? t : t - f.copies[0];
        double* faces = d == 0 ? f.u : f.v;
        faces[f.copy_to[d][i]] = faces[f.copy_from[d][i]];
    }
}

// `effective_viscosity` (`check_cells` and `effective_cells`) into the
// predictor's mu_eff, and the predictor's own check of it (`verdict_cells` over
// the non-SOLID cells).
__global__ void effective_kernel(flow_view f) {
    const std::size_t c = thread_index();
    bool not_finite = false;
    bool negative = false;
    bool mu_not_finite = false;
    bool mu_not_positive = false;
    if (c < f.n) {
        const double x = f.nu_t[c];
        const mask live = f.live[c];
        not_finite = (live & lanes::mask_of((x - x) != 0.0)) != lanes::none;
        negative = (live & lanes::mask_of(x < 0.0)) != lanes::none;
        const double mu = f.mu + f.rho * lanes::select(live, x, 0.0);
        f.mu_eff[c] = mu;
        const bool read = f.solid[c] == 0;
        mu_not_finite = read && !(std::fabs(mu) <= largest_double);
        mu_not_positive = read && mu <= 0.0;
    }
    or_flag(f.words + f_eddy_nf, not_finite);
    or_flag(f.words + f_eddy_neg, negative);
    or_flag(f.words + f_mu_nf, mu_not_finite);
    or_flag(f.words + f_mu_np, mu_not_positive);
}

// `check_wall_viscosity` of each component's pair (`verdict_cells` where the
// stencil reads a wall face).
__global__ void wall_check_kernel(flow_view f) {
    const std::size_t t = thread_index();
    bool nf[2] = {false, false};
    bool np[2] = {false, false};
    if (t < 2 * f.corners) {
        const int c = t < f.corners ? 0 : 1;
        const std::size_t k = c == 0 ? t : t - f.corners;
        const bool read = f.wall_read[c][k] != 0;
        const double mu = f.wall[c][k];
        nf[c] = read && !(std::fabs(mu) <= largest_double);
        np[c] = read && mu <= 0.0;
    }
    or_flag(f.words + f_wall_nf0, nf[0]);
    or_flag(f.words + f_wall_np0, np[0]);
    or_flag(f.words + f_wall_nf1, nf[1]);
    or_flag(f.words + f_wall_np1, np[1]);
}

// The prediction's refusals in `predict`'s order, and the IF node's condition.
__global__ void decide_predict_kernel(flow_view f) {
    const std::int64_t* w = f.words;
    using host::failure;
    if (w[f_eddy_nf] != 0) {
        fail(f, failure::eddy_viscosity_not_finite);
    } else if (w[f_eddy_neg] != 0) {
        fail(f, failure::eddy_viscosity_negative);
    } else if (w[f_mu_nf] != 0) {
        fail(f, failure::mu_eff_not_finite);
    } else if (w[f_mu_np] != 0) {
        fail(f, failure::mu_eff_not_positive);
    } else {
        for (int c = 0; c < 2 && f.words[c_failed] == 0; ++c) {
            const int nf = c == 0 ? f_wall_nf0 : f_wall_nf1;
            const int np = c == 0 ? f_wall_np0 : f_wall_np1;
            if (w[nf] != 0) {
                fail(f, failure::wall_mu_not_finite);
                f.words[c_component] = c;
            } else if (w[np] != 0) {
                fail(f, failure::wall_mu_not_positive);
                f.words[c_component] = c;
            }
        }
    }
    f.words[c_go] = f.words[c_failed] == 0 ? 1 : 0;
    cudaGraphSetConditional(f.go, f.words[c_go] != 0 ? 1u : 0u);
}

// The IF node's condition again, for an outer iteration's second graph (with the
// multigrid).
__global__ void go_kernel(flow_view f) {
    cudaGraphSetConditional(f.go, f.words[c_failed] == 0 ? 1u : 0u);
}

// ---------------------------------------------------------------------------
// The correction's end

// `correct`'s refusal, by one thread, so that the failure word the corrected
// fields' blocks read is written before any of them reads it (prompt 105b).
__global__ void pressure_verdict_kernel(flow_view f) {
    const std::int64_t status = f.pressure_words[f.w_status];
    if (!failed(f) && status != 0) {
        fail(f, host::failure::pressure);
        f.words[c_pressure] = status;
    }
}

// `correct`'s end: the solve's numbers into the record and the corrected fields
// into the resident ones.
__global__ void corrected_kernel(flow_view f) {
    if (failed(f)) {
        return;
    }
    if (first_thread()) {
        std::int64_t* q = record_words_of(f);
        q[q_iterations] = f.pressure_words[f.w_iterations];
        q[q_products] = f.pressure_words[f.w_products];
        q[q_capped] = f.pressure_words[f.w_capped] != 0 ? 1 : 0;
    }
    for (std::size_t t = thread_index(); t < f.f0 + f.f1 + f.n; t += thread_stride()) {
        if (t < f.f0) {
            f.u[t] = f.corrected[0][t];
        } else if (t < f.f0 + f.f1) {
            f.v[t - f.f0] = f.corrected[1][t - f.f0];
        } else {
            f.p[t - f.f0 - f.f1] = f.p_next[t - f.f0 - f.f1];
        }
    }
}

// ---------------------------------------------------------------------------
// The turbulence step's checks and end

// `all_finite` of the corrected faces (`_check_faces`).
__global__ void faces_kernel(flow_view f) {
    if (failed(f)) {
        return;
    }
    const std::size_t t = thread_index();
    bool bad = false;
    if (t < f.f0 + f.f1) {
        const double x = t < f.f0 ? f.u[t] : f.v[t - f.f0];
        bad = !(std::fabs(x) <= largest_double);
    }
    or_flag(f.words + f_faces_nf, bad);
}

__global__ void decide_faces_kernel(flow_view f) {
    if (!failed(f) && f.words[f_faces_nf] != 0) {
        fail(f, host::failure::faces_not_finite);
    }
}

// `check_formed` of the conditions: any value not finite, an inflow not positive
// on a domain face or a vent's, eps_wall not positive where it is held, the
// production negative where it is given. Which of them failed is formed after
// the chunk by the CPU core's check.
__global__ void conditions_kernel(flow_view f) {
    if (failed(f)) {
        return;
    }
    const tin::conditions_view& c = f.conditions;
    const std::size_t edges = (f.nx + 1) + (f.ny + 1);
    const std::size_t total = 2 * (f.f0 + f.f1) + 2 * edges + 2 * f.n;
    bool bad = false;
    for (std::size_t t = thread_index(); t < total; t += thread_stride()) {
        double x = 0.0;
        std::size_t g = t;
        if (g < 2 * (f.f0 + f.f1)) {
            const bool k = g < f.f0 + f.f1;
            const std::size_t h = k ? g : g - (f.f0 + f.f1);
            const int d = h < f.f0 ? 0 : 1;
            const std::size_t face = d == 0 ? h : h - f.f0;
            x = (k ? c.inflow_k : c.inflow_eps)[d][face];
        } else if ((g -= 2 * (f.f0 + f.f1)) < 2 * edges) {
            const bool high = g >= edges;
            const std::size_t h = high ? g - edges : g;
            const int d = h < f.nx + 1 ? 0 : 1;
            const std::size_t e = d == 0 ? h : h - (f.nx + 1);
            x = (high ? c.high : c.low)[d][e];
        } else {
            g -= 2 * edges;
            const bool wall = g < f.n;
            const std::size_t cell = wall ? g : g - f.n;
            x = wall ? c.eps_wall[cell] : c.production[cell];
            if (wall) {
                bad = bad || (c.held[cell] != lanes::none && !(x > 0.0));
            } else {
                bad = bad || (c.given[cell] != lanes::none && !(x >= 0.0));
            }
        }
        bad = bad || !(std::fabs(x) <= largest_double);
    }
    for (int d = 0; d < 2; ++d) {
        for (int kind = 0; kind < 2; ++kind) {
            for (std::size_t t = thread_index(); t < f.checked_count[d][kind];
                 t += thread_stride()) {
                const std::size_t face = static_cast<std::size_t>(f.checked[d][kind][t]);
                bad = bad || !(c.inflow_k[d][face] > 0.0 && c.inflow_eps[d][face] > 0.0);
            }
        }
    }
    or_flag(f.words + f_conditions, bad);
}

__global__ void decide_conditions_kernel(flow_view f) {
    if (!failed(f) && f.words[f_conditions] != 0) {
        fail(f, host::failure::conditions);
    }
}

// The step's end (`turbulence_step` after `step`): its solves' numbers into the
// record, and its refusals.
__global__ void stepped_kernel(flow_view f) {
    if (failed(f)) {
        return;
    }
    std::int64_t* q = record_words_of(f);
    bool converged = true;
    for (int s = 0; s < 2; ++s) {
        const std::int64_t* w = f.solve_words[s];
        const bool solved = w[tin::v_any] != 0;
        const bool fall = w[tin::v_fallback] != 0;
        q[s == 0 ? q_k_fallbacks : q_eps_fallbacks] = fall ? 1 : 0;
        converged = converged &&
                    (!solved || (fall ? w[tin::v_jconverged] != 0 : w[tin::v_converged] != 0));
    }
    q[q_converged] = converged ? 1 : 0;
    const std::int64_t status = f.step_words[tin::s_status];
    if (status == tin::status_nothing_moves) {
        fail(f, host::failure::nothing_moves);
    } else if (status == tin::status_k_not_positive) {
        fail(f, host::failure::k_not_positive);
    } else if (status == tin::status_eps_not_positive) {
        fail(f, host::failure::eps_not_positive);
    }
}

// `relax` (`relaxed_cells`) into nu_t_next and `largest_change` against nu_t
// over the non-SOLID cells (`change_cells`).
__global__ void relax_kernel(flow_view f) {
    if (failed(f)) {
        return;
    }
    const std::size_t c = thread_index();
    bool nan = false;
    unsigned long long largest = 0;
    if (c < f.n) {
        const double next = f.keep * f.nu_t[c] + f.alpha * f.nu_t_step[c];
        f.nu_t_next[c] = next;
        const double change = lanes::keep(f.live[c], std::fabs(next - f.nu_t[c]));
        nan = change != change;
        largest = nan ? 0 : bits_of(change);
    }
    or_flag(f.words + f_nan_nu, nan);
    max_bits(f.words + m_change_nu, largest);
}

// The step's fields made the iterate (the CPU core's swaps), and the viscosity
// step into the record.
__global__ void commit_kernel(flow_view f) {
    if (failed(f)) {
        return;
    }
    if (first_thread()) {
        record_reals_of(f)[r_viscosity_step] =
            f.words[f_nan_nu] != 0
                ? quiet_nan()
                : double_of(static_cast<std::uint64_t>(f.words[m_change_nu]));
    }
    for (std::size_t c = thread_index(); c < f.n; c += thread_stride()) {
        f.k[c] = f.k_next[c];
        f.eps[c] = f.eps_next[c];
        f.nu_t[c] = f.nu_t_next[c];
    }
}

// An order-preserving key of a double that is not a NaN.
__device__ __forceinline__ std::uint64_t key_of(double x) {
    const std::uint64_t b = bits_of(x);
    return (b >> 63) != 0 ? ~b : b | (std::uint64_t{1} << 63);
}
__device__ __forceinline__ double from_key(std::uint64_t k) {
    return (k >> 63) != 0 ? double_of(k & ~(std::uint64_t{1} << 63)) : double_of(~k);
}

// The value of sorted position `rank` among the keys of the live cells' nu_t, by
// a radix selection a byte at a time, the whole block.
__device__ double select_rank(const flow_view& f, std::size_t rank, unsigned* hist,
                              std::uint64_t* shared) {
    std::uint64_t prefix = 0;
    std::uint64_t taken = 0;
    for (int byte = 7; byte >= 0; --byte) {
        for (unsigned b = threadIdx.x; b < 256; b += blockDim.x) {
            hist[b] = 0;
        }
        __syncthreads();
        for (std::size_t i = threadIdx.x; i < f.live_count; i += blockDim.x) {
            const std::uint64_t key = key_of(f.nu_t[f.live_cells[i]]);
            if ((key & taken) == prefix) {
                atomicAdd(&hist[(key >> (8 * byte)) & 0xff], 1u);
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            std::size_t below = 0;
            unsigned bin = 0;
            for (; bin < 255; ++bin) {
                if (below + hist[bin] > rank) {
                    break;
                }
                below += hist[bin];
            }
            rank -= below;
            shared[0] = rank;
            shared[1] = prefix | (static_cast<std::uint64_t>(bin) << (8 * byte));
        }
        __syncthreads();
        rank = static_cast<std::size_t>(shared[0]);
        prefix = shared[1];
        taken |= std::uint64_t{0xff} << (8 * byte);
        __syncthreads();
    }
    return from_key(prefix);
}

// Condition (e)'s scale (`viscosity_scale`): nu plus the median of nu_t over
// the live cells, NaN where one is NaN, into the record.
__global__ void median_kernel(flow_view f) {
    if (failed(f)) {
        return;
    }
    __shared__ unsigned hist[256];
    __shared__ std::uint64_t shared[2];
    bool nan = false;
    for (std::size_t i = threadIdx.x; i < f.live_count; i += blockDim.x) {
        const double x = f.nu_t[f.live_cells[i]];
        nan = nan || x != x;
    }
    const bool any_nan = __syncthreads_or(nan) != 0;
    double scale = 0.0;
    if (any_nan) {
        scale = f.nu + quiet_nan();
    } else {
        const std::size_t count = f.live_count;
        const std::size_t half = count / 2;
        const double high = select_rank(f, half, hist, shared);
        double median = 0.0;
        if (count % 2 == 0) {
            const double low = select_rank(f, half - 1, hist, shared);
            // `np.mean` of the two: their pairwise sum (0.0 + ((0.0 + a) + b)) over two.
            double sum = 0.0;
            sum += low;
            sum += high;
            median = (0.0 + sum) / 2.0;
        } else {
            double sum = 0.0;
            sum += high;
            median = (0.0 + sum) / 1.0;
        }
        scale = f.nu + median;
    }
    if (threadIdx.x == 0) {
        record_reals_of(f)[r_nu_scale] = scale;
    }
}

// ---------------------------------------------------------------------------
// The residual and the rule

// `cell_centres` of both components, and `largest_change` against the centres
// before over the live cells; with `Start` the centres alone (`start`).
template <bool Start>
__global__ void centres_kernel(flow_view f) {
    if (!Start && failed(f)) {
        return;
    }
    const std::size_t c = thread_index();
    bool nan[2] = {false, false};
    unsigned long long largest[2] = {0, 0};
    if (c < f.n) {
        const std::size_t fu = c + c / f.nx;
        const double centre[2] = {0.5 * (f.u[fu] + f.u[fu + 1]), 0.5 * (f.v[c] + f.v[c + f.nx])};
        for (int d = 0; d < 2; ++d) {
            if constexpr (!Start) {
                const double change =
                    lanes::keep(f.live[c], std::fabs(centre[d] - f.centres[d][c]));
                nan[d] = change != change;
                largest[d] = nan[d] ? 0 : bits_of(change);
            }
            f.centres[d][c] = centre[d];
        }
    }
    if constexpr (!Start) {
        or_flag(f.words + f_nan0, nan[0]);
        or_flag(f.words + f_nan1, nan[1]);
        max_bits(f.words + m_change0, largest[0]);
        max_bits(f.words + m_change1, largest[1]);
    }
}

// `push`: a step onto a window of `length`, oldest first.
__device__ void push(double* window, std::int64_t& count, std::int64_t length, double value) {
    if (count < length) {
        window[count] = value;
        ++count;
        return;
    }
    for (std::int64_t k = 0; k + 1 < length; ++k) {
        window[k] = window[k + 1];
    }
    window[length - 1] = value;
}

// `estimate_of` by the whole block: zero where the last step is exactly zero (an
// exact fixed point, rule version 6); else +inf with fewer steps than the window
// or a step not positive and finite; else the logarithms (a thread each), the rate
// fit's dot product in `reduce::blocked_dot`'s order (one block of the window)
// and the exponential, the last two by thread 0. Every thread returns it.
__device__ double estimate_of(const flow_view& f, const double* steps, std::int64_t count,
                              double scale, double* logs, double* broadcast) {
    const std::int64_t n = f.window;
    // Every thread reads the same word, so the return is the block's.
    if (count > 0 && steps[count - 1] == 0.0) {
        return 0.0;
    }
    bool good = count >= n;
    for (std::int64_t k = threadIdx.x; k < n; k += blockDim.x) {
        good = good && positive_and_finite(steps[k]);
    }
    good = __syncthreads_and(good) != 0;
    if (good) {
        for (std::int64_t k = threadIdx.x; k < n; k += blockDim.x) {
            logs[k] = elementary::log(steps[k]);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        double estimate = infinity();
        if (good) {
            const double* x = f.abscissa;
            const auto product = [x, logs](std::int64_t i) { return x[i] * logs[i]; };
            double dot = 0.0;
            dot += pin::pairwise_of(product, 0, n);
            const double slope = dot / f.abscissa_square;
            const double rho = elementary::exp(slope);
            if (0.0 < rho && rho < 1.0) {
                estimate = steps[n - 1] * rho / (1.0 - rho) / scale;
            }
        }
        broadcast[0] = estimate;
    }
    __syncthreads();
    const double out = broadcast[0];
    __syncthreads();
    return out;
}

// `residual` and `stop`: the velocity step and the residual into the record;
// the velocity step's bound, or the rule's record of the step (with (e), its
// scale's refusal first) and whether (a) and (e) hold. One block.
__global__ void rule_kernel(flow_view f) {
    extern __shared__ double logs[];
    __shared__ double broadcast[1];
    __shared__ bool skip;
    // One read of the failure word for the block, before thread 0 can write it
    // below (prompt 105b).
    if (threadIdx.x == 0) {
        skip = failed(f);
    }
    __syncthreads();
    if (skip) {
        return;
    }
    std::int64_t* w = f.words;
    double* r = record_reals_of(f);
    const double change0 =
        w[f_nan0] != 0 ? quiet_nan() : double_of(static_cast<std::uint64_t>(w[m_change0]));
    const double change1 =
        w[f_nan1] != 0 ? quiet_nan() : double_of(static_cast<std::uint64_t>(w[m_change1]));
    // Python's `max(du, dv)`.
    const double step = change1 > change0 ? change1 : change0;
    const double residual = step / f.residual_scale;
    if (!f.error_estimate) {
        if (threadIdx.x == 0) {
            r[r_step] = step;
            r[r_residual] = residual;
            if (residual < f.convergence_tol && record_words_of(f)[q_capped] == 0) {
                w[c_stopped] = 1;
            }
        }
        return;
    }
    const double nu_scale = r[r_nu_scale];
    if (f.coupled && !positive_and_finite(nu_scale)) {
        if (threadIdx.x == 0) {
            r[r_step] = step;
            r[r_residual] = residual;
            fail(f, host::failure::nu_scale);
            f.reals[x_nu_scale] = nu_scale;
        }
        return;
    }
    // Every thread reads the counts before thread 0 pushes.
    std::int64_t count = w[c_count];
    std::int64_t nu_count = w[c_nu_count];
    __syncthreads();
    if (threadIdx.x == 0) {
        r[r_step] = step;
        r[r_residual] = residual;
        w[c_recorded] = 1;
        push(f.steps, count, f.window, step);
        w[c_count] = count;
        if (f.viscosity_condition) {
            push(f.nu_steps, nu_count, f.window, r[r_viscosity_step]);
            w[c_nu_count] = nu_count;
        }
    }
    __syncthreads();
    count = w[c_count];
    nu_count = w[c_nu_count];
    const double estimate = estimate_of(f, f.steps, count, f.velocity_scale, logs, broadcast);
    double viscosity_estimate = quiet_nan();
    double scale_read = quiet_nan();
    bool viscosity_ok = true;
    if (f.viscosity_condition) {
        scale_read = nu_scale;
        viscosity_estimate = estimate_of(f, f.nu_steps, nu_count, nu_scale, logs, broadcast);
        viscosity_ok = viscosity_estimate < f.iteration_tol;
    }
    if (threadIdx.x == 0) {
        r[r_estimate] = estimate;
        r[r_viscosity_estimate] = viscosity_estimate;
        r[r_nu_scale] = scale_read;
        // The iteration's own solves met their stops (rule version 6, AUD-20): the
        // record's words, which the correction and the k-epsilon step wrote.
        const std::int64_t* q = record_words_of(f);
        w[c_estimates] = (estimate < f.iteration_tol && viscosity_ok && q[q_capped] == 0 &&
                          q[q_converged] != 0)
                             ? 1
                             : 0;
    }
}

// The corrected faces' mass imbalance (`mass_imbalance`, `imbalance_cells`) and
// its magnitude, where the rule asks for it.
__global__ void imbalance_kernel(flow_view f) {
    if (failed(f) || f.words[c_estimates] == 0) {
        return;
    }
    for (std::size_t c = thread_index(); c < f.n; c += thread_stride()) {
        const std::size_t i = c % f.nx;
        const std::size_t j = c / f.nx;
        const std::size_t fu = c + j;
        double sum = (f.u[fu + 1] - f.u[fu]) * f.area[0][j];
        sum = sum + (f.v[c + f.nx] - f.v[c]) * f.area[1][i];
        const double value = lanes::keep(~static_cast<mask>(f.solid[c]), f.imbalance_rho * sum);
        f.imbalance[c] = value;
        f.magnitude[c] = std::fabs(value);
    }
}

}  // namespace

// ---------------------------------------------------------------------------
// The solver's state

struct solver_state {
    const grid::grid<2>* grid = nullptr;
    modules m;
    host::flow_input<2> input;
    bool coupled = false;
    // An outer iteration in two launches with the CPU core's eigensolver between
    // them: the corrector has a coarsest level (the multigrid).
    bool split = false;
    std::unique_ptr<device_resources> run;
    flow_view f;
    std::vector<double> fixed_mu;
    std::optional<cfdcore::stopping::rule> rule;
    bool stepped = false;
    std::size_t capacity = 0;
    // The host's copies of the chunk's words and of a launch's records, allocated
    // at construction so that a chunk allocates nothing (review 105 S8).
    std::vector<std::int64_t> words_host;
    std::vector<double> reals_host;
    std::vector<std::int64_t> qwords_host;
    std::unique_ptr<reduction_plan> worst;
    std::unique_ptr<reduction_plan> absolute;
    std::unique_ptr<reduction_plan> signed_sum;
    double* summary = nullptr;
    std::size_t slot = 0;
    std::size_t slot_front = 0;
    std::size_t slot_back = 0;
    std::int64_t nodes_outside = 0;
    std::int64_t nodes_body = 0;
    double seconds = 0.0;
};

}  // namespace cfdcore::cuda::flow::internal

namespace cfdcore::cuda::flow {

using internal::flow_view;
using internal::solver_state;
namespace fi = internal;

namespace {

void require(bool condition, const char* what) {
    if (!condition) {
        throw std::invalid_argument(std::string("device flow: ") + what);
    }
}

// The CPU core's modules the device's were made from, for the CPU core's check
// and for the failures' numbers.
host::modules<2> cpu_modules(const modules& m) {
    host::modules<2> out;
    if (m.predictor != nullptr) {
        out.predictor = const_cast<cfdcore::momentum::predictor<2>*>(&m.predictor->cpu());
    }
    if (m.corrector != nullptr) {
        out.corrector = const_cast<cfdcore::pressure::corrector<2>*>(&m.corrector->cpu());
    }
    out.outlets = m.outlets;
    if (m.model != nullptr) {
        out.model = const_cast<cfdcore::turbulence::model<2>*>(&m.model->cpu());
    }
    if (m.walls != nullptr) {
        out.walls = const_cast<cfdcore::walls::boundary<2>*>(&m.walls->cpu());
    }
    return out;
}

// The largest window the rule kernel's shared memory holds.
constexpr std::int64_t largest_window = 4096;
// The outer iterations a graph launch holds at most: a longer chunk is several.
constexpr std::size_t chunk_capacity = 2048;

struct arena_count {
    std::size_t bytes = 0;
    void add(std::size_t count, std::size_t times = 1) {
        bytes += times * device_resources::carve_bytes(count);
    }
};

}  // namespace

std::string_view solver::check(const grid::grid<2>& g, const modules& m,
                               const host::flow_input<2>& input) {
    if (m.predictor == nullptr || m.corrector == nullptr || m.outlets == nullptr) {
        return "the predictor, the corrector and the outlets are required";
    }
    const std::string_view reason = host::solver<2>::check(g, cpu_modules(m), input);
    if (!reason.empty()) {
        return reason;
    }
    if (&m.predictor->mesh() != &g || &m.corrector->mesh() != &g ||
        (m.model != nullptr && &m.model->mesh() != &g) ||
        (m.walls != nullptr && &m.walls->mesh() != &g)) {
        return "a device module is on another grid";
    }
    if (input.rule == host::stop_rule::error_estimate &&
        static_cast<std::int64_t>(input.keys.window) > largest_window) {
        return "the window holds more steps than the device's rule kernel takes (4096)";
    }
    return {};
}

solver::solver(std::unique_ptr<solver_state> s) : state_(std::move(s)) {}
solver::~solver() = default;

std::unique_ptr<solver> solver::create(const grid::grid<2>& g, const modules& m,
                                       const host::flow_input<2>& input, status& out) {
    const std::string_view reason = check(g, m, input);
    if (!reason.empty()) {
        throw std::invalid_argument("device flow: " + std::string(reason));
    }
    auto s = std::make_unique<solver_state>();
    s->grid = &g;
    s->m = m;
    s->input = input;
    s->coupled = input.mode == host::viscosity_mode::coupled;
    s->split = m.corrector->has_coarsest();
    s->fixed_mu.assign(input.mu_eff.begin(), input.mu_eff.end());
    s->input.mu_eff = {};
    if (input.rule == host::stop_rule::error_estimate) {
        s->rule.emplace(input.keys);
    }
    const std::size_t nx = g.cells(0);
    const std::size_t ny = g.cells(1);
    const std::size_t n = nx * ny;
    const std::size_t f0 = ny * (nx + 1);
    const std::size_t f1 = (ny + 1) * nx;
    const std::size_t window = s->rule ? input.keys.window : 1;
    std::vector<std::int64_t> live_cells;
    std::vector<std::int64_t> live_masks(n);
    for (std::size_t i = 0; i < n; ++i) {
        const bool live = !g.solid(i);
        live_masks[i] = static_cast<std::int64_t>(lanes::mask_of(live));
        if (live) {
            live_cells.push_back(static_cast<std::int64_t>(i));
        }
    }
    std::vector<std::int64_t> to[2], from[2];
    for (int d = 0; d < 2; ++d) {
        for (const auto& c : m.outlets->copies(d)) {
            to[d].push_back(static_cast<std::int64_t>(c.to));
            from[d].push_back(static_cast<std::int64_t>(c.from));
        }
    }
    std::vector<std::int64_t> checked[2][2];
    if (s->coupled) {
        const auto& cpu = m.model->cpu();
        for (int d = 0; d < 2; ++d) {
            for (const std::size_t face : cpu.domain_faces(d)) {
                checked[d][0].push_back(static_cast<std::int64_t>(face));
            }
            for (const std::size_t face : cpu.vent_faces(d)) {
                checked[d][1].push_back(static_cast<std::int64_t>(face));
            }
        }
    }
    arena_count need;
    need.add(n, 15);
    need.add(live_cells.size());
    for (int d = 0; d < 2; ++d) {
        need.add(to[d].size(), 2);
        need.add(checked[d][0].size());
        need.add(checked[d][1].size());
    }
    need.add(window, 3);
    need.add(fi::chunk_word_count);
    need.add(fi::chunk_real_count);
    need.add(chunk_capacity * fi::record_real_count);
    need.add(chunk_capacity * fi::record_word_count);
    need.add(3);
    need.bytes += reduction_plan::arena_bytes(reduction::max_norm, n);
    need.bytes += 2 * reduction_plan::arena_bytes(reduction::pairwise_sum, n);
    s->run = device_resources::create(need.bytes, out);
    if (s->run == nullptr) {
        return nullptr;
    }
    device_resources& run = *s->run;
    // The modules enqueue on the solve's stream from here on.
    out = m.predictor->share_stream(run);
    if (out.ok()) {
        out = m.corrector->share_stream(run);
    }
    if (!out.ok()) {
        return nullptr;
    }
    flow_view& f = s->f;
    f.nx = nx;
    f.ny = ny;
    f.n = n;
    f.f0 = f0;
    f.f1 = f1;
    f.corners = (nx + 1) * (ny + 1);
    f.coupled = s->coupled;
    f.error_estimate = s->rule.has_value();
    f.viscosity_condition = s->rule && input.keys.viscosity_condition;
    f.mu = input.mu;
    f.rho = input.rho;
    f.imbalance_rho = m.corrector->cpu().rho();
    f.nu = input.nu;
    f.alpha = input.alpha_turbulence;
    f.keep = 1.0 - input.alpha_turbulence;
    f.residual_scale = input.residual_scale;
    f.convergence_tol = input.convergence_tol;
    const auto words = [&](const std::vector<std::int64_t>& host) -> std::int64_t* {
        const device_words d = run.carve_words(host.size());
        if (out.ok() && !host.empty()) {
            out = run.upload_words(d, host);
        }
        return d.data;
    };
    // The resident u, v and p are the predictor's own arrays, which its kernels
    // read: the outlets write them, the correction's end writes them.
    const momentum::resident_arrays& pa = m.predictor->arrays();
    f.u = pa.u.data;
    f.v = pa.v.data;
    f.p = pa.p.data;
    for (double** field : {&f.k, &f.eps, &f.nu_t, &f.centres[0], &f.centres[1], &f.k_next,
                           &f.eps_next, &f.nu_t_step, &f.nu_t_next, &f.imbalance, &f.magnitude}) {
        *field = run.carve(n).data;
    }
    f.live = reinterpret_cast<const lanes::mask*>(words(live_masks));
    f.live_cells = words(live_cells);
    f.live_count = live_cells.size();
    for (int d = 0; d < 2; ++d) {
        f.copy_to[d] = words(to[d]);
        f.copy_from[d] = words(from[d]);
        f.copies[d] = to[d].size();
        for (int kind = 0; kind < 2; ++kind) {
            f.checked[d][kind] = words(checked[d][kind]);
            f.checked_count[d][kind] = checked[d][kind].size();
        }
    }
    if (s->rule) {
        const cfdcore::stopping::rule_keys& keys = input.keys;
        f.window = static_cast<std::int64_t>(keys.window);
        f.velocity_scale = keys.velocity_scale;
        f.flux_scale = keys.flux_scale;
        f.iteration_tol = keys.iteration_error_tol;
        f.mass_tol = keys.mass_imbalance_tol;
        f.hold = static_cast<std::int64_t>(keys.hold);
        // np.arange(n) - (n - 1) / 2.0 and its square's sum, as the CPU core's rule
        // forms them.
        std::vector<double> abscissa(keys.window);
        const double centre = static_cast<double>(keys.window - 1) / 2.0;
        for (std::size_t k = 0; k < keys.window; ++k) {
            abscissa[k] = static_cast<double>(k) - centre;
        }
        f.abscissa_square = reduce::blocked_dot(abscissa, abscissa, keys.window);
        const device_span a = run.carve(keys.window);
        if (out.ok()) {
            out = run.upload(a, abscissa);
        }
        f.abscissa = a.data;
    } else {
        f.abscissa = run.carve(1).data;
    }
    f.steps = run.carve(window).data;
    f.nu_steps = run.carve(window).data;
    // The predictor's, the corrector's, the model's and the boundary's arrays.
    f.mu_eff = pa.mu_eff.data;
    for (int c = 0; c < 2; ++c) {
        f.stencil[c] = m.predictor->stencil(c).data;
        f.wall_read[c] = m.predictor->wall_read(c);
    }
    f.wall[0] = pa.wall_u.data;
    f.wall[1] = pa.wall_v.data;
    f.solid = m.predictor->solid();
    const pressure::corrector::resident_arrays ca = m.corrector->resident();
    f.corrected[0] = ca.velocity[0].data;
    f.corrected[1] = ca.velocity[1].data;
    f.p_next = ca.p_next.data;
    f.pressure_words = ca.words;
    const pressure::corrector::result_index index = pressure::corrector::result_words();
    f.w_status = index.status;
    f.w_iterations = index.iterations;
    f.w_products = index.products;
    f.w_capped = index.capped;
    f.area[0] = ca.area[0];
    f.area[1] = ca.area[1];
    if (s->coupled) {
        const turbulence::internal::model_view& mv =
            turbulence::internal::view_of(m.model->internals());
        f.step_words = mv.step_words;
        f.solve_words[0] = mv.solve_words[0];
        f.solve_words[1] = mv.solve_words[1];
        f.conditions =
            turbulence::internal::conditions_of(turbulence::internal::view_of(m.walls->internals()));
    }
    f.words = run.carve_words(fi::chunk_word_count).data;
    f.reals = run.carve(fi::chunk_real_count).data;
    f.record_reals = run.carve(chunk_capacity * fi::record_real_count).data;
    f.record_words = run.carve_words(chunk_capacity * fi::record_word_count).data;
    s->capacity = chunk_capacity;
    s->words_host.assign(fi::chunk_word_count, 0);
    s->reals_host.assign(chunk_capacity * fi::record_real_count, 0.0);
    s->qwords_host.assign(chunk_capacity * fi::record_word_count, 0);
    s->summary = run.carve(3).data;
    f.summary = s->summary;
    status plan_status;
    s->worst = std::make_unique<reduction_plan>(run, reduction::max_norm, n, 0, plan_status);
    if (out.ok()) {
        out = plan_status;
    }
    s->absolute = std::make_unique<reduction_plan>(run, reduction::pairwise_sum, n, 0, plan_status);
    if (out.ok()) {
        out = plan_status;
    }
    s->signed_sum =
        std::make_unique<reduction_plan>(run, reduction::pairwise_sum, n, 0, plan_status);
    if (out.ok()) {
        out = plan_status;
    }
    // A fixed viscosity is the predictor's mu_eff for the whole solve.
    if (out.ok() && input.mode == host::viscosity_mode::fixed) {
        out = run.upload(pa.mu_eff, s->fixed_mu);
    }
    if (out.ok()) {
        out = detail::status_of(
            cudaMemsetAsync(f.words, 0, fi::chunk_word_count * sizeof(std::int64_t),
                            run.stream()),
            "cudaMemsetAsync (words)");
    }
    if (out.ok()) {
        out = run.synchronize();
    }
    if (!out.ok()) {
        return nullptr;
    }
    s->slot = run.add_graph();
    s->slot_front = run.add_graph();
    s->slot_back = run.add_graph();
    return std::unique_ptr<solver>(new solver(std::move(s)));
}

namespace {

std::vector<std::int64_t> read_words(device_resources& run, const flow_view& f,
                                     status& st) {
    std::vector<std::int64_t> words(fi::chunk_word_count);
    if (st.ok()) {
        st = run.download_words({f.words, words.size()}, words);
    }
    return words;
}

// The chunk's words into the solver's own copy, which allocates nothing.
void read_words_into(device_resources& run, const flow_view& f, status& st,
                     std::vector<std::int64_t>& words) {
    if (st.ok()) {
        st = run.download_words({f.words, words.size()}, words);
    }
}

}  // namespace

status solver::start(const std::array<std::span<const double>, 2>& velocity,
                     std::span<const double> p, std::span<const double> k,
                     std::span<const double> eps, std::span<const double> nu_t) {
    solver_state& s = *state_;
    flow_view& f = s.f;
    require(velocity[0].size() == f.f0 && velocity[1].size() == f.f1,
            "a velocity is not one value per face");
    require(p.size() == f.n, "p is not one value per cell");
    const std::size_t expected = s.coupled ? f.n : 0;
    require(k.size() == expected && eps.size() == expected && nu_t.size() == expected,
            "k, eps and nu_t are one value per cell when coupled and empty otherwise");
    device_resources& run = *s.run;
    status st = run.upload({f.u, f.f0}, velocity[0]);
    if (st.ok()) {
        st = run.upload({f.v, f.f1}, velocity[1]);
    }
    if (st.ok()) {
        st = run.upload({f.p, f.n}, p);
    }
    if (st.ok() && s.coupled) {
        st = run.upload({f.k, f.n}, k);
        if (st.ok()) {
            st = run.upload({f.eps, f.n}, eps);
        }
        if (st.ok()) {
            st = run.upload({f.nu_t, f.n}, nu_t);
        }
    }
    if (st.ok()) {
        fi::centres_kernel<true><<<detail::blocks_for(f.n), detail::threads, 0, run.stream()>>>(f);
        st = detail::launched("flow centres_kernel");
    }
    // The rule fresh.
    std::vector<std::int64_t> words = read_words(run, f, st);
    words[fi::c_count] = 0;
    words[fi::c_nu_count] = 0;
    words[fi::c_recorded] = 0;
    words[fi::c_held] = 0;
    if (st.ok()) {
        st = run.upload_words({f.words, words.size()}, words);
    }
    if (s.rule) {
        s.rule->reset();
    }
    s.stepped = false;
    return st;
}

status solver::restore(std::span<const double> steps, std::span<const double> viscosity_steps,
                       std::size_t held, cfdcore::stopping::restore_status& result) {
    solver_state& s = *state_;
    if (!s.rule) {
        result = steps.empty() && viscosity_steps.empty() && held == 0
                     ? cfdcore::stopping::restore_status::ok
                     : cfdcore::stopping::restore_status::no_rule;
        return {};
    }
    if (s.stepped) {
        result = cfdcore::stopping::restore_status::already_stepped;
        return {};
    }
    result = s.rule->restore(steps, viscosity_steps, held);
    if (result != cfdcore::stopping::restore_status::ok) {
        return {};
    }
    device_resources& run = *s.run;
    flow_view& f = s.f;
    status st;
    if (!steps.empty()) {
        st = run.upload({f.steps, steps.size()}, steps);
    }
    if (st.ok() && !viscosity_steps.empty()) {
        st = run.upload({f.nu_steps, viscosity_steps.size()}, viscosity_steps);
    }
    std::vector<std::int64_t> words = read_words(run, f, st);
    words[fi::c_count] = static_cast<std::int64_t>(steps.size());
    words[fi::c_nu_count] = static_cast<std::int64_t>(viscosity_steps.size());
    words[fi::c_held] = static_cast<std::int64_t>(held);
    if (st.ok()) {
        st = run.upload_words({f.words, words.size()}, words);
    }
    return st;
}

namespace {

// The front of an outer iteration in `graph`: the record begun, the outlets,
// and with the model the effective viscosity, the stencil's and the walls'
// viscosities and the prediction's refusals.
status add_front(solver_state& s, detail::graph_builder& build, cudaGraph_t graph) {
    const flow_view& f = s.f;
    cudaStream_t stream = build.stream();
    return build.capture(graph, [&] {
        fi::begin_kernel<<<1, 1, 0, stream>>>(f);
        status w = detail::launched("flow begin_kernel");
        if (w.ok() && f.copies[0] + f.copies[1] > 0) {
            fi::outlets_kernel<<<detail::blocks_for(f.copies[0] + f.copies[1]), detail::threads, 0,
                                 stream>>>(f);
            w = detail::launched("flow outlets_kernel");
        }
        if (!s.coupled) {
            return w;
        }
        if (w.ok()) {
            fi::effective_kernel<<<detail::blocks_for(f.n), detail::threads, 0, stream>>>(f);
            w = detail::launched("flow effective_kernel");
        }
        if (w.ok()) {
            w = s.m.predictor->enqueue_stencil();
        }
        if (w.ok()) {
            const turbulence::internal::wall_view& wv =
                turbulence::internal::view_of(s.m.walls->internals());
            const double* elsewhere[2] = {f.stencil[0], f.stencil[1]};
            double* out[2] = {f.wall[0], f.wall[1]};
            w = turbulence::internal::enqueue_wall_viscosity(wv, f.k, elsewhere, out, nullptr,
                                                             stream);
        }
        if (w.ok()) {
            fi::wall_check_kernel<<<detail::blocks_for(2 * f.corners), detail::threads, 0,
                                    stream>>>(f);
            w = detail::launched("flow wall_check_kernel");
        }
        if (w.ok()) {
            fi::decide_predict_kernel<<<1, 1, 0, stream>>>(f);
            w = detail::launched("flow decide_predict_kernel");
        }
        return w;
    });
}

// The prediction and the correction's inputs copied in, then the correction's
// `part` (0 whole without a coarsest level, 1 or 2 with one), in `graph`.
status add_prediction(solver_state& s, detail::graph_builder& build, cudaGraph_t root,
                      cudaGraph_t graph, int part) {
    const flow_view& f = s.f;
    cudaStream_t stream = build.stream();
    status st;
    if (part != 2) {
        st = build.capture(graph, [&] {
            const momentum::viscosities kind{s.input.mode != host::viscosity_mode::laminar,
                                             s.coupled};
            status w = s.m.predictor->enqueue(kind);
            const momentum::resident_arrays& pa = s.m.predictor->arrays();
            const pressure::corrector::resident_arrays ca = s.m.corrector->resident();
            const std::pair<device_span, device_span> copies[] = {
                {pa.star_u, ca.star[0]},
                {pa.star_v, ca.star[1]},
                {pa.diagonal_u, ca.diagonal[0]},
                {pa.diagonal_v, ca.diagonal[1]},
                {device_span{f.p, f.n}, ca.p}};
            for (const auto& [from, to] : copies) {
                if (w.ok()) {
                    w = detail::status_of(cudaMemcpyAsync(to.data, from.data,
                                                          from.size * sizeof(double),
                                                          cudaMemcpyDeviceToDevice, stream),
                                          "cudaMemcpyAsync (to the correction)");
                }
            }
            return w;
        });
    }
    if (st.ok()) {
        st = s.m.corrector->add_resident(root, graph, part);
    }
    return st;
}

// The back of an outer iteration in `graph`: the correction's end, with the model
// the step and its checks, the relaxation and condition (e)'s scale; the
// residual, the rule and the imbalance; and the iteration's end.
status add_back(solver_state& s, detail::graph_builder& build, cudaGraph_t root,
                cudaGraph_t graph, bool loop) {
    const flow_view& f = s.f;
    cudaStream_t stream = build.stream();
    const unsigned cells = detail::blocks_for(f.n);
    status st = build.capture(graph, [&] {
        fi::pressure_verdict_kernel<<<1, 1, 0, stream>>>(f);
        status w = detail::launched("flow pressure_verdict_kernel");
        if (!w.ok()) {
            return w;
        }
        fi::corrected_kernel<<<detail::blocks_for(f.f0 + f.f1 + f.n), detail::threads, 0,
                               stream>>>(f);
        w = detail::launched("flow corrected_kernel");
        if (!s.coupled) {
            return w;
        }
        if (w.ok()) {
            fi::faces_kernel<<<detail::blocks_for(f.f0 + f.f1), detail::threads, 0, stream>>>(f);
            w = detail::launched("flow faces_kernel");
        }
        if (w.ok()) {
            fi::decide_faces_kernel<<<1, 1, 0, stream>>>(f);
            w = detail::launched("flow decide_faces_kernel");
        }
        if (w.ok()) {
            w = turbulence::internal::enqueue_conditions(
                turbulence::internal::view_of(s.m.walls->internals()), f.u, f.v, f.k, f.eps,
                f.words + fi::c_failed, stream);
        }
        if (w.ok()) {
            fi::conditions_kernel<<<cells, detail::threads, 0, stream>>>(f);
            w = detail::launched("flow conditions_kernel");
        }
        if (w.ok()) {
            fi::decide_conditions_kernel<<<1, 1, 0, stream>>>(f);
            w = detail::launched("flow decide_conditions_kernel");
        }
        return w;
    });
    if (st.ok() && s.coupled) {
        turbulence::internal::step_io io;
        io.k = f.k;
        io.eps = f.eps;
        io.nu_t = f.nu_t;
        io.u = f.u;
        io.v = f.v;
        io.c = f.conditions;
        io.k_out = f.k_next;
        io.eps_out = f.eps_next;
        io.nu_t_out = f.nu_t_step;
        io.skip = f.words + fi::c_failed;
        turbulence::internal::step_handles handles;
        st = turbulence::internal::build_step(turbulence::internal::view_of(s.m.model->internals()),
                                              io, build, root, graph, handles);
    }
    if (st.ok()) {
        st = build.capture(graph, [&] {
            status w;
            if (s.coupled) {
                fi::stepped_kernel<<<1, 1, 0, stream>>>(f);
                w = detail::launched("flow stepped_kernel");
                if (w.ok()) {
                    fi::relax_kernel<<<cells, detail::threads, 0, stream>>>(f);
                    w = detail::launched("flow relax_kernel");
                }
                if (w.ok()) {
                    fi::commit_kernel<<<cells, detail::threads, 0, stream>>>(f);
                    w = detail::launched("flow commit_kernel");
                }
                if (w.ok()) {
                    fi::median_kernel<<<1, fi::median_threads, 0, stream>>>(f);
                    w = detail::launched("flow median_kernel");
                }
            }
            if (w.ok()) {
                fi::centres_kernel<false><<<cells, detail::threads, 0, stream>>>(f);
                w = detail::launched("flow centres_kernel");
            }
            if (w.ok()) {
                const std::size_t shared =
                    static_cast<std::size_t>(std::max<std::int64_t>(f.window, 1)) * sizeof(double);
                fi::rule_kernel<<<1, fi::rule_threads, shared, stream>>>(f);
                w = detail::launched("flow rule_kernel");
            }
            if (w.ok() && f.error_estimate) {
                fi::imbalance_kernel<<<cells, detail::threads, 0, stream>>>(f);
                w = detail::launched("flow imbalance_kernel");
                device_resources& run = *s.run;
                if (w.ok()) {
                    w = s.worst->enqueue(run, {f.imbalance, f.n}, {}, {s.summary, 1});
                }
                if (w.ok()) {
                    w = s.absolute->enqueue(run, {f.magnitude, f.n}, {}, {s.summary + 1, 1});
                }
                if (w.ok()) {
                    w = s.signed_sum->enqueue(run, {f.imbalance, f.n}, {}, {s.summary + 2, 1});
                }
            }
            if (w.ok()) {
                fi::end_kernel<<<1, 1, 0, stream>>>(f, loop);
                w = detail::launched("flow end_kernel");
            }
            return w;
        });
    }
    return st;
}

// The chunk's graph: the entry kernel and a while node over the outer
// iterations (the Jacobi preconditioner's form, with no coarsest level).
status record_chunk(solver_state& s) {
    device_resources& run = *s.run;
    const device_span key[] = {device_span{nullptr, 1}};
    if (detail::current(*run.state().graphs[s.slot], detail::key_of(key))) {
        return {};
    }
    cudaGraph_t root = nullptr;
    status st = detail::status_of(cudaGraphCreate(&root, 0), "cudaGraphCreate");
    if (!st.ok()) {
        return st;
    }
    detail::graph_owner owner(root);
    detail::graph_builder build(run.stream());
    flow_view& f = s.f;
    st = detail::status_of(cudaGraphConditionalHandleCreate(&f.outer, root, 0, 0),
                           "cudaGraphConditionalHandleCreate");
    if (st.ok() && s.coupled) {
        st = detail::status_of(cudaGraphConditionalHandleCreate(&f.go, root, 0, 0),
                               "cudaGraphConditionalHandleCreate");
    }
    if (st.ok()) {
        st = build.capture(root, [&] {
            fi::entry_kernel<<<1, 1, 0, run.stream()>>>(f, true);
            return detail::launched("flow entry_kernel");
        });
    }
    cudaGraph_t body = nullptr;
    if (st.ok()) {
        st = build.conditional(root, f.outer, cudaGraphCondTypeWhile, body);
    }
    if (st.ok()) {
        st = add_front(s, build, body);
    }
    cudaGraph_t go_body = body;
    if (st.ok() && s.coupled) {
        st = build.conditional(body, f.go, cudaGraphCondTypeIf, go_body);
    }
    if (st.ok()) {
        st = add_prediction(s, build, root, go_body, 0);
    }
    if (st.ok()) {
        s.nodes_body = detail::graph_builder::count(body);
        st = add_back(s, build, root, body, true);
    }
    if (!st.ok()) {
        return st;
    }
    s.nodes_outside = detail::graph_builder::count(root);
    s.nodes_body = detail::graph_builder::count(body);
    return detail::instantiate(*run.state().graphs[s.slot], owner.release(), detail::key_of(key));
}

// With the multigrid, an outer iteration's two graphs: the front, the
// prediction and the correction's first part, and the chunk's words copied to
// the pinned buffer; then the correction's second part and the back.
status record_split(solver_state& s) {
    device_resources& run = *s.run;
    const device_span key[] = {device_span{nullptr, 2}};
    if (detail::current(*run.state().graphs[s.slot_front], detail::key_of(key)) &&
        detail::current(*run.state().graphs[s.slot_back], detail::key_of(key))) {
        return {};
    }
    flow_view& f = s.f;
    for (int which = 0; which < 2; ++which) {
        cudaGraph_t root = nullptr;
        status st = detail::status_of(cudaGraphCreate(&root, 0), "cudaGraphCreate");
        if (!st.ok()) {
            return st;
        }
        detail::graph_owner owner(root);
        detail::graph_builder build(run.stream());
        if (s.coupled) {
            st = detail::status_of(cudaGraphConditionalHandleCreate(&f.go, root, 0, 0),
                                   "cudaGraphConditionalHandleCreate");
        }
        cudaGraph_t go_body = root;
        if (which == 0) {
            if (st.ok()) {
                st = add_front(s, build, root);
            }
            if (st.ok() && s.coupled) {
                st = build.conditional(root, f.go, cudaGraphCondTypeIf, go_body);
            }
            if (st.ok()) {
                st = add_prediction(s, build, root, go_body, 1);
            }
            if (st.ok()) {
                st = build.capture(root, [&] {
                    return detail::status_of(
                        cudaMemcpyAsync(run.state().pinned, f.words,
                                        fi::chunk_word_count * sizeof(std::int64_t),
                                        cudaMemcpyDeviceToHost, run.stream()),
                        "cudaMemcpyAsync (words)");
                });
            }
        } else {
            if (st.ok() && s.coupled) {
                st = build.capture(root, [&] {
                    fi::go_kernel<<<1, 1, 0, run.stream()>>>(f);
                    return detail::launched("flow go_kernel");
                });
                if (st.ok()) {
                    st = build.conditional(root, f.go, cudaGraphCondTypeIf, go_body);
                }
            }
            if (st.ok()) {
                st = add_prediction(s, build, root, go_body, 2);
            }
            if (st.ok()) {
                st = add_back(s, build, root, root, false);
            }
        }
        if (!st.ok()) {
            return st;
        }
        if (which == 0) {
            s.nodes_outside = detail::graph_builder::count(root);
        } else {
            s.nodes_body = detail::graph_builder::count(root);
        }
        st = detail::instantiate(*run.state().graphs[which == 0 ? s.slot_front : s.slot_back],
                                 owner.release(), detail::key_of(key));
        if (!st.ok()) {
            return st;
        }
    }
    return {};
}

// One graph launch of at most `count` outer iterations (with no coarsest level),
// or that many iterations of the two graphs and the host's eigensolver between
// them, and the chunk's words read.
status launch(solver_state& s, std::int64_t count, std::vector<std::int64_t>& words) {
    device_resources& run = *s.run;
    flow_view& f = s.f;
    status st;
    read_words_into(run, f, st, words);
    words[fi::c_max] = count;
    if (st.ok()) {
        st = run.upload_words({f.words, words.size()}, words);
    }
    if (!s.split) {
        if (st.ok()) {
            st = record_chunk(s);
        }
        if (st.ok()) {
            st = run.replay(s.slot);
        }
        read_words_into(run, f, st, words);
        return st;
    }
    if (st.ok()) {
        st = record_split(s);
    }
    if (st.ok()) {
        fi::entry_kernel<<<1, 1, 0, run.stream()>>>(f, false);
        st = detail::launched("flow entry_kernel");
    }
    for (std::int64_t i = 0; i < count && st.ok(); ++i) {
        st = run.replay(s.slot_front);
        if (st.ok()) {
            st = run.synchronize();
        }
        if (st.ok()) {
            const bool go = run.state().pinned[fi::c_failed] == 0;
            st = s.m.corrector->host_pseudo_inverse(go);
        }
        if (st.ok()) {
            st = run.replay(s.slot_back);
        }
        read_words_into(run, f, st, words);
        if (words[fi::c_failed] != 0 || words[fi::c_stopped] != 0) {
            break;
        }
    }
    return st;
}

}  // namespace

status solver::run(std::int64_t first, std::span<host::iteration_record> records,
                   host::chunk_result& result) {
    solver_state& s = *state_;
    flow_view& f = s.f;
    device_resources& run = *s.run;
    const auto started = std::chrono::steady_clock::now();
    result = host::chunk_result{};
    status st;
    std::size_t done = 0;
    std::vector<std::int64_t>& words = s.words_host;
    std::vector<double>& reals = s.reals_host;
    std::vector<std::int64_t>& qwords = s.qwords_host;
    while (done < records.size() && st.ok()) {
        const std::size_t count = std::min(s.capacity, records.size() - done);
        st = launch(s, static_cast<std::int64_t>(count), words);
        if (!st.ok()) {
            break;
        }
        const auto outer = static_cast<std::size_t>(words[fi::c_outer]);
        const bool failure = words[fi::c_failed] != 0;
        const std::size_t rows = outer + (failure ? 1 : 0);
        if (rows > 0) {
            st = run.download({f.record_reals, rows * fi::record_real_count},
                              {reals.data(), rows * fi::record_real_count});
            // The words copied as 64-bit values through the doubles' copy: more than
            // the pinned buffer of download_words holds.
            if (st.ok()) {
                st = run.download({reinterpret_cast<double*>(f.record_words),
                                   rows * fi::record_word_count},
                                  {reinterpret_cast<double*>(qwords.data()),
                                   rows * fi::record_word_count});
            }
        }
        if (!st.ok()) {
            break;
        }
        for (std::size_t r = 0; r < rows; ++r) {
            const double* x = reals.data() + r * fi::record_real_count;
            const std::int64_t* q = qwords.data() + r * fi::record_word_count;
            host::iteration_record& rec = records[done + r];
            rec = host::iteration_record{};
            rec.residual = x[fi::r_residual];
            rec.step = x[fi::r_step];
            rec.viscosity_step = x[fi::r_viscosity_step];
            rec.rule = {x[fi::r_estimate], x[fi::r_viscosity_estimate], x[fi::r_nu_scale]};
            rec.pressure_iterations = q[fi::q_iterations];
            rec.pressure_products = q[fi::q_products];
            rec.reached_cap = q[fi::q_capped] != 0;
            rec.k_fallbacks = static_cast<int>(q[fi::q_k_fallbacks]);
            rec.eps_fallbacks = static_cast<int>(q[fi::q_eps_fallbacks]);
            rec.solves_converged = q[fi::q_converged] != 0;
        }
        if (words[fi::c_recorded] != 0) {
            s.stepped = true;
        }
        result.outer += static_cast<std::int64_t>(outer);
        result.failure.iteration = first + static_cast<std::int64_t>(done + outer);
        if (failure) {
            host::chunk_failure& fl = result.failure;
            fl.kind = static_cast<host::failure>(words[fi::c_failure]);
            fl.component = static_cast<int>(words[fi::c_component]);
            fl.pressure = static_cast<cfdcore::pressure::solve_status>(words[fi::c_pressure]);
            if (fl.kind == host::failure::nu_scale) {
                std::vector<double> x(fi::chunk_real_count);
                st = run.download({f.reals, x.size()}, x);
                fl.nu_scale = x[fi::x_nu_scale];
            }
            if (fl.kind == host::failure::k_not_positive ||
                fl.kind == host::failure::eps_not_positive) {
                std::vector<double> field(f.n);
                const bool is_k = fl.kind == host::failure::k_not_positive;
                if (st.ok()) {
                    st = run.download({is_k ? f.k_next : f.eps_next, f.n}, field);
                }
                s.m.model->cpu().find_bad(field, fl.bad);
            }
            if (fl.kind == host::failure::conditions && st.ok()) {
                walls::conditions_fields c;
                // The boundary's arrays as the step read them, read back.
                const turbulence::internal::wall_view& wv =
                    turbulence::internal::view_of(s.m.walls->internals());
                const auto read = [&](const double* from, std::vector<double>& to,
                                      std::size_t n) {
                    to.assign(n, 0.0);
                    if (st.ok()) {
                        st = run.download({const_cast<double*>(from), n}, to);
                    }
                };
                for (int d = 0; d < 2; ++d) {
                    read(wv.inflow_k[d], c.inflow_k[d], d == 0 ? f.f0 : f.f1);
                    read(wv.inflow_eps[d], c.inflow_eps[d], d == 0 ? f.f0 : f.f1);
                    read(wv.tangential[d][0], c.low[d], d == 0 ? f.nx + 1 : f.ny + 1);
                    read(wv.tangential[d][1], c.high[d], d == 0 ? f.nx + 1 : f.ny + 1);
                }
                read(wv.eps_wall, c.eps_wall, f.n);
                read(wv.production, c.production, f.n);
                cfdcore::turbulence::conditions<2> spans;
                for (int d = 0; d < 2; ++d) {
                    spans.inflow_k[d] = c.inflow_k[d];
                    spans.inflow_eps[d] = c.inflow_eps[d];
                    spans.low[d][0] = c.low[d];
                    spans.high[d][0] = c.high[d];
                }
                spans.eps_held = s.m.walls->cpu().wall_cells();
                spans.eps_wall = c.eps_wall;
                spans.production_given = s.m.walls->cpu().wall_cells();
                spans.production = c.production;
                fl.conditions = s.m.model->cpu().check_formed(spans);
            }
            break;
        }
        done += outer;
        if (words[fi::c_stopped] != 0) {
            result.stopped = true;
            break;
        }
        if (outer < count) {
            break;
        }
    }
    s.seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    return st;
}

status solver::fields(const std::array<std::span<double>, 2>& velocity, std::span<double> p,
                      std::span<double> k, std::span<double> eps, std::span<double> nu_t) {
    solver_state& s = *state_;
    const flow_view& f = s.f;
    require(velocity[0].size() == f.f0 && velocity[1].size() == f.f1,
            "a velocity is not one value per face");
    require(p.size() == f.n, "p is not one value per cell");
    device_resources& run = *s.run;
    status st = run.download({f.u, f.f0}, velocity[0]);
    if (st.ok()) {
        st = run.download({f.v, f.f1}, velocity[1]);
    }
    if (st.ok()) {
        st = run.download({f.p, f.n}, p);
    }
    if (s.coupled) {
        require(k.size() == f.n && eps.size() == f.n && nu_t.size() == f.n,
                "k, eps and nu_t are one value per cell");
        if (st.ok()) {
            st = run.download({f.k, f.n}, k);
        }
        if (st.ok()) {
            st = run.download({f.eps, f.n}, eps);
        }
        if (st.ok()) {
            st = run.download({f.nu_t, f.n}, nu_t);
        }
    }
    return st;
}

status solver::window(std::vector<double>& steps, std::vector<double>& viscosity_steps) {
    solver_state& s = *state_;
    steps.clear();
    viscosity_steps.clear();
    if (!s.rule) {
        return {};
    }
    const flow_view& f = s.f;
    status st;
    const std::vector<std::int64_t> words = read_words(*s.run, f, st);
    steps.assign(static_cast<std::size_t>(words[fi::c_count]), 0.0);
    viscosity_steps.assign(static_cast<std::size_t>(words[fi::c_nu_count]), 0.0);
    if (st.ok() && !steps.empty()) {
        st = s.run->download({f.steps, steps.size()}, steps);
    }
    if (st.ok() && !viscosity_steps.empty()) {
        st = s.run->download({f.nu_steps, viscosity_steps.size()}, viscosity_steps);
    }
    return st;
}

status solver::held(std::size_t& out) {
    solver_state& s = *state_;
    out = 0;
    if (!s.rule) {
        return {};
    }
    status st;
    const std::vector<std::int64_t> words = read_words(*s.run, s.f, st);
    out = static_cast<std::size_t>(words[fi::c_held]);
    return st;
}

status solver::rule_calls(std::span<const rule_call> calls, std::vector<rule_outcome>& out) {
    solver_state& s = *state_;
    require(s.rule.has_value(), "the velocity step has no rule to call");
    flow_view& f = s.f;
    device_resources& run = *s.run;
    out.assign(calls.size(), rule_outcome{});
    status st;
    const double negative_infinity = -std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < calls.size() && st.ok(); ++i) {
        const rule_call& call = calls[i];
        std::vector<std::int64_t> words = read_words(run, f, st);
        words[fi::c_n] = 0;
        words[fi::c_max] = 1;
        words[fi::c_failed] = 0;
        words[fi::c_stopped] = 0;
        words[fi::c_estimates] = 0;
        // The velocity step as the maximum of two changes, the second -inf, so
        // that Python's max returns the step whatever it is.
        const bool nan = std::isnan(call.step);
        words[fi::f_nan0] = nan ? 1 : 0;
        words[fi::m_change0] = nan ? 0 : std::bit_cast<std::int64_t>(call.step);
        words[fi::f_nan1] = 0;
        words[fi::m_change1] = std::bit_cast<std::int64_t>(negative_infinity);
        std::vector<double> record(fi::record_real_count, 0.0);
        record[fi::r_viscosity_step] = call.viscosity_step;
        record[fi::r_nu_scale] = call.nu_scale;
        // The words travel through the doubles' copy, as `run` reads them back.
        std::vector<std::int64_t> record_ints(fi::record_word_count, 0);
        record_ints[fi::q_capped] = call.capped ? 1 : 0;
        record_ints[fi::q_converged] = call.converged ? 1 : 0;
        std::vector<double> record_words(fi::record_word_count, 0.0);
        std::memcpy(record_words.data(), record_ints.data(),
                    record_ints.size() * sizeof(std::int64_t));
        const std::vector<double> summary{call.found.worst, call.found.absolute_sum,
                                          call.found.signed_sum};
        if (st.ok()) {
            st = run.upload_words({f.words, words.size()}, words);
        }
        if (st.ok()) {
            st = run.upload({f.record_reals, record.size()}, record);
        }
        if (st.ok()) {
            st = run.upload({reinterpret_cast<double*>(f.record_words), record_words.size()},
                            record_words);
        }
        if (st.ok()) {
            st = run.upload({s.summary, 3}, summary);
        }
        if (st.ok()) {
            const std::size_t shared = static_cast<std::size_t>(f.window) * sizeof(double);
            fi::rule_kernel<<<1, fi::rule_threads, shared, run.stream()>>>(f);
            st = detail::launched("flow rule_kernel");
        }
        if (st.ok()) {
            fi::end_kernel<<<1, 1, 0, run.stream()>>>(f, false);
            st = detail::launched("flow end_kernel");
        }
        words = read_words(run, f, st);
        if (st.ok()) {
            st = run.download({f.record_reals, record.size()}, record);
        }
        rule_outcome& o = out[i];
        o.refused = words[fi::c_failed] != 0;
        o.estimates = words[fi::c_estimates] != 0;
        o.accepted = words[fi::c_stopped] != 0;
        o.reading = {record[fi::r_estimate], record[fi::r_viscosity_estimate],
                     record[fi::r_nu_scale]};
    }
    if (st.ok()) {
        s.stepped = true;
    }
    return st;
}

status solver::viscosity_scale(std::span<const double> nu_t, double& out) {
    solver_state& s = *state_;
    flow_view& f = s.f;
    require(nu_t.size() == f.n, "nu_t is not one value per cell");
    device_resources& run = *s.run;
    status st = run.upload({f.nu_t, f.n}, nu_t);
    std::vector<std::int64_t> words = read_words(run, f, st);
    words[fi::c_n] = 0;
    words[fi::c_failed] = 0;
    if (st.ok()) {
        st = run.upload_words({f.words, words.size()}, words);
    }
    if (st.ok()) {
        fi::median_kernel<<<1, fi::median_threads, 0, run.stream()>>>(f);
        st = detail::launched("flow median_kernel");
    }
    std::vector<double> record(fi::record_real_count);
    if (st.ok()) {
        st = run.download({f.record_reals, record.size()}, record);
    }
    out = record[fi::r_nu_scale];
    return st;
}

status solver::imbalance_summary(const std::array<std::span<const double>, 2>& velocity,
                                 cfdcore::stopping::imbalance_summary& out) {
    solver_state& s = *state_;
    flow_view& f = s.f;
    require(velocity[0].size() == f.f0 && velocity[1].size() == f.f1,
            "a velocity is not one value per face");
    require(s.rule.has_value(), "the velocity step reads no imbalance");
    device_resources& run = *s.run;
    status st = run.upload({f.u, f.f0}, velocity[0]);
    if (st.ok()) {
        st = run.upload({f.v, f.f1}, velocity[1]);
    }
    std::vector<std::int64_t> words = read_words(run, f, st);
    words[fi::c_failed] = 0;
    words[fi::c_estimates] = 1;
    if (st.ok()) {
        st = run.upload_words({f.words, words.size()}, words);
    }
    if (st.ok()) {
        fi::imbalance_kernel<<<detail::blocks_for(f.n), detail::threads, 0, run.stream()>>>(f);
        st = detail::launched("flow imbalance_kernel");
    }
    if (st.ok()) {
        st = s.worst->enqueue(run, {f.imbalance, f.n}, {}, {s.summary, 1});
    }
    if (st.ok()) {
        st = s.absolute->enqueue(run, {f.magnitude, f.n}, {}, {s.summary + 1, 1});
    }
    if (st.ok()) {
        st = s.signed_sum->enqueue(run, {f.imbalance, f.n}, {}, {s.summary + 2, 1});
    }
    std::vector<double> summary(3);
    if (st.ok()) {
        st = run.download({s.summary, 3}, summary);
    }
    out = {summary[0], summary[1], summary[2]};
    return st;
}

device_span solver::velocity(int c) const {
    const flow_view& f = state_->f;
    return c == 0 ? device_span{f.u, f.f0} : device_span{f.v, f.f1};
}
device_span solver::eddy_viscosity() const {
    return state_->coupled ? device_span{state_->f.nu_t, state_->f.n} : device_span{};
}
bool solver::coupled() const { return state_->coupled; }
const cfdcore::stopping::rule* solver::rule() const {
    return state_->rule ? &*state_->rule : nullptr;
}
const grid::grid<2>& solver::mesh() const { return *state_->grid; }
double solver::chunk_seconds() const { return state_->seconds; }

void solver::set_chunk_capacity(std::size_t count) {
    require(count >= 1 && count <= chunk_capacity,
            "a launch holds from 1 to 2048 outer iterations");
    state_->capacity = count;
}
std::size_t solver::chunk_capacity_of() const { return state_->capacity; }
std::int64_t solver::recordings() const {
    return state_->run->recordings(state_->split ? state_->slot_front : state_->slot);
}
std::int64_t solver::nodes_outside() const { return state_->nodes_outside; }
std::int64_t solver::nodes_per_iteration() const { return state_->nodes_body; }

}  // namespace cfdcore::cuda::flow
