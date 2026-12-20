// The k-epsilon model and the wall functions on the device (turbulence.hpp).
//
// Each kernel below is one pass of the CPU core's walk (core/src/turbulence.cpp,
// walls.cpp, scalar.cpp), one element per thread, the element's expression
// transcribed from the CPU core's block function named beside it or called
// through the shared helpers of scalar_cells.hpp. The CPU core walks rows; the
// device forms every element of a pass before the next pass reads it.
//
// A step's flags and maxima (a cell moves, the largest pseudo-time step, a bad
// cell) are ORs and maxima of the cells', exact in any order. The implicit
// solves' dot products are the CPU core's: a block a row, the row's pairwise sum
// (`reduce::block_dot`), the rows' sums added to 0.0 in order by the last block
// to finish (as the pressure correction's, pressure.cu).

#include "cfdcore/cuda/turbulence.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "blocks.cuh"
#include "cfdcore/lanes.hpp"
#include "cfdcore/scalar.hpp"
#include "cfdcore/scalar_cells.hpp"
#include "elementary.cuh"
#include "pairwise_plan.hpp"
#include "turbulence_internal.cuh"

namespace cfdcore::cuda::turbulence::internal {

namespace pin = pressure::internal;

namespace {

constexpr unsigned row_threads = 128;
constexpr double largest_double = 1.7976931348623157e308;

__device__ __forceinline__ std::size_t thread_index() {
    return static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
}
__device__ __forceinline__ std::size_t thread_stride() {
    return static_cast<std::size_t>(gridDim.x) * blockDim.x;
}
__device__ __forceinline__ bool skipped(const std::int64_t* skip) {
    return skip != nullptr && *skip != 0;
}
__device__ __forceinline__ std::uint64_t bits_of(double x) {
    return CFDCORE_BIT_CAST(std::uint64_t, x);
}
__device__ __forceinline__ double double_of(std::uint64_t b) {
    return CFDCORE_BIT_CAST(double, b);
}
// An order-preserving key of a double that is not a NaN, for an atomic maximum.
__device__ __forceinline__ unsigned long long key_of(double x) {
    const std::uint64_t b = bits_of(x);
    return (b >> 63) != 0 ? ~b : b | (std::uint64_t{1} << 63);
}
__device__ __forceinline__ double from_key(unsigned long long k) {
    return (k >> 63) != 0 ? double_of(k & ~(std::uint64_t{1} << 63)) : double_of(~k);
}

// A warp's OR of a flag and its maximum of a key, then one atomic a warp. The
// vote and the shuffles name the whole warp: every lane of it calls them, a lane
// past the last cell with the identity (false, key 0), so the mask never depends
// on whether the lanes have reconverged after a branch (prompt 105b). Every
// launch's blockDim.x is a multiple of 32, and no lane leaves its kernel before
// the call where another lane of its warp stays.
__device__ __forceinline__ void or_flag(std::int64_t* word, bool flag) {
    const unsigned any = __ballot_sync(0xffffffffu, flag);
    if (any != 0 && (threadIdx.x % 32) == 0) {
        atomicOr(reinterpret_cast<unsigned long long*>(word), 1ull);
    }
}
__device__ __forceinline__ void max_key(std::int64_t* word, unsigned long long key) {
    for (int offset = 16; offset > 0; offset /= 2) {
        // A lane whose source is past the warp's end reads its own key back.
        const unsigned long long other = __shfl_down_sync(0xffffffffu, key, offset);
        key = other > key ? other : key;
    }
    if ((threadIdx.x % 32) == 0) {
        atomicMax(reinterpret_cast<unsigned long long*>(word), key);
    }
}

// The cell's position.
__device__ __forceinline__ std::size_t col(const model_view& m, std::size_t c) { return c % m.nx; }
__device__ __forceinline__ std::size_t row(const model_view& m, std::size_t c) { return c / m.nx; }
// The cell's low face normal to direction 0 (layout::low_face).
__device__ __forceinline__ std::size_t u_face(const model_view& m, std::size_t c) {
    return c + row(m, c);
}

// `larger`: np.maximum of two magnitudes.
__device__ __forceinline__ double larger(double a, double b) {
    return lanes::select(lanes::mask_of(a > b), a, b);
}

// ---------------------------------------------------------------------------
// The pseudo-time step

__global__ void begin_kernel(model_view m, const std::int64_t* skip) {
    if (threadIdx.x != 0 || blockIdx.x != 0) {
        return;
    }
    std::int64_t* w = m.step_words;
    w[s_status] = skipped(skip) ? -1 : status_ok;
    w[s_moving] = 0;
    w[s_dt_bits] = 0;
    w[s_bad_k] = 0;
    w[s_bad_eps] = 0;
}

__device__ __forceinline__ bool stopped(const model_view& m) {
    return m.step_words[s_status] != status_ok;
}

// `carried_cells`: a face's velocity where it carries air, zero elsewhere.
__global__ void carry_kernel(model_view m, const double* u, const double* v) {
    if (stopped(m)) {
        return;
    }
    for (std::size_t t = thread_index(); t < m.f0 + m.f1; t += thread_stride()) {
        const int d = t < m.f0 ? 0 : 1;
        const std::size_t f = d == 0 ? t : t - m.f0;
        m.carried[d][f] = lanes::keep(m.live[d][f], (d == 0 ? u : v)[f]);
    }
}

// `step_cells`: cfl / rate where the cell moves, -1 elsewhere; the moving flag
// and the largest step.
__global__ void rate_kernel(model_view m) {
    if (stopped(m)) {
        return;
    }
    const std::size_t c = thread_index();
    bool moves = false;
    unsigned long long largest = 0;
    if (c < m.n) {
        const std::size_t i = col(m, c);
        const std::size_t j = row(m, c);
        const std::size_t fu = u_face(m, c);
        double rate = larger(std::fabs(m.carried[0][fu]), std::fabs(m.carried[0][fu + 1])) /
                      m.cell_w[0][i];
        rate = rate +
               larger(std::fabs(m.carried[1][c]), std::fabs(m.carried[1][c + m.nx])) / m.cell_w[1][j];
        const mask moving = m.fluid[c] & lanes::mask_of(rate > 0.0);
        const double step = lanes::select(moving, m.cfl / rate, -1.0);
        m.dt[c] = step;
        moves = moving != lanes::none;
        largest = step > 0.0 ? bits_of(step) : 0;
    }
    or_flag(m.step_words + s_moving, moves);
    max_key(m.step_words + s_dt_bits, largest);
}

// The step's refusal where no cell moves, by one thread, so that the status the
// next kernels read is written before any of their blocks reads it (prompt 105b:
// a word written by one block of a kernel is not read by another).
__global__ void moving_kernel(model_view m) {
    if (!stopped(m) && m.step_words[s_moving] == 0) {
        m.step_words[s_status] = status_nothing_moves;
    }
}

// `cap_cells` and the volume fluxes (`product_cells`).
__global__ void cap_kernel(model_view m) {
    if (stopped(m)) {
        return;
    }
    const double cap = double_of(static_cast<std::uint64_t>(m.step_words[s_dt_bits]));
    for (std::size_t t = thread_index(); t < m.n + m.f0 + m.f1; t += thread_stride()) {
        if (t < m.n) {
            m.dt[t] = lanes::select(lanes::mask_of(m.dt[t] < 0.0), cap, m.dt[t]);
        } else {
            const std::size_t g = t - m.n;
            const int d = g < m.f0 ? 0 : 1;
            const std::size_t f = d == 0 ? g : g - m.f0;
            m.flux[d][f] = m.carried[d][f] * m.area[d][f];
        }
    }
}

// ---------------------------------------------------------------------------
// The strain and the terms

// `gradient_cells` of u's pair at corner k (du/dy): u's carried faces below
// and above the corner, an edge's tangential value beyond the field.
__device__ __forceinline__ double gradient_u(const model_view& m, const double* u,
                                            const double* low, const double* high,
                                            std::size_t k) {
    const std::size_t i = k % (m.nx + 1);
    const std::size_t j = k / (m.nx + 1);
    const double below = j > 0 ? u[i + (j - 1) * (m.nx + 1)] : low[i];
    const double above = j < m.ny ? u[i + j * (m.nx + 1)] : high[i];
    return lanes::keep(m.defined[0][k], (above - below) / m.span[0][k]);
}

// The same of v's pair (dv/dx): v's carried faces left and right of the corner.
__device__ __forceinline__ double gradient_v(const model_view& m, const double* v,
                                            const double* low, const double* high,
                                            std::size_t k) {
    const std::size_t i = k % (m.nx + 1);
    const std::size_t j = k / (m.nx + 1);
    const double left = i > 0 ? v[(i - 1) + j * m.nx] : low[j];
    const double right = i < m.nx ? v[i + j * m.nx] : high[j];
    return lanes::keep(m.defined[1][k], (right - left) / m.span[1][k]);
}

// The pair's shear at each corner: u's gradient, then v's added to it.
__global__ void shear_kernel(model_view m, conditions_view cv) {
    if (stopped(m)) {
        return;
    }
    for (std::size_t k = thread_index(); k < m.corners; k += thread_stride()) {
        const double g_u = gradient_u(m, m.carried[0], cv.low[0], cv.high[0], k);
        const double g_v = gradient_v(m, m.carried[1], cv.low[1], cv.high[1], k);
        m.shear[k] = g_u + g_v;
    }
}

// One component's corner gradient alone (`corner_gradient`), of its carried
// faces.
template <int C>
__global__ void gradient_kernel(model_view m, const double* low, const double* high, double* out) {
    for (std::size_t k = thread_index(); k < m.corners; k += thread_stride()) {
        out[k] = C == 0 ? gradient_u(m, m.carried[0], low, high, k)
                        : gradient_v(m, m.carried[1], low, high, k);
    }
}

// `strain_cells`, then `production_cells` and the variant's growth and decay
// (`standard_cells` or `rng_cells`, eta and its cube by the device's pow).
template <bool Terms>
__global__ void terms_kernel(model_view m, conditions_view cv, const double* k_in,
                             const double* eps_in, const double* nu_t) {
    if (stopped(m)) {
        return;
    }
    for (std::size_t c = thread_index(); c < m.n; c += thread_stride()) {
        const std::size_t i = col(m, c);
        const std::size_t j = row(m, c);
        const std::size_t fu = u_face(m, c);
        const double along = (m.carried[0][fu + 1] - m.carried[0][fu]) / m.cell_w[0][i];
        double s2 = 2.0 * (along * along);
        const double across = (m.carried[1][c + m.nx] - m.carried[1][c]) / m.cell_w[1][j];
        s2 = s2 + 2.0 * (across * across);
        const std::size_t k = i + j * (m.nx + 1);
        const double sum = m.shear[k] + m.shear[k + 1] + m.shear[k + m.nx + 1] +
                           m.shear[k + m.nx + 2];
        const double centre = 0.25 * sum;
        s2 = s2 + centre * centre;
        const double strain = lanes::keep(m.fluid[c], s2);
        m.strain[c] = strain;
        if constexpr (!Terms) {
            continue;
        }
        const mask fluid = m.fluid[c];
        const double production =
            lanes::keep(fluid, lanes::select(cv.given[c], cv.production[c], nu_t[c] * strain));
        const double ratio = lanes::keep(fluid, eps_in[c] / k_in[c]);
        m.production[c] = production;
        m.ratio[c] = ratio;
        // k's sink linearised on this step's held eps (turbulence.cpp's
        // decay_k_cells, prompt 121).
        m.decay_k[c] = lanes::select(cv.held[c], cv.eps_wall[c] / k_in[c], ratio);
        if (!m.has_r) {
            m.growth_eps[c] = m.c_1 * ratio * production;
            m.decay_eps[c] = m.c_2 * ratio;
            continue;
        }
        const double eta = fluid == lanes::none ? 0.0 : std::sqrt(strain) * k_in[c] / eps_in[c];
        const double cube = elementary::power(eta, 3.0);
        m.eta[c] = eta;
        m.cube[c] = cube;
        const double coefficient =
            m.c_mu * cube * (1.0 - eta / m.eta_0) / (1.0 + m.beta * cube);
        const double ri = lanes::keep(fluid, coefficient * eps_in[c] * ratio);
        m.rng_r[c] = ri;
        const double negative = lanes::keep(lanes::mask_of(!(ri >= 0.0)), ri);
        const double positive = lanes::keep(lanes::mask_of(!(ri <= 0.0)), ri);
        m.growth_eps[c] = m.c_1 * ratio * production - negative;
        m.decay_eps[c] = lanes::keep(fluid, m.c_2 * ratio + positive / eps_in[c]);
    }
}

// ---------------------------------------------------------------------------
// The explicit part

// `advective_flux` of one quantity through face t of both directions' faces
// (direction 0's first): the boundary faces' upwind value, the interior faces'
// limited QUICK or upwind value, a vent face's value in place of the scheme's.
// Two arrays, one per direction, passed by value.
struct pair_of {
    const double* p[2] = {};
};

__global__ void advect_kernel(model_view m, const double* q, pair_of inflow_of) {
    if (stopped(m)) {
        return;
    }
    for (std::size_t t = thread_index(); t < m.f0 + m.f1; t += thread_stride()) {
        const int d = t < m.f0 ? 0 : 1;
        const std::size_t face = d == 0 ? t : t - m.f0;
        const std::size_t n = d == 0 ? m.nx : m.ny;
        // The faces' stride along d and the cells'.
        const std::size_t s = d == 0 ? 1 : m.nx;
        const std::size_t p = d == 0 ? face % (m.nx + 1) : face / m.nx;
        // The cell above the face along d (on its high side).
        const std::size_t high_cell = d == 0 ? face - face / (m.nx + 1) : face;
        const double* flux = m.flux[d];
        const double* inflow = inflow_of.p[d];
        const double volume_flux = flux[face];
        double out = 0.0;
        if (p == 0) {
            out = volume_flux * scalar::low_boundary_node(volume_flux, inflow[face], q[high_cell]);
        } else if (p == n) {
            out = volume_flux *
                  scalar::high_boundary_node(volume_flux, inflow[face], q[high_cell - s]);
        } else {
            const std::size_t low_cell = high_cell - s;
            const double low = q[low_cell];
            const double high = q[high_cell];
            const std::size_t f = p - 1;
            if (m.upwind) {
                out = scalar::upwind_face_flux(volume_flux, low, high);
            } else {
                const std::size_t fs = d == 0 ? 1 : m.nx;
                const std::size_t low_end = face - p * fs;
                const std::size_t high_end = face + (n - p) * fs;
                const bool at_low = f == 0;
                const bool at_high = f + 2 == n;
                const double below =
                    at_low ? scalar::low_boundary_node(flux[low_end], inflow[low_end], low)
                           : q[low_cell - s];
                const double above =
                    at_high ? scalar::high_boundary_node(flux[high_end], inflow[high_end], high)
                            : q[high_cell + s];
                const mask solid_below =
                    at_low ? lanes::none : static_cast<mask>(m.solid[low_cell - s]);
                const mask solid_above =
                    at_high ? lanes::none : static_cast<mask>(m.solid[high_cell + s]);
                const double* const* w = m.weights[d];
                out = scalar::quick_face_flux(volume_flux, low, high, below, above, solid_below,
                                              solid_above, w[0][f], w[1][f], w[2][f], w[3][f],
                                              w[4][f], w[5][f]);
            }
            if (m.vented && m.vents[d][face] != 0) {
                out = scalar::vent_face_flux(volume_flux, m.solid[low_cell] != 0,
                                             m.solid[high_cell] != 0, inflow[face], low, high);
            }
        }
        m.adv[d][face] = out;
    }
}

// What a pass of the explicit part forms (`part`): the advected field alone,
// the explicit field, or the explicit field with cells held.
enum class part { advected, grown, held };

// `explicit_cells`: the divergence, `q - dt div / V`, the growth, the held value.
template <part Part>
__global__ void explicit_kernel(model_view m, const double* q, const double* growth,
                                const mask* held, const double* held_value, double* out) {
    if (stopped(m)) {
        return;
    }
    for (std::size_t c = thread_index(); c < m.n; c += thread_stride()) {
        const std::size_t fu = u_face(m, c);
        double divergence = m.adv[0][fu + 1] - m.adv[0][fu];
        divergence = divergence + m.adv[1][c + m.nx];
        divergence = divergence - m.adv[1][c];
        double star = q[c] - m.dt[c] * divergence / m.volume[c];
        if constexpr (Part != part::advected) {
            star = lanes::keep(m.fluid[c], star + m.dt[c] * growth[c]);
        }
        if constexpr (Part == part::held) {
            star = lanes::select(held[c], held_value[c], star);
        }
        out[c] = star;
    }
}

// ---------------------------------------------------------------------------
// The conductances

// `gamma_cells` at one cell: nu + nu_t / sigma, 1 in a SOLID cell.
__device__ __forceinline__ double gamma_at(const model_view& m, const double* nu_t, double sigma,
                                           std::size_t c) {
    return lanes::select(m.fluid[c], m.nu + nu_t[c] / sigma, 1.0);
}

// `conductance_cells` of each face, zero on the domain's faces.
__global__ void conductance_kernel(model_view m, const double* nu_t, double sigma) {
    if (stopped(m)) {
        return;
    }
    for (std::size_t t = thread_index(); t < m.f0 + m.f1; t += thread_stride()) {
        const int d = t < m.f0 ? 0 : 1;
        const std::size_t face = d == 0 ? t : t - m.f0;
        const std::size_t p = d == 0 ? face % (m.nx + 1) : face / m.nx;
        const std::size_t n = d == 0 ? m.nx : m.ny;
        if (p == 0 || p == n) {
            m.cond[d][face] = 0.0;
            continue;
        }
        const std::size_t high_cell = d == 0 ? face - face / (m.nx + 1) : face;
        const std::size_t low_cell = high_cell - (d == 0 ? 1 : m.nx);
        const double low = gamma_at(m, nu_t, sigma, low_cell);
        const double high = gamma_at(m, nu_t, sigma, high_cell);
        const double share = m.far_share[d][p];
        const double value = low / (1.0 + share * (low / high - 1.0));
        m.cond[d][face] = lanes::keep(m.inner[d][face], value * m.area[d][face] / m.face_w[d][p]);
    }
}

// ---------------------------------------------------------------------------
// The implicit solve (`scalar::implicit_step` under the conjugate gradients)

// What one solve's kernels read beside the model: C*, the decay, the held
// cells (null for none), the output, its words and reals.
struct solve_io {
    const double* star = nullptr;
    const double* decay = nullptr;
    const mask* held = nullptr;
    double* out = nullptr;
    std::int64_t* w = nullptr;
    double* x = nullptr;
};

__device__ __forceinline__ unsigned* counter_of(const solve_io& s) {
    return reinterpret_cast<unsigned*>(s.w + v_counter);
}

// `neighbour_sum` of a field at cell (i, j): east, west, then north, south, a
// missing neighbour read as zero.
__device__ __forceinline__ double neighbour_sum(const model_view& m, const double* x,
                                               std::size_t c) {
    const std::size_t i = col(m, c);
    const std::size_t j = row(m, c);
    const std::size_t fu = c + j;
    const double east = i + 1 < m.nx ? x[c + 1] : 0.0;
    const double west = i > 0 ? x[c - 1] : 0.0;
    const double north = j + 1 < m.ny ? x[c + m.nx] : 0.0;
    const double south = j > 0 ? x[c - m.nx] : 0.0;
    const double sum = scalar::neighbour_terms(m.cond[0][fu + 1], east, m.cond[0][fu], west);
    return scalar::add_neighbours(sum, m.cond[1][c + m.nx], north, m.cond[1][c], south);
}

__global__ void solve_reset_kernel(model_view m, solve_io s) {
    if (threadIdx.x != 0 || blockIdx.x != 0) {
        return;
    }
    for (int k = 0; k < solve_word_count; ++k) {
        if (k != v_counter) {
            s.w[k] = 0;
        }
    }
    s.w[v_converged] = 1;
    s.w[v_done] = stopped(m) ? 1 : 0;
}

// `implicit_system` (`setup_cells`, per cell step) and the conjugate gradients'
// start (`start_cells`) and masks (`set_masks`): the diagonal's extra terms west,
// east, south, north, then the sink; a_P, b, |b|'s maximum and NaN flag; c and
// the preconditioner.
__global__ void setup_kernel(model_view m, solve_io s) {
    if (stopped(m)) {
        return;
    }
    const std::size_t c = thread_index();
    bool any = false;
    bool nan = false;
    unsigned long long largest = 0;
    if (c < m.n) {
        const std::size_t fu = u_face(m, c);
        double extra = m.cond[0][fu] + m.cond[0][fu + 1];
        extra = extra + m.cond[1][c];
        extra = extra + m.cond[1][c + m.nx];
        extra = extra + m.volume[c] * s.decay[c];
        any = extra != 0.0;
        const double over_dt = m.volume[c] / m.dt[c];
        const double a_p = scalar::system_diagonal(over_dt, extra);
        m.a_p[c] = a_p;
        const double b = scalar::system_rhs(over_dt, s.star[c]);
        m.b[c] = b;
        const double magnitude = std::fabs(b);
        nan = magnitude != magnitude;
        largest = nan ? 0 : bits_of(magnitude);
        const mask fluid = m.fluid[c];
        const mask free = s.held == nullptr ? fluid : fluid & ~s.held[c];
        m.free[c] = free;
        m.c[c] = lanes::keep(fluid, s.star[c]);
        m.inverse[c] = lanes::keep(free, 1.0 / a_p);
    }
    or_flag(s.w + v_any, any);
    or_flag(s.w + v_nan, nan);
    max_key(s.w + v_maxb, largest);
}

// The stop, tol times the largest |b| (NaN where one is); a system where
// nothing diffuses or sinks is not solved.
__global__ void stop_kernel(model_view m, solve_io s, double* reals) {
    if (stopped(m)) {
        return;
    }
    if (s.w[v_any] == 0) {
        s.w[v_done] = 1;
        return;
    }
    const double largest = double_of(static_cast<std::uint64_t>(s.w[v_maxb]));
    reals[r_stop] = m.tol * (s.w[v_nan] != 0 ? double_of(0x7ff8000000000000ULL) : largest);
}

// The true residual of c (`residual_cells`) and whether it misses the stop;
// with `Check` only in an iteration that confirms.
template <bool Check>
__global__ void residual_kernel(model_view m, solve_io s, const double* reals) {
    if (s.w[v_done] != 0 || (Check && s.w[v_check] == 0)) {
        return;
    }
    const double stop = reals[r_stop];
    const std::size_t c = thread_index();
    bool outside = false;
    if (c < m.n) {
        const double r =
            scalar::stencil_residual(m.b[c], neighbour_sum(m, m.c, c), m.a_p[c], m.c[c], m.free[c]);
        m.r[c] = r;
        outside = scalar::outside_stop(r, stop) != lanes::none;
    }
    or_flag(s.w + (Check ? v_outside2 : v_outside), outside);
}

// The start's decision: the start's residual meets the stop (converged with no
// iteration), or the iterations begin.
__global__ void first_decision_kernel(solve_io s, cudaGraphConditionalHandle loop) {
    if (s.w[v_done] == 0 && s.w[v_outside] == 0) {
        s.w[v_done] = 1;
    }
    cudaGraphSetConditional(loop, s.w[v_done] == 0 ? 1u : 0u);
}

// The passes of a row's kernel, each forming its cells' values and one term of a
// dot product per cell, the last block reading the dot product.
enum class pass { restart, product, update, direction };

template <pass P>
__global__ void row_kernel(model_view m, solve_io s, double* reals) {
    extern __shared__ double shared[];
    std::int64_t* w = s.w;
    if (w[v_done] != 0) {
        return;
    }
    // A pass of the restart or the direction: the direction alone where the
    // decision made one, without a dot product.
    const bool restart = P == pass::restart || (P == pass::direction && w[v_restart] != 0);
    if (P == pass::direction && !restart) {
        const double beta = reals[r_beta];
        const std::size_t j = blockIdx.x;
        for (std::size_t i = threadIdx.x; i < m.nx; i += blockDim.x) {
            const std::size_t c = i + j * m.nx;
            m.p[c] = m.p[c] * beta + m.z[c];
        }
        return;
    }
    double* terms = shared;
    double* values = shared + m.nx;
    const std::size_t j = blockIdx.x;
    const double alpha = reals[r_alpha];
    const double stop = reals[r_stop];
    bool outside = false;
    for (std::size_t i = threadIdx.x; i < m.nx; i += blockDim.x) {
        const std::size_t c = i + j * m.nx;
        double term = 0.0;
        if constexpr (P == pass::product) {
            const double q =
                lanes::keep(m.free[c], m.a_p[c] * m.p[c] - neighbour_sum(m, m.p, c));
            m.q[c] = q;
            term = m.p[c] * q;
        } else if constexpr (P == pass::update) {
            m.c[c] = m.c[c] + alpha * m.p[c];
            const double r = m.r[c] - alpha * m.q[c];
            m.r[c] = r;
            outside = outside || scalar::outside_stop(r, stop) != lanes::none;
            const double z = m.inverse[c] * r;
            m.z[c] = z;
            term = r * z;
        } else {
            const double z = m.inverse[c] * m.r[c];
            m.z[c] = z;
            m.p[c] = z;
            term = m.r[c] * z;
        }
        terms[i] = term;
    }
    if constexpr (P == pass::update) {
        or_flag(w + v_outside, outside);
    }
    __syncthreads();
    const double sum = pin::row_sum(m.plan, terms, values);
    if (threadIdx.x == 0) {
        m.rowsums[j] = sum;
    }
    if (!detail::last_block(counter_of(s)) || threadIdx.x != 0) {
        return;
    }
    double total = 0.0;
    for (std::size_t k = 0; k < m.ny; ++k) {
        total += m.rowsums[k];
    }
    if constexpr (P == pass::product) {
        reals[r_alpha] = reals[r_rz] / total;
        // The update's flag is formed afresh.
        w[v_outside] = 0;
    } else if constexpr (P == pass::update) {
        reals[r_rz_new] = total;
        ++w[v_iterations];
        w[v_check] = (w[v_outside] == 0 || w[v_iterations] == m.max_iter) ? 1 : 0;
        w[v_outside2] = 0;
    } else {
        reals[r_rz] = total;
        w[v_restart] = 0;
    }
}

// An iteration's decision (`conjugate_gradient`'s loop): a confirmed stop ends
// the solve converged; the cap ends it; a missed stop restarts from the true
// residual; otherwise beta and the next direction.
__global__ void decision_kernel(model_view m, solve_io s, double* reals,
                                cudaGraphConditionalHandle loop) {
    std::int64_t* w = s.w;
    if (w[v_done] == 0) {
        if (w[v_check] != 0) {
            if (w[v_outside2] == 0) {
                w[v_done] = 1;
            } else if (w[v_iterations] == m.max_iter) {
                w[v_done] = 1;
                w[v_converged] = 0;
            } else {
                w[v_restart] = 1;
                ++w[v_restarts];
            }
        } else {
            reals[r_beta] = reals[r_rz_new] / reals[r_rz];
            reals[r_rz] = reals[r_rz_new];
        }
    }
    cudaGraphSetConditional(loop, w[v_done] == 0 ? 1u : 0u);
}

// Whether the conjugate gradients' field leaves a cell it solves for at or
// below zero (`c[~fixed] > 0.0`, a NaN not positive).
__global__ void positive_kernel(model_view m, solve_io s) {
    if (stopped(m) || s.w[v_any] == 0) {
        return;
    }
    const std::size_t c = thread_index();
    bool bad = false;
    if (c < m.n) {
        bad = m.free[c] != lanes::none && !(m.c[c] > 0.0);
    }
    or_flag(s.w + v_nonpositive, bad);
}

// The fallback's decision: the field is the conjugate gradients' where they
// converged to a positive field, C* where nothing was solved, else Jacobi's from
// C*.
__global__ void fallback_kernel(model_view m, solve_io s, cudaGraphConditionalHandle loop) {
    std::int64_t* w = s.w;
    const bool solved = !stopped(m) && w[v_any] != 0;
    const bool fall = solved && !(w[v_converged] != 0 && w[v_nonpositive] == 0);
    w[v_fallback] = fall ? 1 : 0;
    w[v_jdone] = fall ? 0 : 1;
    w[v_jconverged] = 0;
    w[v_sweeps] = 0;
    w[v_current] = 0;
    w[v_jout] = 0;
    cudaGraphSetConditional(loop, fall ? 1u : 0u);
}

// The field where there is no fallback, and Jacobi's first iterate where there
// is.
__global__ void place_kernel(model_view m, solve_io s) {
    if (stopped(m)) {
        return;
    }
    const bool fall = s.w[v_fallback] != 0;
    const bool solved = s.w[v_any] != 0;
    for (std::size_t c = thread_index(); c < m.n; c += thread_stride()) {
        if (fall) {
            m.x[0][c] = s.star[c];
        } else {
            s.out[c] = solved ? m.c[c] : s.star[c];
        }
    }
}

// One Jacobi sweep (`sweep_cells`): the residual of x and the next iterate.
__global__ void jacobi_kernel(model_view m, solve_io s, const double* reals) {
    if (s.w[v_jdone] != 0) {
        return;
    }
    const double stop = reals[r_stop];
    const int current = static_cast<int>(s.w[v_current]);
    const double* x = m.x[current];
    double* next = m.x[1 - current];
    const std::size_t c = thread_index();
    bool outside = false;
    if (c < m.n) {
        const double r =
            scalar::stencil_residual(m.b[c], neighbour_sum(m, x, c), m.a_p[c], x[c], m.free[c]);
        outside = scalar::outside_stop(r, stop) != lanes::none;
        next[c] = scalar::jacobi_next(x[c], r, m.a_p[c], m.fluid[c]);
    }
    or_flag(s.w + v_jout, outside);
}

// A sweep's decision (`jacobi`): the residual met the stop (x is the field), the
// cap (x is the field), or the next iterate.
__global__ void jacobi_decision_kernel(model_view m, solve_io s,
                                       cudaGraphConditionalHandle loop) {
    std::int64_t* w = s.w;
    if (w[v_jdone] == 0) {
        if (w[v_jout] == 0) {
            w[v_jdone] = 1;
            w[v_jconverged] = 1;
        } else if (w[v_sweeps] >= m.max_iter) {
            w[v_jdone] = 1;
        } else {
            ++w[v_sweeps];
            w[v_current] = 1 - w[v_current];
        }
        w[v_jout] = 0;
    }
    cudaGraphSetConditional(loop, w[v_jdone] == 0 ? 1u : 0u);
}

__global__ void jacobi_out_kernel(model_view m, solve_io s) {
    if (s.w[v_fallback] == 0) {
        return;
    }
    const double* x = m.x[s.w[v_current]];
    for (std::size_t c = thread_index(); c < m.n; c += thread_stride()) {
        s.out[c] = x[c];
    }
}

// ---------------------------------------------------------------------------
// The end of a step

// `out_of_range_cells` of k and eps: a non-SOLID cell not positive and finite.
__global__ void bad_kernel(model_view m, const double* k, const double* eps) {
    if (stopped(m)) {
        return;
    }
    const std::size_t c = thread_index();
    bool bad_k = false;
    bool bad_eps = false;
    if (c < m.n && m.fluid[c] != lanes::none) {
        bad_k = !(k[c] > 0.0 && k[c] <= largest_double);
        bad_eps = !(eps[c] > 0.0 && eps[c] <= largest_double);
    }
    or_flag(m.step_words + s_bad_k, bad_k);
    or_flag(m.step_words + s_bad_eps, bad_eps);
}

// The status of k and eps, by one thread (as `moving_kernel`).
__global__ void verdict_kernel(model_view m) {
    if (stopped(m)) {
        return;
    }
    const bool bad_k = m.step_words[s_bad_k] != 0;
    const bool bad_eps = m.step_words[s_bad_eps] != 0;
    if (bad_k || bad_eps) {
        m.step_words[s_status] = bad_k ? status_k_not_positive : status_eps_not_positive;
    }
}

// Where the status is ok, `clear_solid_cells` and `viscosity_cells`.
__global__ void finish_kernel(model_view m, double* k, double* eps, double* nu_t) {
    if (stopped(m)) {
        return;
    }
    for (std::size_t c = thread_index(); c < m.n; c += thread_stride()) {
        const mask fluid = m.fluid[c];
        const double kc = lanes::keep(fluid, k[c]);
        const double ec = lanes::keep(fluid, eps[c]);
        k[c] = kc;
        eps[c] = ec;
        nu_t[c] = lanes::keep(fluid, m.c_mu * (kc * kc) / ec);
    }
}

// `viscosity_cells` alone (`eddy_viscosity`).
__global__ void eddy_kernel(model_view m, const double* k, const double* eps, double* out) {
    for (std::size_t c = thread_index(); c < m.n; c += thread_stride()) {
        out[c] = lanes::keep(m.fluid[c], m.c_mu * (k[c] * k[c]) / eps[c]);
    }
}

// ---------------------------------------------------------------------------
// The boundary (walls.cpp)

__device__ __forceinline__ std::size_t wall_u_face(const wall_view& w, std::size_t c) {
    return c + c / w.nx;
}

__global__ void wall_reset_kernel(wall_view w, const std::int64_t* skip) {
    if (threadIdx.x != 0 || blockIdx.x != 0 || skipped(skip)) {
        return;
    }
    const double negative_infinity = -double_of(0x7ff0000000000000ULL);
    w.words[0] = static_cast<std::int64_t>(key_of(negative_infinity));
    w.words[1] = static_cast<std::int64_t>(key_of(negative_infinity));
    w.words[2] = 0;
    w.words[3] = 0;
}

// The stand-ins' maxima (`largest_cells` of k and of eps over the non-SOLID
// cells, -inf elsewhere, a NaN flagged), the wall cells' eps and production,
// and the edges' tangential velocities (`tangential_cells`).
__global__ void wall_cells_kernel(wall_view w, const double* u, const double* v, const double* k,
                                  const double* eps, const std::int64_t* skip) {
    if (skipped(skip)) {
        return;
    }
    const std::size_t t = thread_index();
    bool nan_k = false;
    bool nan_eps = false;
    unsigned long long key_k = 0;
    unsigned long long key_eps = 0;
    if (t < w.n) {
        const double negative_infinity = -double_of(0x7ff0000000000000ULL);
        const double kv = lanes::select(w.fluid[t], k[t], negative_infinity);
        const double ev = lanes::select(w.fluid[t], eps[t], negative_infinity);
        nan_k = kv != kv;
        nan_eps = ev != ev;
        key_k = nan_k ? 0 : key_of(kv);
        key_eps = nan_eps ? 0 : key_of(ev);
    }
    max_key(w.words + 0, key_k);
    max_key(w.words + 1, key_eps);
    or_flag(w.words + 2, nan_k);
    or_flag(w.words + 3, nan_eps);
    if (t < w.wall_cells) {
        const std::size_t cell = static_cast<std::size_t>(w.cell[t]);
        const double u_k = w.root_c_mu * std::sqrt(k[cell]);
        const double cube = elementary::power(u_k, 3.0);
        double eps_sum = 0.0;
        double production_sum = 0.0;
        for (std::int64_t at = w.first[t]; at < w.last[t]; ++at) {
            const int c = 1 - static_cast<int>(w.direction[at]);
            const std::size_t low = c == 0 ? wall_u_face(w, cell) : cell;
            const std::size_t high = low + (c == 0 ? 1 : w.nx);
            const double* vel = c == 0 ? u : v;
            const double along = 0.5 * (lanes::keep(w.live[c][low], vel[low]) +
                                        lanes::keep(w.live[c][high], vel[high]));
            const double slip = std::fabs(along - w.speed[at]);
            const double distance = w.distance[at];
            // The CPU core's form (walls.cpp): the virtual distance y~ and the
            // non-equilibrium production (prompt 121, AUD-03).
            const double y_star = u_k * distance / w.nu;
            const double floored = scalar::np_maximum(y_star, w.floor);
            const double log_term = elementary::log(w.e * floored);
            const double y_tilde = floored * w.nu / u_k;
            const double shear = u_k * w.kappa * slip / log_term;
            eps_sum += cube / (w.kappa * y_tilde);
            production_sum += shear * shear / (w.kappa * u_k * y_tilde);
        }
        const auto count = static_cast<double>(w.last[t] - w.first[t]);
        w.eps_wall[cell] = eps_sum / count;
        w.production[cell] = production_sum / count;
    }
    // u's pair: nx + 1 entries along x, from u's first and last rows; v's pair:
    // ny + 1 entries along y, from v's first and last columns.
    if (t < w.nx + 1) {
        const std::size_t near_high = (w.ny - 1) * (w.nx + 1);
        w.tangential[0][0][t] = lanes::select(w.known[0][0][t], w.value[0][0][t], u[t]);
        w.tangential[0][1][t] = lanes::select(w.known[0][1][t], w.value[0][1][t], u[t + near_high]);
    }
    if (t < w.ny + 1) {
        w.tangential[1][0][t] = lanes::select(w.known[1][0][t], w.value[1][0][t], v[t * w.nx]);
        w.tangential[1][1][t] =
            lanes::select(w.known[1][1][t], w.value[1][1][t], v[t * w.nx + w.nx - 1]);
    }
}

// The inflow entries that take a cell's value (`inflow`): the cell's where it
// is positive, the stand-in elsewhere.
__global__ void outflow_kernel(wall_view w, const double* k, const double* eps,
                               const std::int64_t* skip) {
    if (skipped(skip)) {
        return;
    }
    const double nan = double_of(0x7ff8000000000000ULL);
    const double stand_k =
        w.words[2] != 0 ? nan : from_key(static_cast<unsigned long long>(w.words[0]));
    const double stand_eps =
        w.words[3] != 0 ? nan : from_key(static_cast<unsigned long long>(w.words[1]));
    for (std::size_t t = thread_index(); t < w.outflows; t += thread_stride()) {
        const int d = static_cast<int>(w.out_direction[t]);
        const std::size_t face = static_cast<std::size_t>(w.out_face[t]);
        const std::size_t cell = static_cast<std::size_t>(w.out_cell[t]);
        const double kc = k[cell];
        const double ec = eps[cell];
        w.inflow_k[d][face] = lanes::select(lanes::mask_of(kc > 0.0), kc, stand_k);
        w.inflow_eps[d][face] = lanes::select(lanes::mask_of(ec > 0.0), ec, stand_eps);
    }
}

__global__ void copy_corners_kernel(std::size_t corners, const double* a, const double* b,
                                    double* to_a, double* to_b, const std::int64_t* skip) {
    if (skipped(skip)) {
        return;
    }
    for (std::size_t t = thread_index(); t < 2 * corners; t += thread_stride()) {
        if (t < corners) {
            to_a[t] = a[t];
        } else {
            to_b[t - corners] = b[t - corners];
        }
    }
}

// `wall_viscosity_at` of each stencil wall face, u's pair's then v's.
__global__ void wall_faces_kernel(wall_view w, const double* k, double* out_u, double* out_v,
                                  const std::int64_t* skip) {
    if (skipped(skip)) {
        return;
    }
    const std::size_t total = w.stencil_faces[0] + w.stencil_faces[1];
    for (std::size_t t = thread_index(); t < total; t += thread_stride()) {
        const int c = t < w.stencil_faces[0] ? 0 : 1;
        const std::size_t i = c == 0 ? t : t - w.stencil_faces[0];
        const double k_p = 0.5 * (k[w.cell_low[c][i]] + k[w.cell_high[c][i]]);
        const double y = w.stencil_distance[c][i];
        const double u_k = w.root_c_mu * std::sqrt(k_p);
        const double y_star = u_k * y / w.nu;
        const double value = w.rho * u_k * w.kappa * y /
                             elementary::log(w.e * scalar::np_maximum(y_star, w.floor));
        (c == 0 ? out_u : out_v)[w.corner[c][i]] = value;
    }
}

}  // namespace

// ---------------------------------------------------------------------------
// The step's graph

namespace {

// One solve's kernels: the conductances of its quantity, the set-up, the
// conjugate gradients' start, their loop, the fallback's decision and its loop.
status add_solve(const model_view& m, int which, const solve_io& s, double sigma,
                 const double* nu_t, std::size_t shared_bytes, detail::graph_builder& build,
                 cudaGraph_t graph, const step_handles& handles) {
    cudaStream_t stream = build.stream();
    double* reals = m.solve_reals[which];
    const unsigned cells = detail::blocks_for(m.n);
    const unsigned faces = detail::blocks_for(m.f0 + m.f1);
    const auto rows = static_cast<unsigned>(m.ny);
    const auto launched = [](const char* name) { return detail::launched(name); };
    status st = build.capture(graph, [&] {
        conductance_kernel<<<faces, detail::threads, 0, stream>>>(m, nu_t, sigma);
        status w = launched("turbulence conductance_kernel");
        if (w.ok()) {
            solve_reset_kernel<<<1, 1, 0, stream>>>(m, s);
            w = launched("turbulence solve_reset_kernel");
        }
        if (w.ok()) {
            setup_kernel<<<cells, detail::threads, 0, stream>>>(m, s);
            w = launched("turbulence setup_kernel");
        }
        if (w.ok()) {
            stop_kernel<<<1, 1, 0, stream>>>(m, s, reals);
            w = launched("turbulence stop_kernel");
        }
        if (w.ok()) {
            residual_kernel<false><<<cells, detail::threads, 0, stream>>>(m, s, reals);
            w = launched("turbulence residual_kernel");
        }
        if (w.ok()) {
            first_decision_kernel<<<1, 1, 0, stream>>>(s, handles.cg[which]);
            w = launched("turbulence first_decision_kernel");
        }
        if (w.ok()) {
            row_kernel<pass::restart><<<rows, row_threads, shared_bytes, stream>>>(m, s, reals);
            w = launched("turbulence row_kernel");
        }
        return w;
    });
    cudaGraph_t body = nullptr;
    if (st.ok()) {
        st = build.conditional(graph, handles.cg[which], cudaGraphCondTypeWhile, body);
    }
    if (st.ok()) {
        st = build.capture(body, [&] {
            row_kernel<pass::product><<<rows, row_threads, shared_bytes, stream>>>(m, s, reals);
            status w = launched("turbulence row_kernel");
            if (w.ok()) {
                row_kernel<pass::update><<<rows, row_threads, shared_bytes, stream>>>(m, s, reals);
                w = launched("turbulence row_kernel");
            }
            if (w.ok()) {
                residual_kernel<true><<<cells, detail::threads, 0, stream>>>(m, s, reals);
                w = launched("turbulence residual_kernel");
            }
            if (w.ok()) {
                decision_kernel<<<1, 1, 0, stream>>>(m, s, reals, handles.cg[which]);
                w = launched("turbulence decision_kernel");
            }
            if (w.ok()) {
                row_kernel<pass::direction><<<rows, row_threads, shared_bytes, stream>>>(m, s,
                                                                                       reals);
                w = launched("turbulence row_kernel");
            }
            return w;
        });
    }
    if (st.ok()) {
        st = build.capture(graph, [&] {
            positive_kernel<<<cells, detail::threads, 0, stream>>>(m, s);
            status w = launched("turbulence positive_kernel");
            if (w.ok()) {
                fallback_kernel<<<1, 1, 0, stream>>>(m, s, handles.jacobi[which]);
                w = launched("turbulence fallback_kernel");
            }
            if (w.ok()) {
                place_kernel<<<cells, detail::threads, 0, stream>>>(m, s);
                w = launched("turbulence place_kernel");
            }
            return w;
        });
    }
    if (st.ok()) {
        st = build.conditional(graph, handles.jacobi[which], cudaGraphCondTypeWhile, body);
    }
    if (st.ok()) {
        st = build.capture(body, [&] {
            jacobi_kernel<<<cells, detail::threads, 0, stream>>>(m, s, reals);
            status w = launched("turbulence jacobi_kernel");
            if (w.ok()) {
                jacobi_decision_kernel<<<1, 1, 0, stream>>>(m, s, handles.jacobi[which]);
                w = launched("turbulence jacobi_decision_kernel");
            }
            return w;
        });
    }
    if (st.ok()) {
        st = build.capture(graph, [&] {
            jacobi_out_kernel<<<cells, detail::threads, 0, stream>>>(m, s);
            return launched("turbulence jacobi_out_kernel");
        });
    }
    return st;
}

std::size_t shared_bytes_of(const model_view& m) {
    return (m.nx + static_cast<std::size_t>(m.plan.slots)) * sizeof(double);
}

}  // namespace

// The front of a step on `stream`: its words reset, the carried faces, the
// pseudo-time step and the fluxes, the shear, the strain and the terms, and the
// two explicit fields.
status enqueue_front(const model_view& m, const step_io& io, cudaStream_t stream) {
    const unsigned cells = detail::blocks_for(m.n);
    const unsigned faces = detail::blocks_for(m.f0 + m.f1);
    const unsigned corners = detail::blocks_for(m.corners);
    const unsigned all = detail::blocks_for(m.n + m.f0 + m.f1);
    const auto launched = [](const char* name) { return detail::launched(name); };
    begin_kernel<<<1, 1, 0, stream>>>(m, io.skip);
    status w = launched("turbulence begin_kernel");
    if (w.ok()) {
        carry_kernel<<<faces, detail::threads, 0, stream>>>(m, io.u, io.v);
        w = launched("turbulence carry_kernel");
    }
    if (w.ok()) {
        rate_kernel<<<cells, detail::threads, 0, stream>>>(m);
        w = launched("turbulence rate_kernel");
    }
    if (w.ok()) {
        moving_kernel<<<1, 1, 0, stream>>>(m);
        w = launched("turbulence moving_kernel");
    }
    if (w.ok()) {
        cap_kernel<<<all, detail::threads, 0, stream>>>(m);
        w = launched("turbulence cap_kernel");
    }
    if (w.ok()) {
        shear_kernel<<<corners, detail::threads, 0, stream>>>(m, io.c);
        w = launched("turbulence shear_kernel");
    }
    if (w.ok()) {
        terms_kernel<true><<<cells, detail::threads, 0, stream>>>(m, io.c, io.k, io.eps, io.nu_t);
        w = launched("turbulence terms_kernel");
    }
    if (w.ok()) {
        advect_kernel<<<faces, detail::threads, 0, stream>>>(
            m, io.k, pair_of{{io.c.inflow_k[0], io.c.inflow_k[1]}});
        w = launched("turbulence advect_kernel");
    }
    if (w.ok()) {
        explicit_kernel<part::grown><<<cells, detail::threads, 0, stream>>>(
            m, io.k, m.production, nullptr, nullptr, m.k_star);
        w = launched("turbulence explicit_kernel");
    }
    if (w.ok()) {
        advect_kernel<<<faces, detail::threads, 0, stream>>>(
            m, io.eps, pair_of{{io.c.inflow_eps[0], io.c.inflow_eps[1]}});
        w = launched("turbulence advect_kernel");
    }
    if (w.ok()) {
        explicit_kernel<part::held><<<cells, detail::threads, 0, stream>>>(
            m, io.eps, m.growth_eps, io.c.held, io.c.eps_wall, m.eps_star);
        w = launched("turbulence explicit_kernel");
    }
    return w;
}

status build_step(const model_view& m, const step_io& io, detail::graph_builder& build,
                  cudaGraph_t root, cudaGraph_t graph, step_handles& handles) {
    status st;
    for (int q = 0; q < 2 && st.ok(); ++q) {
        st = detail::status_of(cudaGraphConditionalHandleCreate(&handles.cg[q], root, 0, 0),
                               "cudaGraphConditionalHandleCreate");
        if (st.ok()) {
            st = detail::status_of(cudaGraphConditionalHandleCreate(&handles.jacobi[q], root, 0, 0),
                                   "cudaGraphConditionalHandleCreate");
        }
    }
    if (st.ok()) {
        st = build.capture(graph, [&] { return enqueue_front(m, io, build.stream()); });
    }
    const std::size_t shared = shared_bytes_of(m);
    const solve_io k{m.k_star, m.decay_k, nullptr, io.k_out, m.solve_words[0], nullptr};
    const solve_io eps{m.eps_star, m.decay_eps, io.c.held, io.eps_out, m.solve_words[1], nullptr};
    if (st.ok()) {
        st = add_solve(m, 0, k, m.sigma_k, io.nu_t, shared, build, graph, handles);
    }
    if (st.ok()) {
        st = add_solve(m, 1, eps, m.sigma_e, io.nu_t, shared, build, graph, handles);
    }
    if (st.ok()) {
        st = build.capture(graph, [&] {
            cudaStream_t stream = build.stream();
            const unsigned cells = detail::blocks_for(m.n);
            bad_kernel<<<cells, detail::threads, 0, stream>>>(m, io.k_out, io.eps_out);
            status w = detail::launched("turbulence bad_kernel");
            if (w.ok()) {
                verdict_kernel<<<1, 1, 0, stream>>>(m);
                w = detail::launched("turbulence verdict_kernel");
            }
            if (w.ok()) {
                finish_kernel<<<cells, detail::threads, 0, stream>>>(m, io.k_out, io.eps_out,
                                                                     io.nu_t_out);
                w = detail::launched("turbulence finish_kernel");
            }
            return w;
        });
    }
    return st;
}

step_numbers numbers_of(const std::int64_t* step_words, const std::int64_t* const* solve_words) {
    step_numbers out;
    out.status = step_words[s_status];
    for (int q = 0; q < 2; ++q) {
        const std::int64_t* w = solve_words[q];
        const bool solved = w[v_any] != 0;
        const bool fall = w[v_fallback] != 0;
        out.iterations[q] = solved ? w[v_iterations] : 0;
        out.restarts[q] = solved ? w[v_restarts] : 0;
        out.converged[q] = !solved || (fall ? w[v_jconverged] != 0 : w[v_converged] != 0);
        out.fallbacks[q] = fall ? 1 : 0;
        out.fallback_sweeps[q] = fall ? w[v_sweeps] : 0;
    }
    return out;
}

conditions_view conditions_of(const wall_view& w) {
    conditions_view c;
    for (int d = 0; d < 2; ++d) {
        c.inflow_k[d] = w.inflow_k[d];
        c.inflow_eps[d] = w.inflow_eps[d];
        c.low[d] = w.tangential[d][0];
        c.high[d] = w.tangential[d][1];
    }
    c.held = w.wall_mask;
    c.eps_wall = w.eps_wall;
    c.given = w.wall_mask;
    c.production = w.production;
    return c;
}

status enqueue_conditions(const wall_view& w, const double* u, const double* v, const double* k,
                          const double* eps, const std::int64_t* skip, cudaStream_t stream) {
    wall_reset_kernel<<<1, 1, 0, stream>>>(w, skip);
    status st = detail::launched("walls wall_reset_kernel");
    const std::size_t most = std::max({w.n, w.wall_cells, w.nx + 1, w.ny + 1});
    if (st.ok()) {
        wall_cells_kernel<<<detail::blocks_for(most), detail::threads, 0, stream>>>(w, u, v, k,
                                                                                   eps, skip);
        st = detail::launched("walls wall_cells_kernel");
    }
    if (st.ok()) {
        outflow_kernel<<<detail::blocks_for(w.outflows), detail::threads, 0, stream>>>(w, k, eps,
                                                                                      skip);
        st = detail::launched("walls outflow_kernel");
    }
    return st;
}

status enqueue_wall_viscosity(const wall_view& w, const double* k, const double* const* elsewhere,
                              double* const* out, const std::int64_t* skip, cudaStream_t stream) {
    const std::size_t corners = (w.nx + 1) * (w.ny + 1);
    copy_corners_kernel<<<detail::blocks_for(2 * corners), detail::threads, 0, stream>>>(
        corners, elsewhere[0], elsewhere[1], out[0], out[1], skip);
    status st = detail::launched("walls copy_corners_kernel");
    if (st.ok()) {
        wall_faces_kernel<<<detail::blocks_for(w.stencil_faces[0] + w.stencil_faces[1]),
                            detail::threads, 0, stream>>>(w, k, out[0], out[1], skip);
        st = detail::launched("walls wall_faces_kernel");
    }
    return st;
}

// ---------------------------------------------------------------------------
// The model's and the boundary's state

struct model_state {
    const grid::grid<2>* grid = nullptr;
    const host::model<2>* cpu = nullptr;
    std::unique_ptr<device_resources> run;
    model_view v;
    // The host calls' arrays: the iterate, the faces, the conditions, the
    // outputs, and the step's graph on them.
    device_span k, eps, nu_t, u, vf;
    device_span inflow_k[2], inflow_eps[2], low[2], high[2], eps_wall, production;
    device_words held, given;
    device_span out[3];
    std::size_t slot = 0;
    step_handles handles;
    std::int64_t nodes = 0;
};

const model_view& view_of(const model_state& s) { return s.v; }
device_resources& run_of(model_state& s) { return *s.run; }

struct boundary_state {
    const grid::grid<2>* grid = nullptr;
    const walls::host::boundary<2>* cpu = nullptr;
    std::unique_ptr<device_resources> run;
    wall_view w;
    device_span k, eps, u, v, elsewhere[2], out[2];
};

const wall_view& view_of(const boundary_state& s) { return s.w; }
device_resources& run_of(boundary_state& s) { return *s.run; }

}  // namespace cfdcore::cuda::turbulence::internal

namespace cfdcore::cuda::turbulence {

using internal::model_state;
using internal::model_view;

namespace {

void require_length(std::size_t got, std::size_t expected, const char* what) {
    if (got != expected) {
        throw std::invalid_argument(std::string("device turbulence: ") + what +
                                    " does not have the length the grid needs");
    }
}

std::vector<std::int64_t> words_of(std::span<const lanes::mask> masks) {
    std::vector<std::int64_t> out(masks.size());
    for (std::size_t i = 0; i < masks.size(); ++i) {
        out[i] = static_cast<std::int64_t>(masks[i]);
    }
    return out;
}

std::vector<std::int64_t> words_of_flags(std::span<const bool> flags) {
    std::vector<std::int64_t> out(flags.size());
    for (std::size_t i = 0; i < flags.size(); ++i) {
        out[i] = static_cast<std::int64_t>(lanes::mask_of(flags[i]));
    }
    return out;
}

// The bytes a carve list takes.
struct arena_count {
    std::size_t bytes = 0;
    void add(std::size_t count, std::size_t times = 1) {
        bytes += times * device_resources::carve_bytes(count);
    }
};

}  // namespace

model::model(std::unique_ptr<model_state> s) : state_(std::move(s)) {}
model::~model() = default;

std::unique_ptr<model> model::create(const host::model<2>& cpu, status& out) {
    auto s = std::make_unique<model_state>();
    const grid::grid<2>& g = cpu.mesh();
    s->grid = &g;
    s->cpu = &cpu;
    const std::size_t nx = g.cells(0);
    const std::size_t ny = g.cells(1);
    const std::size_t n = nx * ny;
    const std::size_t f0 = ny * (nx + 1);
    const std::size_t f1 = (ny + 1) * nx;
    const std::size_t corners = (nx + 1) * (ny + 1);
    const detail::host_plan plan = detail::plan_of(nx, nx);
    arena_count need;
    need.add(nx + 1, 4);  // the cell and face widths, the far shares
    need.add(ny + 1, 4);
    need.add(f0, 14);  // areas, masks, vents, the step's faces, the host calls' faces
    need.add(f1, 14);
    need.add(n, 45);  // the fixed cells, the step's, the solves', the host calls'
    need.add(corners, 4);
    need.add(nx, 6);  // the QUICK weights, one per interior face
    need.add(ny, 6);
    need.add(nx + 1, 2);  // the edges' conditions
    need.add(ny + 1, 2);
    for (const auto& host : {plan.leaf_first, plan.leaf_count, plan.node_left, plan.node_right,
                             plan.level_start}) {
        need.add(host.size());
    }
    need.add(ny);
    need.add(internal::step_word_count);
    need.add(internal::solve_word_count, 2);
    need.add(internal::solve_real_count, 2);
    s->run = device_resources::create(need.bytes, out);
    if (s->run == nullptr) {
        return nullptr;
    }
    device_resources& run = *s->run;
    model_view& v = s->v;
    v.nx = nx;
    v.ny = ny;
    v.n = n;
    v.f0 = f0;
    v.f1 = f1;
    v.corners = corners;
    const host::constants& c = cpu.variant();
    v.c_mu = c.c_mu;
    v.c_1 = c.c_1;
    v.c_2 = c.c_2;
    v.sigma_k = c.sigma_k;
    v.sigma_e = c.sigma_e;
    v.has_r = c.has_r;
    v.eta_0 = c.eta_0;
    v.beta = c.beta;
    v.cfl = cpu.cfl();
    v.nu = cpu.nu();
    v.tol = cpu.tol();
    v.max_iter = cpu.max_iter();
    v.upwind = cpu.upwind();
    v.vented = cpu.vented();
    const auto doubles = [&](std::span<const double> from) -> double* {
        const device_span to = run.carve(from.size());
        if (out.ok() && !from.empty()) {
            out = run.upload(to, from);
        }
        return to.data;
    };
    const auto words = [&](const std::vector<std::int64_t>& from) -> std::int64_t* {
        const device_words to = run.carve_words(from.size());
        if (out.ok() && !from.empty()) {
            out = run.upload_words(to, from);
        }
        return to.data;
    };
    const auto masks = [&](std::span<const lanes::mask> from) {
        return reinterpret_cast<const lanes::mask*>(words(words_of(from)));
    };
    std::vector<lanes::mask> fluid(n);
    std::vector<std::int64_t> solid(n);
    for (std::size_t i = 0; i < n; ++i) {
        fluid[i] = lanes::mask_of(!g.solid(i));
        solid[i] = static_cast<std::int64_t>(g.solid_flags()[i]);
    }
    for (int d = 0; d < 2; ++d) {
        v.cell_w[d] = doubles(cpu.cell_widths(d));
        v.face_w[d] = doubles(cpu.face_widths(d));
        v.far_share[d] = doubles(cpu.far_share(d));
        v.area[d] = doubles(cpu.area(d));
        v.live[d] = masks(cpu.live_faces(d));
        v.inner[d] = masks(cpu.inner_faces(d));
        v.vents[d] = v.vented ? words(words_of_flags(cpu.vents(d))) : nullptr;
        v.span[d] = doubles(cpu.pair_span(d, 0));
        v.defined[d] = masks(cpu.pair_defined(d, 0));
        const auto& w = cpu.scheme().weights(d);
        for (int j = 0; j < 3; ++j) {
            v.weights[d][j] = doubles(w.positive[j]);
            v.weights[d][3 + j] = doubles(w.negative[j]);
        }
    }
    v.volume = doubles(cpu.volume());
    v.fluid = masks(fluid);
    v.solid = words(solid);
    for (int d = 0; d < 2; ++d) {
        const std::size_t faces = d == 0 ? f0 : f1;
        v.carried[d] = run.carve(faces).data;
        v.flux[d] = run.carve(faces).data;
        v.adv[d] = run.carve(faces).data;
        v.cond[d] = run.carve(faces).data;
    }
    v.shear = run.carve(corners).data;
    for (double** to : {&v.strain, &v.production, &v.ratio, &v.decay_k, &v.eta, &v.cube, &v.rng_r,
                        &v.growth_eps, &v.decay_eps, &v.dt, &v.k_star, &v.eps_star, &v.a_p, &v.b,
                        &v.c, &v.r, &v.inverse, &v.z, &v.p, &v.q, &v.x[0], &v.x[1]}) {
        *to = run.carve(n).data;
    }
    v.free = reinterpret_cast<lanes::mask*>(run.carve_words(n).data);
    v.rowsums = run.carve(ny).data;
    v.plan.leaf_first = words(plan.leaf_first);
    v.plan.leaf_count = words(plan.leaf_count);
    v.plan.node_left = words(plan.node_left);
    v.plan.node_right = words(plan.node_right);
    v.plan.level_start = words(plan.level_start);
    v.plan.leaves = static_cast<std::int64_t>(plan.leaf_first.size());
    v.plan.heights = static_cast<int>(plan.level_start.size()) - 1;
    v.plan.root = plan.roots.at(0);
    v.plan.slots = v.plan.leaves + static_cast<std::int64_t>(plan.node_left.size());
    v.step_words = run.carve_words(internal::step_word_count).data;
    for (int q = 0; q < 2; ++q) {
        v.solve_words[q] = run.carve_words(internal::solve_word_count).data;
        v.solve_reals[q] = run.carve(internal::solve_real_count).data;
    }
    // The host calls' arrays.
    s->k = run.carve(n);
    s->eps = run.carve(n);
    s->nu_t = run.carve(n);
    s->u = run.carve(f0);
    s->vf = run.carve(f1);
    for (int d = 0; d < 2; ++d) {
        s->inflow_k[d] = run.carve(d == 0 ? f0 : f1);
        s->inflow_eps[d] = run.carve(d == 0 ? f0 : f1);
        s->low[d] = run.carve(d == 0 ? nx + 1 : ny + 1);
        s->high[d] = run.carve(d == 0 ? nx + 1 : ny + 1);
    }
    s->eps_wall = run.carve(n);
    s->production = run.carve(n);
    s->held = run.carve_words(n);
    s->given = run.carve_words(n);
    for (device_span& o : s->out) {
        o = run.carve(n);
    }
    // RNG's R stays zero for a variant without it, as the CPU core's does; the
    // row kernels' counters start at zero.
    if (out.ok()) {
        out = detail::status_of(cudaMemsetAsync(v.rng_r, 0, n * sizeof(double), run.stream()),
                                "cudaMemsetAsync (rng_r)");
    }
    for (int q = 0; q < 2 && out.ok(); ++q) {
        out = detail::status_of(cudaMemsetAsync(v.solve_words[q], 0,
                                                internal::solve_word_count * sizeof(std::int64_t),
                                                run.stream()),
                                "cudaMemsetAsync (solve words)");
    }
    if (out.ok()) {
        out = run.synchronize();
    }
    if (!out.ok()) {
        return nullptr;
    }
    s->slot = run.add_graph();
    return std::unique_ptr<model>(new model(std::move(s)));
}

namespace {

// The host's state, faces and conditions onto the model's own arrays.
status upload_state(model_state& s, const host::state& st) {
    status r = s.run->upload(s.k, st.k);
    if (r.ok()) {
        r = s.run->upload(s.eps, st.eps);
    }
    if (r.ok()) {
        r = s.run->upload(s.nu_t, st.nu_t);
    }
    return r;
}

status upload_faces(model_state& s, const std::array<std::span<const double>, 2>& velocity) {
    require_length(velocity[0].size(), s.v.f0, "a velocity component");
    require_length(velocity[1].size(), s.v.f1, "a velocity component");
    status r = s.run->upload(s.u, velocity[0]);
    if (r.ok()) {
        r = s.run->upload(s.vf, velocity[1]);
    }
    return r;
}

status upload_conditions(model_state& s, const host::conditions<2>& c) {
    status r;
    for (int d = 0; d < 2 && r.ok(); ++d) {
        r = s.run->upload(s.inflow_k[d], c.inflow_k[d]);
        if (r.ok()) {
            r = s.run->upload(s.inflow_eps[d], c.inflow_eps[d]);
        }
        if (r.ok()) {
            r = s.run->upload(s.low[d], c.low[d][0]);
        }
        if (r.ok()) {
            r = s.run->upload(s.high[d], c.high[d][0]);
        }
    }
    if (r.ok()) {
        r = s.run->upload(s.eps_wall, c.eps_wall);
    }
    if (r.ok()) {
        r = s.run->upload(s.production, c.production);
    }
    if (r.ok()) {
        r = s.run->upload_words(s.held, words_of_flags(c.eps_held));
    }
    if (r.ok()) {
        r = s.run->upload_words(s.given, words_of_flags(c.production_given));
    }
    return r;
}

internal::step_io io_of(const model_state& s) {
    internal::step_io io;
    io.k = s.k.data;
    io.eps = s.eps.data;
    io.nu_t = s.nu_t.data;
    io.u = s.u.data;
    io.v = s.vf.data;
    for (int d = 0; d < 2; ++d) {
        io.c.inflow_k[d] = s.inflow_k[d].data;
        io.c.inflow_eps[d] = s.inflow_eps[d].data;
        io.c.low[d] = s.low[d].data;
        io.c.high[d] = s.high[d].data;
    }
    io.c.held = reinterpret_cast<const lanes::mask*>(s.held.data);
    io.c.eps_wall = s.eps_wall.data;
    io.c.given = reinterpret_cast<const lanes::mask*>(s.given.data);
    io.c.production = s.production.data;
    io.k_out = s.out[0].data;
    io.eps_out = s.out[1].data;
    io.nu_t_out = s.out[2].data;
    return io;
}

status download(model_state& s, const double* from, std::span<double> to) {
    return s.run->download({const_cast<double*>(from), to.size()}, to);
}

// The carried faces and the pseudo-time step with its fluxes, outside a graph.
status run_time_step(model_state& s) {
    cudaStream_t stream = s.run->stream();
    internal::begin_kernel<<<1, 1, 0, stream>>>(s.v, nullptr);
    internal::carry_kernel<<<detail::blocks_for(s.v.f0 + s.v.f1), detail::threads, 0, stream>>>(
        s.v, s.u.data, s.vf.data);
    internal::rate_kernel<<<detail::blocks_for(s.v.n), detail::threads, 0, stream>>>(s.v);
    internal::moving_kernel<<<1, 1, 0, stream>>>(s.v);
    internal::cap_kernel<<<detail::blocks_for(s.v.n + s.v.f0 + s.v.f1), detail::threads, 0,
                           stream>>>(s.v);
    return detail::launched("turbulence cap_kernel");
}

// The carried faces, the shear and the strain with the terms or without.
template <bool Terms>
status run_terms(model_state& s) {
    cudaStream_t stream = s.run->stream();
    const internal::step_io io = io_of(s);
    internal::begin_kernel<<<1, 1, 0, stream>>>(s.v, nullptr);
    internal::carry_kernel<<<detail::blocks_for(s.v.f0 + s.v.f1), detail::threads, 0, stream>>>(
        s.v, io.u, io.v);
    internal::shear_kernel<<<detail::blocks_for(s.v.corners), detail::threads, 0, stream>>>(s.v,
                                                                                          io.c);
    internal::terms_kernel<Terms><<<detail::blocks_for(s.v.n), detail::threads, 0, stream>>>(
        s.v, io.c, io.k, io.eps, io.nu_t);
    return detail::launched("turbulence terms_kernel");
}

}  // namespace

status model::eddy_viscosity(std::span<const double> k, std::span<const double> eps,
                             std::span<double> out) {
    model_state& s = *state_;
    require_length(k.size(), s.v.n, "k");
    require_length(eps.size(), s.v.n, "eps");
    require_length(out.size(), s.v.n, "an output");
    status r = s.run->upload(s.k, k);
    if (r.ok()) {
        r = s.run->upload(s.eps, eps);
    }
    if (r.ok()) {
        internal::eddy_kernel<<<detail::blocks_for(s.v.n), detail::threads, 0,
                                s.run->stream()>>>(s.v, s.k.data, s.eps.data, s.out[0].data);
        r = detail::launched("turbulence eddy_kernel");
    }
    if (r.ok()) {
        r = download(s, s.out[0].data, out);
    }
    return r;
}

status model::corner_gradient(int c, std::span<const double> velocity, std::span<const double> low,
                              std::span<const double> high, std::span<double> out) {
    model_state& s = *state_;
    if (c < 0 || c > 1) {
        throw std::invalid_argument("device turbulence: there is no such pair");
    }
    const std::size_t edge = c == 0 ? s.v.nx + 1 : s.v.ny + 1;
    require_length(velocity.size(), c == 0 ? s.v.f0 : s.v.f1, "a velocity component");
    require_length(low.size(), edge, "an edge's velocity");
    require_length(high.size(), edge, "an edge's velocity");
    require_length(out.size(), s.v.corners, "a corner field");
    status r = s.run->upload(c == 0 ? s.u : s.vf, velocity);
    if (r.ok()) {
        r = s.run->upload(s.low[c], low);
    }
    if (r.ok()) {
        r = s.run->upload(s.high[c], high);
    }
    cudaStream_t stream = s.run->stream();
    if (r.ok()) {
        internal::begin_kernel<<<1, 1, 0, stream>>>(s.v, nullptr);
        internal::carry_kernel<<<detail::blocks_for(s.v.f0 + s.v.f1), detail::threads, 0,
                                 stream>>>(s.v, s.u.data, s.vf.data);
        const unsigned blocks = detail::blocks_for(s.v.corners);
        if (c == 0) {
            internal::gradient_kernel<0><<<blocks, detail::threads, 0, stream>>>(
                s.v, s.low[0].data, s.high[0].data, s.out[0].data);
        } else {
            internal::gradient_kernel<1><<<blocks, detail::threads, 0, stream>>>(
                s.v, s.low[1].data, s.high[1].data, s.out[0].data);
        }
        r = detail::launched("turbulence gradient_kernel");
    }
    if (r.ok()) {
        r = s.run->download({s.out[0].data, s.v.corners}, out);
    }
    return r;
}

status model::strain_squared(const std::array<std::span<const double>, 2>& velocity,
                             const host::conditions<2>& conditions, std::span<double> out) {
    model_state& s = *state_;
    require_length(out.size(), s.v.n, "an output");
    status r = upload_faces(s, velocity);
    if (r.ok()) {
        r = upload_conditions(s, conditions);
    }
    if (r.ok()) {
        r = run_terms<false>(s);
    }
    if (r.ok()) {
        r = download(s, s.v.strain, out);
    }
    return r;
}

status model::terms(const host::state& st, const std::array<std::span<const double>, 2>& velocity,
                    const host::conditions<2>& conditions, terms_fields& out) {
    model_state& s = *state_;
    require_length(st.k.size(), s.v.n, "k");
    require_length(st.eps.size(), s.v.n, "eps");
    require_length(st.nu_t.size(), s.v.n, "nu_t");
    status r = upload_state(s, st);
    if (r.ok()) {
        r = upload_faces(s, velocity);
    }
    if (r.ok()) {
        r = upload_conditions(s, conditions);
    }
    if (r.ok()) {
        r = run_terms<true>(s);
    }
    const std::size_t n = s.v.n;
    for (auto* field :
         {&out.production, &out.rng_r, &out.growth_eps, &out.decay_k, &out.decay_eps}) {
        field->assign(n, 0.0);
    }
    if (r.ok()) {
        r = download(s, s.v.production, out.production);
    }
    if (r.ok()) {
        r = download(s, s.v.rng_r, out.rng_r);
    }
    if (r.ok()) {
        r = download(s, s.v.growth_eps, out.growth_eps);
    }
    if (r.ok()) {
        r = download(s, s.v.decay_k, out.decay_k);
    }
    if (r.ok()) {
        r = download(s, s.v.decay_eps, out.decay_eps);
    }
    return r;
}

status model::pseudo_time_step(const std::array<std::span<const double>, 2>& velocity,
                               std::span<double> dt, bool& moves) {
    model_state& s = *state_;
    require_length(dt.size(), s.v.n, "an output");
    status r = upload_faces(s, velocity);
    if (r.ok()) {
        r = run_time_step(s);
    }
    std::vector<std::int64_t> words(internal::step_word_count);
    if (r.ok()) {
        r = s.run->download_words({s.v.step_words, words.size()}, words);
    }
    moves = words[internal::s_moving] != 0;
    if (r.ok()) {
        r = download(s, s.v.dt, dt);
    }
    return r;
}

status model::advected(const std::array<std::span<const double>, 2>& velocity,
                       std::span<const double> q,
                       const std::array<std::span<const double>, 2>& inflow,
                       std::span<double> out) {
    model_state& s = *state_;
    require_length(q.size(), s.v.n, "a field");
    require_length(out.size(), s.v.n, "an output");
    require_length(inflow[0].size(), s.v.f0, "an inflow array");
    require_length(inflow[1].size(), s.v.f1, "an inflow array");
    status r = upload_faces(s, velocity);
    if (r.ok()) {
        r = s.run->upload(s.k, q);
    }
    for (int d = 0; d < 2 && r.ok(); ++d) {
        r = s.run->upload(s.inflow_k[d], inflow[d]);
    }
    if (r.ok()) {
        r = run_time_step(s);
    }
    cudaStream_t stream = s.run->stream();
    if (r.ok()) {
        internal::advect_kernel<<<detail::blocks_for(s.v.f0 + s.v.f1), detail::threads, 0,
                                  stream>>>(
            s.v, s.k.data, internal::pair_of{{s.inflow_k[0].data, s.inflow_k[1].data}});
        internal::explicit_kernel<internal::part::advected>
            <<<detail::blocks_for(s.v.n), detail::threads, 0, stream>>>(s.v, s.k.data, nullptr,
                                                                       nullptr, nullptr,
                                                                       s.out[0].data);
        r = detail::launched("turbulence explicit_kernel");
    }
    if (r.ok()) {
        r = download(s, s.out[0].data, out);
    }
    return r;
}

status model::explicit_fields(const host::state& st,
                              const std::array<std::span<const double>, 2>& velocity,
                              const host::conditions<2>& conditions, std::span<double> k_star,
                              std::span<double> eps_star) {
    model_state& s = *state_;
    require_length(k_star.size(), s.v.n, "an output");
    require_length(eps_star.size(), s.v.n, "an output");
    status r = upload_state(s, st);
    if (r.ok()) {
        r = upload_faces(s, velocity);
    }
    if (r.ok()) {
        r = upload_conditions(s, conditions);
    }
    if (r.ok()) {
        r = internal::enqueue_front(s.v, io_of(s), s.run->stream());
    }
    if (r.ok()) {
        r = download(s, s.v.k_star, k_star);
    }
    if (r.ok()) {
        r = download(s, s.v.eps_star, eps_star);
    }
    return r;
}

status model::conductances(host::quantity which, std::span<const double> nu_t,
                           const std::array<std::span<double>, 2>& out) {
    model_state& s = *state_;
    require_length(nu_t.size(), s.v.n, "nu_t");
    require_length(out[0].size(), s.v.f0, "a conductance array");
    require_length(out[1].size(), s.v.f1, "a conductance array");
    status r = s.run->upload(s.nu_t, nu_t);
    cudaStream_t stream = s.run->stream();
    if (r.ok()) {
        internal::begin_kernel<<<1, 1, 0, stream>>>(s.v, nullptr);
        internal::conductance_kernel<<<detail::blocks_for(s.v.f0 + s.v.f1), detail::threads, 0,
                                       stream>>>(
            s.v, s.nu_t.data, which == host::quantity::k ? s.v.sigma_k : s.v.sigma_e);
        r = detail::launched("turbulence conductance_kernel");
    }
    if (r.ok()) {
        r = download(s, s.v.cond[0], out[0]);
    }
    if (r.ok()) {
        r = download(s, s.v.cond[1], out[1]);
    }
    return r;
}

namespace {

status record_step(model_state& s) {
    const device_span key[] = {device_span{nullptr, 1}};
    if (detail::current(*s.run->state().graphs[s.slot], detail::key_of(key))) {
        return {};
    }
    cudaGraph_t graph = nullptr;
    status st = detail::status_of(cudaGraphCreate(&graph, 0), "cudaGraphCreate");
    if (!st.ok()) {
        return st;
    }
    detail::graph_owner owner(graph);
    detail::graph_builder build(s.run->stream());
    st = internal::build_step(s.v, io_of(s), build, graph, graph, s.handles);
    if (!st.ok()) {
        return st;
    }
    s.nodes = detail::graph_builder::count(graph);
    return detail::instantiate(*s.run->state().graphs[s.slot], owner.release(),
                               detail::key_of(key));
}

}  // namespace

status model::step(const host::state& st, const std::array<std::span<const double>, 2>& velocity,
                   const host::conditions<2>& conditions, std::span<double> k,
                   std::span<double> eps, std::span<double> nu_t, host::step_result& result) {
    model_state& s = *state_;
    require_length(st.k.size(), s.v.n, "k");
    require_length(st.eps.size(), s.v.n, "eps");
    require_length(st.nu_t.size(), s.v.n, "nu_t");
    for (const auto& o : {k, eps, nu_t}) {
        require_length(o.size(), s.v.n, "an output");
    }
    status r = upload_state(s, st);
    if (r.ok()) {
        r = upload_faces(s, velocity);
    }
    if (r.ok()) {
        r = upload_conditions(s, conditions);
    }
    if (r.ok()) {
        r = record_step(s);
    }
    if (r.ok()) {
        r = s.run->replay(s.slot);
    }
    std::vector<std::int64_t> step_words(internal::step_word_count);
    std::vector<std::int64_t> solve_words[2] = {
        std::vector<std::int64_t>(internal::solve_word_count),
        std::vector<std::int64_t>(internal::solve_word_count)};
    if (r.ok()) {
        r = s.run->download_words({s.v.step_words, step_words.size()}, step_words);
    }
    for (int q = 0; q < 2 && r.ok(); ++q) {
        r = s.run->download_words({s.v.solve_words[q], solve_words[q].size()}, solve_words[q]);
    }
    if (r.ok()) {
        r = download(s, s.out[0].data, k);
    }
    if (r.ok()) {
        r = download(s, s.out[1].data, eps);
    }
    if (r.ok()) {
        r = download(s, s.out[2].data, nu_t);
    }
    if (!r.ok()) {
        return r;
    }
    const std::int64_t* words[2] = {solve_words[0].data(), solve_words[1].data()};
    const internal::step_numbers numbers = internal::numbers_of(step_words.data(), words);
    result = host::step_result{};
    if (numbers.status == internal::status_nothing_moves) {
        result.status = host::step_status::nothing_moves;
        return r;
    }
    for (int q = 0; q < 2; ++q) {
        result.solves[q].method = scalar::implicit_method::conjugate_gradient;
        result.solves[q].iterations = numbers.iterations[q];
        result.solves[q].restarts = numbers.restarts[q];
        result.solves[q].converged = numbers.converged[q];
        result.solves[q].fallbacks = numbers.fallbacks[q];
        result.solves[q].fallback_sweeps = numbers.fallback_sweeps[q];
    }
    if (numbers.status == internal::status_k_not_positive) {
        result.status = host::step_status::k_not_positive;
        s.cpu->find_bad(k, result.bad);
    } else if (numbers.status == internal::status_eps_not_positive) {
        result.status = host::step_status::eps_not_positive;
        s.cpu->find_bad(eps, result.bad);
    }
    return r;
}

std::int64_t model::nodes() const { return state_->nodes; }
std::int64_t model::recordings() const { return state_->run->recordings(state_->slot); }
const host::model<2>& model::cpu() const { return *state_->cpu; }
const grid::grid<2>& model::mesh() const { return *state_->grid; }

}  // namespace cfdcore::cuda::turbulence

namespace cfdcore::cuda::walls {

using cfdcore::cuda::turbulence::internal::boundary_state;
using cfdcore::cuda::turbulence::internal::wall_view;

boundary::boundary(std::unique_ptr<boundary_state> s) : state_(std::move(s)) {}
boundary::~boundary() = default;

std::unique_ptr<boundary> boundary::create(const host::boundary<2>& cpu, status& out) {
    auto s = std::make_unique<boundary_state>();
    const grid::grid<2>& g = cpu.mesh();
    s->grid = &g;
    s->cpu = &cpu;
    const std::size_t nx = g.cells(0);
    const std::size_t ny = g.cells(1);
    const std::size_t n = nx * ny;
    const std::size_t f0 = ny * (nx + 1);
    const std::size_t f1 = (ny + 1) * nx;
    const std::size_t corners = (nx + 1) * (ny + 1);
    const auto cells = cpu.wall_cell_list();
    const auto walls = cpu.wall_list();
    const auto outflow = cpu.outflow_entries();
    const auto bytes = [](std::size_t count) { return device_resources::carve_bytes(count); };
    std::size_t need = bytes(n) * 8 + bytes(f0) * 4 + bytes(f1) * 4 + bytes(corners) * 4;
    need += bytes(cells.size()) * 3 + bytes(walls.size()) * 3 + bytes(outflow.size()) * 3;
    need += (bytes(nx + 1) + bytes(ny + 1)) * 6 + bytes(4);
    for (int c = 0; c < 2; ++c) {
        need += bytes(cpu.stencil(c, 0).corner.size()) * 4;
    }
    s->run = device_resources::create(need, out);
    if (s->run == nullptr) {
        return nullptr;
    }
    device_resources& run = *s->run;
    wall_view& w = s->w;
    w.nx = nx;
    w.ny = ny;
    w.n = n;
    w.rho = cpu.rho();
    w.nu = cpu.nu();
    w.kappa = cpu.law().kappa;
    w.e = cpu.law().e;
    w.floor = cpu.law().floor;
    w.root_c_mu = cpu.root_c_mu();
    const auto doubles = [&](std::span<const double> from) -> double* {
        const device_span to = run.carve(from.size());
        if (out.ok() && !from.empty()) {
            out = run.upload(to, from);
        }
        return to.data;
    };
    const auto words = [&](const std::vector<std::int64_t>& from) -> std::int64_t* {
        const device_words to = run.carve_words(from.size());
        if (out.ok() && !from.empty()) {
            out = run.upload_words(to, from);
        }
        return to.data;
    };
    const auto masks = [&](std::span<const lanes::mask> from) {
        std::vector<std::int64_t> m(from.size());
        for (std::size_t i = 0; i < from.size(); ++i) {
            m[i] = static_cast<std::int64_t>(from[i]);
        }
        return reinterpret_cast<const lanes::mask*>(words(m));
    };
    std::vector<lanes::mask> fluid(n);
    std::vector<lanes::mask> wall_mask(n);
    for (std::size_t i = 0; i < n; ++i) {
        fluid[i] = lanes::mask_of(!g.solid(i));
        wall_mask[i] = lanes::mask_of(cpu.wall_cells()[i]);
    }
    w.fluid = masks(fluid);
    w.wall_mask = masks(wall_mask);
    for (int d = 0; d < 2; ++d) {
        w.live[d] = masks(cpu.live_faces(d));
    }
    std::vector<std::int64_t> cell(cells.size()), first(cells.size()), last(cells.size());
    for (std::size_t i = 0; i < cells.size(); ++i) {
        cell[i] = static_cast<std::int64_t>(cells[i].cell);
        first[i] = static_cast<std::int64_t>(cells[i].first);
        last[i] = static_cast<std::int64_t>(cells[i].last);
    }
    w.wall_cells = cells.size();
    w.cell = words(cell);
    w.first = words(first);
    w.last = words(last);
    std::vector<std::int64_t> direction(walls.size());
    std::vector<double> distance(walls.size());
    std::vector<double> speed(walls.size());
    for (std::size_t i = 0; i < walls.size(); ++i) {
        direction[i] = walls[i].direction;
        distance[i] = walls[i].distance;
        speed[i] = cpu.wall_speeds()[walls[i].speed];
    }
    w.direction = words(direction);
    w.distance = doubles(distance);
    w.speed = doubles(speed);
    for (int c = 0; c < 2; ++c) {
        const host::stencil_walls& sw = cpu.stencil(c, 0);
        const std::size_t count = sw.corner.size();
        w.stencil_faces[c] = count;
        std::vector<std::int64_t> corner(count), low(count), high(count);
        for (std::size_t i = 0; i < count; ++i) {
            corner[i] = static_cast<std::int64_t>(sw.corner[i]);
            low[i] = static_cast<std::int64_t>(sw.cell_low[i]);
            high[i] = static_cast<std::int64_t>(sw.cell_high[i]);
        }
        w.corner[c] = words(corner);
        w.cell_low[c] = words(low);
        w.cell_high[c] = words(high);
        w.stencil_distance[c] = doubles(sw.distance);
        for (int side = 0; side < 2; ++side) {
            w.known[c][side] = masks(cpu.known(c, 0, side == 1));
            w.value[c][side] = doubles(cpu.value(c, 0, side == 1));
            w.tangential[c][side] = run.carve(c == 0 ? nx + 1 : ny + 1).data;
        }
    }
    std::vector<std::int64_t> out_direction(outflow.size()), out_face(outflow.size()),
        out_cell(outflow.size());
    for (std::size_t i = 0; i < outflow.size(); ++i) {
        out_direction[i] = outflow[i].direction;
        out_face[i] = static_cast<std::int64_t>(outflow[i].face);
        out_cell[i] = static_cast<std::int64_t>(outflow[i].cell);
    }
    w.outflows = outflow.size();
    w.out_direction = words(out_direction);
    w.out_face = words(out_face);
    w.out_cell = words(out_cell);
    for (int d = 0; d < 2; ++d) {
        w.inflow_k[d] = doubles(cpu.inflow_k_values(d));
        w.inflow_eps[d] = doubles(cpu.inflow_eps_values(d));
    }
    // eps and the production are zero but at the wall cells, as the CPU core's
    // arrays are from construction on.
    const std::vector<double> zeros(n, 0.0);
    w.eps_wall = doubles(zeros);
    w.production = doubles(zeros);
    w.words = run.carve_words(4).data;
    s->k = run.carve(n);
    s->eps = run.carve(n);
    s->u = run.carve(f0);
    s->v = run.carve(f1);
    for (int c = 0; c < 2; ++c) {
        s->elsewhere[c] = run.carve(corners);
        s->out[c] = run.carve(corners);
    }
    if (out.ok()) {
        out = run.synchronize();
    }
    if (!out.ok()) {
        return nullptr;
    }
    return std::unique_ptr<boundary>(new boundary(std::move(s)));
}

status boundary::wall_viscosity(std::span<const double> k,
                                const std::array<std::span<const double>, 2>& elsewhere,
                                const std::array<std::span<double>, 2>& out) {
    boundary_state& s = *state_;
    const std::size_t corners = (s.w.nx + 1) * (s.w.ny + 1);
    if (k.size() != s.w.n) {
        throw std::invalid_argument("device walls: k is not one value per cell");
    }
    for (int c = 0; c < 2; ++c) {
        if (elsewhere[c].size() != corners || out[c].size() != corners) {
            throw std::invalid_argument(
                "device walls: a wall viscosity is not one value per corner");
        }
    }
    status r = s.run->upload(s.k, k);
    for (int c = 0; c < 2 && r.ok(); ++c) {
        r = s.run->upload(s.elsewhere[c], elsewhere[c]);
    }
    if (r.ok()) {
        const double* from[2] = {s.elsewhere[0].data, s.elsewhere[1].data};
        double* to[2] = {s.out[0].data, s.out[1].data};
        r = turbulence::internal::enqueue_wall_viscosity(s.w, s.k.data, from, to, nullptr,
                                                         s.run->stream());
    }
    for (int c = 0; c < 2 && r.ok(); ++c) {
        r = s.run->download(s.out[c], out[c]);
    }
    return r;
}

status boundary::conditions(const std::array<std::span<const double>, 2>& velocity,
                            std::span<const double> k, std::span<const double> eps,
                            conditions_fields& out) {
    boundary_state& s = *state_;
    const std::size_t f0 = s.w.ny * (s.w.nx + 1);
    const std::size_t f1 = (s.w.ny + 1) * s.w.nx;
    if (k.size() != s.w.n || eps.size() != s.w.n) {
        throw std::invalid_argument("device walls: k or eps is not one value per cell");
    }
    if (velocity[0].size() != f0 || velocity[1].size() != f1) {
        throw std::invalid_argument(
            "device walls: a velocity component is not one value per face");
    }
    status r = s.run->upload(s.k, k);
    if (r.ok()) {
        r = s.run->upload(s.eps, eps);
    }
    if (r.ok()) {
        r = s.run->upload(s.u, velocity[0]);
    }
    if (r.ok()) {
        r = s.run->upload(s.v, velocity[1]);
    }
    if (r.ok()) {
        r = turbulence::internal::enqueue_conditions(s.w, s.u.data, s.v.data, s.k.data,
                                                     s.eps.data, nullptr, s.run->stream());
    }
    const auto read = [&](const double* from, std::vector<double>& to, std::size_t count) {
        to.assign(count, 0.0);
        if (r.ok()) {
            r = s.run->download({const_cast<double*>(from), count}, to);
        }
    };
    for (int d = 0; d < 2; ++d) {
        read(s.w.inflow_k[d], out.inflow_k[d], d == 0 ? f0 : f1);
        read(s.w.inflow_eps[d], out.inflow_eps[d], d == 0 ? f0 : f1);
        const std::size_t edge = d == 0 ? s.w.nx + 1 : s.w.ny + 1;
        read(s.w.tangential[d][0], out.low[d], edge);
        read(s.w.tangential[d][1], out.high[d], edge);
    }
    read(s.w.eps_wall, out.eps_wall, s.w.n);
    read(s.w.production, out.production, s.w.n);
    return r;
}

const host::boundary<2>& boundary::cpu() const { return *state_->cpu; }
const grid::grid<2>& boundary::mesh() const { return *state_->grid; }

}  // namespace cfdcore::cuda::walls
