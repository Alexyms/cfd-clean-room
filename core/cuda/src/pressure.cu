// The pressure correction on the device (pressure.hpp).

#include "cfdcore/cuda/pressure.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "blocks.cuh"
#include "pairwise.cuh"
#include "pairwise_plan.hpp"
#include "pressure_internal.cuh"
#include "run_internal.cuh"

namespace cfdcore::cuda::pressure {

namespace {

using internal::level_view;
using internal::view;
namespace in = internal;

// The threads of a row's kernel (one block a row of cells), of the one-block
// V-cycle and of the one-block build and eigensolver.
constexpr unsigned row_threads = 128;
constexpr unsigned cycle_threads = 1024;
constexpr unsigned dense_threads = 256;

// dense.cpp's constants: the sweeps allowed and the cosine at which two rows
// are orthogonal; std::numeric_limits<double>::epsilon(), the factor's stop.
constexpr int max_sweeps = 60;
constexpr double orthogonal = 0x1.0p-50;
constexpr double epsilon = 0x1.0p-52;
// The quiet NaN a non-finite matrix's pseudo-inverse holds
// (std::numeric_limits<double>::quiet_NaN() on x86-64).
constexpr std::uint64_t quiet_nan_bits = 0x7ff8000000000000ULL;

__device__ __forceinline__ std::size_t thread_index() {
    return static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
}
__device__ __forceinline__ std::size_t thread_stride() {
    return static_cast<std::size_t>(gridDim.x) * blockDim.x;
}
__device__ __forceinline__ bool done(const view& v) { return v.words[in::w_done] != 0; }

// ---------------------------------------------------------------------------
// The p' equation and the correction (pressure.cpp)

// What the corrector's kernels read besides the solve's view.
struct assembly_view {
    std::size_t n0 = 0;
    std::size_t n1 = 0;
    std::size_t n = 0;
    const double* star0 = nullptr;
    const double* star1 = nullptr;
    const double* diag0 = nullptr;
    const double* diag1 = nullptr;
    const double* p = nullptr;
    double* d0 = nullptr;
    double* d1 = nullptr;
    const double* area0 = nullptr;  // u's faces' area, one per row of cells
    const double* area1 = nullptr;  // v's faces' area, one per column
    const std::int64_t* outlet_low0 = nullptr;
    const std::int64_t* outlet_high0 = nullptr;
    const std::int64_t* outlet_low1 = nullptr;
    const std::int64_t* outlet_high1 = nullptr;
    const std::int64_t* solid = nullptr;
    double rho = 0.0;
    double alpha = 0.0;
    bool pin = false;
    std::size_t pin_cell = 0;
    double* u_out = nullptr;
    double* v_out = nullptr;
    double* p_next = nullptr;
    double* p_prime = nullptr;
};

__device__ __forceinline__ lanes::mask mask_word(std::int64_t w) {
    return static_cast<lanes::mask>(w);
}

// d = A_face / a_P on every face (`face_d_cells`), an outlet's borrowed from the
// face inward of it (`form_d`'s edges, `borrow_cells`): u's faces, then v's.
__global__ void face_d_kernel(assembly_view a) {
    const std::size_t faces0 = a.n1 * (a.n0 + 1);
    const std::size_t faces1 = (a.n1 + 1) * a.n0;
    for (std::size_t t = thread_index(); t < faces0 + faces1; t += thread_stride()) {
        if (t < faces0) {
            const std::size_t f = t;
            const std::size_t i = f % (a.n0 + 1);
            const std::size_t j = f / (a.n0 + 1);
            const double area = a.area0[j];
            double d = lanes::keep(lanes::mask_of(a.diag0[f] > 0.0), area / a.diag0[f]);
            if (i == 0 && a.outlet_low0[j] != 0 && a.diag0[f + 1] > 0.0) {
                d = area / a.diag0[f + 1];
            }
            if (i == a.n0 && a.outlet_high0[j] != 0 && a.diag0[f - 1] > 0.0) {
                d = area / a.diag0[f - 1];
            }
            a.d0[f] = d;
        } else {
            const std::size_t f = t - faces0;
            const std::size_t i = f % a.n0;
            const std::size_t j = f / a.n0;
            const double area = a.area1[i];
            double d = lanes::keep(lanes::mask_of(a.diag1[f] > 0.0), area / a.diag1[f]);
            if (j == 0) {
                const double near = a.diag1[f + a.n0];
                d = lanes::select(mask_word(a.outlet_low1[i]) & lanes::mask_of(near > 0.0),
                                  area / near, d);
            }
            if (j == a.n1) {
                const double near = a.diag1[f - a.n0];
                d = lanes::select(mask_word(a.outlet_high1[i]) & lanes::mask_of(near > 0.0),
                                  area / near, d);
            }
            a.d1[f] = d;
        }
    }
}

// The couplings rho d A and the diagonal of every cell (`coupling_cells`), u's
// faces' then v's, zero in SOLID cells, a face of the domain's edge kept in the
// diagonal with no neighbour (`add_couplings`).
__global__ void couple_kernel(assembly_view a, level_view l) {
    for (std::size_t c = thread_index(); c < a.n; c += thread_stride()) {
        const std::size_t i = c % a.n0;
        const std::size_t j = c / a.n0;
        const lanes::mask open = ~mask_word(a.solid[c]);
        const std::size_t f0 = i + j * (a.n0 + 1);
        const double a0 = a.area0[j];
        const double to_east = a.rho * a.d0[f0 + 1] * a0;
        const double to_west = a.rho * a.d0[f0] * a0;
        const double along = to_east + to_west;
        double e = lanes::keep(open, to_east);
        double w = lanes::keep(open, to_west);
        double centre = lanes::keep(open, along);
        if (i == 0) {
            w = 0.0;
        }
        if (i + 1 == a.n0) {
            e = 0.0;
        }
        const double a1 = a.area1[i];
        const double to_north = a.rho * a.d1[c + a.n0] * a1;
        const double to_south = a.rho * a.d1[c] * a1;
        const double sum = (centre + to_north) + to_south;
        double north = lanes::keep(open, to_north);
        double south = lanes::keep(open, to_south);
        centre = lanes::keep(open, sum);
        if (j == 0) {
            south = 0.0;
        }
        if (j + 1 == a.n1) {
            north = 0.0;
        }
        l.centre[c] = centre;
        l.e[c] = e;
        l.w[c] = w;
        l.n[c] = north;
        l.s[c] = south;
    }
}

// The right-hand side, minus the mass imbalance of the predicted velocities,
// zero where a cell has no equation (`source_cells`).
__global__ void rhs_kernel(assembly_view a, view v) {
    const level_view& l = v.level[0];
    for (std::size_t c = thread_index(); c < a.n; c += thread_stride()) {
        const std::size_t i = c % a.n0;
        const std::size_t j = c / a.n0;
        const std::size_t f0 = i + j * (a.n0 + 1);
        double sum = (a.star0[f0 + 1] - a.star0[f0]) * a.area0[j];
        sum = sum + (a.star1[c + a.n0] - a.star1[c]) * a.area1[i];
        v.f[c] = lanes::keep(lanes::mask_of(l.centre[c] > 0.0), -(a.rho * sum));
    }
}

// x - shift where a cell has an equation (`shift_cells`).
__device__ __forceinline__ double shifted(double x, double centre, double shift) {
    return lanes::select(lanes::mask_of(centre > 0.0), x - shift, x);
}

// The right-hand side less its mean over the cells with an equation, on a closed
// domain that has any.
__global__ void shift_f_kernel(view v) {
    if (v.words[in::w_count] == 0) {
        return;
    }
    const double mean = v.reals[in::x_mean_f];
    for (std::size_t c = thread_index(); c < v.n; c += thread_stride()) {
        v.f[c] = shifted(v.f[c], v.level[0].centre[c], mean);
    }
}

// The pin's p' and its own update (`apply`'s shift and `pinned`), read before
// any cell is shifted.
__global__ void pin_kernel(assembly_view a, view v) {
    if (v.words[in::w_status] != in::status_ok) {
        return;
    }
    const std::size_t k = a.pin_cell;
    const double centre = v.level[0].centre[k];
    const double shift = v.x[k];
    const double own = shifted(v.x[k], centre, shift);
    v.reals[in::x_shift] = shift;
    v.reals[in::x_pinned] = centre > 0.0 ? a.p[k] + a.alpha * own : a.p[k];
}

// The correction (`apply`): the corrected velocities from p', pinned on a
// closed domain, and the pressure p + alpha p' where a cell has an equation.
__global__ void apply_kernel(assembly_view a, view v) {
    if (v.words[in::w_status] != in::status_ok) {
        return;
    }
    const double* centre = v.level[0].centre;
    const double shift = a.pin ? v.reals[in::x_shift] : 0.0;
    const auto prime = [&](std::size_t c) {
        return a.pin ? shifted(v.x[c], centre[c], shift) : v.x[c];
    };
    const std::size_t faces0 = a.n1 * (a.n0 + 1);
    const std::size_t faces1 = (a.n1 + 1) * a.n0;
    for (std::size_t t = thread_index(); t < faces0 + faces1 + a.n; t += thread_stride()) {
        if (t < faces0) {
            const std::size_t f = t;
            const std::size_t i = f % (a.n0 + 1);
            const std::size_t j = f / (a.n0 + 1);
            const double low = i > 0 ? prime(i - 1 + j * a.n0) : 0.0;
            const double high = i < a.n0 ? prime(i + j * a.n0) : 0.0;
            a.u_out[f] = a.star0[f] - a.d0[f] * (high - low);
        } else if (t < faces0 + faces1) {
            const std::size_t f = t - faces0;
            const std::size_t i = f % a.n0;
            const std::size_t j = f / a.n0;
            const double low = j > 0 ? prime(i + (j - 1) * a.n0) : 0.0;
            const double high = j < a.n1 ? prime(i + j * a.n0) : 0.0;
            a.v_out[f] = a.star1[f] - a.d1[f] * (high - low);
        } else {
            const std::size_t c = t - faces0 - faces1;
            const double own = prime(c);
            a.p_prime[c] = own;
            const double relaxed = a.p[c] + a.alpha * own;
            const double next = a.pin ? relaxed - v.reals[in::x_pinned] : relaxed;
            a.p_next[c] = lanes::select(lanes::mask_of(centre[c] > 0.0), next, a.p[c]);
        }
    }
}

// ---------------------------------------------------------------------------
// The solve's state

// The state a solve starts from: nothing counted, the first direction z itself.
// The keys (rtol, floor, the cap) are left as uploaded.
__global__ void reset_kernel(view v) {
    std::int64_t* w = v.words;
    w[in::w_status] = in::status_ok;
    w[in::w_done] = 0;
    w[in::w_iterations] = 0;
    w[in::w_checks] = 0;
    w[in::w_check] = 0;
    w[in::w_restart] = 1;
    w[in::w_copy] = 0;
    w[in::w_capped] = 0;
    w[in::w_products] = 0;
    w[in::w_below] = 0;
    w[in::w_rank] = 0;
    v.reals[in::x_norm] = 0.0;
}

// The cells with an equation in ascending order (`cells_with_equation`) and
// their count, by one block: each pass of blockDim.x cells written at its
// running offset, a warp's cells by their ballot.
__global__ void active_kernel(view v) {
    __shared__ std::int64_t warp_first[32];
    __shared__ std::int64_t base;
    __shared__ std::int64_t next_base;
    if (threadIdx.x == 0) {
        base = 0;
    }
    __syncthreads();
    const unsigned lane = threadIdx.x % 32;
    const unsigned warp = threadIdx.x / 32;
    for (std::size_t start = 0; start < v.n; start += blockDim.x) {
        const std::size_t c = start + threadIdx.x;
        const bool has = c < v.n && v.level[0].centre[c] > 0.0;
        const unsigned ballot = __ballot_sync(0xffffffffu, has);
        const unsigned before = __popc(ballot & ((1u << lane) - 1u));
        if (lane == 0) {
            warp_first[warp] = __popc(ballot);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            std::int64_t at = base;
            for (unsigned k = 0; k < blockDim.x / 32; ++k) {
                const std::int64_t count = warp_first[k];
                warp_first[k] = at;
                at += count;
            }
            next_base = at;
        }
        __syncthreads();
        if (has) {
            v.active[warp_first[warp] + before] = static_cast<std::int64_t>(c);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            base = next_base;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        v.words[in::w_count] = base;
    }
}

// The node of the pairwise tree of `count` terms at depth h and index i, the
// nodes of each depth numbered from the left as in a complete binary tree: its
// terms, `first` to `first` + `n`, found by the splits from the root. False
// where an ancestor is a leaf, so that there is no such node.
__device__ __forceinline__ bool tree_node(std::int64_t count, int h, std::int64_t i,
                                          std::int64_t& first, std::int64_t& n) {
    constexpr auto leaf = static_cast<std::int64_t>(detail::pairwise_block);
    constexpr auto unroll = static_cast<std::int64_t>(detail::pairwise_unroll);
    first = 0;
    n = count;
    for (int b = h - 1; b >= 0; --b) {
        if (n <= leaf) {
            return false;
        }
        std::int64_t half = n / 2;
        half -= half % unroll;
        if (((i >> b) & 1) != 0) {
            first += half;
            n -= half;
        } else {
            n = half;
        }
    }
    return true;
}

// The mean of a field over the cells with an equation (`mean_over`: NumPy's
// pairwise sum of them in ascending order, added to 0.0, over their count);
// nothing where there are none. The count is the device's, so the tree is found
// here: a thread a slot of a complete binary tree `depth` deep, each leaf's sum
// by its thread, then the nodes depth by depth by the last block to finish, the
// root added to 0.0.
__global__ void mean_kernel(view v, const double* field, int at) {
    if (at == in::x_mean_z && done(v)) {
        return;
    }
    const std::int64_t count = v.words[in::w_count];
    if (count == 0) {
        return;
    }
    constexpr auto leaf = static_cast<std::int64_t>(detail::pairwise_block);
    const std::int64_t* cells = v.active;
    const auto term = [&](std::int64_t k) { return field[cells[k]]; };
    const std::int64_t slots = (std::int64_t{2} << v.mean_depth) - 1;
    const auto slot = static_cast<std::int64_t>(thread_index());
    if (slot < slots) {
        const int h = 63 - __clzll(static_cast<unsigned long long>(slot + 1));
        const std::int64_t i = slot + 1 - (std::int64_t{1} << h);
        std::int64_t first = 0;
        std::int64_t n = 0;
        if (tree_node(count, h, i, first, n) && n <= leaf) {
            v.tree[slot] = detail::pairwise_leaf(term, first, n);
        }
    }
    if (!detail::last_block(v.counter)) {
        return;
    }
    for (int h = v.mean_depth - 1; h >= 0; --h) {
        const std::int64_t base = (std::int64_t{1} << h) - 1;
        for (std::int64_t i = threadIdx.x; i < (std::int64_t{1} << h); i += blockDim.x) {
            std::int64_t first = 0;
            std::int64_t n = 0;
            if (tree_node(count, h, i, first, n) && n > leaf) {
                const std::int64_t child = 2 * (base + i) + 1;
                v.tree[base + i] = v.tree[child] + v.tree[child + 1];
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        const double sum = 0.0 + v.tree[0];
        v.reals[at] = sum / static_cast<double>(count);
    }
}

// The blocks of the mean's kernel: a thread a slot of its tree.
unsigned mean_blocks(const view& v) {
    return detail::blocks_for((std::size_t{2} << v.mean_depth) - 1);
}

// ---------------------------------------------------------------------------
// The hierarchy's build (multigrid.cpp's `build`)

// The finest level's weak dominance and its smoother.
__global__ void level0_kernel(view v) {
    const level_view& l = v.level[0];
    bool below = false;
    for (std::size_t c = thread_index(); c < l.cells; c += thread_stride()) {
        double couplings = l.e[c] + l.w[c];
        couplings = couplings + (l.n[c] + l.s[c]);
        below = below || l.centre[c] * v.allowance < couplings;
        if (l.smoother != nullptr) {
            l.smoother[c] =
                v.weight * lanes::keep(lanes::mask_of(l.centre[c] > 0.0), 1.0 / l.centre[c]);
        }
    }
    if (below) {
        atomicOr(reinterpret_cast<unsigned long long*>(v.words + in::w_below), 1ULL);
    }
}

// The Galerkin operator of level `fine` + 1 from level `fine`.
__global__ void coarsen_kernel(view v, int fine) {
    const level_view& from = v.level[fine];
    const level_view& to = v.level[fine + 1];
    for (std::size_t k = thread_index(); k < to.cells; k += thread_stride()) {
        in::coarsen_at(from, to, k % to.n0, k / to.n0, v.weight);
    }
}

// The levels from the first of the V-cycle's block down, by one block, then the
// coarsest operator as a dense matrix (`form_matrix`); the refusal of a finest
// system that is not dominant before it.
__global__ void block_build_kernel(view v) {
    const int last = v.levels - 1;
    for (int l = v.first_block; l < last; ++l) {
        const level_view& from = v.level[l];
        const level_view& to = v.level[l + 1];
        for (std::size_t k = threadIdx.x; k < to.cells; k += blockDim.x) {
            in::coarsen_at(from, to, k % to.n0, k / to.n0, v.weight);
        }
        __syncthreads();
    }
    if (v.words[in::w_below] != 0) {
        if (threadIdx.x == 0) {
            v.words[in::w_status] = in::status_not_dominant;
        }
        return;
    }
    const level_view& c = v.level[last];
    const std::size_t m = c.cells;
    for (std::size_t k = threadIdx.x; k < m * m; k += blockDim.x) {
        v.matrix[k] = 0.0;
    }
    __syncthreads();
    for (std::size_t i = threadIdx.x; i < m; i += blockDim.x) {
        const std::size_t i0 = i % c.n0;
        const std::size_t i1 = i / c.n0;
        v.matrix[i * m + i] = c.centre[i];
        if (i0 + 1 < c.n0) {
            v.matrix[i * m + i + 1] = 0.0 - c.e[i];
        }
        if (i0 > 0) {
            v.matrix[i * m + i - 1] = 0.0 - c.w[i];
        }
        if (i1 + 1 < c.n1) {
            v.matrix[i * m + i + c.n0] = 0.0 - c.n[i];
        }
        if (i1 > 0) {
            v.matrix[i * m + i - c.n0] = 0.0 - c.s[i];
        }
    }
}

// The dense arrays of a pseudo-inverse: an n by n matrix, its pseudo-inverse
// (out), the factor's scratch, its rows, the eigenvalues and the pivots' order.
struct dense_view {
    std::size_t n = 0;
    const double* matrix = nullptr;
    double* out = nullptr;
    double* work = nullptr;
    double* factor = nullptr;
    double* values = nullptr;
    std::int64_t* order = nullptr;
};

// `semidefinite::pseudo_inverse` by the threads of one block: the finiteness
// test, Cholesky's method with pivoting (`factorise`), the one-sided rotations
// in the CPU core's cyclic order by the first warp (`decompose`), and NumPy's
// cutoff. Returns 0 (ok) or 1 (not converged) to every thread; `out` is not
// written after 1.
__device__ int pseudo_inverse_block(const dense_view& d, double rcond) {
    __shared__ int finite;
    __shared__ int stop;
    __shared__ std::int64_t pivot_row;
    __shared__ double root;
    __shared__ double smallest;
    __shared__ int converged;
    __shared__ double cutoff;
    const std::size_t n = d.n;
    if (threadIdx.x == 0) {
        finite = 1;
    }
    __syncthreads();
    for (std::size_t k = threadIdx.x; k < n * n; k += blockDim.x) {
        if (k % n <= k / n && !isfinite(d.matrix[k])) {
            finite = 0;
        }
    }
    __syncthreads();
    if (finite == 0) {
        for (std::size_t k = threadIdx.x; k < n * n; k += blockDim.x) {
            d.out[k] = __longlong_as_double(static_cast<long long>(quiet_nan_bits));
        }
        __syncthreads();
        return 0;
    }
    // factorise: the lower triangle and its mirror; the pivots in order.
    for (std::size_t k = threadIdx.x; k < n * n; k += blockDim.x) {
        const std::size_t i = k / n;
        const std::size_t j = k % n;
        if (j <= i) {
            d.work[i * n + j] = d.matrix[i * n + j];
            d.work[j * n + i] = d.matrix[i * n + j];
        }
    }
    for (std::size_t i = threadIdx.x; i < n; i += blockDim.x) {
        d.order[i] = static_cast<std::int64_t>(i);
        d.values[i] = 0.0;
    }
    __syncthreads();
    std::size_t rank = 0;
    for (std::size_t k = 0; k < n; ++k) {
        if (threadIdx.x == 0) {
            std::size_t at = k;
            for (std::size_t m = k + 1; m < n; ++m) {
                if (d.work[d.order[m] * (n + 1)] > d.work[d.order[at] * (n + 1)]) {
                    at = m;
                }
            }
            const std::int64_t held = d.order[k];
            d.order[k] = d.order[at];
            d.order[at] = held;
            const std::int64_t p = d.order[k];
            const double pivot = d.work[p * (n + 1)];
            if (k == 0) {
                smallest = epsilon * pivot;
            }
            stop = pivot <= smallest ? 1 : 0;
            root = sqrt(pivot);
            pivot_row = p;
        }
        __syncthreads();
        if (stop != 0) {
            break;
        }
        const std::size_t p = static_cast<std::size_t>(pivot_row);
        double* row = d.factor + k * n;
        for (std::size_t j = threadIdx.x; j < n; j += blockDim.x) {
            row[j] = d.work[p * n + j] / root;
        }
        __syncthreads();
        rank = k + 1;
        for (std::size_t t = threadIdx.x; t < (n - k - 1) * n; t += blockDim.x) {
            const std::size_t i = static_cast<std::size_t>(d.order[k + 1 + t / n]);
            const std::size_t j = t % n;
            const double scale = -row[i];
            if (row[i] != 0.0) {
                d.work[i * n + j] = d.work[i * n + j] + scale * row[j];
            }
        }
        __syncthreads();
        for (std::size_t j = threadIdx.x; j < n; j += blockDim.x) {
            d.work[j * n + p] = 0.0;
        }
        __syncthreads();
    }
    // decompose: the rows rotated in pairs until orthogonal, by the first warp.
    if (threadIdx.x == 0) {
        converged = 0;
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        const unsigned lane = threadIdx.x;
        for (int sweep = 0; sweep < max_sweeps; ++sweep) {
            bool rotated = false;
            for (std::size_t k = lane; k < rank; k += 32) {
                const double* row = d.factor + k * n;
                d.values[k] = in::dense_dot(row, row, n);
            }
            __syncwarp();
            for (std::size_t p = 0; p + 1 < rank; ++p) {
                double* x = d.factor + p * n;
                for (std::size_t q = p + 1; q < rank; ++q) {
                    double* y = d.factor + q * n;
                    const double entry = in::dense_dot_warp(x, y, n);
                    const double vp = d.values[p];
                    const double vq = d.values[q];
                    if (entry * entry <= orthogonal * orthogonal * vp * vq) {
                        continue;
                    }
                    rotated = true;
                    const double difference = vq - vp;
                    const double twice = 2.0 * entry;
                    const double r =
                        fabs(difference) + sqrt(difference * difference + twice * twice);
                    const double t = (difference < 0.0 ? -twice : twice) / r;
                    const double c = 1.0 / sqrt(1.0 + t * t);
                    const double s = t * c;
                    const double tau = s / (1.0 + c);
                    __syncwarp();
                    if (lane == 0) {
                        d.values[p] = vp - t * entry;
                        d.values[q] = vq + t * entry;
                    }
                    for (std::size_t i = lane; i < n; i += 32) {
                        const double xi = x[i];
                        const double yi = y[i];
                        x[i] = xi - s * (yi + tau * xi);
                        y[i] = yi + s * (xi - tau * yi);
                    }
                    __syncwarp();
                }
            }
            if (!rotated) {
                if (lane == 0) {
                    converged = 1;
                }
                break;
            }
        }
    }
    __syncthreads();
    if (converged == 0) {
        return 1;
    }
    if (threadIdx.x == 0) {
        double largest = 0.0;
        for (std::size_t k = 0; k < n; ++k) {
            largest = largest < d.values[k] ? d.values[k] : largest;
        }
        cutoff = rcond * largest;
    }
    for (std::size_t k = threadIdx.x; k < n * n; k += blockDim.x) {
        d.out[k] = 0.0;
    }
    __syncthreads();
    for (std::size_t k = 0; k < rank; ++k) {
        const double value = d.values[k];
        if (!(value > cutoff)) {
            continue;
        }
        const double* row = d.factor + k * n;
        for (std::size_t t = threadIdx.x; t < n * n; t += blockDim.x) {
            const std::size_t i = t / n;
            const std::size_t j = t % n;
            if (j <= i) {
                const double scale = row[i] / value / value;
                d.out[t] = d.out[t] + scale * row[j];
            }
        }
        __syncthreads();
    }
    for (std::size_t t = threadIdx.x; t < n * n; t += blockDim.x) {
        const std::size_t i = t / n;
        const std::size_t j = t % n;
        if (j < i) {
            d.out[j * n + i] = d.out[t];
        }
    }
    __syncthreads();
    return 0;
}

dense_view dense_of(const view& v) {
    return {v.m, v.matrix, v.inverse, v.work, v.factor, v.values, v.order};
}

// The coarsest level's pseudo-inverse, unless the build has refused the system.
__global__ void eigen_kernel(view v, dense_view d) {
    if (v.words[in::w_status] != in::status_ok) {
        return;
    }
    if (pseudo_inverse_block(d, v.rcond) != 0 && threadIdx.x == 0) {
        v.words[in::w_status] = in::status_not_converged;
    }
}

// A planted matrix's pseudo-inverse alone; its status into status[0].
__global__ void planted_inverse_kernel(dense_view d, double rcond, std::int64_t* status) {
    const int s = pseudo_inverse_block(d, rcond);
    if (threadIdx.x == 0) {
        status[0] = s;
    }
}

// The Jacobi preconditioner's inverse diagonal (`inverse_cells`).
__global__ void inverse_kernel(view v) {
    const double* centre = v.level[0].centre;
    for (std::size_t c = thread_index(); c < v.n; c += thread_stride()) {
        v.inverse_diagonal[c] = lanes::keep(lanes::mask_of(centre[c] > 0.0), 1.0 / centre[c]);
    }
}

// ---------------------------------------------------------------------------
// The V-cycle (multigrid.cpp's `cycle`)

// x = smoother r: the first sweep from zero (`first_cells`).
__global__ void first_kernel(view v, int at, const double* r, double* x) {
    if (done(v)) {
        return;
    }
    const level_view& l = v.level[at];
    for (std::size_t c = thread_index(); c < l.cells; c += thread_stride()) {
        x[c] = l.smoother[c] * r[c];
    }
}

// One weighted Jacobi sweep of level `at`, from the plain iterate or, when
// `coarse` is given, from the iterate with the coarse level's correction added.
__global__ void sweep_kernel(view v, int at, const double* x, const double* coarse,
                             const double* r, double* out, bool masked) {
    if (done(v)) {
        return;
    }
    const level_view& l = v.level[at];
    for (std::size_t c = thread_index(); c < l.cells; c += thread_stride()) {
        const std::size_t i = c % l.n0;
        const std::size_t j = c / l.n0;
        if (coarse == nullptr) {
            out[c] = in::sweep_at(l, in::plain_x{x}, r, i, j, masked);
        } else {
            out[c] = in::sweep_at(l, in::prolonged_x{x, coarse, l.n0, v.level[at + 1].n0}, r, i,
                                  j, masked);
        }
    }
}

// The next level's residual: the group sums of r - A x.
__global__ void restrict_kernel(view v, int at, const double* x, const double* r) {
    if (done(v)) {
        return;
    }
    const level_view& fine = v.level[at];
    const level_view& coarse = v.level[at + 1];
    for (std::size_t k = thread_index(); k < coarse.cells; k += thread_stride()) {
        coarse.r[k] = in::restrict_at(fine, x, r, k % coarse.n0, k / coarse.n0);
    }
}

// The iterates of a level: the one a sweep reads and the one it writes.
struct iterates {
    double* read;
    double* write;
};

__device__ __forceinline__ void swap_iterates(iterates& it) {
    double* held = it.read;
    it.read = it.write;
    it.write = held;
}

// The V-cycle from level `first_block` down and back, by one block: the same
// passes as the kernels above, a __syncthreads between them, and the coarsest
// level's product with its pseudo-inverse, each value one block of `reduce`'s
// dot product (`solve_coarsest`).
__global__ void block_cycle_kernel(view v) {
    if (done(v)) {
        return;
    }
    const int last = v.levels - 1;
    double* down[in::max_levels];
    for (int l = v.first_block; l < last; ++l) {
        const level_view& lv = v.level[l];
        const double* r = l == 0 ? v.r : lv.r;
        iterates it{lv.x, lv.other};
        for (std::size_t c = threadIdx.x; c < lv.cells; c += blockDim.x) {
            it.read[c] = lv.smoother[c] * r[c];
        }
        __syncthreads();
        for (std::int64_t s = 1; s < v.sweeps; ++s) {
            for (std::size_t c = threadIdx.x; c < lv.cells; c += blockDim.x) {
                it.write[c] =
                    in::sweep_at(lv, in::plain_x{it.read}, r, c % lv.n0, c / lv.n0, false);
            }
            __syncthreads();
            swap_iterates(it);
        }
        const level_view& next = v.level[l + 1];
        for (std::size_t k = threadIdx.x; k < next.cells; k += blockDim.x) {
            next.r[k] = in::restrict_at(lv, it.read, r, k % next.n0, k / next.n0);
        }
        __syncthreads();
        down[l] = it.read;
    }
    const level_view& c = v.level[last];
    const double* rc = last == 0 ? v.r : c.r;
    double* zc = last == 0 ? v.z : c.x;
    const std::size_t m = c.cells;
    for (std::size_t i = threadIdx.x; i < m; i += blockDim.x) {
        const double* row = v.inverse + i * m;
        const double value = in::pairwise_of([&](std::int64_t k) { return row[k] * rc[k]; }, 0,
                                             static_cast<std::int64_t>(m));
        zc[i] = last == 0 ? lanes::keep(lanes::mask_of(c.centre[i] > 0.0), value) : value;
    }
    __syncthreads();
    const double* coarse = zc;
    for (int l = last - 1; l >= v.first_block; --l) {
        const level_view& lv = v.level[l];
        const double* r = l == 0 ? v.r : lv.r;
        iterates it{down[l], down[l] == lv.x ? lv.other : lv.x};
        for (std::int64_t s = 0; s < v.sweeps; ++s) {
            const bool result = l == 0 && s + 1 == v.sweeps;
            double* out = result ? v.z : it.write;
            for (std::size_t cell = threadIdx.x; cell < lv.cells; cell += blockDim.x) {
                const std::size_t i = cell % lv.n0;
                const std::size_t j = cell / lv.n0;
                out[cell] = s == 0 ? in::sweep_at(lv,
                                                  in::prolonged_x{it.read, coarse, lv.n0,
                                                                  v.level[l + 1].n0},
                                                  r, i, j, result)
                                   : in::sweep_at(lv, in::plain_x{it.read}, r, i, j, result);
            }
            __syncthreads();
            if (!result) {
                swap_iterates(it);
            }
        }
        coarse = l == 0 ? v.z : it.read;
    }
}

// ---------------------------------------------------------------------------
// The conjugate gradients (pressure.cpp's `solve`)

// The preconditioned vector's last step where it is not the V-cycle's alone:
// the Jacobi scaling (`scale_cells`), or the projection's shift on a projected
// multigrid solve.
__device__ __forceinline__ double finish_z(const view& v, std::size_t c) {
    if (!v.multigrid) {
        const double z = v.inverse_diagonal[c] * v.r[c];
        v.z[c] = z;
        return z;
    }
    if (v.project && v.words[in::w_count] != 0) {
        const double z = shifted(v.z[c], v.level[0].centre[c], v.reals[in::x_mean_z]);
        v.z[c] = z;
        return z;
    }
    return v.z[c];
}

// The passes of a row's kernel: each forms its cells' values and one term of
// a dot product per cell, then the last block reads the dot product.
enum class pass { start, product, update, check, rz, cap };

// One block a row of cells: the row's values and terms, the terms' pairwise
// sum (`block_dot`), and the rows' sums added to 0.0 in order by the last block
// to finish, which reads the dot product as the CPU core's solve reads it. A
// pass that does not run returns from every block at once: what it reads to
// decide is written only by an earlier kernel.
template <pass P>
__global__ void row_kernel(view v) {
    extern __shared__ double shared[];
    std::int64_t* w = v.words;
    if constexpr (P == pass::start) {
        if (w[in::w_status] != in::status_ok) {
            if (blockIdx.x == 0 && threadIdx.x == 0) {
                w[in::w_done] = 1;
            }
            return;
        }
    } else if constexpr (P == pass::check) {
        if (w[in::w_done] != 0 || w[in::w_check] == 0) {
            return;
        }
    } else {
        if (w[in::w_done] != 0) {
            return;
        }
    }
    double* terms = shared;
    double* values = shared + v.n0;
    const std::size_t j = blockIdx.x;
    const level_view& l = v.level[0];
    const double alpha = v.reals[in::x_alpha];
    for (std::size_t i = threadIdx.x; i < v.n0; i += blockDim.x) {
        const std::size_t c = i + j * v.n0;
        double term = 0.0;
        if constexpr (P == pass::start) {
            v.x[c] = 0.0;
            v.r[c] = v.f[c];
            term = v.f[c] * v.f[c];
        } else if constexpr (P == pass::product) {
            const double q = in::product_at(l, in::plain_x{v.p}, i, j);
            v.q[c] = q;
            term = v.p[c] * q;
        } else if constexpr (P == pass::update) {
            v.x[c] = v.x[c] + alpha * v.p[c];
            const double r = v.r[c] - alpha * v.q[c];
            v.r[c] = r;
            term = r * r;
        } else if constexpr (P == pass::check || P == pass::cap) {
            const double r = v.f[c] - in::product_at(l, in::plain_x{v.x}, i, j);
            v.r[c] = r;
            term = r * r;
        } else {
            term = v.r[c] * finish_z(v, c);
        }
        terms[i] = term;
    }
    __syncthreads();
    const double sum = in::row_sum(v.plan, terms, values);
    if (threadIdx.x == 0) {
        v.rowsums[j] = sum;
    }
    if (!detail::last_block(v.counter) || threadIdx.x != 0) {
        return;
    }
    double total = 0.0;
    for (std::size_t k = 0; k < v.n1; ++k) {
        total += v.rowsums[k];
    }
    double* x = v.reals;
    if constexpr (P == pass::start) {
        const double norm = sqrt(total);
        const double level = x[in::x_rtol] * norm;
        x[in::x_stop] = x[in::x_floor] > level ? x[in::x_floor] : level;
        if (norm == 0.0) {
            w[in::w_done] = 1;
        }
    } else if constexpr (P == pass::product) {
        if (total == 0.0) {
            w[in::w_status] = in::status_division_by_zero;
            w[in::w_done] = 1;
        } else {
            x[in::x_alpha] = x[in::x_rz] / total;
        }
    } else if constexpr (P == pass::update) {
        ++w[in::w_iterations];
        w[in::w_check] = sqrt(total) <= x[in::x_stop] ? 1 : 0;
    } else if constexpr (P == pass::check) {
        const double norm = sqrt(total);
        ++w[in::w_checks];
        if (norm <= x[in::x_stop]) {
            x[in::x_norm] = norm;
            w[in::w_products] = w[in::w_iterations] + w[in::w_checks];
            w[in::w_done] = 1;
        } else {
            w[in::w_restart] = 1;
        }
    } else if constexpr (P == pass::rz) {
        // The direction's kernel reads whether it is z itself; the restart is
        // spent.
        const bool restart = w[in::w_restart] != 0;
        w[in::w_copy] = restart ? 1 : 0;
        w[in::w_restart] = 0;
        if (restart) {
            x[in::x_rz] = total;
        } else if (x[in::x_rz] == 0.0) {
            w[in::w_status] = in::status_division_by_zero;
            w[in::w_done] = 1;
        } else {
            x[in::x_beta] = total / x[in::x_rz];
            x[in::x_rz] = total;
        }
    } else {
        w[in::w_capped] = 1;
        x[in::x_norm] = sqrt(total);
        w[in::w_products] = w[in::w_iterations] + w[in::w_checks] + 1;
    }
}

// The next direction: z itself after a start or a missed stop (the CPU core's
// swap of z and p), else p beta + z (`direction_cells`); then the loop's
// condition, another iteration while the solve has not ended and is below its
// cap.
__global__ void direction_kernel(view v, bool loop) {
    const std::int64_t* w = v.words;
    const bool ended = w[in::w_done] != 0;
    if (!ended) {
        const bool restart = w[in::w_copy] != 0;
        const double beta = v.reals[in::x_beta];
        for (std::size_t c = thread_index(); c < v.n; c += thread_stride()) {
            v.p[c] = restart ? v.z[c] : v.p[c] * beta + v.z[c];
        }
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        if (loop) {
            const bool more = !ended && w[in::w_iterations] < w[in::w_max_iter];
            cudaGraphSetConditional(v.loop, more ? 1u : 0u);
        }
    }
}

// The preconditioned vector alone (`precondition`): the Jacobi scaling or the
// projection's shift, as the dot product's pass forms them.
__global__ void finish_z_kernel(view v) {
    for (std::size_t c = thread_index(); c < v.n; c += thread_stride()) {
        finish_z(v, c);
    }
}

// ---------------------------------------------------------------------------
// The host side

void require_length(std::size_t got, std::size_t expected, const char* what) {
    if (got != expected) {
        throw std::invalid_argument(what);
    }
}

// The bytes a run's carves take, counted as they are carved.
struct bytes_of {
    std::size_t total = 0;
    void add(std::size_t count) { total += device_resources::carve_bytes(count); }
};

// The multigrid's keys, or the reason they are refused (multigrid.cpp's `checked`).
void check_keys(const multigrid::keys& k) {
    if (k.coarsest_cells < 1) {
        throw std::invalid_argument("multigrid: coarsest_cells is at least 1");
    }
    if (k.sweeps < 1) {
        throw std::invalid_argument("multigrid: sweeps is at least 1");
    }
    if (!(std::isfinite(k.weight) && k.weight > 0.0)) {
        throw std::invalid_argument("multigrid: weight is finite and positive");
    }
    if (!(std::isfinite(k.dominance_tolerance) && k.dominance_tolerance >= 0.0)) {
        throw std::invalid_argument("multigrid: dominance_tolerance is finite and at least 0");
    }
    if (!(std::isfinite(k.rcond) && k.rcond >= 0.0)) {
        throw std::invalid_argument("multigrid: rcond is finite and at least 0");
    }
}

// pressure.cpp's `keys_reason`.
void check_solve_keys(const host::solve_keys& k) {
    if (!(k.rtol >= 0.0 && k.rtol < 1.0)) {
        throw std::invalid_argument("pressure: rtol is in [0, 1)");
    }
    if (!(std::isfinite(k.floor) && k.floor >= 0.0)) {
        throw std::invalid_argument("pressure: floor is finite and at least 0");
    }
    if (k.max_iter < 1) {
        throw std::invalid_argument("pressure: max_iter is at least 1");
    }
}

// The sides of each level, finest first: halved, rounded up, until the
// coarsest (multigrid.cpp's `is_coarsest`). One level without the multigrid.
std::vector<std::array<std::size_t, 2>> sides_of(const layout::layout<2>& fields,
                                                 bool with_multigrid,
                                                 std::int64_t coarsest_cells) {
    std::vector<std::array<std::size_t, 2>> out{{fields.cells(0), fields.cells(1)}};
    while (with_multigrid) {
        const auto [n0, n1] = out.back();
        if (n0 * n1 <= static_cast<std::size_t>(coarsest_cells) || std::min(n0, n1) == 1) {
            break;
        }
        out.push_back({(n0 + 1) / 2, (n1 + 1) / 2});
    }
    if (out.size() > static_cast<std::size_t>(in::max_levels)) {
        throw std::invalid_argument("device pressure: the hierarchy has more levels than " +
                                    std::to_string(in::max_levels));
    }
    return out;
}

// A pinned host buffer, freed with its owner.
template <typename T>
struct pinned {
    T* data = nullptr;
    std::size_t size = 0;
    pinned() = default;
    pinned(const pinned&) = delete;
    pinned& operator=(const pinned&) = delete;
    ~pinned() {
        if (data != nullptr) {
            cudaFreeHost(data);
        }
    }
    status allocate(std::size_t n) {
        size = n;
        void* p = nullptr;
        const status s = detail::status_of(cudaHostAlloc(&p, std::max<std::size_t>(1, n) * sizeof(T),
                                                         cudaHostAllocDefault),
                                           "cudaHostAlloc");
        data = static_cast<T*>(p);
        return s;
    }
};

}  // namespace

// ---------------------------------------------------------------------------
// The solver

struct solver::state {
    std::unique_ptr<device_run<2>> run;
    std::unique_ptr<layout::layout<2>> fields;
    bool with_multigrid = false;
    multigrid::keys keys{};
    shape form{};
    std::vector<std::array<std::size_t, 2>> sides;
    view v{};
    detail::host_plan plan;
    std::size_t shared_bytes = 0;
    device_words counters;
    // The pinned buffers: a right-hand side or r in, x or z out, the keys in
    // (rtol and floor; the cap), and the words and reals out.
    pinned<double> in_field;
    pinned<double> out_field;
    pinned<double> in_reals;
    pinned<std::int64_t> in_words;
    pinned<std::int64_t> out_words;
    pinned<double> out_reals;
    std::size_t slot = 0;
    bool built = false;
    std::int64_t nodes_outside = 0;
    std::int64_t nodes_body = 0;

    cudaStream_t stream() const { return run->stream(); }
};

namespace {

// Each level's iterate after its sweeps down (the first from zero into x, then
// one swap a further sweep) and, but on the coarsest, its result after its
// sweeps up; the coarsest's result is its x.
struct buffers {
    std::vector<double*> down;
    std::vector<const double*> result;
};

buffers buffers_of(const view& v) {
    buffers b;
    const int last = v.levels - 1;
    b.down.assign(static_cast<std::size_t>(v.levels), nullptr);
    b.result.assign(static_cast<std::size_t>(v.levels), nullptr);
    for (int l = 0; l < last; ++l) {
        const level_view& lv = v.level[l];
        const bool odd_down = (v.sweeps - 1) % 2 == 1;
        b.down[l] = odd_down ? lv.other : lv.x;
        const bool flips = v.sweeps % 2 == 1;
        b.result[l] = flips ? (b.down[l] == lv.x ? lv.other : lv.x) : b.down[l];
    }
    b.result[last] = last == 0 ? v.z : v.level[last].x;
    return b;
}

// Enqueues one V-cycle of the built hierarchy, v.r to v.z.
status enqueue_cycle(const view& v, cudaStream_t stream) {
    const int last = v.levels - 1;
    const buffers b = buffers_of(v);
    status st;
    for (int l = 0; l < v.first_block && st.ok(); ++l) {
        const level_view& lv = v.level[l];
        const double* r = l == 0 ? v.r : lv.r;
        const unsigned blocks = detail::blocks_for(lv.cells);
        first_kernel<<<blocks, detail::threads, 0, stream>>>(v, l, r, lv.x);
        st = detail::launched("first_kernel");
        double* read = lv.x;
        double* write = lv.other;
        for (std::int64_t s = 1; s < v.sweeps && st.ok(); ++s) {
            sweep_kernel<<<blocks, detail::threads, 0, stream>>>(v, l, read, nullptr, r, write,
                                                                 false);
            st = detail::launched("sweep_kernel");
            std::swap(read, write);
        }
        if (st.ok()) {
            restrict_kernel<<<detail::blocks_for(v.level[l + 1].cells), detail::threads, 0,
                              stream>>>(v, l, read, r);
            st = detail::launched("restrict_kernel");
        }
    }
    if (st.ok()) {
        block_cycle_kernel<<<1, cycle_threads, 0, stream>>>(v);
        st = detail::launched("block_cycle_kernel");
    }
    for (int l = std::min(v.first_block, last) - 1; l >= 0 && st.ok(); --l) {
        const level_view& lv = v.level[l];
        const double* r = l == 0 ? v.r : lv.r;
        const unsigned blocks = detail::blocks_for(lv.cells);
        double* read = b.down[l];
        double* write = read == lv.x ? lv.other : lv.x;
        for (std::int64_t s = 0; s < v.sweeps && st.ok(); ++s) {
            const bool result = l == 0 && s + 1 == v.sweeps;
            double* out = result ? v.z : write;
            sweep_kernel<<<blocks, detail::threads, 0, stream>>>(
                v, l, read, s == 0 ? b.result[l + 1] : nullptr, r, out, result);
            st = detail::launched("sweep_kernel");
            if (!result) {
                std::swap(read, write);
            }
        }
    }
    return st;
}

// Enqueues the preconditioner's set-up for the system on level 0 (`prepare`):
// the hierarchy's build, or the Jacobi inverse; with the cells with an equation
// first on a projected solve.
status enqueue_prepare(const view& v, cudaStream_t stream, bool with_active = true,
                       bool eigen = true) {
    status st;
    if (v.project && with_active) {
        active_kernel<<<1, cycle_threads, 0, stream>>>(v);
        st = detail::launched("active_kernel");
    }
    if (!st.ok()) {
        return st;
    }
    if (!v.multigrid) {
        inverse_kernel<<<detail::blocks_for(v.n), detail::threads, 0, stream>>>(v);
        return detail::launched("inverse_kernel");
    }
    level0_kernel<<<detail::blocks_for(v.n), detail::threads, 0, stream>>>(v);
    st = detail::launched("level0_kernel");
    for (int l = 0; l < v.first_block && st.ok(); ++l) {
        coarsen_kernel<<<detail::blocks_for(v.level[l + 1].cells), detail::threads, 0, stream>>>(
            v, l);
        st = detail::launched("coarsen_kernel");
    }
    if (st.ok()) {
        block_build_kernel<<<1, dense_threads, 0, stream>>>(v);
        st = detail::launched("block_build_kernel");
    }
    if (st.ok() && eigen) {
        eigen_kernel<<<1, dense_threads, 0, stream>>>(v, dense_of(v));
        st = detail::launched("eigen_kernel");
    }
    return st;
}

template <pass P>
status launch_row(const solver::state& s) {
    row_kernel<P><<<static_cast<unsigned>(s.v.n1), row_threads, s.shared_bytes, s.stream()>>>(
        s.v);
    return detail::launched("row_kernel");
}

// The preconditioner's application and r . z, then the next direction.
status enqueue_precondition_step(const solver::state& s, bool loop) {
    const view& v = s.v;
    cudaStream_t stream = s.stream();
    status st;
    if (v.multigrid) {
        st = enqueue_cycle(v, stream);
        if (st.ok() && v.project) {
            mean_kernel<<<mean_blocks(v), detail::threads, 0, stream>>>(v, v.z, in::x_mean_z);
            st = detail::launched("mean_kernel");
        }
    }
    if (st.ok()) {
        st = launch_row<pass::rz>(s);
    }
    if (st.ok()) {
        direction_kernel<<<detail::blocks_for(v.n), detail::threads, 0, stream>>>(v, loop);
        st = detail::launched("direction_kernel");
    }
    return st;
}

// The conjugate gradients after the system and the right-hand side are in
// place: the preconditioner's set-up (where `prepare`; the cells with an
// equation too where `with_active`), the start, the while node over the
// iterations and the cap's true residual, added to `graph`.
status build_solve(solver::state& s, cudaGraph_t graph, detail::graph_builder& build,
                   bool prepare, bool with_active, cudaGraph_t root = nullptr) {
    cudaStream_t stream = s.stream();
    status st = detail::status_of(
        cudaGraphConditionalHandleCreate(&s.v.loop, root != nullptr ? root : graph, 0, 0),
        "cudaGraphConditionalHandleCreate");
    if (st.ok()) {
        st = build.capture(graph, [&] {
            status w = prepare ? enqueue_prepare(s.v, stream, with_active) : status{};
            if (w.ok()) {
                w = launch_row<pass::start>(s);
            }
            if (w.ok()) {
                w = enqueue_precondition_step(s, true);
            }
            return w;
        });
    }
    cudaGraph_t body = nullptr;
    if (st.ok()) {
        st = build.conditional(graph, s.v.loop, cudaGraphCondTypeWhile, body);
    }
    if (st.ok()) {
        st = build.capture(body, [&] {
            status w = launch_row<pass::product>(s);
            if (w.ok()) {
                w = launch_row<pass::update>(s);
            }
            if (w.ok()) {
                w = launch_row<pass::check>(s);
            }
            if (w.ok()) {
                w = enqueue_precondition_step(s, true);
            }
            return w;
        });
        s.nodes_body = detail::graph_builder::count(body);
    }
    if (st.ok()) {
        st = build.capture(graph, [&] { return launch_row<pass::cap>(s); });
    }
    return st;
}

}  // namespace

solver::solver(std::unique_ptr<state> s) : state_(std::move(s)) {}
solver::~solver() = default;

namespace {

// The depth of a complete binary tree that holds the pairwise tree of any count
// of terms up to n. A node of m = 16k + r terms above a leaf's 128 splits into
// a left of 8k and a right of 8k + r, so its larger child has at most
// m / 2 + 7.5 terms (r = 15 is the worst), and by induction every node at depth
// d has fewer than n / 2^d + 15 terms: at most (n >> d) + 15 of them, a leaf once
// that is at most 128. A depth more than a tree needs costs a few slots, since
// the mean's kernel finds no node under a leaf.
int mean_depth_of(std::size_t n) {
    int d = 0;
    while ((n >> d) + 15 > detail::pairwise_block) {
        ++d;
    }
    return d;
}

std::size_t solver_arena_bytes(const std::vector<std::array<std::size_t, 2>>& sides,
                               const detail::host_plan& plan, bool with_multigrid) {
    bytes_of b;
    const std::size_t n = sides[0][0] * sides[0][1];
    for (const auto& side : sides) {
        const std::size_t cells = side[0] * side[1];
        // centre, e, w, n, s, smoother, r, x, other
        for (int k = 0; k < 9; ++k) {
            b.add(cells);
        }
    }
    const std::size_t m = with_multigrid ? sides.back()[0] * sides.back()[1] : 0;
    for (int k = 0; k < 4; ++k) {
        b.add(m * m);
    }
    b.add(m);
    b.add(m);
    // f, x, r, z, p, q, the inverse diagonal; the cells with an equation; the
    // rows' sums.
    for (int k = 0; k < 7; ++k) {
        b.add(n);
    }
    b.add(n);
    b.add((std::size_t{2} << mean_depth_of(n)) - 1);
    b.add(sides[0][1]);
    b.add(plan.leaf_first.size());
    b.add(plan.leaf_count.size());
    b.add(plan.node_left.size());
    b.add(plan.node_right.size());
    b.add(plan.level_start.size());
    b.add(in::word_count);
    b.add(in::real_count);
    b.add(1);
    return b.total;
}

std::size_t first_block_of(const std::vector<std::array<std::size_t, 2>>& sides,
                           std::size_t block_cells) {
    const std::size_t last = sides.size() - 1;
    for (std::size_t l = 0; l < last; ++l) {
        if (sides[l][0] * sides[l][1] <= block_cells) {
            return l;
        }
    }
    return last;
}

// Copies host words or doubles to a device array on the run's stream.
status upload_words(device_run<2>& run, device_words to, const std::vector<std::int64_t>& from) {
    return run.upload_words(to, from);
}

}  // namespace

std::unique_ptr<solver> solver::create(const layout::layout<2>& fields, bool with_multigrid,
                                       const multigrid::keys& keys, status& out, shape form,
                                       std::size_t extra_bytes) {
    if (with_multigrid) {
        check_keys(keys);
    }
    if (fields.cells(0) > max_row) {
        throw std::invalid_argument("device pressure: a row of cells is longer than " +
                                    std::to_string(max_row));
    }
    auto s = std::make_unique<state>();
    s->fields = std::make_unique<layout::layout<2>>(fields);
    s->with_multigrid = with_multigrid;
    s->keys = keys;
    s->form = form;
    s->sides = sides_of(fields, with_multigrid, keys.coarsest_cells);
    const std::size_t n0 = fields.cells(0);
    const std::size_t n1 = fields.cells(1);
    const std::size_t n = n0 * n1;
    s->plan = detail::plan_of(n0, n0);
    s->run = device_run<2>::create(*s->fields, solver_arena_bytes(s->sides, s->plan, with_multigrid) + extra_bytes,
                                   out);
    if (s->run == nullptr) {
        return nullptr;
    }
    device_run<2>& run = *s->run;
    view& v = s->v;
    v.n0 = n0;
    v.n1 = n1;
    v.n = n;
    v.levels = static_cast<int>(s->sides.size());
    v.sweeps = keys.sweeps;
    v.weight = keys.weight;
    v.allowance = 1.0 + keys.dominance_tolerance;
    v.rcond = keys.rcond;
    for (std::size_t l = 0; l < s->sides.size(); ++l) {
        level_view& lv = v.level[l];
        lv.n0 = s->sides[l][0];
        lv.n1 = s->sides[l][1];
        lv.cells = lv.n0 * lv.n1;
        lv.centre = run.carve(lv.cells).data;
        lv.e = run.carve(lv.cells).data;
        lv.w = run.carve(lv.cells).data;
        lv.n = run.carve(lv.cells).data;
        lv.s = run.carve(lv.cells).data;
        const device_span smoother = run.carve(lv.cells);
        const device_span r = run.carve(lv.cells);
        lv.x = run.carve(lv.cells).data;
        lv.other = run.carve(lv.cells).data;
        lv.smoother = l + 1 < s->sides.size() ? smoother.data : nullptr;
        lv.r = l > 0 ? r.data : nullptr;
    }
    // The coarsest level's dense arrays, with the multigrid alone.
    const std::size_t m = with_multigrid ? v.level[v.levels - 1].cells : 0;
    v.m = m;
    v.matrix = run.carve(m * m).data;
    v.inverse = run.carve(m * m).data;
    v.work = run.carve(m * m).data;
    v.factor = run.carve(m * m).data;
    v.values = run.carve(m).data;
    v.order = run.carve_words(m).data;
    v.f = run.carve(n).data;
    v.x = run.carve(n).data;
    v.r = run.carve(n).data;
    v.z = run.carve(n).data;
    v.p = run.carve(n).data;
    v.q = run.carve(n).data;
    v.inverse_diagonal = run.carve(n).data;
    v.active = run.carve_words(n).data;
    v.mean_depth = mean_depth_of(n);
    v.tree = run.carve((std::size_t{2} << v.mean_depth) - 1).data;
    v.rowsums = run.carve(n1).data;
    const detail::host_plan& p = s->plan;
    const auto words_of = [&](const std::vector<std::int64_t>& host) {
        const device_words d = run.carve_words(host.size());
        if (out.ok() && !host.empty()) {
            out = upload_words(run, d, host);
        }
        return d;
    };
    v.plan.leaf_first = words_of(p.leaf_first).data;
    v.plan.leaf_count = words_of(p.leaf_count).data;
    v.plan.node_left = words_of(p.node_left).data;
    v.plan.node_right = words_of(p.node_right).data;
    v.plan.level_start = words_of(p.level_start).data;
    v.plan.leaves = static_cast<std::int64_t>(p.leaf_first.size());
    v.plan.heights = static_cast<int>(p.level_start.size()) - 1;
    v.plan.root = p.roots.at(0);
    v.plan.slots = v.plan.leaves + static_cast<std::int64_t>(p.node_left.size());
    s->shared_bytes = (n0 + static_cast<std::size_t>(v.plan.slots)) * sizeof(double);
    v.words = run.carve_words(in::word_count).data;
    v.reals = run.carve(in::real_count).data;
    s->counters = run.carve_words(1);
    v.counter = reinterpret_cast<unsigned*>(s->counters.data);
    if (out.ok()) {
        out = detail::status_of(cudaMemsetAsync(s->counters.data, 0, sizeof(std::int64_t),
                                                run.stream()),
                                "cudaMemsetAsync (counter)");
    }
    v.multigrid = with_multigrid;
    v.first_block = static_cast<int>(first_block_of(s->sides, form.block_cells));
    for (auto* buffer : {&s->in_field, &s->out_field}) {
        if (out.ok()) {
            out = buffer->allocate(n);
        }
    }
    if (out.ok()) {
        out = s->in_reals.allocate(2);
    }
    if (out.ok()) {
        out = s->in_words.allocate(1);
    }
    if (out.ok()) {
        out = s->out_words.allocate(in::word_count);
    }
    if (out.ok()) {
        out = s->out_reals.allocate(in::real_count);
    }
    if (out.ok()) {
        out = run.synchronize();
    }
    if (!out.ok()) {
        return nullptr;
    }
    s->slot = run.add_graph();
    return std::unique_ptr<solver>(new solver(std::move(s)));
}

std::size_t solver::levels() const { return state_->sides.size(); }

status solver::load(const multigrid::system<2>& system) {
    state& s = *state_;
    for (int d = 0; d < 2; ++d) {
        require_length(system.fields->cells(d), s.fields->cells(d),
                       "device pressure: the system is on another layout");
    }
    const level_view& l = s.v.level[0];
    const std::size_t n = l.cells;
    status st = s.run->upload({l.centre, n}, system.centre);
    if (st.ok()) {
        st = s.run->upload({l.e, n}, system.high[0]);
    }
    if (st.ok()) {
        st = s.run->upload({l.w, n}, system.low[0]);
    }
    if (st.ok()) {
        st = s.run->upload({l.n, n}, system.high[1]);
    }
    if (st.ok()) {
        st = s.run->upload({l.s, n}, system.low[1]);
    }
    s.built = false;
    return st;
}

status solver::apply_operator(std::span<const double> x, std::span<double> out) {
    state& s = *state_;
    require_length(x.size(), s.v.n, "apply_operator: x");
    require_length(out.size(), s.v.n, "apply_operator: out");
    // p is the product pass's operand; its dot product is not read.
    view v = s.v;
    status st = s.run->upload({v.p, v.n}, x);
    if (st.ok()) {
        reset_kernel<<<1, 1, 0, s.stream()>>>(v);
        st = detail::launched("reset_kernel");
    }
    if (st.ok()) {
        st = launch_row<pass::product>(s);
    }
    if (st.ok()) {
        st = s.run->download({v.q, v.n}, out);
    }
    return st;
}

status solver::build(multigrid::build_status& built) {
    state& s = *state_;
    if (!s.with_multigrid) {
        throw std::invalid_argument("device pressure: the solver was built without multigrid");
    }
    view v = s.v;
    v.project = false;
    reset_kernel<<<1, 1, 0, s.stream()>>>(v);
    status st = detail::launched("reset_kernel");
    if (st.ok()) {
        st = enqueue_prepare(v, s.stream());
    }
    std::vector<std::int64_t> words(in::word_count);
    if (st.ok()) {
        st = s.run->download_words({v.words, in::word_count}, words);
    }
    if (!st.ok()) {
        return st;
    }
    switch (words[in::w_status]) {
        case in::status_not_dominant:
            built = multigrid::build_status::not_dominant;
            break;
        case in::status_not_converged:
            built = multigrid::build_status::not_converged;
            break;
        default:
            built = multigrid::build_status::ok;
            break;
    }
    s.built = built == multigrid::build_status::ok;
    return st;
}

status solver::level(std::size_t l, multigrid::system<2>& out, std::vector<double>& smoother) {
    state& s = *state_;
    if (l >= s.sides.size()) {
        throw std::invalid_argument("device pressure: no such level");
    }
    const level_view& lv = s.v.level[l];
    for (int d = 0; d < 2; ++d) {
        require_length(out.fields->cells(d), s.sides[l][static_cast<std::size_t>(d)],
                       "device pressure: the level's layout");
    }
    const std::size_t n = lv.cells;
    status st = s.run->download({lv.centre, n}, out.centre);
    if (st.ok()) {
        st = s.run->download({lv.e, n}, out.high[0]);
    }
    if (st.ok()) {
        st = s.run->download({lv.w, n}, out.low[0]);
    }
    if (st.ok()) {
        st = s.run->download({lv.n, n}, out.high[1]);
    }
    if (st.ok()) {
        st = s.run->download({lv.s, n}, out.low[1]);
    }
    smoother.assign(lv.smoother == nullptr ? 0 : n, 0.0);
    if (st.ok() && lv.smoother != nullptr) {
        st = s.run->download({lv.smoother, n}, smoother);
    }
    return st;
}

status solver::coarsest(std::vector<double>& matrix, std::vector<double>& inverse) {
    state& s = *state_;
    const std::size_t m = s.v.m;
    matrix.assign(m * m, 0.0);
    inverse.assign(m * m, 0.0);
    status st = s.run->download({s.v.matrix, m * m}, matrix);
    if (st.ok()) {
        st = s.run->download({s.v.inverse, m * m}, inverse);
    }
    return st;
}

status solver::cycle(std::span<const double> r, std::span<double> z) {
    state& s = *state_;
    if (!s.built) {
        throw std::invalid_argument("multigrid: cycle before build");
    }
    require_length(r.size(), s.v.n, "multigrid: r");
    require_length(z.size(), s.v.n, "multigrid: z");
    status st = s.run->upload({s.v.r, s.v.n}, r);
    if (st.ok()) {
        // The cycle's kernels read `done` alone of the solve's words.
        reset_kernel<<<1, 1, 0, s.stream()>>>(s.v);
        st = detail::launched("reset_kernel");
    }
    if (st.ok()) {
        st = enqueue_cycle(s.v, s.stream());
    }
    if (st.ok()) {
        st = s.run->download({s.v.z, s.v.n}, z);
    }
    return st;
}

namespace {

host::solve_status status_from(std::int64_t word) {
    switch (word) {
        case in::status_not_dominant:
            return host::solve_status::not_dominant;
        case in::status_not_converged:
            return host::solve_status::not_converged;
        case in::status_division_by_zero:
            return host::solve_status::division_by_zero;
        default:
            return host::solve_status::ok;
    }
}

}  // namespace

status solver::precondition(const host::solve_keys& k, bool project, std::span<const double> r,
                            std::span<double> z, host::solve_status& prepared) {
    state& s = *state_;
    check_solve_keys(k);
    require_length(r.size(), s.v.n, "pressure: r");
    require_length(z.size(), s.v.n, "pressure: z");
    const bool multigrid = k.method == host::preconditioner::multigrid;
    if (multigrid && !s.with_multigrid) {
        throw std::invalid_argument("pressure: the solver was built without multigrid");
    }
    view v = s.v;
    v.multigrid = multigrid;
    v.project = project && multigrid;
    cudaStream_t stream = s.stream();
    status st = s.run->upload({v.r, v.n}, r);
    if (st.ok()) {
        reset_kernel<<<1, 1, 0, stream>>>(v);
        st = detail::launched("reset_kernel");
    }
    if (st.ok()) {
        st = enqueue_prepare(v, stream);
    }
    std::vector<std::int64_t> words(in::word_count);
    if (st.ok()) {
        st = s.run->download_words({v.words, in::word_count}, words);
    }
    if (!st.ok()) {
        return st;
    }
    prepared = status_from(words[in::w_status]);
    if (prepared != host::solve_status::ok) {
        return st;
    }
    if (multigrid) {
        st = enqueue_cycle(v, stream);
        if (st.ok() && v.project) {
            mean_kernel<<<mean_blocks(v), detail::threads, 0, stream>>>(v, v.z, in::x_mean_z);
            st = detail::launched("mean_kernel");
        }
    }
    if (st.ok()) {
        finish_z_kernel<<<detail::blocks_for(v.n), detail::threads, 0, stream>>>(v);
        st = detail::launched("finish_z_kernel");
    }
    if (st.ok()) {
        st = s.run->download({v.z, v.n}, z);
    }
    s.built = multigrid;
    return st;
}

namespace {

// The planted solve's graph: the right-hand side and the keys in, the solve,
// the solution and the state out.
status record_solve(solver::state& s, bool multigrid, bool project) {
    device_run<2>& run = *s.run;
    const device_span key[] = {device_span{nullptr, multigrid ? 1u : 0u},
                               device_span{nullptr, project ? 1u : 0u},
                               device_span{nullptr, static_cast<std::size_t>(s.v.first_block)}};
    if (detail::current(*run.state().graphs[s.slot], detail::key_of(key))) {
        return {};
    }
    s.v.multigrid = multigrid;
    s.v.project = project;
    cudaGraph_t graph = nullptr;
    status st = detail::status_of(cudaGraphCreate(&graph, 0), "cudaGraphCreate");
    if (!st.ok()) {
        return st;
    }
    detail::graph_owner owner(graph);
    detail::graph_builder build(s.stream());
    cudaStream_t stream = s.stream();
    const view& v = s.v;
    st = build.capture(graph, [&] {
        status w = detail::status_of(cudaMemcpyAsync(v.f, s.in_field.data, v.n * sizeof(double),
                                                     cudaMemcpyHostToDevice, stream),
                                     "cudaMemcpyAsync (f)");
        if (w.ok()) {
            w = detail::status_of(cudaMemcpyAsync(v.reals + in::x_rtol, s.in_reals.data,
                                                  2 * sizeof(double), cudaMemcpyHostToDevice,
                                                  stream),
                                  "cudaMemcpyAsync (keys)");
        }
        if (w.ok()) {
            w = detail::status_of(cudaMemcpyAsync(v.words + in::w_max_iter, s.in_words.data,
                                                  sizeof(std::int64_t), cudaMemcpyHostToDevice,
                                                  stream),
                                  "cudaMemcpyAsync (cap)");
        }
        if (w.ok()) {
            reset_kernel<<<1, 1, 0, stream>>>(v);
            w = detail::launched("reset_kernel");
        }
        return w;
    });
    if (st.ok()) {
        st = build_solve(s, graph, build, true, true);
    }
    if (st.ok()) {
        st = build.capture(graph, [&] {
            status w = detail::status_of(cudaMemcpyAsync(s.out_field.data, s.v.x,
                                                         v.n * sizeof(double),
                                                         cudaMemcpyDeviceToHost, stream),
                                         "cudaMemcpyAsync (x)");
            if (w.ok()) {
                w = detail::status_of(
                    cudaMemcpyAsync(s.out_words.data, v.words, in::word_count * sizeof(std::int64_t),
                                    cudaMemcpyDeviceToHost, stream),
                    "cudaMemcpyAsync (words)");
            }
            if (w.ok()) {
                w = detail::status_of(
                    cudaMemcpyAsync(s.out_reals.data, v.reals, in::real_count * sizeof(double),
                                    cudaMemcpyDeviceToHost, stream),
                    "cudaMemcpyAsync (reals)");
            }
            return w;
        });
    }
    if (!st.ok()) {
        return st;
    }
    s.nodes_outside = detail::graph_builder::count(graph);
    return detail::instantiate(*run.state().graphs[s.slot], owner.release(),
                               detail::key_of(key));
}

host::solve_result result_of(const std::int64_t* words, const double* reals) {
    host::solve_result r;
    r.status = status_from(words[in::w_status]);
    r.iterations = words[in::w_iterations];
    r.products = words[in::w_products];
    r.reached_cap = words[in::w_capped] != 0;
    r.residual_norm = reals[in::x_norm];
    return r;
}

}  // namespace

status solver::solve(std::span<const double> f, const host::solve_keys& k, bool project,
                     std::span<double> x, host::solve_result& result) {
    state& s = *state_;
    check_solve_keys(k);
    require_length(f.size(), s.v.n, "pressure: f");
    require_length(x.size(), s.v.n, "pressure: x");
    const bool multigrid = k.method == host::preconditioner::multigrid;
    if (multigrid && !s.with_multigrid) {
        throw std::invalid_argument("pressure: the solver was built without multigrid");
    }
    status st = record_solve(s, multigrid, project && multigrid);
    if (!st.ok()) {
        return st;
    }
    std::copy(f.begin(), f.end(), s.in_field.data);
    s.in_reals.data[0] = k.rtol;
    s.in_reals.data[1] = k.floor;
    s.in_words.data[0] = k.max_iter;
    st = s.run->replay(s.slot);
    if (st.ok()) {
        st = s.run->synchronize();
    }
    if (!st.ok()) {
        return st;
    }
    std::copy(s.out_field.data, s.out_field.data + s.v.n, x.begin());
    result = result_of(s.out_words.data, s.out_reals.data);
    s.built = multigrid && result.status == host::solve_status::ok;
    return st;
}

status solver::time_cycle(std::span<const double> r, int repeats, cycle_times& out) {
    state& s = *state_;
    if (!s.built) {
        throw std::invalid_argument("multigrid: cycle before build");
    }
    require_length(r.size(), s.v.n, "multigrid: r");
    const view& v = s.v;
    cudaStream_t stream = s.stream();
    status st = s.run->upload({v.r, v.n}, r);
    if (st.ok()) {
        reset_kernel<<<1, 1, 0, stream>>>(v);
        st = detail::launched("reset_kernel");
    }
    const int last = v.levels - 1;
    const int grid_levels = std::min(v.first_block, last);
    std::vector<std::vector<double>> down(static_cast<std::size_t>(grid_levels));
    std::vector<std::vector<double>> up(static_cast<std::size_t>(grid_levels));
    std::vector<double> block;
    const buffers b = buffers_of(v);
    for (int rep = 0; rep < repeats && st.ok(); ++rep) {
        for (int l = 0; l < grid_levels && st.ok(); ++l) {
            double seconds = 0.0;
            st = s.run->device_seconds(
                [&] {
                    // The level's passes down alone: its first sweep, its further
                    // sweeps and its restriction.
                    const level_view& lv = v.level[l];
                    const double* rr = l == 0 ? v.r : lv.r;
                    const unsigned blocks = detail::blocks_for(lv.cells);
                    first_kernel<<<blocks, detail::threads, 0, stream>>>(v, l, rr, lv.x);
                    status w = detail::launched("first_kernel");
                    double* read = lv.x;
                    double* write = lv.other;
                    for (std::int64_t k = 1; k < v.sweeps && w.ok(); ++k) {
                        sweep_kernel<<<blocks, detail::threads, 0, stream>>>(v, l, read, nullptr,
                                                                             rr, write, false);
                        w = detail::launched("sweep_kernel");
                        std::swap(read, write);
                    }
                    if (w.ok()) {
                        restrict_kernel<<<detail::blocks_for(v.level[l + 1].cells),
                                          detail::threads, 0, stream>>>(v, l, read, rr);
                        w = detail::launched("restrict_kernel");
                    }
                    return w;
                },
                seconds);
            down[static_cast<std::size_t>(l)].push_back(seconds);
        }
        double seconds = 0.0;
        if (st.ok()) {
            st = s.run->device_seconds(
                [&] {
                    block_cycle_kernel<<<1, cycle_threads, 0, stream>>>(v);
                    return detail::launched("block_cycle_kernel");
                },
                seconds);
            block.push_back(seconds);
        }
        for (int l = grid_levels - 1; l >= 0 && st.ok(); --l) {
            st = s.run->device_seconds(
                [&] {
                    const level_view& lv = v.level[l];
                    const double* rr = l == 0 ? v.r : lv.r;
                    const unsigned blocks = detail::blocks_for(lv.cells);
                    double* read = b.down[l];
                    double* write = read == lv.x ? lv.other : lv.x;
                    status w;
                    for (std::int64_t k = 0; k < v.sweeps && w.ok(); ++k) {
                        const bool result = l == 0 && k + 1 == v.sweeps;
                        double* o = result ? v.z : write;
                        sweep_kernel<<<blocks, detail::threads, 0, stream>>>(
                            v, l, read, k == 0 ? b.result[l + 1] : nullptr, rr, o, result);
                        w = detail::launched("sweep_kernel");
                        if (!result) {
                            std::swap(read, write);
                        }
                    }
                    return w;
                },
                seconds);
            up[static_cast<std::size_t>(l)].push_back(seconds);
        }
    }
    if (!st.ok()) {
        return st;
    }
    const auto median = [](std::vector<double> xs) {
        if (xs.empty()) {
            return 0.0;
        }
        std::sort(xs.begin(), xs.end());
        const std::size_t h = xs.size() / 2;
        return xs.size() % 2 == 1 ? xs[h] : 0.5 * (xs[h - 1] + xs[h]);
    };
    out = cycle_times{};
    for (int l = 0; l < grid_levels; ++l) {
        out.down.push_back(median(down[static_cast<std::size_t>(l)]));
        out.up.push_back(median(up[static_cast<std::size_t>(l)]));
    }
    out.block = median(block);
    out.first_block_level = static_cast<std::size_t>(v.first_block);
    return st;
}

void solver::set_shape(shape form) {
    state& s = *state_;
    s.form = form;
    s.v.first_block = static_cast<int>(first_block_of(s.sides, form.block_cells));
    s.run->state().graphs[s.slot]->clear();
}

shape solver::current_shape() const { return state_->form; }

// ---------------------------------------------------------------------------
// A planted matrix's pseudo-inverse

status pseudo_inverse(std::span<const double> matrix, std::size_t n, double rcond,
                      std::span<double> out, dense::eigen_status& eigen) {
    require_length(matrix.size(), n * n, "semidefinite: the matrix is not n by n");
    require_length(out.size(), n * n, "semidefinite: the matrix is not n by n");
    bytes_of b;
    for (int k = 0; k < 5; ++k) {
        b.add(n * n);
    }
    b.add(n);
    b.add(n);
    b.add(1);
    status st;
    auto run = device_resources::create(std::max<std::size_t>(1, b.total), st);
    if (run == nullptr) {
        return st;
    }
    const device_span m = run->carve(n * n);
    const device_span o = run->carve(n * n);
    dense_view d;
    d.n = n;
    d.matrix = m.data;
    d.out = o.data;
    d.work = run->carve(n * n).data;
    d.factor = run->carve(n * n).data;
    run->carve(n * n);
    d.values = run->carve(n).data;
    d.order = run->carve_words(n).data;
    const device_words status_word = run->carve_words(1);
    st = run->upload(m, matrix);
    if (st.ok()) {
        planted_inverse_kernel<<<1, dense_threads, 0, run->stream()>>>(d, rcond, status_word.data);
        st = detail::launched("planted_inverse_kernel");
    }
    std::vector<std::int64_t> word(1, 0);
    if (st.ok()) {
        st = run->download_words(status_word, word);
    }
    if (!st.ok()) {
        return st;
    }
    eigen = word[0] == 0 ? dense::eigen_status::ok : dense::eigen_status::not_converged;
    if (eigen == dense::eigen_status::ok) {
        st = run->download(o, out);
    }
    return st;
}

// ---------------------------------------------------------------------------
// The corrector

struct corrector::state {
    const grid::grid<2>* grid = nullptr;
    // The CPU core's corrector: its refusals, its pin, built from the same input.
    std::unique_ptr<host::corrector<2>> cpu;
    std::unique_ptr<solver> solve;
    assembly_view a{};
    bool pin = false;
    // The arguments in and the corrected fields out, pinned.
    pinned<double> in_star0, in_star1, in_diag0, in_diag1, in_p;
    pinned<double> out_u, out_v, out_p, out_prime;
    std::size_t slot = 0;
    status last{};
    std::int64_t nodes_outside = 0;
    std::int64_t nodes_body = 0;
    // The solve alone (the conjugate gradients from their start), for time_parts.
    std::size_t solve_slot = 0;
    // The shape's option: the second graph (the solve on), the dense matrix out
    // and its pseudo-inverse and the status in, and the CPU core's eigensolver.
    shape form{};
    std::size_t second_slot = 0;
    pinned<double> host_matrix, host_inverse;
    pinned<std::int64_t> status_in;
    std::unique_ptr<dense::semidefinite> eigen;
    // Whether a flow solve enqueues on this corrector (`share_stream`): its
    // recorded graph holds the shape, so the shape no longer changes.
    bool shared = false;

    solver::state& s() { return solve->internals(); }
    device_run<2>& run() { return *s().run; }
    cudaStream_t stream() { return run().stream(); }
};

namespace {

std::size_t assembly_bytes(const layout::layout<2>& f) {
    bytes_of b;
    const std::size_t n = f.cell_count();
    // star0, diag0, d0, u_out; star1, diag1, d1, v_out
    for (int k = 0; k < 4; ++k) {
        b.add(f.face_count(0));
        b.add(f.face_count(1));
    }
    // p, p_next, p_prime, solid
    for (int k = 0; k < 4; ++k) {
        b.add(n);
    }
    // the areas and the outlets
    for (int k = 0; k < 3; ++k) {
        b.add(f.cells(1));
        b.add(f.cells(0));
    }
    return b.total;
}

// The equation and its right-hand side: d, the couplings, the cells with an
// equation on a closed domain, the source, less its mean there.
status enqueue_equation(const assembly_view& a, const view& v, bool pin, bool rhs,
                        cudaStream_t stream) {
    reset_kernel<<<1, 1, 0, stream>>>(v);
    status st = detail::launched("reset_kernel");
    const std::size_t faces = a.n1 * (a.n0 + 1) + (a.n1 + 1) * a.n0;
    if (st.ok()) {
        face_d_kernel<<<detail::blocks_for(faces), detail::threads, 0, stream>>>(a);
        st = detail::launched("face_d_kernel");
    }
    if (st.ok()) {
        couple_kernel<<<detail::blocks_for(a.n), detail::threads, 0, stream>>>(a, v.level[0]);
        st = detail::launched("couple_kernel");
    }
    if (st.ok() && pin) {
        active_kernel<<<1, cycle_threads, 0, stream>>>(v);
        st = detail::launched("active_kernel");
    }
    if (st.ok() && rhs) {
        rhs_kernel<<<detail::blocks_for(a.n), detail::threads, 0, stream>>>(a, v);
        st = detail::launched("rhs_kernel");
    }
    if (st.ok() && rhs && pin) {
        mean_kernel<<<mean_blocks(v), detail::threads, 0, stream>>>(v, v.f, in::x_mean_f);
        st = detail::launched("mean_kernel");
        if (st.ok()) {
            shift_f_kernel<<<detail::blocks_for(a.n), detail::threads, 0, stream>>>(v);
            st = detail::launched("shift_f_kernel");
        }
    }
    return st;
}

// The correction by the solved p'.
status enqueue_apply(const assembly_view& a, const view& v, cudaStream_t stream) {
    status st;
    if (a.pin) {
        pin_kernel<<<1, 1, 0, stream>>>(a, v);
        st = detail::launched("pin_kernel");
    }
    const std::size_t all = a.n1 * (a.n0 + 1) + (a.n1 + 1) * a.n0 + a.n;
    if (st.ok()) {
        apply_kernel<<<detail::blocks_for(all), detail::threads, 0, stream>>>(a, v);
        st = detail::launched("apply_kernel");
    }
    return st;
}

status copy_async(void* to, const void* from, std::size_t bytes, cudaMemcpyKind kind,
                  cudaStream_t stream, const char* what) {
    return detail::status_of(cudaMemcpyAsync(to, from, bytes, kind, stream), what);
}

status enqueue_upload(corrector::state& c) {
    const assembly_view& a = c.a;
    cudaStream_t stream = c.stream();
    const std::size_t f0 = a.n1 * (a.n0 + 1) * sizeof(double);
    const std::size_t f1 = (a.n1 + 1) * a.n0 * sizeof(double);
    const auto h2d = cudaMemcpyHostToDevice;
    status st = copy_async(const_cast<double*>(a.star0), c.in_star0.data, f0, h2d, stream,
                           "cudaMemcpyAsync (u*)");
    if (st.ok()) {
        st = copy_async(const_cast<double*>(a.star1), c.in_star1.data, f1, h2d, stream,
                        "cudaMemcpyAsync (v*)");
    }
    if (st.ok()) {
        st = copy_async(const_cast<double*>(a.diag0), c.in_diag0.data, f0, h2d, stream,
                        "cudaMemcpyAsync (a_P of u)");
    }
    if (st.ok()) {
        st = copy_async(const_cast<double*>(a.diag1), c.in_diag1.data, f1, h2d, stream,
                        "cudaMemcpyAsync (a_P of v)");
    }
    if (st.ok()) {
        st = copy_async(const_cast<double*>(a.p), c.in_p.data, a.n * sizeof(double), h2d, stream,
                        "cudaMemcpyAsync (p)");
    }
    return st;
}

status enqueue_download(corrector::state& c) {
    const assembly_view& a = c.a;
    const view& v = c.s().v;
    cudaStream_t stream = c.stream();
    const std::size_t f0 = a.n1 * (a.n0 + 1) * sizeof(double);
    const std::size_t f1 = (a.n1 + 1) * a.n0 * sizeof(double);
    const auto d2h = cudaMemcpyDeviceToHost;
    status st = copy_async(c.out_u.data, a.u_out, f0, d2h, stream, "cudaMemcpyAsync (u)");
    if (st.ok()) {
        st = copy_async(c.out_v.data, a.v_out, f1, d2h, stream, "cudaMemcpyAsync (v)");
    }
    if (st.ok()) {
        st = copy_async(c.out_p.data, a.p_next, a.n * sizeof(double), d2h, stream,
                        "cudaMemcpyAsync (p)");
    }
    if (st.ok()) {
        st = copy_async(c.s().out_words.data, v.words, in::word_count * sizeof(std::int64_t), d2h,
                        stream, "cudaMemcpyAsync (words)");
    }
    if (st.ok()) {
        st = copy_async(c.s().out_reals.data, v.reals, in::real_count * sizeof(double), d2h,
                        stream, "cudaMemcpyAsync (reals)");
    }
    return st;
}

// The option's first graph: the arguments in, the equation, the hierarchy to
// its coarsest dense matrix, and the matrix and the state out.
status record_first(corrector::state& c, const std::vector<std::uintptr_t>& key) {
    device_run<2>& run = c.run();
    solver::state& s = c.s();
    cudaGraph_t graph = nullptr;
    status st = detail::status_of(cudaGraphCreate(&graph, 0), "cudaGraphCreate");
    if (!st.ok()) {
        return st;
    }
    detail::graph_owner owner(graph);
    detail::graph_builder build(c.stream());
    const view& v = s.v;
    st = build.capture(graph, [&] {
        status w = enqueue_upload(c);
        if (w.ok()) {
            w = enqueue_equation(c.a, v, c.pin, true, c.stream());
        }
        if (w.ok()) {
            w = enqueue_prepare(v, c.stream(), false, false);
        }
        if (w.ok() && v.m > 0) {
            w = copy_async(c.host_matrix.data, v.matrix, v.m * v.m * sizeof(double),
                           cudaMemcpyDeviceToHost, c.stream(), "cudaMemcpyAsync (matrix)");
        }
        if (w.ok()) {
            w = copy_async(s.out_words.data, v.words, in::word_count * sizeof(std::int64_t),
                           cudaMemcpyDeviceToHost, c.stream(), "cudaMemcpyAsync (words)");
        }
        return w;
    });
    if (!st.ok()) {
        return st;
    }
    c.nodes_outside = detail::graph_builder::count(graph);
    return detail::instantiate(*run.state().graphs[c.slot], owner.release(), key);
}

// The option's second graph: the pseudo-inverse and the state in, the solve, the
// correction and the fields out.
status record_second(corrector::state& c, const std::vector<std::uintptr_t>& key) {
    device_run<2>& run = c.run();
    solver::state& s = c.s();
    cudaGraph_t graph = nullptr;
    status st = detail::status_of(cudaGraphCreate(&graph, 0), "cudaGraphCreate");
    if (!st.ok()) {
        return st;
    }
    detail::graph_owner owner(graph);
    detail::graph_builder build(c.stream());
    const view& v = s.v;
    st = build.capture(graph, [&] {
        status w;
        if (v.m > 0) {
            w = copy_async(v.inverse, c.host_inverse.data, v.m * v.m * sizeof(double),
                           cudaMemcpyHostToDevice, c.stream(), "cudaMemcpyAsync (inverse)");
        }
        if (w.ok()) {
            w = copy_async(v.words + in::w_status, c.status_in.data, sizeof(std::int64_t),
                           cudaMemcpyHostToDevice, c.stream(), "cudaMemcpyAsync (status)");
        }
        return w;
    });
    if (st.ok()) {
        st = build_solve(s, graph, build, false, false);
    }
    if (st.ok()) {
        st = build.capture(graph, [&] {
            status w = enqueue_apply(c.a, v, c.stream());
            if (w.ok()) {
                w = enqueue_download(c);
            }
            return w;
        });
    }
    if (!st.ok()) {
        return st;
    }
    c.nodes_outside += detail::graph_builder::count(graph);
    c.nodes_body = s.nodes_body;
    return detail::instantiate(*run.state().graphs[c.second_slot], owner.release(), key);
}

// The correction's graph: the arguments in, the equation, the solve, the
// correction and the fields out; under the option, its two graphs.
status record_correction(corrector::state& c) {
    device_run<2>& run = c.run();
    solver::state& s = c.s();
    const device_span key[] = {device_span{nullptr, static_cast<std::size_t>(s.v.first_block)},
                               device_span{nullptr, c.form.coarsest_on_host ? 1u : 0u}};
    // Under the option both graphs must be current. The first alone is what a
    // second recording that failed leaves, and replaying the second then would
    // launch a graph that was never made; both are recorded again instead.
    if (detail::current(*run.state().graphs[c.slot], detail::key_of(key)) &&
        (!c.form.coarsest_on_host ||
         detail::current(*run.state().graphs[c.second_slot], detail::key_of(key)))) {
        return {};
    }
    if (c.form.coarsest_on_host) {
        status st = record_first(c, detail::key_of(key));
        if (st.ok()) {
            st = record_second(c, detail::key_of(key));
        }
        return st;
    }
    cudaGraph_t graph = nullptr;
    status st = detail::status_of(cudaGraphCreate(&graph, 0), "cudaGraphCreate");
    if (!st.ok()) {
        return st;
    }
    detail::graph_owner owner(graph);
    detail::graph_builder build(c.stream());
    st = build.capture(graph, [&] {
        status w = enqueue_upload(c);
        if (w.ok()) {
            w = enqueue_equation(c.a, s.v, c.pin, true, c.stream());
        }
        return w;
    });
    if (st.ok()) {
        st = build_solve(s, graph, build, true, false);
    }
    if (st.ok()) {
        st = build.capture(graph, [&] {
            status w = enqueue_apply(c.a, s.v, c.stream());
            if (w.ok()) {
                w = enqueue_download(c);
            }
            return w;
        });
    }
    if (!st.ok()) {
        return st;
    }
    c.nodes_outside = detail::graph_builder::count(graph);
    c.nodes_body = s.nodes_body;
    return detail::instantiate(*run.state().graphs[c.slot], owner.release(), detail::key_of(key));
}

// The solve alone, from its start to the cap's residual, for the parts' timing.
status record_solve_alone(corrector::state& c) {
    device_run<2>& run = c.run();
    solver::state& s = c.s();
    const device_span key[] = {device_span{nullptr, static_cast<std::size_t>(s.v.first_block)}};
    if (detail::current(*run.state().graphs[c.solve_slot], detail::key_of(key))) {
        return {};
    }
    cudaGraph_t graph = nullptr;
    status st = detail::status_of(cudaGraphCreate(&graph, 0), "cudaGraphCreate");
    if (!st.ok()) {
        return st;
    }
    detail::graph_owner owner(graph);
    detail::graph_builder build(c.stream());
    st = build_solve(s, graph, build, false, false);
    if (!st.ok()) {
        return st;
    }
    return detail::instantiate(*run.state().graphs[c.solve_slot], owner.release(),
                               detail::key_of(key));
}

void require_faces(const corrector::state& c,
                   const std::array<std::span<const double>, 2>& arrays, const char* what) {
    require_length(arrays[0].size(), c.a.n1 * (c.a.n0 + 1), what);
    require_length(arrays[1].size(), (c.a.n1 + 1) * c.a.n0, what);
}

}  // namespace

corrector::corrector(std::unique_ptr<state> s) : state_(std::move(s)) {}
corrector::~corrector() = default;

std::unique_ptr<corrector> corrector::create(const grid::grid<2>& g,
                                             const host::corrector_input<2>& input, status& out,
                                             shape form) {
    auto c = std::make_unique<state>();
    c->grid = &g;
    // The CPU core's checks and its refusals, the pin among what it forms.
    c->cpu = std::make_unique<host::corrector<2>>(g, input);
    const auto& f = g.fields();
    const bool multigrid = input.method == host::preconditioner::multigrid;
    if (form.coarsest_on_host && !multigrid) {
        throw std::invalid_argument("device pressure: the option has no coarsest level without "
                                    "the multigrid");
    }
    c->solve = solver::create(f, multigrid, input.levels, out, form, assembly_bytes(f));
    if (c->solve == nullptr) {
        return nullptr;
    }
    solver::state& s = c->s();
    device_run<2>& run = *s.run;
    const std::size_t n0 = f.cells(0);
    const std::size_t n1 = f.cells(1);
    const std::size_t n = n0 * n1;
    assembly_view& a = c->a;
    a.n0 = n0;
    a.n1 = n1;
    a.n = n;
    a.star0 = run.carve(f.face_count(0)).data;
    a.diag0 = run.carve(f.face_count(0)).data;
    a.d0 = run.carve(f.face_count(0)).data;
    a.u_out = run.carve(f.face_count(0)).data;
    a.star1 = run.carve(f.face_count(1)).data;
    a.diag1 = run.carve(f.face_count(1)).data;
    a.d1 = run.carve(f.face_count(1)).data;
    a.v_out = run.carve(f.face_count(1)).data;
    a.p = run.carve(n).data;
    a.p_next = run.carve(n).data;
    a.p_prime = run.carve(n).data;
    const device_words solid = run.carve_words(n);
    a.solid = solid.data;
    const device_span area0 = run.carve(n1);
    const device_span area1 = run.carve(n0);
    const device_words low0 = run.carve_words(n1);
    const device_words high0 = run.carve_words(n1);
    const device_words low1 = run.carve_words(n0);
    const device_words high1 = run.carve_words(n0);
    a.area0 = area0.data;
    a.area1 = area1.data;
    a.outlet_low0 = low0.data;
    a.outlet_high0 = high0.data;
    a.outlet_low1 = low1.data;
    a.outlet_high1 = high1.data;
    a.rho = input.rho;
    a.alpha = input.alpha;
    c->pin = c->cpu->needs_pin();
    a.pin = c->pin;
    a.pin_cell = c->cpu->pin_cell();
    // The faces' area (the corrector's `area_`, the product of the other
    // directions' widths from 1.0) and the edges' outlets as masks.
    std::vector<double> area(n1);
    for (std::size_t j = 0; j < n1; ++j) {
        area[j] = 1.0 * input.cell_widths[1][j];
    }
    out = run.upload(area0, area);
    area.assign(n0, 0.0);
    for (std::size_t i = 0; i < n0; ++i) {
        area[i] = 1.0 * input.cell_widths[0][i];
    }
    if (out.ok()) {
        out = run.upload(area1, area);
    }
    const auto masks = [](std::span<const bool> flags) {
        std::vector<std::int64_t> m(flags.size());
        for (std::size_t i = 0; i < flags.size(); ++i) {
            m[i] = static_cast<std::int64_t>(lanes::mask_of(flags[i]));
        }
        return m;
    };
    if (out.ok()) {
        out = run.upload_words(low0, masks(input.outlet_low[0]));
    }
    if (out.ok()) {
        out = run.upload_words(high0, masks(input.outlet_high[0]));
    }
    if (out.ok()) {
        out = run.upload_words(low1, masks(input.outlet_low[1]));
    }
    if (out.ok()) {
        out = run.upload_words(high1, masks(input.outlet_high[1]));
    }
    std::vector<std::int64_t> solid_words(n);
    for (std::size_t k = 0; k < n; ++k) {
        solid_words[k] = static_cast<std::int64_t>(g.solid_flags()[k]);
    }
    if (out.ok()) {
        out = run.upload_words(solid, solid_words);
    }
    // The solve's keys, the corrector's for every correction.
    view& v = s.v;
    v.project = c->pin && multigrid;
    if (out.ok()) {
        out = run.upload({v.reals + in::x_rtol, 2}, std::vector<double>{input.rtol, input.floor});
    }
    if (out.ok()) {
        out = run.upload_words({v.words + in::w_max_iter, 1},
                               std::vector<std::int64_t>{input.max_iter});
    }
    for (auto* buffer : {&c->in_star0, &c->in_diag0, &c->out_u}) {
        if (out.ok()) {
            out = buffer->allocate(f.face_count(0));
        }
    }
    for (auto* buffer : {&c->in_star1, &c->in_diag1, &c->out_v}) {
        if (out.ok()) {
            out = buffer->allocate(f.face_count(1));
        }
    }
    for (auto* buffer : {&c->in_p, &c->out_p, &c->out_prime}) {
        if (out.ok()) {
            out = buffer->allocate(n);
        }
    }
    if (out.ok()) {
        out = run.synchronize();
    }
    if (!out.ok()) {
        return nullptr;
    }
    c->form = form;
    if (multigrid) {
        const std::size_t m = s.v.m;
        c->eigen = std::make_unique<dense::semidefinite>(m);
        if (out.ok()) {
            out = c->host_matrix.allocate(m * m);
        }
        if (out.ok()) {
            out = c->host_inverse.allocate(m * m);
        }
    }
    if (out.ok()) {
        out = c->status_in.allocate(1);
    }
    if (!out.ok()) {
        return nullptr;
    }
    c->slot = run.add_graph();
    c->solve_slot = run.add_graph();
    c->second_slot = run.add_graph();
    return std::unique_ptr<corrector>(new corrector(std::move(c)));
}

const grid::grid<2>& corrector::mesh() const { return *state_->grid; }
const status& corrector::last_status() const { return state_->last; }
bool corrector::needs_pin() const { return state_->pin; }
std::size_t corrector::pin_cell() const { return state_->a.pin_cell; }

host::solve_result corrector::correct(const std::array<std::span<const double>, 2>& star,
                                      const std::array<std::span<const double>, 2>& diagonal,
                                      std::span<const double> p,
                                      const std::array<std::span<double>, 2>& velocity,
                                      std::span<double> p_next, std::span<double> p_prime) {
    state& c = *state_;
    const std::size_t n = c.a.n;
    require_faces(c, diagonal, "pressure: a diagonal");
    require_faces(c, star, "pressure: a velocity");
    require_length(p.size(), n, "pressure: p");
    require_length(p_next.size(), n, "pressure: the updated p");
    if (!p_prime.empty()) {
        require_length(p_prime.size(), n, "pressure: p'");
    }
    require_length(velocity[0].size(), c.a.n1 * (c.a.n0 + 1), "pressure: a corrected velocity");
    require_length(velocity[1].size(), (c.a.n1 + 1) * c.a.n0, "pressure: a corrected velocity");
    host::solve_result result;
    c.last = record_correction(c);
    if (!c.last.ok()) {
        result.status = host::solve_status::device_error;
        return result;
    }
    std::copy(star[0].begin(), star[0].end(), c.in_star0.data);
    std::copy(star[1].begin(), star[1].end(), c.in_star1.data);
    std::copy(diagonal[0].begin(), diagonal[0].end(), c.in_diag0.data);
    std::copy(diagonal[1].begin(), diagonal[1].end(), c.in_diag1.data);
    std::copy(p.begin(), p.end(), c.in_p.data);
    c.last = c.run().replay(c.slot);
    if (c.last.ok() && c.form.coarsest_on_host) {
        // The coarsest matrix to the CPU core's eigensolver, unless the build
        // refused the system; the pseudo-inverse and the status back.
        c.last = c.run().synchronize();
        if (c.last.ok()) {
            std::int64_t status_word = c.s().out_words.data[in::w_status];
            if (status_word == in::status_ok && c.eigen != nullptr) {
                const std::size_t m = c.s().v.m;
                if (c.eigen->pseudo_inverse({c.host_matrix.data, m * m}, c.s().keys.rcond,
                                            {c.host_inverse.data, m * m}) !=
                    dense::eigen_status::ok) {
                    status_word = in::status_not_converged;
                }
            }
            c.status_in.data[0] = status_word;
            c.last = c.run().replay(c.second_slot);
        }
    }
    if (c.last.ok() && !p_prime.empty()) {
        c.last = copy_async(c.out_prime.data, c.a.p_prime, n * sizeof(double),
                            cudaMemcpyDeviceToHost, c.stream(), "cudaMemcpyAsync (p')");
    }
    if (c.last.ok()) {
        c.last = c.run().synchronize();
    }
    if (!c.last.ok()) {
        result.status = host::solve_status::device_error;
        return result;
    }
    result = result_of(c.s().out_words.data, c.s().out_reals.data);
    std::copy(c.out_u.data, c.out_u.data + velocity[0].size(), velocity[0].begin());
    std::copy(c.out_v.data, c.out_v.data + velocity[1].size(), velocity[1].begin());
    std::copy(c.out_p.data, c.out_p.data + n, p_next.begin());
    if (!p_prime.empty()) {
        std::copy(c.out_prime.data, c.out_prime.data + n, p_prime.begin());
    }
    return result;
}

status corrector::assemble(const std::array<std::span<const double>, 2>& diagonal) {
    state& c = *state_;
    require_faces(c, diagonal, "pressure: a diagonal");
    status st = c.run().upload({const_cast<double*>(c.a.diag0), diagonal[0].size()}, diagonal[0]);
    if (st.ok()) {
        st = c.run().upload({const_cast<double*>(c.a.diag1), diagonal[1].size()}, diagonal[1]);
    }
    if (st.ok()) {
        st = enqueue_equation(c.a, c.s().v, c.pin, false, c.stream());
    }
    if (st.ok()) {
        st = c.run().synchronize();
    }
    return st;
}

status corrector::equation(multigrid::system<2>& out) {
    std::vector<double> none;
    return state_->solve->level(0, out, none);
}

status corrector::face_d(int c, std::span<double> out) {
    state& s = *state_;
    if (c != 0 && c != 1) {
        throw std::invalid_argument("pressure: a direction is 0 or 1");
    }
    const std::size_t count = c == 0 ? s.a.n1 * (s.a.n0 + 1) : (s.a.n1 + 1) * s.a.n0;
    require_length(out.size(), count, "pressure: d");
    return s.run().download({c == 0 ? s.a.d0 : s.a.d1, count}, out);
}

status corrector::right_hand_side(const std::array<std::span<const double>, 2>& star,
                                  std::span<double> out) {
    state& c = *state_;
    require_faces(c, star, "pressure: a velocity");
    require_length(out.size(), c.a.n, "pressure: the right-hand side");
    const view& v = c.s().v;
    status st = c.run().upload({const_cast<double*>(c.a.star0), star[0].size()}, star[0]);
    if (st.ok()) {
        st = c.run().upload({const_cast<double*>(c.a.star1), star[1].size()}, star[1]);
    }
    cudaStream_t stream = c.stream();
    if (st.ok()) {
        rhs_kernel<<<detail::blocks_for(c.a.n), detail::threads, 0, stream>>>(c.a, v);
        st = detail::launched("rhs_kernel");
    }
    if (st.ok() && c.pin) {
        mean_kernel<<<mean_blocks(v), detail::threads, 0, stream>>>(v, v.f, in::x_mean_f);
        st = detail::launched("mean_kernel");
        if (st.ok()) {
            shift_f_kernel<<<detail::blocks_for(c.a.n), detail::threads, 0, stream>>>(v);
            st = detail::launched("shift_f_kernel");
        }
    }
    if (st.ok()) {
        st = c.run().download({v.f, c.a.n}, out);
    }
    return st;
}

status corrector::apply(const std::array<std::span<const double>, 2>& star,
                        std::span<const double> p, std::span<double> p_prime,
                        const std::array<std::span<double>, 2>& velocity,
                        std::span<double> p_next) {
    state& c = *state_;
    const std::size_t n = c.a.n;
    require_faces(c, star, "pressure: a velocity");
    require_length(p.size(), n, "pressure: p");
    require_length(p_prime.size(), n, "pressure: p'");
    require_length(p_next.size(), n, "pressure: the updated p");
    require_length(velocity[0].size(), c.a.n1 * (c.a.n0 + 1), "pressure: a corrected velocity");
    require_length(velocity[1].size(), (c.a.n1 + 1) * c.a.n0, "pressure: a corrected velocity");
    const view& v = c.s().v;
    device_run<2>& run = c.run();
    status st = run.upload({const_cast<double*>(c.a.star0), star[0].size()}, star[0]);
    if (st.ok()) {
        st = run.upload({const_cast<double*>(c.a.star1), star[1].size()}, star[1]);
    }
    if (st.ok()) {
        st = run.upload({const_cast<double*>(c.a.p), n}, p);
    }
    if (st.ok()) {
        st = run.upload({v.x, n}, p_prime);
    }
    if (st.ok()) {
        // The status the correction reads, ok; the rest of the solve's state is
        // not read.
        reset_kernel<<<1, 1, 0, c.stream()>>>(v);
        st = detail::launched("reset_kernel");
    }
    if (st.ok()) {
        st = enqueue_apply(c.a, v, c.stream());
    }
    if (st.ok()) {
        st = run.download({c.a.u_out, velocity[0].size()}, velocity[0]);
    }
    if (st.ok()) {
        st = run.download({c.a.v_out, velocity[1].size()}, velocity[1]);
    }
    if (st.ok()) {
        st = run.download({c.a.p_next, n}, p_next);
    }
    if (st.ok()) {
        st = run.download({c.a.p_prime, n}, p_prime);
    }
    return st;
}

status corrector::time_parts(correction_times& out) {
    state& c = *state_;
    device_run<2>& run = c.run();
    solver::state& s = c.s();
    cudaStream_t stream = c.stream();
    status st = record_solve_alone(c);
    const auto timed = [&](double& seconds, const std::function<status()>& work) {
        if (st.ok()) {
            st = run.device_seconds(work, seconds);
        }
    };
    timed(out.upload, [&] { return enqueue_upload(c); });
    timed(out.equation, [&] { return enqueue_equation(c.a, s.v, c.pin, true, stream); });
    timed(out.build, [&] { return enqueue_prepare(s.v, stream, false); });
    timed(out.pseudo_inverse, [&] {
        if (!s.v.multigrid) {
            return status{};
        }
        eigen_kernel<<<1, dense_threads, 0, stream>>>(s.v, dense_of(s.v));
        return detail::launched("eigen_kernel");
    });
    timed(out.solve, [&] { return run.replay(c.solve_slot); });
    timed(out.apply, [&] { return enqueue_apply(c.a, s.v, stream); });
    timed(out.download, [&] { return enqueue_download(c); });
    return st;
}

status corrector::time_graph(double& seconds) {
    state& c = *state_;
    status st = record_correction(c);
    if (st.ok()) {
        st = c.run().device_seconds([&] { return c.run().replay(c.slot); }, seconds);
    }
    return st;
}

void corrector::set_shape(shape form) {
    state& c = *state_;
    if (c.shared && (form.coarsest_on_host != c.form.coarsest_on_host ||
                     form.block_cells != c.form.block_cells)) {
        throw std::invalid_argument("device pressure: the shape is fixed once a flow solve is "
                                    "built on the corrector");
    }
    if (form.coarsest_on_host && c.eigen == nullptr) {
        throw std::invalid_argument("device pressure: the option has no coarsest level without "
                                    "the multigrid");
    }
    c.form = form;
    c.solve->set_shape(form);
    c.run().state().graphs[c.slot]->clear();
    c.run().state().graphs[c.solve_slot]->clear();
    c.run().state().graphs[c.second_slot]->clear();
}

shape corrector::current_shape() const { return state_->form; }
std::int64_t corrector::nodes_outside() const { return state_->nodes_outside; }
std::int64_t corrector::nodes_per_iteration() const { return state_->nodes_body; }
std::int64_t corrector::recordings() const {
    return state_->solve->internals().run->recordings(state_->slot);
}

corrector::resident_arrays corrector::resident() const {
    const state& c = *state_;
    const assembly_view& a = c.a;
    const std::size_t f0 = a.n1 * (a.n0 + 1);
    const std::size_t f1 = (a.n1 + 1) * a.n0;
    resident_arrays r;
    r.star[0] = {const_cast<double*>(a.star0), f0};
    r.star[1] = {const_cast<double*>(a.star1), f1};
    r.diagonal[0] = {const_cast<double*>(a.diag0), f0};
    r.diagonal[1] = {const_cast<double*>(a.diag1), f1};
    r.p = {const_cast<double*>(a.p), a.n};
    r.velocity[0] = {a.u_out, f0};
    r.velocity[1] = {a.v_out, f1};
    r.p_next = {a.p_next, a.n};
    r.words = state_->solve->internals().v.words;
    r.area[0] = a.area0;
    r.area[1] = a.area1;
    return r;
}

corrector::result_index corrector::result_words() {
    return {in::w_status, in::w_iterations, in::w_products, in::w_capped};
}

status corrector::share_stream(const device_resources& owner) {
    state_->shared = true;
    return state_->run().share_stream(owner);
}

status corrector::add_resident(CUgraph_st* root, CUgraph_st* graph, int part) {
    state& c = *state_;
    if (part < 0 || part > 2 || (part != 0 && !c.form.coarsest_on_host)) {
        throw std::invalid_argument("device pressure: a resident part is 0, or 1 or 2 under the "
                                    "option");
    }
    solver::state& s = c.s();
    const view& v = s.v;
    detail::graph_builder build(c.stream());
    status st;
    if (part == 0 || part == 1) {
        st = build.capture(graph, [&] {
            status w = enqueue_equation(c.a, v, c.pin, true, c.stream());
            if (w.ok() && part == 1) {
                w = enqueue_prepare(v, c.stream(), false, false);
                if (w.ok() && v.m > 0) {
                    w = copy_async(c.host_matrix.data, v.matrix, v.m * v.m * sizeof(double),
                                   cudaMemcpyDeviceToHost, c.stream(), "cudaMemcpyAsync (matrix)");
                }
                if (w.ok()) {
                    w = copy_async(s.out_words.data, v.words,
                                   in::word_count * sizeof(std::int64_t), cudaMemcpyDeviceToHost,
                                   c.stream(), "cudaMemcpyAsync (words)");
                }
            }
            return w;
        });
        if (st.ok() && part == 0) {
            st = build_solve(s, graph, build, true, false, root);
        }
    } else {
        st = build.capture(graph, [&] {
            status w;
            if (v.m > 0) {
                w = copy_async(v.inverse, c.host_inverse.data, v.m * v.m * sizeof(double),
                               cudaMemcpyHostToDevice, c.stream(), "cudaMemcpyAsync (inverse)");
            }
            if (w.ok()) {
                w = copy_async(v.words + in::w_status, c.status_in.data, sizeof(std::int64_t),
                               cudaMemcpyHostToDevice, c.stream(), "cudaMemcpyAsync (status)");
            }
            return w;
        });
        if (st.ok()) {
            st = build_solve(s, graph, build, false, false, root);
        }
    }
    if (st.ok() && part != 1) {
        st = build.capture(graph, [&] { return enqueue_apply(c.a, v, c.stream()); });
    }
    return st;
}

status corrector::host_pseudo_inverse(bool go) {
    state& c = *state_;
    if (!c.form.coarsest_on_host) {
        throw std::invalid_argument("device pressure: the host's pseudo-inverse is the option's");
    }
    std::int64_t status_word = c.s().out_words.data[in::w_status];
    if (go && status_word == in::status_ok && c.eigen != nullptr) {
        const std::size_t m = c.s().v.m;
        if (c.eigen->pseudo_inverse({c.host_matrix.data, m * m}, c.s().keys.rcond,
                                    {c.host_inverse.data, m * m}) != dense::eigen_status::ok) {
            status_word = in::status_not_converged;
        }
    }
    c.status_in.data[0] = status_word;
    return {};
}

const host::corrector<2>& corrector::cpu() const { return *state_->cpu; }

void corrector::forget_second_recording() {
    state_->run().state().graphs[state_->second_slot]->clear();
}

}  // namespace cfdcore::cuda::pressure
