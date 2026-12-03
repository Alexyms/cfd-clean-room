// The pressure correction's device side (pressure.hpp): what its kernels read,
// and the per-element expressions, each the CPU core's on the same operands
// (multigrid.cpp, pressure.cpp, dense.cpp), transcribed for two directions
// (ADR-018 G, option 2) and tested bit for bit against them.

#pragma once

#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "cfdcore/lanes.hpp"
#include "pairwise.cuh"

namespace cfdcore::cuda::pressure::internal {

// The levels a hierarchy may hold: coarsening halves each side, so sixteen
// levels reach a side of 2^15 cells, beyond any grid of the project.
constexpr int max_levels = 16;

// One level on the device: its sides, its system (the diagonal and the
// couplings toward east, west, north and south, multigrid::system's high[0],
// low[0], high[1], low[1]), its smoother (null on the coarsest), its residual
// (null on the finest, whose residual is the caller's) and its two iterates.
struct level_view {
    std::size_t n0 = 0;
    std::size_t n1 = 0;
    std::size_t cells = 0;
    double* centre = nullptr;
    double* e = nullptr;
    double* w = nullptr;
    double* n = nullptr;
    double* s = nullptr;
    double* smoother = nullptr;
    double* r = nullptr;
    double* x = nullptr;
    double* other = nullptr;
};

// The plan of one row's pairwise sum (pairwise_plan.hpp's host_plan for n0
// terms in one block), on the device.
struct row_plan {
    const std::int64_t* leaf_first = nullptr;
    const std::int64_t* leaf_count = nullptr;
    std::int64_t leaves = 0;
    const std::int64_t* node_left = nullptr;
    const std::int64_t* node_right = nullptr;
    const std::int64_t* level_start = nullptr;
    int heights = 0;
    std::int64_t root = 0;
    std::int64_t slots = 0;
};

// The solve's words and reals, by index.
enum word : int {
    w_status,      // the solve_status as its number
    w_done,        // the solve has ended
    w_iterations,  // iterations performed
    w_checks,      // true residuals formed by a stop
    w_check,       // this iteration's recursion met the stop: confirm it
    w_restart,     // the next direction is z itself (the start, or a missed stop)
    w_copy,        // this direction is z itself: the restart, read by the dot's pass
    w_capped,      // the cap ended the solve
    w_products,    // the products with the operator, as the result counts them
    w_below,       // the finest system is not weakly dominant
    w_count,       // the cells with an equation, on a projected solve
    w_rank,        // the coarsest matrix's factor's rows
    w_max_iter,    // the cap
    word_count
};
enum real : int {
    x_rtol,
    x_floor,
    x_stop,
    x_rz,
    x_alpha,
    x_beta,
    x_norm,    // the residual's norm at exit
    x_mean_f,  // the right-hand side's mean, on a closed domain
    x_mean_z,  // the preconditioned vector's mean, on a projected solve
    x_shift,   // p' at the pin
    x_pinned,  // the pin's own update
    real_count
};
// The solve's statuses, by host::solve_status's order.
constexpr std::int64_t status_ok = 0;
constexpr std::int64_t status_not_dominant = 1;
constexpr std::int64_t status_not_converged = 2;
constexpr std::int64_t status_division_by_zero = 3;

// What every kernel of the solve reads: the hierarchy, the coarsest level's
// dense arrays, the conjugate gradients' vectors and the solve's state. Plain
// data, passed by value.
struct view {
    std::size_t n0 = 0;
    std::size_t n1 = 0;
    std::size_t n = 0;
    int levels = 0;
    int first_block = 0;
    std::int64_t sweeps = 0;
    double weight = 0.0;
    double allowance = 0.0;
    double rcond = 0.0;
    level_view level[max_levels];
    // The coarsest level's cells and its dense arrays (n by n each, but values
    // and order).
    std::size_t m = 0;
    double* matrix = nullptr;
    double* inverse = nullptr;
    double* work = nullptr;
    double* factor = nullptr;
    double* values = nullptr;
    std::int64_t* order = nullptr;
    // The conjugate gradients' vectors on the finest level, the Jacobi
    // preconditioner's inverse diagonal and the rows' sums of a dot product.
    double* f = nullptr;
    double* x = nullptr;
    double* r = nullptr;
    double* z = nullptr;
    double* p = nullptr;
    double* q = nullptr;
    double* inverse_diagonal = nullptr;
    double* rowsums = nullptr;
    // The cells with an equation in ascending order, on a projected solve, and
    // the slots of their mean's pairwise tree, a complete binary tree
    // `mean_depth` deep.
    std::int64_t* active = nullptr;
    double* tree = nullptr;
    int mean_depth = 0;
    row_plan plan;
    std::int64_t* words = nullptr;
    double* reals = nullptr;
    unsigned* counter = nullptr;
    bool multigrid = false;
    bool project = false;
    cudaGraphConditionalHandle loop = 0;
};

// ---------------------------------------------------------------------------
// The stencil (multigrid.cpp's product_at and its walkers)

// The plain iterate.
struct plain_x {
    const double* x;
    __device__ __forceinline__ double operator()(std::size_t c) const { return x[c]; }
};

// The iterate with the coarse level's correction added (`add_prolonged`'s
// x + z of the cell's group), formed where it is read: the bits the CPU core
// stores before its sweep reads them.
struct prolonged_x {
    const double* x;
    const double* z;
    std::size_t n0;
    std::size_t coarse_n0;
    __device__ __forceinline__ double operator()(std::size_t c) const {
        const std::size_t i = c % n0;
        const std::size_t j = c / n0;
        return x[c] + z[i / 2 + (j / 2) * coarse_n0];
    }
};

// (A x) at cell (i, j): the diagonal's term, less east, west, north and south
// in turn, a missing neighbour read as zero (`product_at`).
template <typename X>
__device__ __forceinline__ double product_at(const level_view& l, const X& x, std::size_t i,
                                             std::size_t j) {
    const std::size_t c = i + j * l.n0;
    const double xe = i + 1 < l.n0 ? x(c + 1) : 0.0;
    const double xw = i > 0 ? x(c - 1) : 0.0;
    const double xn = j + 1 < l.n1 ? x(c + l.n0) : 0.0;
    const double xs = j > 0 ? x(c - l.n0) : 0.0;
    double y = l.centre[c] * x(c);
    y = y - l.e[c] * xe;
    y = y - l.w[c] * xw;
    y = y - l.n[c] * xn;
    y = y - l.s[c] * xs;
    return y;
}

// One weighted Jacobi sweep's value (`smooth_cells`), masked to zero where the
// diagonal is not positive when `masked` (the finest level's last sweep).
template <typename X>
__device__ __forceinline__ double sweep_at(const level_view& l, const X& x, const double* r,
                                           std::size_t i, std::size_t j, bool masked) {
    const std::size_t c = i + j * l.n0;
    const double next = x(c) + l.smoother[c] * (r[c] - product_at(l, x, i, j));
    return masked ? lanes::keep(lanes::mask_of(l.centre[c] > 0.0), next) : next;
}

// The restricted residual of coarse cell (I, J) (`restrict_cells`): r - A x at
// the group's cells, its low cells along direction 0 row by row, then its high
// ones.
__device__ __forceinline__ double restrict_at(const level_view& fine, const double* x,
                                              const double* r, std::size_t I, std::size_t J) {
    const plain_x at{x};
    const std::size_t i0 = 2 * I;
    const std::size_t j0 = 2 * J;
    const bool row1 = j0 + 1 < fine.n1;
    const bool both = i0 + 1 < fine.n0;
    const auto residual = [&](std::size_t i, std::size_t j) {
        return r[i + j * fine.n0] - product_at(fine, at, i, j);
    };
    double sum = residual(i0, j0);
    if (row1) {
        sum = sum + residual(i0, j0 + 1);
    }
    if (both) {
        sum = sum + residual(i0 + 1, j0);
        if (row1) {
            sum = sum + residual(i0 + 1, j0 + 1);
        }
    }
    return sum;
}

// The Galerkin operator at coarse cell (I, J) (`coarsen_row`): each coupling the
// sum of the fine ones across its face, the diagonal the group's less twice the
// couplings inside it, a cell the group does not have read as zero; and the
// coarse level's smoother where it has one (`smoother_cells`).
__device__ __forceinline__ void coarsen_at(const level_view& fine, const level_view& coarse,
                                           std::size_t I, std::size_t J, double weight) {
    const std::size_t i0 = 2 * I;
    const std::size_t j0 = 2 * J;
    // A value of the group's row c (0 low, 1 high along direction 1) and side
    // along direction 0, zero where the group has no such cell.
    const auto at = [&](const double* field, std::size_t c, std::size_t side) {
        const std::size_t i = i0 + side;
        const std::size_t j = j0 + c;
        return (j < fine.n1 && i < fine.n0) ? field[i + j * fine.n0] : 0.0;
    };
    const std::size_t k = I + J * coarse.n0;
    coarse.e[k] = at(fine.e, 0, 1) + at(fine.e, 1, 1);
    coarse.w[k] = at(fine.w, 0, 0) + at(fine.w, 1, 0);
    coarse.n[k] = at(fine.n, 1, 0) + at(fine.n, 1, 1);
    coarse.s[k] = at(fine.s, 0, 0) + at(fine.s, 0, 1);
    double inside = at(fine.e, 0, 0) + at(fine.e, 1, 0);
    inside = inside + (at(fine.n, 0, 0) + at(fine.n, 0, 1));
    const double centre = ((at(fine.centre, 0, 0) + at(fine.centre, 0, 1)) +
                           (at(fine.centre, 1, 0) + at(fine.centre, 1, 1))) -
                          2.0 * inside;
    coarse.centre[k] = centre;
    if (coarse.smoother != nullptr) {
        coarse.smoother[k] =
            weight * lanes::keep(lanes::mask_of(centre > 0.0), 1.0 / centre);
    }
}

// ---------------------------------------------------------------------------
// Sums

// reduce.cpp's `pairwise` of term(first) .. term(first + n - 1) in one thread,
// its recursion unwound onto a stack of frames.
template <typename Term>
__device__ inline double pairwise_of(const Term& term, std::int64_t first, std::int64_t n) {
    constexpr std::int64_t leaf = static_cast<std::int64_t>(detail::pairwise_block);
    constexpr std::int64_t unroll = static_cast<std::int64_t>(detail::pairwise_unroll);
    struct frame {
        std::int64_t first;
        std::int64_t n;
        std::int64_t half;
        double left;
        int stage;
    };
    frame stack[64];
    int top = 0;
    stack[0] = {first, n, 0, 0.0, 0};
    double value = 0.0;
    bool have = false;
    while (true) {
        frame& f = stack[top];
        if (have) {
            if (f.stage == 1) {
                f.left = value;
                f.stage = 2;
                have = false;
                stack[++top] = {f.first + f.half, f.n - f.half, 0, 0.0, 0};
                continue;
            }
            value = f.left + value;
            if (top == 0) {
                return value;
            }
            --top;
            continue;
        }
        if (f.n <= leaf) {
            value = detail::pairwise_leaf(term, f.first, f.n);
            if (top == 0) {
                return value;
            }
            have = true;
            --top;
            continue;
        }
        std::int64_t half = f.n / 2;
        half -= half % unroll;
        f.half = half;
        f.stage = 1;
        stack[++top] = {f.first, half, 0, 0.0, 0};
    }
}

// One row's pairwise sum by the threads of one block (`reduce::block_dot`'s
// order): `terms` the row's n0 terms in shared memory, written and visible to
// the block; `values` the plan's scratch, `plan.slots` doubles of shared
// memory. Every thread calls it and receives the sum; the block is synchronised
// on return.
__device__ inline double row_sum(const row_plan& plan, const double* terms, double* values) {
    const auto term = [terms](std::int64_t i) { return terms[i]; };
    for (std::int64_t leaf = threadIdx.x; leaf < plan.leaves; leaf += blockDim.x) {
        values[leaf] = detail::pairwise_leaf(term, plan.leaf_first[leaf], plan.leaf_count[leaf]);
    }
    __syncthreads();
    for (int h = 0; h < plan.heights; ++h) {
        for (std::int64_t k = plan.level_start[h] + threadIdx.x; k < plan.level_start[h + 1];
             k += blockDim.x) {
            values[plan.leaves + k] = values[plan.node_left[k]] + values[plan.node_right[k]];
        }
        __syncthreads();
    }
    const double sum = values[plan.root];
    __syncthreads();
    return sum;
}

// ---------------------------------------------------------------------------
// The dense eigenproblem (dense.cpp)

// dense.cpp's `dot` in one thread: eight running sums, term i into sum i % 8 in
// the order of i, combined as it combines them.
__device__ __forceinline__ double dense_dot(const double* a, const double* b, std::size_t n) {
    double sums[lanes::width] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    for (std::size_t i = 0; i < n; ++i) {
        sums[i % lanes::width] = sums[i % lanes::width] + a[i] * b[i];
    }
    return ((sums[0] + sums[1]) + (sums[2] + sums[3])) + ((sums[4] + sums[5]) + (sums[6] + sums[7]));
}

// The same by the lanes of one warp: lane k (k below 8) forms running sum k,
// and every lane receives the combination. Every lane of the warp calls it.
__device__ __forceinline__ double dense_dot_warp(const double* a, const double* b,
                                                 std::size_t n) {
    const unsigned lane = threadIdx.x % 32;
    double sum = 0.0;
    if (lane < lanes::width) {
        for (std::size_t i = lane; i < n; i += lanes::width) {
            sum = sum + a[i] * b[i];
        }
    }
    double s[lanes::width];
    for (int k = 0; k < static_cast<int>(lanes::width); ++k) {
        s[k] = __shfl_sync(0xffffffffu, sum, k);
    }
    return ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
}

}  // namespace cfdcore::cuda::pressure::internal
