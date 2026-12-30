// The pressure solve: -div(grad x) = b over the fluid cells, no flow through a
// wall, by geometric multigrid alone or preconditioning conjugate gradients.
//
// Solid cells are part of the problem on every level. A level holds, for the low
// face of every cell in each direction, the open share of the face over the
// square of the cell size in that direction: 0 or 1 share on the finest level
// (held as one bit a face), the mean of the shares below on the others. A coarse
// cell is two or three fine cells a side.

#pragma once

#include "device125.cuh"

#include <array>
#include <cmath>
#include <cstdint>
#include <memory>

namespace probe {

// Bits of a cell's `open` byte: bit 2d for its low face in direction d, bit
// 2d + 1 for its high face; set where air can pass (both cells are fluid).
PROBE_SHARED inline bool is_open(unsigned open, int d, int high) {
    return (open >> (2 * d + high)) & 1u;
}

// One level, as a kernel reads it.
template <class T>
struct level_view {
    int n[3];
    int stride[3];
    T per_h2;                  // finest level only: 1 / h^2
    const std::uint8_t* open;  // finest level only, else null
    const T* face[3];          // coarser levels: the low faces' coefficients, 1/m^2
    const std::uint8_t* fluid;  // coarser levels only

    // Whether a cell holds air. On the finest level a fluid cell has an open face.
    PROBE_SHARED bool has_air(int c) const { return open != nullptr ? open[c] != 0 : fluid[c] != 0; }

    PROBE_SHARED void position(int c, int at[3]) const {
        at[0] = c % n[0];
        const int row = c / n[0];
        at[1] = row % n[1];
        at[2] = row / n[1];
    }

    // The operator at a cell: its diagonal, and the sum of its open neighbours'
    // values by their coefficients. (A x)_c = diagonal * x_c - neighbours.
    PROBE_SHARED void gather(const T* x, int c, T& diagonal, T& neighbours) const {
        T sum = 0;
        if (open != nullptr) {
            const unsigned bits = open[c];
            int count = 0;
            for (int d = 0; d < 3; ++d) {
                if (is_open(bits, d, 0)) {
                    sum += x[c - stride[d]];
                    ++count;
                }
                if (is_open(bits, d, 1)) {
                    sum += x[c + stride[d]];
                    ++count;
                }
            }
            diagonal = T(count) * per_h2;
            neighbours = sum * per_h2;
            return;
        }
        int at[3];
        position(c, at);
        T total = 0;
        for (int d = 0; d < 3; ++d) {
            const T low = face[d][c];
            if (low > 0) sum += low * x[c - stride[d]];
            const T high = at[d] + 1 < n[d] ? face[d][c + stride[d]] : T(0);
            if (high > 0) sum += high * x[c + stride[d]];
            total += low + high;
        }
        diagonal = total;
        neighbours = sum;
    }
};

template <class T>
struct level {
    level_view<T> view;
    int cells;
    int ratio[3];  // fine cells per cell of the next level, each direction
    array<std::uint8_t> open, fluid;
    array<T> face[3];
    array<T> x, b;
};

struct solve_result {
    int cycles;       // multigrid cycles
    double residual;  // the residual's 2-norm over b's
};

template <class T>
struct pressure_solver {
    std::vector<std::unique_ptr<level<T>>> levels;
    array<T> inverse;  // the coarsest level's, dense, row-major
    array<T> r, z, p, ap;
    bool conjugate = true;
    int sweeps = 2;  // red-black sweeps before and after each coarse visit
    int cycle_limit = 200;

    static constexpr int dense_cells = 1500;

    // n: cells per direction; h: the cell size, m; open: the finest level's bytes.
    void build(std::array<int, 3> n, double h, const std::vector<std::uint8_t>& open,
               const std::vector<std::uint8_t>& fluid) {
        const int cells = n[0] * n[1] * n[2];
        for (array<T>* field : {&r, &z, &p, &ap}) field->allocate(cells);

        // The open share of each low face, by level, in host memory.
        std::array<std::vector<float>, 3> share;
        for (int d = 0; d < 3; ++d) {
            share[d].resize(cells);
            for (int c = 0; c < cells; ++c) share[d][c] = is_open(open[c], d, 0) ? 1.0f : 0.0f;
        }
        std::vector<std::uint8_t> is_fluid = fluid;
        std::array<double, 3> size = {h, h, h};

        while (true) {
            auto next = std::make_unique<level<T>>();
            level<T>& l = *next;
            l.cells = n[0] * n[1] * n[2];
            l.view = {};
            for (int d = 0; d < 3; ++d) l.view.n[d] = n[d];
            l.view.stride[0] = 1;
            l.view.stride[1] = n[0];
            l.view.stride[2] = n[0] * n[1];
            l.fluid.allocate(l.cells);
            l.fluid.upload(is_fluid);
            l.view.fluid = l.fluid.data;
            if (levels.empty()) {
                l.open.allocate(l.cells);
                l.open.upload(open);
                l.view.open = l.open.data;
                l.view.per_h2 = T(1.0 / (h * h));
            } else {
                l.x.allocate(l.cells);
                l.b.allocate(l.cells);
                for (int d = 0; d < 3; ++d) {
                    std::vector<T> coefficient(l.cells);
                    for (int c = 0; c < l.cells; ++c) {
                        coefficient[c] = T(share[d][c] / (size[d] * size[d]));
                    }
                    l.face[d].allocate(l.cells);
                    l.face[d].upload(coefficient);
                    l.view.face[d] = l.face[d].data;
                }
            }
            levels.push_back(std::move(next));
            if (l.cells <= dense_cells) {
                invert(n, size, share, is_fluid);
                return;
            }
            coarsen(l.ratio, n, size, share, is_fluid);
        }
    }

    // Halves the cells of a direction where their number is even, takes three as
    // one where it is a multiple of three, else keeps them.
    static void coarsen(int ratio[3], std::array<int, 3>& n, std::array<double, 3>& size,
                        std::array<std::vector<float>, 3>& share,
                        std::vector<std::uint8_t>& fluid) {
        std::array<int, 3> m{};
        for (int d = 0; d < 3; ++d) {
            ratio[d] = n[d] % 2 == 0 ? 2 : n[d] % 3 == 0 ? 3 : 1;
            m[d] = n[d] / ratio[d];
        }
        const int cells = m[0] * m[1] * m[2];
        std::array<std::vector<float>, 3> coarse_share;
        std::vector<std::uint8_t> coarse_fluid(cells, 0);
        for (auto& s : coarse_share) s.assign(cells, 0.0f);
        for (int k = 0, c = 0; k < n[2]; ++k) {
            for (int j = 0; j < n[1]; ++j) {
                for (int i = 0; i < n[0]; ++i, ++c) {
                    const int at[3] = {i, j, k};
                    const int parent =
                        i / ratio[0] + m[0] * (j / ratio[1] + m[1] * (k / ratio[2]));
                    coarse_fluid[parent] |= fluid[c];
                    for (int d = 0; d < 3; ++d) {
                        if (at[d] % ratio[d] != 0) continue;
                        const int faces = ratio[(d + 1) % 3] * ratio[(d + 2) % 3];
                        coarse_share[d][parent] += share[d][c] / float(faces);
                    }
                }
            }
        }
        for (int d = 0; d < 3; ++d) size[d] *= ratio[d];
        n = m;
        share = std::move(coarse_share);
        fluid = std::move(coarse_fluid);
    }

    // The coarsest level's inverse, by Gauss-Jordan in double precision. The
    // matrix is singular (a constant is in its null space), so a multiple of the
    // all-ones matrix over the fluid cells is added; for a right side that sums
    // to zero the answer is unchanged.
    void invert(const std::array<int, 3>& n, const std::array<double, 3>& size,
                const std::array<std::vector<float>, 3>& share,
                const std::vector<std::uint8_t>& fluid) {
        const int m = n[0] * n[1] * n[2];
        const int stride[3] = {1, n[0], n[0] * n[1]};
        std::vector<double> a(std::size_t(m) * m, 0.0);
        auto at = [&](int row, int column) -> double& { return a[std::size_t(row) * m + column]; };
        double largest = 0.0;
        for (int c = 0; c < m; ++c) {
            for (int d = 0; d < 3; ++d) {
                const double g = share[d][c] / (size[d] * size[d]);
                if (g == 0.0) continue;
                const int low = c - stride[d];
                at(c, c) += g;
                at(low, low) += g;
                at(c, low) -= g;
                at(low, c) -= g;
            }
        }
        for (int c = 0; c < m; ++c) largest = std::max(largest, at(c, c));
        for (int row = 0; row < m; ++row) {
            if (!fluid[row]) {
                at(row, row) = 1.0;
                continue;
            }
            for (int column = 0; column < m; ++column) {
                if (fluid[column]) at(row, column) += largest / m;
            }
        }
        for (int pivot = 0; pivot < m; ++pivot) {
            const double scale = 1.0 / at(pivot, pivot);
            at(pivot, pivot) = 1.0;
            double* pivot_row = &at(pivot, 0);
            for (int column = 0; column < m; ++column) pivot_row[column] *= scale;
            for (int row = 0; row < m; ++row) {
                if (row == pivot) continue;
                double* this_row = &at(row, 0);
                const double factor = this_row[pivot];
                if (factor == 0.0) continue;
                this_row[pivot] = 0.0;
                for (int column = 0; column < m; ++column) {
                    this_row[column] -= factor * pivot_row[column];
                }
            }
        }
        inverse.allocate(m * m);
        inverse.upload(std::vector<T>(a.begin(), a.end()));
    }

    // One cell of a sweep: x_c so that its own equation holds.
    PROBE_SHARED static void relax(const level_view<T>& l, T* x, const T* b, int c,
                                   bool from_zero) {
        if (!l.has_air(c)) return;
        T diagonal, neighbours;
        l.gather(x, c, diagonal, neighbours);
        if (from_zero) neighbours = 0;
        x[c] = (b[c] + neighbours) / diagonal;
    }

    // Half a red-black sweep: the cells whose coordinates' sum has this colour.
    // from_zero: x is read as zero everywhere (the first half sweep of a cycle,
    // which so clears what the last cycle left; the second reads these cells alone).
    static void half_sweep(const level_view<T>& l, T* x, const T* b, int colour,
                           bool from_zero) {
        const int half = (l.n[0] + 1) / 2;
        for_each(half * l.n[1] * l.n[2], [=] __device__(int index) {
            const int row = index / half;
            const int j = row % l.n[1], k = row / l.n[1];
            const int i = 2 * (index % half) + ((j + k + colour) & 1);
            if (i >= l.n[0]) return;
            relax(l, x, b, i + l.n[0] * row, from_zero);
        });
    }

    // The next level's right side: the mean of the residual over each coarse
    // cell's fine cells, a solid one counting as zero.
    static void restrict_residual(const level<T>& fine, const T* x, const T* b,
                                  const level<T>& coarse) {
        const level_view<T> l = fine.view, m = coarse.view;
        const int r0 = fine.ratio[0], r1 = fine.ratio[1], r2 = fine.ratio[2];
        T* out = coarse.b.data;
        for_each(coarse.cells, [=] __device__(int parent) {
            int at[3];
            m.position(parent, at);
            const int first = at[0] * r0 + l.n[0] * (at[1] * r1 + l.n[1] * at[2] * r2);
            T sum = 0;
            for (int dk = 0; dk < r2; ++dk) {
                for (int dj = 0; dj < r1; ++dj) {
                    for (int di = 0; di < r0; ++di) {
                        const int c = first + di + dj * l.stride[1] + dk * l.stride[2];
                        if (!l.has_air(c)) continue;
                        T diagonal, neighbours;
                        l.gather(x, c, diagonal, neighbours);
                        sum += b[c] - (diagonal * x[c] - neighbours);
                    }
                }
            }
            out[parent] = sum / T(r0 * r1 * r2);
        });
    }

    // Adds the coarse level's answer, linear between coarse cell centres. A coarse
    // neighbour that is solid or outside is read as the cell's own parent.
    static void prolong(const level<T>& fine, T* x, const level<T>& coarse) {
        const level_view<T> l = fine.view, m = coarse.view;
        const int r0 = fine.ratio[0], r1 = fine.ratio[1], r2 = fine.ratio[2];
        const T* e = coarse.x.data;
        for_each(fine.cells, [=] __device__(int c) {
            if (!l.has_air(c)) return;
            const int ratio[3] = {r0, r1, r2};
            int at[3], up[3], side[3];
            T weight[3];
            l.position(c, at);
            for (int d = 0; d < 3; ++d) {
                up[d] = at[d] / ratio[d];
                const T offset = (T(at[d] % ratio[d]) + T(0.5)) / T(ratio[d]) - T(0.5);
                side[d] = offset > 0 ? 1 : -1;
                weight[d] = offset > 0 ? offset : -offset;
                if (up[d] + side[d] < 0 || up[d] + side[d] >= m.n[d]) weight[d] = 0;
            }
            const int parent = up[0] + m.stride[1] * up[1] + m.stride[2] * up[2];
            const T own = e[parent];
            T value = 0;
            for (int corner = 0; corner < 8; ++corner) {
                T w = 1;
                int q = parent;
                for (int d = 0; d < 3; ++d) {
                    const bool across = (corner >> d) & 1;
                    w *= across ? weight[d] : T(1) - weight[d];
                    if (across) q += side[d] * m.stride[d];
                }
                if (w > 0) value += w * (m.fluid[q] ? e[q] : own);
            }
            x[c] += value;
        });
    }

    // One V-cycle from zero for A x = b on a level.
    void cycle(std::size_t index, T* x, const T* b) {
        level<T>& l = *levels[index];
        if (index + 1 == levels.size()) {
            const int m = l.cells;
            const T* inv = inverse.data;
            for_each(m, [=] __device__(int row) {
                T sum = 0;
                for (int column = 0; column < m; ++column) sum += inv[row * m + column] * b[column];
                x[row] = sum;
            });
            return;
        }
        for (int s = 0; s < sweeps; ++s) {
            half_sweep(l.view, x, b, 0, s == 0);
            half_sweep(l.view, x, b, 1, false);
        }
        level<T>& coarse = *levels[index + 1];
        restrict_residual(l, x, b, coarse);
        cycle(index + 1, coarse.x.data, coarse.b.data);
        prolong(l, x, coarse);
        for (int s = 0; s < sweeps; ++s) {
            half_sweep(l.view, x, b, 1, false);
            half_sweep(l.view, x, b, 0, false);
        }
    }

    // Solves A x = r from x = 0 and leaves the residual in r. norm: r's 2-norm at
    // the start. Stops where the residual's 2-norm is at most rtol * norm.
    //
    // The residual is updated by A times each correction and not formed again from
    // x: in single precision x's own rounding would set a floor that the velocity
    // correction, the solve's only use, does not see.
    solve_result solve(T* x, double norm, double rtol) {
        const level_view<T> l = levels[0]->view;
        const int cells = levels[0]->cells;
        T *res = r.data, *zed = z.data, *dir = p.data, *image = ap.data;
        check(cudaMemset(x, 0, sizeof(T) * std::size_t(cells)), "memset");
        solve_result result{0, 1.0};
        if (norm == 0.0) return {0, 0.0};
        double rz = 0.0, alpha = 0.0;
        while (result.cycles < cycle_limit) {
            cycle(0, zed, res);
            ++result.cycles;
            double now;
            if (conjugate) {
                const auto dots = reduce<2, sum_of>(cells, [=] __device__(int c, double* s) {
                    s[0] = double(zed[c]) * double(res[c]);
                    s[1] = double(zed[c]) * double(image[c]);
                });
                // Polak and Ribiere's form, which allows a preconditioner that is
                // not symmetric: r_new - r_old = -alpha A p.
                const T beta = result.cycles == 1 ? T(0) : T(-alpha * dots.value[1] / rz);
                rz = dots.value[0];
                for_each(cells, [=] __device__(int c) {
                    dir[c] = beta == 0 ? zed[c] : zed[c] + beta * dir[c];
                });
                const auto curvature = reduce<1, sum_of>(cells, [=] __device__(int c, double* s) {
                    if (!l.has_air(c)) return;
                    T diagonal, neighbours;
                    l.gather(dir, c, diagonal, neighbours);
                    image[c] = diagonal * dir[c] - neighbours;
                    s[0] = double(dir[c]) * double(image[c]);
                });
                alpha = rz / curvature.value[0];
                const T step = T(alpha);
                now = reduce<1, sum_of>(cells, [=] __device__(int c, double* s) {
                          x[c] += step * dir[c];
                          res[c] -= step * image[c];
                          s[0] = double(res[c]) * double(res[c]);
                      }).value[0];
            } else {
                now = reduce<1, sum_of>(cells, [=] __device__(int c, double* s) {
                          if (!l.has_air(c)) return;
                          T diagonal, neighbours;
                          l.gather(zed, c, diagonal, neighbours);
                          x[c] += zed[c];
                          res[c] -= diagonal * zed[c] - neighbours;
                          s[0] = double(res[c]) * double(res[c]);
                      }).value[0];
            }
            result.residual = std::sqrt(now) / norm;
            if (!(result.residual > rtol)) break;
        }
        return result;
    }
};

}  // namespace probe
