// The planted solve's host side (planted.hpp): the system made from a seed, and
// the CPU core's solve, built by the host compiler under the core's flags.

#include "cfdcore/cuda/planted.hpp"

#include <algorithm>
#include <random>
#include <stdexcept>
#include <utility>

namespace cfdcore::cuda::planted {

namespace {

void need(std::size_t have, std::size_t want, const char* what) {
    if (have != want) {
        throw std::invalid_argument(std::string("planted solve: ") + what +
                                    " does not have the layout's length");
    }
}

// What one row's sweep reads, each pointer at the row's first cell.
//
// x:               the iterate's row
// west, east:      a row end cell's neighbours along the row: the row of zeros
//                  where the cell has none (read by `at_end` alone)
// south, north:    the rows below and above, or the row of zeros
// g_x:             the row's faces normal to direction 0, nx + 1 of them
// g_south, g_north: the row's low and high faces normal to direction 1
struct row_operands {
    const double* b;
    const double* a;
    const double* x;
    const double* west;
    const double* east;
    const double* south;
    const double* north;
    const double* g_x;
    const double* g_south;
    const double* g_north;
    const lanes::mask* fluid;
};

// A cell with both neighbours along the row inside it, and a row's end cell.
struct between {};
struct at_end {};

CFDCORE_INLINE double west_of(between, const row_operands& in, std::size_t i) {
    return in.x[i - 1];
}
CFDCORE_INLINE double east_of(between, const row_operands& in, std::size_t i) {
    return in.x[i + 1];
}
CFDCORE_INLINE double west_of(at_end, const row_operands& in, std::size_t i) {
    return in.west[i];
}
CFDCORE_INLINE double east_of(at_end, const row_operands& in, std::size_t i) {
    return in.east[i];
}

// One sweep over N cells from element `first`: the residual into r, the next
// iterate into next; returns the cells' `outside` masks, ORed. r and next
// overlap nothing the operands point to.
template <std::size_t N, typename Where>
inline lanes::mask sweep_cells(lanes::cells<N>, Where where, const row_operands& in,
                               std::size_t first, double omega, double stop,
                               double* CFDCORE_RESTRICT r, double* CFDCORE_RESTRICT next) {
    lanes::mask out = lanes::none;
    for (std::size_t k = 0; k < N; ++k) {
        const std::size_t i = first + k;
        const double ri = residual(in.b[i], in.a[i], in.x[i], in.g_x[i], west_of(where, in, i),
                                   in.g_x[i + 1], east_of(where, in, i), in.g_south[i],
                                   in.south[i], in.g_north[i], in.north[i], in.fluid[i]);
        r[i] = ri;
        out |= outside(ri, stop);
        next[i] = update(in.x[i], ri, in.a[i], omega, in.fluid[i]);
    }
    return out;
}

// The operands at cell m of a row, its neighbours along the row the row's own
// or the row of zeros at an end.
row_operands at_cell(const row_operands& row, std::size_t m, std::size_t n, const double* zeros) {
    row_operands out{row.b + m,     row.a + m,       row.x + m,       nullptr,
                     nullptr,       row.south + m,   row.north + m,   row.g_x + m,
                     row.g_south + m, row.g_north + m, row.fluid + m};
    out.west = m == 0 ? zeros : row.x + m - 1;
    out.east = m + 1 == n ? zeros : row.x + m + 1;
    return out;
}

// One sweep of a row of n cells: the two end cells apart on operands with the
// row of zeros, the cells between in blocks. Operands by value, as the CPU
// core's walkers take them.
lanes::mask sweep_row(const row_operands row, std::size_t n, double omega, double stop,
                      const double* zeros, double* r, double* next) {
    lanes::mask out = lanes::none;
    out |= sweep_cells(lanes::cells<1>{}, at_end{}, at_cell(row, 0, n, zeros), 0, omega, stop,
                       r, next);
    lanes::for_each_block(1, n - 1, [&](auto count, std::size_t m) {
        out |= sweep_cells(count, between{}, row, m, omega, stop, r, next);
    });
    if (n > 1) {
        out |= sweep_cells(lanes::cells<1>{}, at_end{}, at_cell(row, n - 1, n, zeros), 0, omega,
                           stop, r + n - 1, next + n - 1);
    }
    return out;
}

}  // namespace

system make_system(const layout::layout<2>& fields, std::uint64_t seed, double stop,
                   std::int64_t cap) {
    const std::size_t nx = fields.cells(0);
    const std::size_t ny = fields.cells(1);
    const std::size_t n = fields.cell_count();
    std::mt19937_64 engine(seed);
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    system s;
    s.g_x.resize(fields.face_count(0));
    s.g_y.resize(fields.face_count(1));
    for (double& g : s.g_x) {
        g = 0.5 + unit(engine);
    }
    for (double& g : s.g_y) {
        g = 0.5 + unit(engine);
    }
    s.a.resize(n);
    s.b.resize(n);
    s.start.resize(n);
    s.fluid.resize(n);
    for (std::size_t j = 0; j < ny; ++j) {
        for (std::size_t i = 0; i < nx; ++i) {
            const std::size_t cell = j * nx + i;
            const std::size_t fx = fields.low_face(0, cell);
            const std::size_t fy = fields.low_face(1, cell);
            const double sum = s.g_x[fx] + s.g_x[fx + 1] + s.g_y[fy] + s.g_y[fy + nx];
            s.a[cell] = sum * (1.2 + 0.4 * unit(engine));
            s.b[cell] = unit(engine);
            s.start[cell] = unit(engine);
            s.fluid[cell] = lanes::mask_of(unit(engine) >= 0.05);
        }
    }
    s.stop = stop;
    s.cap = cap;
    return s;
}

outcome solve_on_host(const layout::layout<2>& fields, const system& s, std::span<double> x,
                      std::span<double> r, std::span<double> spare) {
    const std::size_t n = fields.cell_count();
    const std::size_t nx = fields.cells(0);
    const std::size_t ny = fields.cells(1);
    need(s.b.size(), n, "b");
    need(s.a.size(), n, "a");
    need(s.fluid.size(), n, "fluid");
    need(s.start.size(), n, "start");
    need(s.g_x.size(), fields.face_count(0), "g_x");
    need(s.g_y.size(), fields.face_count(1), "g_y");
    need(x.size(), n, "x");
    need(r.size(), n, "r");
    need(spare.size(), n, "spare");
    const std::vector<double> zeros(nx, 0.0);
    // The iterate is the start until the first update; the next iterate is
    // written to x and to spare in turn, so no sweep copies a field.
    const double* current = s.start.data();
    double* next = x.data();
    double* other = spare.data();
    outcome result;
    while (true) {
        ++result.evaluations;
        lanes::mask out = lanes::none;
        for (const auto& line : fields.lines(0)) {
            const std::size_t j = line.cell / nx;
            const row_operands row{s.b.data() + line.cell,
                                   s.a.data() + line.cell,
                                   current + line.cell,
                                   nullptr,
                                   nullptr,
                                   j == 0 ? zeros.data() : current + line.cell - nx,
                                   j + 1 == ny ? zeros.data() : current + line.cell + nx,
                                   s.g_x.data() + line.face,
                                   s.g_y.data() + line.cell,
                                   s.g_y.data() + line.cell + nx,
                                   s.fluid.data() + line.cell};
            out |= sweep_row(row, nx, s.omega, s.stop, zeros.data(), r.data() + line.cell,
                             next + line.cell);
        }
        if (out == lanes::none) {
            result.converged = true;
            break;
        }
        if (result.sweeps >= s.cap) {
            break;
        }
        current = next;
        std::swap(next, other);
        ++result.sweeps;
    }
    if (current != x.data()) {
        std::copy(current, current + n, x.begin());
    }
    return result;
}

}  // namespace cfdcore::cuda::planted
