// The momentum predictor on the device (momentum.hpp).
//
// Each kernel below is one pass of the CPU core's walk over a component's rows
// (core/src/momentum.cpp), one element per thread, the element's expression
// transcribed from the CPU core's block function named beside it. The CPU core
// walks the rows of unknowns and forms each row of fluxes as the walk reaches
// it; the device forms every row of fluxes first (the cells' and the corners'
// kernels) and then every unknown's equation, which reads the same values.
//
// Two forms the CPU core chooses between by row are one form here, with the
// same bits: the obstacles' boundary form of the deferred correction is
// applied on every row, since its selections leave a row without an obstacle
// as it is (a select whose mask is clear is its second operand, bit for bit);
// and the domain-edge faces of the sweeps' iterates are written by every
// sweep with the input's values, which the CPU core copies once into each.

#include "cfdcore/cuda/momentum.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "cfdcore/lanes.hpp"
#include "run_internal.cuh"

namespace cfdcore::cuda::momentum {

namespace {

using lanes::mask;

// What a kernel reads of one component's pair (pair_setup), on the device.
struct pair_view {
    const double* width_t = nullptr;
    const double* t_pos[3] = {};
    const double* t_neg[3] = {};
    const double* wall_pos[2] = {};
    const double* wall_neg[2] = {};
    const double* harmonic_low = nullptr;
    const double* harmonic_high = nullptr;
    const double* reach = nullptr;
    const double* conductance_t = nullptr;
    const mask* wall_face = nullptr;
    const mask* takes_wall = nullptr;
    const mask* conducts = nullptr;
    const mask* far_wall_low = nullptr;
    const mask* far_wall_high = nullptr;
    const mask* wall_read = nullptr;
    const mask* couples_high = nullptr;
    const mask* couples_low = nullptr;
    const mask* low_known = nullptr;
    const mask* high_known = nullptr;
    const double* low_value = nullptr;
    const double* high_value = nullptr;
};

// What a kernel reads of one component (component_setup), on the device.
struct component_view {
    const double* width_s = nullptr;
    const double* face_width = nullptr;
    const double* std_pos[3] = {};
    const double* std_neg[3] = {};
    const double* alt_pos[3] = {};
    const double* alt_neg[3] = {};
    const double* mean_high = nullptr;
    const double* conductance_s = nullptr;
    const mask* blocked_pos = nullptr;
    const mask* blocked_neg = nullptr;
    const mask* unknown = nullptr;
    const mask* held = nullptr;
    pair_view pair;
};

// A call's view: the grid, the constants, the set-up, the inputs, the scratch
// and the outputs, plain data a launch copies.
//
// Scratch: the fluxes through the rows of cells (Fc the mass flux, Pc and Mc
// the coefficients toward s+ and s-, CDc the deferred correction, SC the stress
// flux), one per cell; through the rows of corners (Fk, Pk, Mk, CDk, SK and VK
// the corner viscosity), one per corner; and one component's equations, one
// per face.
struct view {
    std::size_t nx = 0;
    std::size_t ny = 0;
    double half_rho = 0.0;
    double mu = 0.0;
    double alpha = 0.0;
    double relaxation = 0.0;
    const mask* solid = nullptr;
    component_view comp[2];
    const double* u = nullptr;
    const double* v = nullptr;
    const double* p = nullptr;
    const double* mu_eff = nullptr;
    const double* wall[2] = {};
    double* Fc = nullptr;
    double* Pc = nullptr;
    double* Mc = nullptr;
    double* CDc = nullptr;
    double* SC = nullptr;
    double* Fk = nullptr;
    double* Pk = nullptr;
    double* Mk = nullptr;
    double* CDk = nullptr;
    double* SK = nullptr;
    double* VK = nullptr;
    double* coef[4] = {};
    double* source = nullptr;
    double* relaxed = nullptr;
    double* iterate = nullptr;
    double* star[2] = {};
    double* diagonal[2] = {};
    double* stencil[2] = {};
};

__device__ __forceinline__ std::size_t thread_index() {
    return static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
}
__device__ __forceinline__ std::size_t thread_stride() {
    return static_cast<std::size_t>(gridDim.x) * blockDim.x;
}

// `positive_part`: np.maximum(x, 0.0), a NaN kept and -0.0 to 0.0.
__device__ __forceinline__ double positive_part(double x) {
    return lanes::keep(lanes::mask_of(!(x <= 0.0)), x);
}

// `relaxed_diagonal`: the diagonal relaxed, and 1 where a_P is not positive.
__device__ __forceinline__ double relaxed_diagonal(double a_p, double alpha) {
    return lanes::select(lanes::mask_of(a_p > 0.0), a_p / alpha, 1.0);
}

// `harmonic_cells`: the viscosity's harmonic mean across a transverse face
// between cells `low` and `high`, a SOLID one taking the other's value.
__device__ __forceinline__ double harmonic(const view& w, std::size_t low, std::size_t high,
                                           double frac_a, double frac_b) {
    const double lo = w.mu_eff[low];
    const double hi = w.mu_eff[high];
    const double a = lanes::select(w.solid[low] & ~w.solid[high], hi, lo);
    const double b = lanes::select(w.solid[high] & ~w.solid[low], lo, hi);
    return a + (b - a) * (a * frac_b) / (frac_a * b + frac_b * a);
}

// `harmonic_row`'s value for component 0's pair (t = 1), at row of corners r and
// cell column x: at a domain edge the edge cells' own.
__device__ __forceinline__ double harmonic_across_rows(const view& w, std::size_t r,
                                                       std::size_t x) {
    const pair_view& q = w.comp[0].pair;
    if (r == 0) {
        return w.mu_eff[x];
    }
    if (r == w.ny) {
        return w.mu_eff[(w.ny - 1) * w.nx + x];
    }
    return harmonic(w, (r - 1) * w.nx + x, r * w.nx + x, q.harmonic_low[r], q.harmonic_high[r]);
}

// `harmonic_row`'s value for component 1's pair (t = 0), at row of cells j and
// face position x along it.
__device__ __forceinline__ double harmonic_along_row(const view& w, std::size_t j,
                                                     std::size_t x) {
    const pair_view& q = w.comp[1].pair;
    const std::size_t row = j * w.nx;
    if (x == 0) {
        return w.mu_eff[row];
    }
    if (x == w.nx) {
        return w.mu_eff[row + w.nx - 1];
    }
    return harmonic(w, row + x - 1, row + x, q.harmonic_low[x], q.harmonic_high[x]);
}

// `corner_viscosity` (`mean_cells` of the harmonic means) of component C at
// corner (r, i), a position interior along s.
template <int C>
__device__ __forceinline__ double corner_viscosity(const view& w, std::size_t r, std::size_t i) {
    if constexpr (C == 0) {
        const double a = harmonic_across_rows(w, r, i - 1);
        const double b = harmonic_across_rows(w, r, i);
        return a + (b - a) * w.comp[0].mean_high[i];
    } else {
        const double a = harmonic_along_row(w, r - 1, i);
        const double b = harmonic_along_row(w, r, i);
        return a + (b - a) * w.comp[1].mean_high[r];
    }
}

// ---------------------------------------------------------------------------
// The fluxes through the rows of cells (`cell_row`: `cell_conductance`,
// `cell_stress`, `cell_flux`, `cell_deferred`), one cell per thread.

template <int C, bool Field>
__global__ void cells_kernel(view w) {
    const component_view& o = w.comp[C];
    const double* own = C == 0 ? w.u : w.v;
    const std::size_t n = w.nx * w.ny;
    for (std::size_t cell = thread_index(); cell < n; cell += thread_stride()) {
        const std::size_t i = cell % w.nx;
        const std::size_t j = cell / w.nx;
        // The component's faces on the cell's low and high side along s, the
        // cell's position along s, the cells along s and the faces' stride.
        const std::size_t low = C == 0 ? j * (w.nx + 1) + i : cell;
        const std::size_t stride = C == 0 ? 1 : w.nx;
        const std::size_t high = low + stride;
        const std::size_t s = C == 0 ? i : j;
        const std::size_t ns = C == 0 ? w.nx : w.ny;
        const double ws = o.width_s[s];
        const double wt = o.pair.width_t[C == 0 ? j : i];
        double conductance = 0.0;
        if constexpr (Field) {
            conductance = w.mu_eff[cell] * wt / ws;
        } else {
            conductance = o.conductance_s[cell];
        }
        const double lo = own[low];
        const double hi = own[high];
        if constexpr (Field) {
            w.SC[cell] = (hi - lo) / ws * wt;
        }
        const double f = w.half_rho * (lo + hi) * wt;
        w.Fc[cell] = f;
        w.Pc[cell] = conductance + positive_part(-f);
        w.Mc[cell] = conductance + positive_part(f);

        // The far nodes: at the domain's two ends the one that exists.
        const double above = s + 1 < ns ? own[high + stride] : own[low - stride];
        const double below = s > 0 ? own[low - stride] : above;
        const mask positive = lanes::mask_of(f > 0.0);
        const double q_pos = o.std_pos[0][s] * below + o.std_pos[1][s] * lo + o.std_pos[2][s] * hi;
        const double q_neg = o.std_neg[0][s] * above + o.std_neg[1][s] * hi + o.std_neg[2][s] * lo;
        double q = lanes::select(positive, q_pos, q_neg);
        const double alt_pos =
            o.alt_pos[0][s] * above + o.alt_pos[1][s] * lo + o.alt_pos[2][s] * hi;
        const double alt_neg =
            o.alt_neg[0][s] * below + o.alt_neg[1][s] * hi + o.alt_neg[2][s] * lo;
        q = lanes::select(positive & o.blocked_pos[cell], alt_pos, q);
        q = lanes::select(~positive & o.blocked_neg[cell], alt_neg, q);
        w.CDc[cell] = (q - lanes::select(positive, lo, hi)) * f;
    }
}

// ---------------------------------------------------------------------------
// The fluxes through the rows of corners (`corner_row`: `corner_viscosity`,
// `corner_conductance`, `corner_stress`, `corner_flux`, `edge_nodes`,
// `corner_deferred`), one corner per thread, at the corners the CPU core forms:
// component 0's positions 1 to nx - 1 of every row, component 1's rows 1 to
// ny - 1.

template <int C, bool Field, bool Wall>
__global__ void corners_kernel(view w) {
    const component_view& o = w.comp[C];
    const pair_view& q = o.pair;
    const std::size_t row = w.nx + 1;
    const std::size_t n = (w.ny + 1) * row;
    for (std::size_t k = thread_index(); k < n; k += thread_stride()) {
        const std::size_t i = k % row;
        const std::size_t r = k / row;
        if (C == 0 ? (i == 0 || i == w.nx) : (r == 0 || r == w.ny)) {
            continue;
        }
        // The transverse velocity on the two half cells along s, the face's
        // width and the half cells' widths.
        double other_low = 0.0;
        double other_high = 0.0;
        std::size_t s = 0;
        if constexpr (C == 0) {
            other_low = w.v[r * w.nx + i - 1];
            other_high = w.v[r * w.nx + i];
            s = i;
        } else {
            other_low = w.u[(r - 1) * row + i];
            other_high = w.u[r * row + i];
            s = r;
        }
        const double face_width = o.face_width[s];
        double viscosity = 0.0;
        if constexpr (Field) {
            viscosity = corner_viscosity<C>(w, r, i);
            w.VK[k] = viscosity;
        }
        double conductance = q.conductance_t[k];
        if constexpr (Field) {
            double m = viscosity;
            if constexpr (Wall) {
                m = lanes::select(q.takes_wall[k], w.wall[C][k], m);
            }
            conductance = lanes::keep(q.conducts[k], m * face_width / q.reach[k]);
        } else if constexpr (Wall) {
            conductance = lanes::select(q.takes_wall[k], w.wall[C][k] * face_width / q.reach[k],
                                        q.conductance_t[k]);
        }
        if constexpr (Field) {
            w.SK[k] = (other_high - other_low) / face_width * face_width;
        }
        const double f =
            w.half_rho * (other_low * o.width_s[s - 1] + other_high * o.width_s[s]);
        w.Fk[k] = f;
        w.Pk[k] = conductance + positive_part(-f);
        w.Mk[k] = conductance + positive_part(f);

        // The deferred correction; a domain edge's face adds nothing.
        const double* own = C == 0 ? w.u : w.v;
        double lo = 0.0;
        double hi = 0.0;
        double below = 0.0;
        double above = 0.0;
        std::size_t t = 0;
        if constexpr (C == 0) {
            if (r == 0 || r == w.ny) {
                w.CDk[k] = 0.0;
                continue;
            }
            // Face r between the rows of nodes r - 1 and r, an edge's value
            // standing for the row beyond it.
            lo = own[(r - 1) * row + i];
            hi = own[r * row + i];
            below = r == 1 ? lanes::select(q.low_known[i], q.low_value[i], lo)
                           : own[(r - 2) * row + i];
            above = r + 1 == w.ny ? lanes::select(q.high_known[i], q.high_value[i], hi)
                                  : own[(r + 1) * row + i];
            t = r;
        } else {
            if (i == 0 || i == w.nx) {
                w.CDk[k] = 0.0;
                continue;
            }
            // Face i between the nodes i - 1 and i of row r.
            const double* nodes = own + r * w.nx;
            lo = nodes[i - 1];
            hi = nodes[i];
            below = i >= 2 ? nodes[i - 2]
                           : lanes::select(q.low_known[r], q.low_value[r], nodes[0]);
            above = i + 1 < w.nx ? nodes[i + 1]
                                 : lanes::select(q.high_known[r], q.high_value[r], nodes[w.nx - 1]);
            t = i;
        }
        const mask positive = lanes::mask_of(f > 0.0);
        const double q_pos = q.t_pos[0][t] * below + q.t_pos[1][t] * lo + q.t_pos[2][t] * hi;
        const double q_neg = q.t_neg[0][t] * above + q.t_neg[1][t] * hi + q.t_neg[2][t] * lo;
        double value = lanes::select(positive, q_pos, q_neg);
        const double wall_pos = q.wall_pos[0][t] * lo + q.wall_pos[1][t] * hi;
        const double wall_neg = q.wall_neg[0][t] * hi + q.wall_neg[1][t] * lo;
        value = lanes::select(positive & q.far_wall_low[k], wall_pos, value);
        value = lanes::select(~positive & q.far_wall_high[k], wall_neg, value);
        double flux = (value - lanes::select(positive, lo, hi)) * f;
        flux = lanes::keep(~q.wall_face[k], flux);
        w.CDk[k] = flux;
    }
}

// ---------------------------------------------------------------------------
// The equations of every unknown (`unknown_row`: `stream_neighbours`,
// `cross_neighbours`, `diagonals`, `edge_unknowns`, `sources`), one face per
// thread; a domain-edge face's diagonal and coefficients are zero.

// `edge_unknowns`: a domain edge beside the unknown, its coefficient `a`
// toward it.
__device__ __forceinline__ void beside_edge(mask unknown, mask is_known, double value, double a,
                                            double alpha, double& known, double& a_p,
                                            double& relaxed, double& neighbour) {
    known = known + lanes::keep(is_known, a * value);
    const double p = lanes::keep(unknown, a_p - lanes::keep(~is_known, a));
    a_p = p;
    relaxed = relaxed_diagonal(p, alpha);
    neighbour = 0.0;
}

template <int C, bool Field>
__global__ void unknowns_kernel(view w) {
    const component_view& o = w.comp[C];
    const pair_view& q = o.pair;
    const std::size_t width = C == 0 ? w.nx + 1 : w.nx;
    const std::size_t n = C == 0 ? w.ny * width : (w.ny + 1) * width;
    const std::size_t row = w.nx + 1;
    for (std::size_t f = thread_index(); f < n; f += thread_stride()) {
        const std::size_t i = f % width;
        const std::size_t j = f / width;
        if (C == 0 ? (i == 0 || i == w.nx) : (j == 0 || j == w.ny)) {
            w.diagonal[C][f] = 0.0;
            for (double* a : w.coef) {
                a[f] = 0.0;
            }
            continue;
        }
        // The cells on the face's high and low side along s, the corners on
        // its low and high side along t, the edge index and the position
        // along s.
        const std::size_t cell_high = j * w.nx + i;
        const std::size_t cell_low = C == 0 ? cell_high - 1 : cell_high - w.nx;
        const std::size_t corner_low = j * row + i;
        const std::size_t corner_high = C == 0 ? corner_low + row : corner_low + 1;
        const bool low_edge = C == 0 ? j == 0 : i == 0;
        const bool high_edge = C == 0 ? j + 1 == w.ny : i + 1 == w.nx;
        const std::size_t e = C == 0 ? i : j;
        const std::size_t s = C == 0 ? i : j;
        const mask unknown = o.unknown[f];

        double a_s_plus = lanes::keep(unknown, w.Pc[cell_high]);
        double a_s_minus = lanes::keep(unknown, w.Mc[cell_low]);
        double a_t_plus = lanes::keep(unknown & q.couples_high[f], w.Pk[corner_high]);
        double a_t_minus = lanes::keep(unknown & q.couples_low[f], w.Mk[corner_low]);

        double sum = w.Pc[cell_high] + w.Mc[cell_low];
        sum = sum + w.Pk[corner_high] + w.Mk[corner_low];
        double net = w.Fc[cell_high] - w.Fc[cell_low];
        net = net + w.Fk[corner_high] - w.Fk[corner_low];
        double a_p = lanes::keep(unknown, sum + net);
        double relaxed = relaxed_diagonal(a_p, w.alpha);
        double known = 0.0;
        if (low_edge) {
            beside_edge(unknown, q.low_known[e], q.low_value[e], w.Mk[corner_low], w.alpha, known,
                        a_p, relaxed, a_t_minus);
        }
        if (high_edge) {
            beside_edge(unknown, q.high_known[e], q.high_value[e], w.Pk[corner_high], w.alpha,
                        known, a_p, relaxed, a_t_plus);
        }

        double change = w.CDc[cell_high] - w.CDc[cell_low];
        change = change + w.CDk[corner_high] - w.CDk[corner_low];
        double deferred = -change;
        if constexpr (Field) {
            const double mu_high = w.mu_eff[cell_high];
            const double mu_low = w.mu_eff[cell_low];
            const double mu_f = mu_low + (mu_high - mu_low) * o.mean_high[s];
            double stress = (mu_high - mu_f) * w.SC[cell_high] - (mu_low - mu_f) * w.SC[cell_low];
            stress = stress + (w.VK[corner_high] - mu_f) * w.SK[corner_high] -
                     (w.VK[corner_low] - mu_f) * w.SK[corner_low];
            deferred = deferred + stress;
        }
        const double width_t = q.width_t[C == 0 ? j : i];
        const double pressure = -(w.p[cell_high] - w.p[cell_low]) * width_t;
        const double own = (C == 0 ? w.u : w.v)[f];
        w.source[f] = known + deferred + pressure + w.relaxation * a_p * own;
        w.diagonal[C][f] = a_p;
        w.relaxed[f] = relaxed;
        w.coef[0][f] = a_s_plus;
        w.coef[1][f] = a_s_minus;
        w.coef[2][f] = a_t_plus;
        w.coef[3][f] = a_t_minus;
    }
}

// ---------------------------------------------------------------------------
// One under-relaxed Jacobi sweep (`sweep_cells`), one face per thread, from
// the iterate `x` into `out`; a domain-edge face keeps the input, a face that
// is not an unknown is zero or, with `Held`, keeps a vent face's input.

template <int C, bool Held>
__global__ void sweep_kernel(view w, const double* x, double* out) {
    const component_view& o = w.comp[C];
    const double* own = C == 0 ? w.u : w.v;
    const std::size_t width = C == 0 ? w.nx + 1 : w.nx;
    const std::size_t n = C == 0 ? w.ny * width : (w.ny + 1) * width;
    for (std::size_t f = thread_index(); f < n; f += thread_stride()) {
        const std::size_t i = f % width;
        const std::size_t j = f / width;
        if (C == 0 ? (i == 0 || i == w.nx) : (j == 0 || j == w.ny)) {
            out[f] = own[f];
            continue;
        }
        double s_high = 0.0;
        double s_low = 0.0;
        double t_high = 0.0;
        double t_low = 0.0;
        if constexpr (C == 0) {
            s_high = x[f + 1];
            s_low = x[f - 1];
            t_high = j + 1 < w.ny ? x[f + width] : 0.0;
            t_low = j > 0 ? x[f - width] : 0.0;
        } else {
            s_high = x[f + width];
            s_low = x[f - width];
            t_high = i + 1 < w.nx ? x[f + 1] : 0.0;
            t_low = i > 0 ? x[f - 1] : 0.0;
        }
        double numerator = w.coef[0][f] * s_high + w.coef[1][f] * s_low;
        numerator = numerator + w.coef[2][f] * t_high + w.coef[3][f] * t_low;
        numerator = numerator + w.source[f];
        const double next = numerator / w.relaxed[f];
        const mask unknown = lanes::mask_of(w.diagonal[C][f] > 0.0);
        if constexpr (Held) {
            out[f] = lanes::select(unknown, next, lanes::keep(o.held[f], own[f]));
        } else {
            out[f] = lanes::keep(unknown, next);
        }
    }
}

// ---------------------------------------------------------------------------
// `stencil_viscosity` (`corner_viscosity`, `read_cells`), one corner per thread:
// the field's face rule where an unknown reads the wall viscosity, air's on the
// rest.

template <int C>
__global__ void stencil_kernel(view w) {
    const pair_view& q = w.comp[C].pair;
    const std::size_t row = w.nx + 1;
    const std::size_t n = (w.ny + 1) * row;
    for (std::size_t k = thread_index(); k < n; k += thread_stride()) {
        const std::size_t i = k % row;
        const std::size_t r = k / row;
        double value = w.mu;
        if (C == 0 ? (i > 0 && i < w.nx) : (r > 0 && r < w.ny)) {
            value = lanes::select(q.wall_read[k], corner_viscosity<C>(w, r, i), w.mu);
        }
        w.stencil[C][k] = value;
    }
}

void require_length(std::size_t got, std::size_t expected, const char* what) {
    if (got != expected) {
        throw std::invalid_argument(std::string("device momentum: ") + what +
                                    " does not have the length the grid needs");
    }
}

// The index of a kind's graph slot: field and wall as two bits.
std::size_t kind_index(viscosities kind) { return (kind.field ? 1u : 0u) + (kind.wall ? 2u : 0u); }

}  // namespace

struct predictor::state {
    const grid::grid<2>* grid = nullptr;
    std::unique_ptr<host::predictor<2>> cpu;
    std::unique_ptr<device_resources> run;
    view w;
    resident_arrays arrays;
    std::int64_t sweeps = 0;
    std::size_t faces[2] = {0, 0};
    std::size_t cells = 0;
    std::size_t corners = 0;
    std::array<std::size_t, 4> slots{};
    std::array<std::int64_t, 4> nodes{};

    cudaStream_t stream() const { return run->stream(); }
};

namespace {

// Enqueues one component's call of `kind`: the three passes and the sweeps.
template <int C>
status enqueue_component(const predictor::state& s, viscosities kind) {
    const view& w = s.w;
    const cudaStream_t stream = s.stream();
    const unsigned cell_blocks = detail::blocks_for(s.cells);
    const unsigned corner_blocks = detail::blocks_for(s.corners);
    const unsigned face_blocks = detail::blocks_for(s.faces[C]);
    if (kind.field) {
        cells_kernel<C, true><<<cell_blocks, detail::threads, 0, stream>>>(w);
    } else {
        cells_kernel<C, false><<<cell_blocks, detail::threads, 0, stream>>>(w);
    }
    status st = detail::launched("momentum cells_kernel");
    if (!st.ok()) {
        return st;
    }
    if (kind.field && kind.wall) {
        corners_kernel<C, true, true><<<corner_blocks, detail::threads, 0, stream>>>(w);
    } else if (kind.field) {
        corners_kernel<C, true, false><<<corner_blocks, detail::threads, 0, stream>>>(w);
    } else if (kind.wall) {
        corners_kernel<C, false, true><<<corner_blocks, detail::threads, 0, stream>>>(w);
    } else {
        corners_kernel<C, false, false><<<corner_blocks, detail::threads, 0, stream>>>(w);
    }
    st = detail::launched("momentum corners_kernel");
    if (!st.ok()) {
        return st;
    }
    if (kind.field) {
        unknowns_kernel<C, true><<<face_blocks, detail::threads, 0, stream>>>(w);
    } else {
        unknowns_kernel<C, false><<<face_blocks, detail::threads, 0, stream>>>(w);
    }
    return detail::launched("momentum unknowns_kernel");
}

// Enqueues the sweeps of component C from its input into its u* (`sweep`):
// the last sweep writes u*, so the sweeps before it alternate.
template <int C>
status enqueue_sweeps(const predictor::state& s) {
    const view& w = s.w;
    const unsigned blocks = detail::blocks_for(s.faces[C]);
    const double* current = C == 0 ? w.u : w.v;
    const bool held = w.comp[C].held != nullptr;
    for (std::int64_t n = 0; n < s.sweeps; ++n) {
        double* next = (s.sweeps - n) % 2 == 1 ? w.star[C] : w.iterate;
        if (held) {
            sweep_kernel<C, true><<<blocks, detail::threads, 0, s.stream()>>>(w, current, next);
        } else {
            sweep_kernel<C, false><<<blocks, detail::threads, 0, s.stream()>>>(w, current, next);
        }
        const status st = detail::launched("momentum sweep_kernel");
        if (!st.ok()) {
            return st;
        }
        current = next;
    }
    return {};
}

status enqueue_predict(const predictor::state& s, viscosities kind) {
    status st = enqueue_component<0>(s, kind);
    if (st.ok()) {
        st = enqueue_sweeps<0>(s);
    }
    if (st.ok()) {
        st = enqueue_component<1>(s, kind);
    }
    if (st.ok()) {
        st = enqueue_sweeps<1>(s);
    }
    return st;
}

// Records the slot of `kind` once: its work reads and writes the resident
// arrays alone, which do not move.
status ensure_recorded(predictor::state& s, viscosities kind) {
    const std::size_t index = kind_index(kind);
    const device_span key[] = {device_span{nullptr, index}};
    const status st = s.run->record(s.slots[index], key, [&] { return enqueue_predict(s, kind); });
    if (st.ok() && s.nodes[index] == 0) {
        cudaGraph_t graph = s.run->state().graphs[s.slots[index]]->graph;
        s.nodes[index] = detail::graph_builder::count(graph);
    }
    return st;
}

viscosities kind_of(std::span<const double> mu_eff,
                    const host::per_pair<std::span<const double>, 2>& wall_mu) {
    return {!mu_eff.empty(), !wall_mu[0][0].empty()};
}

// The lengths `predict` and `equations` check, as the CPU core's
// `require_fields`; a wall viscosity is given for both pairs or neither.
void require_fields(const predictor::state& s,
                    const std::array<std::span<const double>, 2>& velocity,
                    std::span<const double> p, std::span<const double> mu_eff,
                    const host::per_pair<std::span<const double>, 2>& wall_mu) {
    require_length(p.size(), s.cells, "the pressure");
    if (!mu_eff.empty()) {
        require_length(mu_eff.size(), s.cells, "mu_eff");
    }
    for (int c = 0; c < 2; ++c) {
        require_length(velocity[c].size(), s.faces[c], "a velocity component");
        if (!wall_mu[c][0].empty()) {
            require_length(wall_mu[c][0].size(), s.corners, "wall_mu");
        }
    }
    if (wall_mu[0][0].empty() != wall_mu[1][0].empty()) {
        throw std::invalid_argument(
            "device momentum: wall_mu is given for both components' pairs or for neither");
    }
}

// The arguments onto the resident arrays.
status upload_arguments(predictor::state& s,
                        const std::array<std::span<const double>, 2>& velocity,
                        std::span<const double> p, std::span<const double> mu_eff,
                        const host::per_pair<std::span<const double>, 2>& wall_mu) {
    device_resources& run = *s.run;
    status st = run.upload(s.arrays.u, velocity[0]);
    if (st.ok()) {
        st = run.upload(s.arrays.v, velocity[1]);
    }
    if (st.ok()) {
        st = run.upload(s.arrays.p, p);
    }
    if (st.ok() && !mu_eff.empty()) {
        st = run.upload(s.arrays.mu_eff, mu_eff);
    }
    if (st.ok() && !wall_mu[0][0].empty()) {
        st = run.upload(s.arrays.wall_u, wall_mu[0][0]);
        if (st.ok()) {
            st = run.upload(s.arrays.wall_v, wall_mu[1][0]);
        }
    }
    return st;
}

// The bytes the arena needs: every carve of `create`, in its order.
struct arena_count {
    std::size_t bytes = 0;
    void add(std::size_t count, std::size_t times = 1) {
        bytes += times * device_resources::carve_bytes(count);
    }
};

std::vector<std::int64_t> words_of(const std::vector<lanes::mask>& masks) {
    std::vector<std::int64_t> out(masks.size());
    for (std::size_t i = 0; i < masks.size(); ++i) {
        out[i] = static_cast<std::int64_t>(masks[i]);
    }
    return out;
}

}  // namespace

predictor::predictor(std::unique_ptr<state> s) : state_(std::move(s)) {}
predictor::~predictor() = default;

std::unique_ptr<predictor> predictor::create(const grid::grid<2>& g,
                                             const host::predictor_input<2>& input,
                                             status& out) {
    auto s = std::make_unique<state>();
    s->grid = &g;
    // The CPU core's checks and refusals, and its set-up, which the device
    // copies.
    s->cpu = std::make_unique<host::predictor<2>>(g, input);
    const std::size_t nx = g.cells(0);
    const std::size_t ny = g.cells(1);
    s->cells = nx * ny;
    s->corners = (nx + 1) * (ny + 1);
    s->faces[0] = ny * (nx + 1);
    s->faces[1] = (ny + 1) * nx;
    s->sweeps = input.sweeps;
    const std::size_t most = std::max(s->faces[0], s->faces[1]);

    arena_count need;
    for (int c = 0; c < 2; ++c) {
        const host::component_setup<2>& o = s->cpu->setup(c);
        const host::pair_setup<2>& w = o.pairs[0];
        need.add(o.width_s.size());
        need.add(o.face_width.size());
        need.add(o.ns, 12);
        need.add(o.mean_high.size());
        need.add(s->cells, 3);
        need.add(s->faces[c], o.held.empty() ? 3 : 4);
        need.add(w.nt);
        need.add(w.nt + 1, 12);
        need.add(s->corners, 8);
        need.add(w.low_known.size(), 4);
    }
    need.add(s->cells);                    // solid
    need.add(s->faces[0], 2);              // u, u*
    need.add(s->faces[1], 2);              // v, v*
    need.add(s->faces[0]);                 // a_P of u
    need.add(s->faces[1]);                 // a_P of v
    need.add(s->cells, 2);                 // p, mu_eff
    need.add(s->corners, 2);               // wall viscosities
    need.add(s->cells, 5);                 // the cells' fluxes
    need.add(s->corners, 6);               // the corners' fluxes
    need.add(most, 7);                     // the equations and the iterate
    need.add(s->corners, 2);               // the stencil's viscosities
    s->run = device_resources::create(need.bytes, out);
    if (s->run == nullptr) {
        return nullptr;
    }
    device_resources& run = *s->run;
    view& w = s->w;
    w.nx = nx;
    w.ny = ny;
    w.half_rho = input.rho * 0.5;
    w.mu = input.mu;
    w.alpha = input.alpha;
    w.relaxation = (1.0 - input.alpha) / input.alpha;

    const auto doubles = [&](const std::vector<double>& from) -> const double* {
        const device_span to = run.carve(from.size());
        if (out.ok()) {
            out = run.upload(to, from);
        }
        return to.data;
    };
    const auto masks = [&](const std::vector<lanes::mask>& from) -> const mask* {
        const device_words to = run.carve_words(from.size());
        if (out.ok()) {
            out = run.upload_words(to, words_of(from));
        }
        return reinterpret_cast<const mask*>(to.data);
    };
    for (int c = 0; c < 2; ++c) {
        const host::component_setup<2>& o = s->cpu->setup(c);
        const host::pair_setup<2>& p = o.pairs[0];
        component_view& v = w.comp[c];
        v.width_s = doubles(o.width_s);
        v.face_width = doubles(o.face_width);
        for (int m = 0; m < 3; ++m) {
            v.std_pos[m] = doubles(o.std_pos[m]);
            v.std_neg[m] = doubles(o.std_neg[m]);
            v.alt_pos[m] = doubles(o.alt_pos[m]);
            v.alt_neg[m] = doubles(o.alt_neg[m]);
        }
        v.mean_high = doubles(o.mean_high);
        v.conductance_s = doubles(o.conductance_s);
        v.blocked_pos = masks(o.blocked_pos);
        v.blocked_neg = masks(o.blocked_neg);
        v.unknown = masks(o.unknown);
        v.held = o.held.empty() ? nullptr : masks(o.held);
        pair_view& q = v.pair;
        q.width_t = doubles(p.width_t);
        for (int m = 0; m < 3; ++m) {
            q.t_pos[m] = doubles(p.t_pos[m]);
            q.t_neg[m] = doubles(p.t_neg[m]);
        }
        for (int m = 0; m < 2; ++m) {
            q.wall_pos[m] = doubles(p.wall_pos[m]);
            q.wall_neg[m] = doubles(p.wall_neg[m]);
        }
        q.harmonic_low = doubles(p.harmonic_low);
        q.harmonic_high = doubles(p.harmonic_high);
        q.reach = doubles(p.reach);
        q.conductance_t = doubles(p.conductance_t);
        q.wall_face = masks(p.wall_face);
        q.takes_wall = masks(p.takes_wall);
        q.conducts = masks(p.conducts);
        q.far_wall_low = masks(p.far_wall_low);
        q.far_wall_high = masks(p.far_wall_high);
        q.wall_read = masks(p.wall_read);
        q.couples_high = masks(p.couples_high);
        q.couples_low = masks(p.couples_low);
        q.low_known = masks(p.low_known);
        q.high_known = masks(p.high_known);
        q.low_value = doubles(p.low_value);
        q.high_value = doubles(p.high_value);
    }
    std::vector<lanes::mask> solid(g.solid_flags().begin(), g.solid_flags().end());
    w.solid = masks(solid);

    resident_arrays& a = s->arrays;
    a.u = run.carve(s->faces[0]);
    a.star_u = run.carve(s->faces[0]);
    a.v = run.carve(s->faces[1]);
    a.star_v = run.carve(s->faces[1]);
    a.diagonal_u = run.carve(s->faces[0]);
    a.diagonal_v = run.carve(s->faces[1]);
    a.p = run.carve(s->cells);
    a.mu_eff = run.carve(s->cells);
    a.wall_u = run.carve(s->corners);
    a.wall_v = run.carve(s->corners);
    w.u = a.u.data;
    w.v = a.v.data;
    w.p = a.p.data;
    w.mu_eff = a.mu_eff.data;
    w.wall[0] = a.wall_u.data;
    w.wall[1] = a.wall_v.data;
    w.star[0] = a.star_u.data;
    w.star[1] = a.star_v.data;
    w.diagonal[0] = a.diagonal_u.data;
    w.diagonal[1] = a.diagonal_v.data;
    for (double** to : {&w.Fc, &w.Pc, &w.Mc, &w.CDc, &w.SC}) {
        *to = run.carve(s->cells).data;
    }
    for (double** to : {&w.Fk, &w.Pk, &w.Mk, &w.CDk, &w.SK, &w.VK}) {
        *to = run.carve(s->corners).data;
    }
    for (double*& to : w.coef) {
        to = run.carve(most).data;
    }
    w.source = run.carve(most).data;
    w.relaxed = run.carve(most).data;
    w.iterate = run.carve(most).data;
    w.stencil[0] = run.carve(s->corners).data;
    w.stencil[1] = run.carve(s->corners).data;
    for (std::size_t& slot : s->slots) {
        slot = run.add_graph();
    }
    if (!out.ok()) {
        return nullptr;
    }
    return std::unique_ptr<predictor>(new predictor(std::move(s)));
}

status predictor::predict(const std::array<std::span<const double>, 2>& velocity,
                          std::span<const double> p, std::span<const double> mu_eff,
                          const host::per_pair<std::span<const double>, 2>& wall_mu,
                          const std::array<std::span<double>, 2>& star,
                          const std::array<std::span<double>, 2>& diagonal) {
    state& s = *state_;
    require_fields(s, velocity, p, mu_eff, wall_mu);
    for (int c = 0; c < 2; ++c) {
        require_length(star[c].size(), s.faces[c], "star");
        require_length(diagonal[c].size(), s.faces[c], "a diagonal");
    }
    status st = upload_arguments(s, velocity, p, mu_eff, wall_mu);
    if (st.ok()) {
        st = launch(kind_of(mu_eff, wall_mu));
    }
    if (st.ok()) {
        st = download(star, diagonal);
    }
    return st;
}

status predictor::upload(const std::array<std::span<const double>, 2>& velocity,
                         std::span<const double> p, std::span<const double> mu_eff,
                         const host::per_pair<std::span<const double>, 2>& wall_mu) {
    require_fields(*state_, velocity, p, mu_eff, wall_mu);
    return upload_arguments(*state_, velocity, p, mu_eff, wall_mu);
}

status predictor::download(const std::array<std::span<double>, 2>& star,
                           const std::array<std::span<double>, 2>& diagonal) {
    state& s = *state_;
    for (int c = 0; c < 2; ++c) {
        require_length(star[c].size(), s.faces[c], "star");
        require_length(diagonal[c].size(), s.faces[c], "a diagonal");
    }
    status st = s.run->download(s.arrays.star_u, star[0]);
    if (st.ok()) {
        st = s.run->download(s.arrays.star_v, star[1]);
    }
    if (st.ok()) {
        st = s.run->download(s.arrays.diagonal_u, diagonal[0]);
    }
    if (st.ok()) {
        st = s.run->download(s.arrays.diagonal_v, diagonal[1]);
    }
    return st;
}

status predictor::equations(int c, const std::array<std::span<const double>, 2>& velocity,
                            std::span<const double> p, std::span<const double> mu_eff,
                            const host::per_pair<std::span<const double>, 2>& wall_mu,
                            std::span<double> diagonal,
                            const std::array<std::span<double>, 4>& neighbours,
                            std::span<double> source) {
    state& s = *state_;
    if (c < 0 || c > 1) {
        throw std::invalid_argument("device momentum: there is no such component");
    }
    require_fields(s, velocity, p, mu_eff, wall_mu);
    require_length(diagonal.size(), s.faces[c], "the diagonal");
    for (const auto& a : neighbours) {
        require_length(a.size(), s.faces[c], "a neighbour coefficient");
    }
    require_length(source.size(), s.faces[c], "the source");
    const viscosities kind = kind_of(mu_eff, wall_mu);
    status st = upload_arguments(s, velocity, p, mu_eff, wall_mu);
    if (st.ok()) {
        st = c == 0 ? enqueue_component<0>(s, kind) : enqueue_component<1>(s, kind);
    }
    if (st.ok()) {
        st = s.run->download({s.w.diagonal[c], s.faces[c]}, diagonal);
    }
    for (int which = 0; which < 4 && st.ok(); ++which) {
        st = s.run->download({s.w.coef[which], s.faces[c]}, neighbours[which]);
    }
    if (st.ok()) {
        st = s.run->download({s.w.source, s.faces[c]}, source);
    }
    return st;
}

status predictor::stencil_viscosity(std::span<const double> mu_eff,
                                    const host::per_pair<std::span<double>, 2>& out) {
    state& s = *state_;
    require_length(mu_eff.size(), s.cells, "mu_eff");
    for (int c = 0; c < 2; ++c) {
        require_length(out[c][0].size(), s.corners, "a stencil's viscosity");
    }
    status st = s.run->upload(s.arrays.mu_eff, mu_eff);
    const unsigned blocks = detail::blocks_for(s.corners);
    if (st.ok()) {
        stencil_kernel<0><<<blocks, detail::threads, 0, s.stream()>>>(s.w);
        st = detail::launched("momentum stencil_kernel");
    }
    if (st.ok()) {
        stencil_kernel<1><<<blocks, detail::threads, 0, s.stream()>>>(s.w);
        st = detail::launched("momentum stencil_kernel");
    }
    for (int c = 0; c < 2 && st.ok(); ++c) {
        st = s.run->download({s.w.stencil[c], s.corners}, out[c][0]);
    }
    return st;
}

const resident_arrays& predictor::arrays() const { return state_->arrays; }

status predictor::launch(viscosities kind) {
    state& s = *state_;
    status st = ensure_recorded(s, kind);
    if (st.ok()) {
        st = s.run->replay(s.slots[kind_index(kind)]);
    }
    return st;
}

status predictor::synchronize() { return state_->run->synchronize(); }

status predictor::time_resident(viscosities kind, double& seconds) {
    state& s = *state_;
    status st = ensure_recorded(s, kind);
    if (!st.ok()) {
        return st;
    }
    return s.run->device_seconds([&] { return s.run->replay(s.slots[kind_index(kind)]); },
                                 seconds);
}

std::int64_t predictor::nodes(viscosities kind) const { return state_->nodes[kind_index(kind)]; }

std::int64_t predictor::recordings(viscosities kind) const {
    return state_->run->recordings(state_->slots[kind_index(kind)]);
}

status predictor::share_stream(const device_resources& owner) {
    return state_->run->share_stream(owner);
}

status predictor::enqueue(viscosities kind) { return enqueue_predict(*state_, kind); }

status predictor::enqueue_stencil() {
    const state& s = *state_;
    const unsigned blocks = detail::blocks_for(s.corners);
    stencil_kernel<0><<<blocks, detail::threads, 0, s.stream()>>>(s.w);
    status st = detail::launched("momentum stencil_kernel");
    if (st.ok()) {
        stencil_kernel<1><<<blocks, detail::threads, 0, s.stream()>>>(s.w);
        st = detail::launched("momentum stencil_kernel");
    }
    return st;
}

device_span predictor::stencil(int c) const {
    return {state_->w.stencil[c == 0 ? 0 : 1], state_->corners};
}

const std::int64_t* predictor::wall_read(int c) const {
    return reinterpret_cast<const std::int64_t*>(state_->w.comp[c == 0 ? 0 : 1].pair.wall_read);
}

const std::int64_t* predictor::solid() const {
    return reinterpret_cast<const std::int64_t*>(state_->w.solid);
}

const host::predictor<2>& predictor::cpu() const { return *state_->cpu; }
host::predictor<2>& predictor::cpu() { return *state_->cpu; }
const grid::grid<2>& predictor::mesh() const { return *state_->grid; }

}  // namespace cfdcore::cuda::momentum
