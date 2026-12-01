// One particle class advanced one time step on the device (transport.hpp).
//
// The kernels are the CPU core's blocks one element per thread, each element's
// arithmetic the shared expression the CPU core's block calls
// (scalar_cells.hpp, transport_cells.hpp); the sums are the pairwise plans'
// (sums.hpp, pairwise.cuh); the host plans what the conditions fix (which
// faces a sum reads, in which order) and the device computes every value.

#include "cfdcore/cuda/transport.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include "blocks.cuh"
#include "cfdcore/cuda/reductions.hpp"
#include "cfdcore/reduce.hpp"
#include "cfdcore/scalar_cells.hpp"
#include "cfdcore/transport_cells.hpp"
#include "pairwise.cuh"
#include "run_internal.cuh"
#include "sums.hpp"
#include "transport_internal.cuh"

namespace cfdcore::cuda::transport {

using namespace internal;

namespace {

using lanes::mask;

// The threads of the classes-together step's one-block kernels, which combine
// a batch's nodes (as sums.cu's combine does) and then book each class.
constexpr unsigned together_threads = 1024;

// ---------------------------------------------------------------------------
// The device's state of a step, by index.

// A class's interval scalars: the stable step, the source's total, then each
// recirculation's drawn flux.
enum scalar_at : std::size_t { s_stable, s_source_total, scalars_fixed = 4 };

// The kinds of term a sum batch reads (terms_kernel).
enum term_kind : std::int64_t {
    t_content,    // F[cell] * volume[cell] at the non-SOLID cells, in order
    t_room,       // weight * ((F[low] or 0) + (F[high] or 0)) at an intake's faces
    t_domain,     // np.where(mask, adv, 0.0) at the domain faces of lines(d)
    t_vent,       // np.where(mask, adv, 0.0) over a whole face field
    t_obstacle0,  // the deposition through direction 0's interior faces
    t_obstacle1,  // the deposition through direction 1's interior faces
    t_surface,    // the deposition through the domain faces booked to a slot
    t_source,     // rate * volume over the whole field
    t_weight      // |flux| at an intake's faces, kept as the intake's weights
};

// A segment of a batch, as the terms kernel reads it: eight words.
enum segment_at : std::size_t {
    seg_kind,
    seg_d,
    seg_which,
    seg_first,
    seg_count,
    seg_index,
    seg_weight,
    seg_class,  // the class whose arrays the segment reads
    segment_words = 8
};

// What a terms kernel reads besides its segments: the field F is the step's
// start field for batch A and its output for batch C.
constexpr std::int64_t no_cell = -1;

// ---------------------------------------------------------------------------
// What the kernels read, by value.

struct grid_args {
    device_layout<2> f;
    const double* volume;
    const std::int64_t* fluid;
    const std::int64_t* solid;
    const double* widths[2];
    const double* area[2];
    const double* unit[2];
    const std::int64_t* live[2];
    const std::int64_t* inner[2];
    const std::int64_t* solid_low[2];
    const std::int64_t* solid_high[2];
    const double* reach_low[2];
    const double* reach_high[2];
    const double* weights[2][6];
    const std::int64_t* line_face[2];
    const std::int64_t* live_cells;
};

struct class_args {
    double* inflow[2];
    double* velocity[2];
    double* flux[2];
    double* deposit[2];
    double* deposit_dt[2];
    double* conductance[2];
    double* deposit_cell;
    double* rate;
    double* dt_rate;
    const std::int64_t* settles;
    const double* drift[2];
    const std::int64_t* vent_flag[2];
    const std::int64_t* vent_live[2];
    double* scalars;
    double* budget;
    const std::int64_t* air_table;  // per air: discharge first and count per direction
    const double* passed;
    std::int64_t airs;
    const std::int64_t* index;
    double* weights;
    bool has_source;
    bool has_drift;
    bool vents;
    double settling;
    double diffusion;
};

struct keys_args {
    double cfl;
    double tol;
    double limit;
    double share;
    double horizon;
    double schmidt;
    std::int64_t cap;
    bool turbulent;
    bool upwind;
    int k;
};

struct batch_args {
    detail::plan_view plan;
    const std::int64_t* segments;
    std::int64_t count;
    double* terms;
};

struct step_args {
    grid_args g;
    class_args q;
    keys_args keys;
    const double* c;
    double* out;
    double* start;
    double* c_star;
    double* adv[2];
    double* a_p;
    double* b;
    double* r;
    double* next;
    const double* nu_faces[2];
    std::int64_t* words;
    double* reals;
    unsigned* counters;
    double* partials;
    double* report;
    // The classes-together step's: the field as the step found it, and the
    // budget (null in prompt 101's step).
    double* held;
    double* saved;
    batch_args a;
    batch_args bb;
    batch_args c_batch;
    detail::plan_view leftover;
    cudaGraphConditionalHandle go;
    cudaGraphConditionalHandle solve;
    cudaGraphConditionalHandle loop;
    cudaGraphConditionalHandle met;
};

// ---------------------------------------------------------------------------
// Indexing, the CPU core's layout read through device_layout.

__device__ __forceinline__ std::size_t thread_index() {
    return blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
}

// A face's position along d, 0 to n_d, in the face field normal to d.
__device__ __forceinline__ std::size_t face_position(const device_layout<2>& f, int d,
                                                     std::size_t face) {
    return (face / f.cell_stride[d]) % (f.cells[d] + 1);
}

// The cell whose low face normal to d is `face`: layout::low_face inverted.
__device__ __forceinline__ std::size_t cell_above(const device_layout<2>& f, int d,
                                                  std::size_t face) {
    const std::size_t s = f.cell_stride[d];
    return face - (face / (s * (f.cells[d] + 1))) * s;
}

__device__ __forceinline__ mask as_mask(std::int64_t word) { return static_cast<mask>(word); }

// A word another block of the grid wrote, read past the multiprocessor's L1.
__device__ __forceinline__ std::int64_t read_word(const std::int64_t* p) {
    return static_cast<std::int64_t>(__ldcg(reinterpret_cast<const long long*>(p)));
}

// The infinity a stable step of no motion is, by its bits.
constexpr std::uint64_t infinity_bits = 0x7ff0000000000000ULL;

// ---------------------------------------------------------------------------
// The interval's kernels.

// The face eddy viscosity: the harmonic mean of the two cells' nu_t (SOLID
// cells at zero) on each interior face, zero on the domain faces.
__global__ void nu_faces_kernel(grid_args g, const double* nu, double* nu0, double* nu1) {
    const std::size_t at = thread_index();
    const std::size_t f0 = g.f.face_count[0];
    if (at >= f0 + g.f.face_count[1]) {
        return;
    }
    const int d = at < f0 ? 0 : 1;
    const std::size_t face = d == 0 ? at : at - f0;
    double* out = d == 0 ? nu0 : nu1;
    const std::size_t p = face_position(g.f, d, face);
    if (p == 0 || p == g.f.cells[d]) {
        out[face] = 0.0;
        return;
    }
    const std::size_t high = cell_above(g.f, d, face);
    const std::size_t low = high - g.f.cell_stride[d];
    out[face] = cfdcore::transport::harmonic_mean(nu[low], nu[high], g.reach_low[d][p - 1],
                                                  g.reach_high[d][p - 1]);
}

// SOLID cells' eddy viscosity at zero (`_check_eddy_viscosity`), in place.
__global__ void nu_cells_kernel(grid_args g, double* nu) {
    const std::size_t i = thread_index();
    if (i < g.f.cell_count) {
        nu[i] = cfdcore::transport::start_value(as_mask(g.fluid[i]), nu[i]);
    }
}

// A class's face quantities: the advecting velocity, its volume flux, the
// deposition per face (in place over the uploaded velocities) and the
// conductance.
__global__ void class_faces_kernel(grid_args g, class_args q, keys_args keys,
                                   const double* faces0, const double* faces1,
                                   const double* nu0, const double* nu1) {
    const std::size_t at = thread_index();
    const std::size_t f0 = g.f.face_count[0];
    if (at >= f0 + g.f.face_count[1]) {
        return;
    }
    const int d = at < f0 ? 0 : 1;
    const std::size_t face = d == 0 ? at : at - f0;
    const bool vertical = d == 1;
    const double air = d == 0 ? faces0[face] : faces1[face];
    const double velocity = cfdcore::transport::advecting_velocity(
        as_mask(q.vent_live[d][face]), air, vertical,
        lanes::mask_of(vertical && q.settles[face] != 0), q.settling, q.has_drift,
        as_mask(g.inner[d][face]), q.has_drift ? q.drift[d][face] : 0.0);
    q.velocity[d][face] = velocity;
    q.flux[d][face] = velocity * g.area[d][face];
    q.deposit[d][face] = q.deposit[d][face] * g.area[d][face];
    const double nu = d == 0 ? nu0[face] : nu1[face];
    q.conductance[d][face] =
        keys.turbulent
            ? cfdcore::transport::face_conductance(true, q.diffusion, nu, keys.schmidt,
                                                   g.unit[d][face])
            : cfdcore::transport::face_conductance(false, q.diffusion, 0.0, 0.0,
                                                   g.unit[d][face]);
}

// A class's cell quantities: the deposition per cell, and the stable step's
// rate, whose largest is kept by its bits (every rate is at least +0.0, so
// the bits order as the values do; a NaN is left out, as `kept > worst` leaves
// it).
__global__ void class_cells_kernel(grid_args g, class_args q, std::int64_t* words) {
    const std::size_t i = thread_index();
    if (i >= g.f.cell_count) {
        return;
    }
    const std::size_t w = g.f.low_face(0, i);
    const std::size_t low = g.f.low_face(1, i);
    const std::size_t high = low + g.f.cell_stride[1];
    double sum = q.deposit[0][w] + q.deposit[0][w + 1];
    double rate =
        scalar::np_maximum(std::fabs(q.velocity[0][w]), std::fabs(q.velocity[0][w + 1])) /
        g.widths[0][g.f.position(0, i)];
    sum = sum + q.deposit[1][low];
    sum = sum + q.deposit[1][high];
    rate = rate +
           scalar::np_maximum(std::fabs(q.velocity[1][low]), std::fabs(q.velocity[1][high])) /
               g.widths[1][g.f.position(1, i)];
    const mask fluid = as_mask(g.fluid[i]);
    q.deposit_cell[i] = lanes::keep(fluid, sum);
    const double kept = lanes::keep(fluid, rate);
    if (kept > 0.0) {
        atomicMax(reinterpret_cast<unsigned long long*>(&words[w_worst]),
                  static_cast<unsigned long long>(CFDCORE_BIT_CAST(std::uint64_t, kept)));
    }
}

// The interval's close: the stable step from the largest rate, the source's
// total and each recirculation's drawn flux from the interval batch.
__global__ void interval_close_kernel(class_args q, keys_args keys, std::int64_t* words,
                                      const double* results) {
    const double worst = CFDCORE_BIT_CAST(double, words[w_worst]);
    q.scalars[s_stable] =
        worst == 0.0 ? CFDCORE_BIT_CAST(double, infinity_bits) : keys.cfl / worst;
    words[w_worst] = 0;
    std::int64_t at = 0;
    q.scalars[s_source_total] = 0.0;
    if (q.has_source) {
        q.scalars[s_source_total] = results[at++];
    }
    for (std::int64_t air = 0; air < q.airs; ++air) {
        double drawn = results[at++];
        drawn = drawn + results[at++];
        q.scalars[scalars_fixed + air] = drawn;
    }
}

// The step's per-face deposition and per-cell source rate times dt.
__global__ void set_step_kernel(grid_args g, class_args q, const double* reals) {
    const std::size_t at = thread_index();
    const double dt = reals[r_dt];
    const std::size_t f0 = g.f.face_count[0];
    if (at < f0) {
        q.deposit_dt[0][at] = q.deposit[0][at] * dt;
    } else if (at < f0 + g.f.face_count[1]) {
        q.deposit_dt[1][at - f0] = q.deposit[1][at - f0] * dt;
    }
    if (q.has_source && at < g.f.cell_count) {
        q.dt_rate[at] = dt * q.rate[at];
    }
}

// ---------------------------------------------------------------------------
// The sums' terms.

// Term t (below the segment's count) of the segment `seg` of a batch, from the
// field F (the step's start field for batch A, its output for batch C) and the
// advective fluxes. A weight's term (the interval batch) is kept as the
// intake's weight as well.
__device__ __forceinline__ double term_at(const grid_args& g, const class_args& q,
                                          const std::int64_t* seg, const double* field,
                                          const double* adv0, const double* adv1,
                                          std::int64_t t) {
    const double* adv[2] = {adv0, adv1};
    const auto kind = static_cast<term_kind>(seg[seg_kind]);
    const int d = static_cast<int>(seg[seg_d]);
    const std::int64_t which = seg[seg_which];
    const std::int64_t* index = q.index + seg[seg_index];
    double term = 0.0;
    switch (kind) {
        case t_content: {
            const std::int64_t cell = g.live_cells[t];
            term = field[cell] * g.volume[cell];
            break;
        }
        case t_room: {
            const std::int64_t low = index[t];
            const std::int64_t high = index[seg[seg_count] + t];
            const double room =
                (low == no_cell ? 0.0 : field[low]) + (high == no_cell ? 0.0 : field[high]);
            term = q.weights[seg[seg_weight] + t] * room;
            break;
        }
        case t_domain: {
            const std::size_t face =
                static_cast<std::size_t>(g.line_face[d][t]) +
                (which >= 2 ? g.f.cells[d] * g.f.cell_stride[d] : 0);
            const double flux = q.flux[d][face];
            const bool inward_low = which == 0 && flux > 0.0;
            const bool outward_low = which == 1 && flux < 0.0;
            const bool inward_high = which == 2 && flux < 0.0;
            const bool outward_high = which == 3 && flux > 0.0;
            term = lanes::select(
                lanes::mask_of(inward_low || outward_low || inward_high || outward_high),
                adv[d][face], 0.0);
            break;
        }
        case t_vent: {
            const auto face = static_cast<std::size_t>(t);
            const double flux = q.flux[d][face];
            const mask vent = as_mask(q.vent_flag[d][face]);
            const mask positive = lanes::mask_of(flux > 0.0);
            const mask negative = lanes::mask_of(flux < 0.0);
            const mask low = as_mask(g.solid_low[d][face]);
            const mask high = as_mask(g.solid_high[d][face]);
            const mask m = which == 0   ? (vent & low & positive)
                           : which == 1 ? (vent & high & negative)
                           : which == 2 ? (vent & high & positive)
                                        : (vent & low & negative);
            term = lanes::select(m, adv[d][face], 0.0);
            break;
        }
        case t_obstacle0: {
            const std::size_t inner = g.f.cells[0] - 1;
            const std::size_t row = static_cast<std::size_t>(t) / inner;
            const std::size_t m = static_cast<std::size_t>(t) % inner;
            const std::size_t cell = row * g.f.cell_stride[1] + m;
            const std::size_t face = g.f.low_face(0, cell) + 1;
            term = cfdcore::transport::deposition_term(q.deposit_dt[0][face], field[cell],
                                                       field[cell + 1]);
            break;
        }
        case t_obstacle1: {
            const std::size_t cell = g.f.cell_stride[1] + static_cast<std::size_t>(t);
            const std::size_t face = g.f.low_face(1, cell);
            term = cfdcore::transport::deposition_term(
                q.deposit_dt[1][face], field[cell - g.f.cell_stride[1]], field[cell]);
            break;
        }
        case t_surface: {
            const std::int64_t face = index[t];
            const std::int64_t cell = index[seg[seg_count] + t];
            term = which == 0
                       ? cfdcore::transport::deposition_term(q.deposit_dt[d][face], 0.0,
                                                             field[cell])
                       : cfdcore::transport::deposition_term(q.deposit_dt[d][face],
                                                             field[cell], 0.0);
            break;
        }
        case t_source:
            term = q.rate[t] * g.volume[t];
            break;
        case t_weight: {
            term = std::fabs(q.flux[d][index[t]]);
            q.weights[seg[seg_weight] + t] = term;
            break;
        }
    }
    return term;
}

// One batch's terms, one thread per term: blockIdx.y is the segment.
__global__ void terms_kernel(grid_args g, class_args q, batch_args batch, const double* field,
                             const double* adv0, const double* adv1) {
    const std::int64_t* seg = batch.segments + blockIdx.y * segment_words;
    const auto t = static_cast<std::int64_t>(thread_index());
    if (t >= seg[seg_count]) {
        return;
    }
    batch.terms[seg[seg_first] + t] = term_at(g, q, seg, field, adv0, adv1, t);
}

// ---------------------------------------------------------------------------
// The step's work, element by element. Each function below is one kernel's
// work for one class: prompt 101's step graph launches it for one class, its
// decisions set the graph's conditional nodes; the classes-together step
// launches it for every class at once, a class per grid row, its decisions
// written to the class's words (transport_internal.cuh). `Set` is where a
// decision goes.

// The chunk's report cleared: no refusal, no record.
__global__ void reset_kernel(double* report) {
    report[rep_code] = 0.0;
    report[rep_class] = 0.0;
    report[rep_taken] = 0.0;
    report[rep_value] = 0.0;
    report[rep_other] = 0.0;
}

// The field a step starts from, SOLID cells at zero, and the checks: a value
// not finite (read before the SOLID cells are zeroed), then the step against
// the class's stable step. The last block decides and, on a refusal, sets the
// report. A step after a refusal in its chunk does nothing. With `together`
// the field as found is kept in `held` and the budget in `saved`, so that the
// classes-together step can undo the step of a class after one that fails.
template <bool together, typename Set>
__device__ __forceinline__ void copy_check_body(const step_args& a, const Set& set) {
    const std::size_t i = thread_index();
    int bad = 0;
    if (i < a.g.f.cell_count) {
        const double value = a.c[i];
        bad = !cfdcore::transport::is_finite(value);
        a.start[i] = cfdcore::transport::start_value(as_mask(a.g.fluid[i]), value);
        if constexpr (together) {
            a.held[i] = value;
        }
    }
    if (__syncthreads_or(bad) && threadIdx.x == 0) {
        atomicOr(reinterpret_cast<unsigned long long*>(&a.words[w_bad]), 1ULL);
    }
    if (!detail::last_block(&a.counters[0]) || threadIdx.x != 0) {
        return;
    }
    const bool any_bad = read_word(&a.words[w_bad]) != 0;
    a.words[w_bad] = 0;
    unsigned go = 0;
    const double dt = a.reals[r_dt];
    const double stable = a.q.scalars[s_stable];
    if (a.report[rep_code] != 0.0) {
        go = 0;
    } else if (any_bad) {
        a.report[rep_code] = static_cast<double>(host::status::field_not_finite);
        a.report[rep_class] = a.keys.k;
    } else if (!(dt <= stable)) {
        // Written as "not dt <= limit", as the reference writes it.
        a.report[rep_code] = static_cast<double>(host::status::dt_above_stable);
        a.report[rep_class] = a.keys.k;
        a.report[rep_value] = dt;
        a.report[rep_other] = stable;
    } else {
        go = 1;
    }
    if constexpr (together) {
        for (std::size_t b = 0; b < budget_size; ++b) {
            a.saved[b] = a.q.budget[b];
        }
    }
    set(go);
}

__global__ void copy_check_kernel(step_args a) {
    copy_check_body<false>(a, [&](unsigned go) { cudaGraphSetConditional(a.go, go); });
}

// The initial content, booked once, and each recirculating discharge's inflow
// value: the flux-weighted mean of the cells its intake draws from, in the
// field the step starts from, times the fraction it passes. By the threads of
// one block; the discharges are written air by air, in order, so a face two of
// them name carries the later one's value, as on the host.
__device__ __forceinline__ void recirculate_body(const step_args& a) {
    __shared__ double value;
    const double* results = a.a.plan.results;
    if (threadIdx.x == 0 && a.q.budget[b_initial_set] == 0.0) {
        a.q.budget[b_initial] = results[0];
        a.q.budget[b_initial_set] = 1.0;
    }
    for (std::int64_t air = 0; air < a.q.airs; ++air) {
        if (threadIdx.x == 0) {
            const double drawn = a.q.scalars[scalars_fixed + air];
            double carried = 0.0;
            if (drawn > 0.0) {
                double total = results[1 + 2 * air];
                total = total + results[2 + 2 * air];
                carried = total / drawn;
            }
            value = a.q.passed[air] * carried;
        }
        __syncthreads();
        const std::int64_t* table = a.q.air_table + 4 * air;
        for (int d = 0; d < 2; ++d) {
            const std::int64_t* faces = a.q.index + table[2 * d];
            for (std::int64_t m = threadIdx.x; m < table[2 * d + 1]; m += blockDim.x) {
                a.q.inflow[d][faces[m]] = value;
            }
        }
        __syncthreads();
    }
}

__global__ void recirculate_kernel(step_args a) { recirculate_body(a); }

// The advective flux through face `at` of both directions' faces (direction
// 0's first): the boundary faces' upwind value, the interior faces' limited
// QUICK (or upwind) value, a vent face's value in place of the scheme's.
__device__ __forceinline__ void flux_at(const step_args& a, std::size_t at) {
    const device_layout<2>& f = a.g.f;
    const std::size_t f0 = f.face_count[0];
    const int d = at < f0 ? 0 : 1;
    const std::size_t face = d == 0 ? at : at - f0;
    const std::size_t s = f.cell_stride[d];
    const std::size_t n = f.cells[d];
    const std::size_t p = face_position(f, d, face);
    const double* c = a.start;
    const double* flux = a.q.flux[d];
    const double* inflow = a.q.inflow[d];
    const double volume_flux = flux[face];
    double out = 0.0;
    if (p == 0) {
        out = volume_flux * scalar::low_boundary_node(volume_flux, inflow[face],
                                                      c[cell_above(f, d, face)]);
    } else if (p == n) {
        out = volume_flux * scalar::high_boundary_node(volume_flux, inflow[face],
                                                       c[cell_above(f, d, face - s)]);
    } else {
        const std::size_t high_cell = cell_above(f, d, face);
        const std::size_t low_cell = high_cell - s;
        const double low = c[low_cell];
        const double high = c[high_cell];
        const std::size_t q = p - 1;
        if (a.keys.upwind) {
            out = scalar::upwind_face_flux(volume_flux, low, high);
        } else {
            const std::size_t low_end = face - p * s;
            const std::size_t high_end = face + (n - p) * s;
            const bool at_low = q == 0;
            const bool at_high = q + 2 == n;
            const double below = at_low ? scalar::low_boundary_node(flux[low_end],
                                                                    inflow[low_end], low)
                                        : c[low_cell - s];
            const double above = at_high ? scalar::high_boundary_node(flux[high_end],
                                                                      inflow[high_end], high)
                                         : c[high_cell + s];
            const mask solid_below = at_low ? lanes::none : as_mask(a.g.solid[low_cell - s]);
            const mask solid_above = at_high ? lanes::none : as_mask(a.g.solid[high_cell + s]);
            const double* const* w = a.g.weights[d];
            out = scalar::quick_face_flux(volume_flux, low, high, below, above, solid_below,
                                          solid_above, w[0][q], w[1][q], w[2][q], w[3][q],
                                          w[4][q], w[5][q]);
        }
        if (a.q.vents && a.q.vent_flag[d][face] != 0) {
            out = scalar::vent_face_flux(volume_flux, a.g.solid[low_cell] != 0,
                                         a.g.solid[high_cell] != 0, inflow[face], low, high);
        }
    }
    a.adv[d][face] = out;
}

__global__ void flux_kernel(step_args a) {
    const std::size_t at = thread_index();
    if (at < a.g.f.face_count[0] + a.g.f.face_count[1]) {
        flux_at(a, at);
    }
}

// The explicit update and the source at cell i, SOLID cells at zero.
__device__ __forceinline__ void update_at(const step_args& a, std::size_t i) {
    const std::size_t w = a.g.f.low_face(0, i);
    const std::size_t low = a.g.f.low_face(1, i);
    double divergence = cfdcore::transport::divergence_start(a.adv[0][w + 1], a.adv[0][w]);
    divergence = cfdcore::transport::add_divergence(
        divergence, a.adv[1][low + a.g.f.cell_stride[1]], a.adv[1][low]);
    double value = cfdcore::transport::explicit_value(a.start[i], a.reals[r_dt], divergence,
                                                      a.g.volume[i]);
    if (a.q.has_source) {
        value = cfdcore::transport::add_source(value, a.q.dt_rate[i]);
    }
    a.c_star[i] = cfdcore::transport::start_value(as_mask(a.g.fluid[i]), value);
}

__global__ void update_kernel(step_args a) {
    const std::size_t i = thread_index();
    if (i < a.g.f.cell_count) {
        update_at(a, i);
    }
}

// The step's source, inflow and outflow booked in the reference's order, the
// particles supplied and the step's leftover bound; a bound that is negative
// or NaN is refused after the booking, as the reference refuses it. Returns
// whether the solve runs. One thread.
__device__ __forceinline__ unsigned book_body(const step_args& a) {
    const double dt = a.reals[r_dt];
    double* b = a.q.budget;
    const double* r = a.bb.plan.results;
    if (a.q.has_source) {
        b[b_source] = b[b_source] + a.q.scalars[s_source_total] * dt;
    }
    double inflow = r[0] - r[1];
    double outflow = -r[2] + r[3];
    inflow = inflow + r[4];
    inflow = inflow - r[5];
    outflow = outflow - r[6];
    outflow = outflow + r[7];
    if (a.q.vents) {
        double into = r[8] - r[9];
        double out = r[10] - r[11];
        into = into + r[12];
        into = into - r[13];
        out = out + r[14];
        out = out - r[15];
        inflow = inflow + into;
        outflow = outflow + out;
    }
    b[b_inflow] = b[b_inflow] + inflow * dt;
    b[b_outflow] = b[b_outflow] + outflow * dt;
    const double supplied = b[b_initial] + b[b_inflow] + b[b_source];
    const double bound = a.keys.share * a.keys.limit * supplied * dt / a.keys.horizon;
    a.reals[r_supplied] = supplied;
    a.reals[r_bound] = bound;
    unsigned solve = 1;
    // Written as "not >= 0" so that a NaN bound is refused as well.
    if (!(bound >= 0.0)) {
        a.report[rep_code] = static_cast<double>(host::status::bound_negative_or_nan);
        a.report[rep_class] = a.keys.k;
        a.report[rep_value] = bound;
        solve = 0;
    }
    return solve;
}

__global__ void book_kernel(step_args a) { cudaGraphSetConditional(a.solve, book_body(a)); }

// The implicit system's set-up (`implicit_system`): the diagonal and the
// right-hand side, whether any cell's diagonal has a non-zero extra term, and
// the stop, the tolerance times the largest |b| (a NaN where any is NaN). The
// last block sets the solve's state and decides: the loop runs when the system
// diffuses.
template <typename Set>
__device__ __forceinline__ void setup_body(const step_args& a, const Set& set) {
    const std::size_t i = thread_index();
    double magnitude = 0.0;
    int any = 0;
    if (i < a.g.f.cell_count) {
        const std::size_t w = a.g.f.low_face(0, i);
        const std::size_t low = a.g.f.low_face(1, i);
        double extra = a.q.conductance[0][w] + a.q.conductance[0][w + 1];
        extra = extra + a.q.conductance[1][low];
        extra = extra + a.q.conductance[1][low + a.g.f.cell_stride[1]];
        extra = extra + a.q.deposit_cell[i];
        any = extra != 0.0;
        const double over_dt = a.g.volume[i] / a.reals[r_dt];
        a.a_p[i] = scalar::system_diagonal(over_dt, extra);
        const double bi = scalar::system_rhs(over_dt, a.c_star[i]);
        a.b[i] = bi;
        magnitude = std::fabs(bi);
    }
    if (__syncthreads_or(any) && threadIdx.x == 0) {
        atomicOr(reinterpret_cast<unsigned long long*>(&a.words[w_any]), 1ULL);
    }
    const double block = detail::block_largest(magnitude);
    if (threadIdx.x == 0) {
        a.partials[blockIdx.x] = block;
    }
    if (!detail::last_block(&a.counters[1])) {
        return;
    }
    double largest = 0.0;
    for (unsigned k = threadIdx.x; k < gridDim.x; k += blockDim.x) {
        largest = detail::larger(largest, __ldcg(&a.partials[k]));
    }
    __syncthreads();
    largest = detail::block_largest(largest);
    if (threadIdx.x != 0) {
        return;
    }
    const bool diffuses = read_word(&a.words[w_any]) != 0;
    a.words[w_any] = 0;
    a.words[w_diffuses] = diffuses;
    a.words[w_sweeps] = 0;
    a.words[w_converged] = 0;
    a.words[w_id] = 0;
    a.words[w_formed] = 0;
    a.words[w_sums] = 0;
    a.reals[r_leftover] = 0.0;
    a.reals[r_stop] = a.keys.tol * largest;
    set(diffuses ? 1u : 0u);
}

__global__ void setup_kernel(step_args a) {
    setup_body(a, [&](unsigned loop) { cudaGraphSetConditional(a.loop, loop); });
}

// The iterate the solve is at after `sweeps` sweeps, and the field the next
// sweep writes: C* itself first, then `out` and the scratch in turn, so that
// no sweep copies a field (the CPU core's `jacobi`).
__device__ __forceinline__ const double* iterate(const step_args& a, std::int64_t sweeps) {
    return sweeps == 0 ? a.c_star : ((sweeps & 1) != 0 ? a.out : a.next);
}
__device__ __forceinline__ double* next_iterate(const step_args& a, std::int64_t sweeps) {
    return (sweeps & 1) == 0 ? a.out : a.next;
}

// One Jacobi sweep at cell i: the residual of the iterate into r and the next
// iterate, a missing neighbour read as +0.0, the row of zeros of the CPU core.
__device__ __forceinline__ double sweep_cell(const step_args& a, std::size_t i,
                                             std::int64_t sweeps) {
    const double* x = iterate(a, sweeps);
    double* next = next_iterate(a, sweeps);
    const device_layout<2>& f = a.g.f;
    const std::size_t i0 = f.position(0, i);
    const std::size_t j = f.position(1, i);
    const std::size_t s1 = f.cell_stride[1];
    const double x_west = i0 > 0 ? x[i - 1] : 0.0;
    const double x_east = i0 + 1 < f.cells[0] ? x[i + 1] : 0.0;
    const double x_south = j > 0 ? x[i - s1] : 0.0;
    const double x_north = j + 1 < f.cells[1] ? x[i + s1] : 0.0;
    const std::size_t w = f.low_face(0, i);
    const std::size_t low = f.low_face(1, i);
    const double* g0 = a.q.conductance[0];
    const double* g1 = a.q.conductance[1];
    double sum = scalar::neighbour_terms(g0[w + 1], x_east, g0[w], x_west);
    sum = scalar::add_neighbours(sum, g1[low + s1], x_north, g1[low], x_south);
    const mask fluid = as_mask(a.g.fluid[i]);
    const double r = scalar::stencil_residual(a.b[i], sum, a.a_p[i], x[i], fluid);
    a.r[i] = r;
    next[i] = scalar::jacobi_next(x[i], r, a.a_p[i], fluid);
    return r;
}

// The solve's decision after a residual (the CPU core's `jacobi`): the stop
// holds when the max-norm stop held and the leftover met its bound;
// otherwise, at the cap the solve ends, and below it the sweep is counted and
// the next iterate becomes the iterate. Returns whether the loop goes on.
__device__ __forceinline__ unsigned decide(const step_args& a) {
    std::int64_t* w = a.words;
    unsigned go = 0;
    if (w[w_met] != 0 && w[w_accepted] != 0) {
        w[w_converged] = 1;
    } else if (w[w_sweeps] >= a.keys.cap) {
        go = 0;
    } else {
        w[w_sweeps] = w[w_sweeps] + 1;
        go = 1;
    }
    return go;
}

// The leftover of the last residual (ADR-016): dt times the pairwise sum of
// the residual, formed in the reference's order; counted, and tested against
// the step's bound.
__device__ __forceinline__ void form_leftover(const step_args& a, double sum) {
    const double leftover = a.reals[r_dt] * sum;
    a.reals[r_leftover] = leftover;
    a.words[w_formed] = a.words[w_id];
    a.words[w_sums] = a.words[w_sums] + 1;
    a.words[w_accepted] = std::fabs(leftover) <= a.reals[r_bound];
}

// --- The unfused form: prompt 100's components composed.

__global__ void sweep_kernel(step_args a) {
    const std::size_t i = thread_index();
    if (i < a.g.f.cell_count) {
        sweep_cell(a, i, a.words[w_sweeps]);
    }
}

// The max-norm test on the maximum plan's result: the residual counted, and
// the leftover's conditional body entered when the stop holds.
__global__ void test_kernel(step_args a) {
    a.words[w_id] = a.words[w_id] + 1;
    const bool met = a.reals[r_largest] <= a.reals[r_stop];
    a.words[w_met] = met;
    a.words[w_accepted] = 0;
    cudaGraphSetConditional(a.met, met ? 1u : 0u);
}

// The leftover from the pairwise plan's result.
__global__ void leftover_kernel(step_args a) { form_leftover(a, a.leftover.results[0]); }

__global__ void decide_kernel(step_args a) { cudaGraphSetConditional(a.loop, decide(a)); }

// --- The fused form: one kernel an iteration.

// The sweep and each block's largest |r|, the blocks combined by the last
// block to finish, which counts the residual, forms the leftover itself (the
// pairwise plan by its threads) when the max-norm stop holds, and decides.
// `unrolled` is the form of a node in the unrolled prefix of the solve (the
// `unrolled` Jacobi form): the node returns at once when the solve has ended,
// that is when the system does not diffuse or a residual was counted that did
// not continue (`decide` counts a sweep only when it continues, so w_id exceeds
// w_sweeps by one exactly then). Every thread of every block reads the same
// words, which no block of this launch writes before all have read them (the
// last block to finish writes them), so the nodes after the end do nothing.
template <bool unrolled, typename Set>
__device__ __forceinline__ void fused_body(const step_args& a, const Set& set) {
    if constexpr (unrolled) {
        if (a.words[w_diffuses] == 0 || a.words[w_id] > a.words[w_sweeps]) {
            return;
        }
    }
    const std::size_t i = thread_index();
    const std::int64_t sweeps = a.words[w_sweeps];
    double magnitude = 0.0;
    if (i < a.g.f.cell_count) {
        magnitude = detail::larger(0.0, std::fabs(sweep_cell(a, i, sweeps)));
    }
    const double block = detail::block_largest(magnitude);
    if (threadIdx.x == 0) {
        a.partials[blockIdx.x] = block;
    }
    if (!detail::last_block(&a.counters[2])) {
        return;
    }
    __shared__ bool met;
    double largest = 0.0;
    for (unsigned k = threadIdx.x; k < gridDim.x; k += blockDim.x) {
        largest = detail::larger(largest, __ldcg(&a.partials[k]));
    }
    __syncthreads();
    largest = detail::block_largest(largest);
    if (threadIdx.x == 0) {
        a.reals[r_largest] = largest;
        a.words[w_id] = a.words[w_id] + 1;
        met = largest <= a.reals[r_stop];
        a.words[w_met] = met;
        a.words[w_accepted] = 0;
    }
    __syncthreads();
    if (met) {
        const double* r = a.r;
        detail::pairwise_in_block(a.leftover, [r](std::int64_t k) { return __ldcg(&r[k]); });
        if (threadIdx.x == 0) {
            form_leftover(a, a.leftover.results[0]);
        }
    }
    if (threadIdx.x == 0) {
        set(decide(a));
    }
}

template <bool unrolled>
__global__ void fused_kernel(step_args a) {
    fused_body<unrolled>(a, [&](unsigned go) { cudaGraphSetConditional(a.loop, go); });
}

// --- After the loop.

// The leftover of the last residual if it was not formed from it (the
// acceptance's `final`), by the threads of one block.
__device__ __forceinline__ void final_body(const step_args& a) {
    if (a.words[w_diffuses] == 0 || a.words[w_formed] == a.words[w_id]) {
        return;
    }
    const double* r = a.r;
    detail::pairwise_in_block(a.leftover, [r](std::int64_t k) { return r[k]; });
    if (threadIdx.x == 0) {
        form_leftover(a, a.leftover.results[0]);
    }
}

__global__ void final_kernel(step_args a) { final_body(a); }

// The iterate the solve returns into `out` at cell i where it is not already
// there: C* when the system does not diffuse or no sweep was made, the scratch
// after an even count of sweeps.
__device__ __forceinline__ void finish_at(const step_args& a, std::size_t i) {
    const bool diffuses = a.words[w_diffuses] != 0;
    const double* x = diffuses ? iterate(a, a.words[w_sweeps]) : a.c_star;
    if (x != a.out) {
        a.out[i] = x[i];
    }
}

__global__ void finish_kernel(step_args a) {
    const std::size_t i = thread_index();
    if (i < a.g.f.cell_count) {
        finish_at(a, i);
    }
}

// The booking after the solve, in the reference's order: the leftover, the
// deposition (the obstacles, then the floor, the ceiling and the walls), the
// current content; the record; the breach test against the particles supplied.
// One thread.
__device__ __forceinline__ void close_body(const step_args& a) {
    double* b = a.q.budget;
    const double* r = a.c_batch.plan.results;
    const bool diffuses = a.words[w_diffuses] != 0;
    const double leftover = diffuses ? a.reals[r_leftover] : 0.0;
    b[b_leftover] = b[b_leftover] + leftover;
    double obstacle = r[0];
    obstacle = obstacle + r[1];
    b[b_deposited + host::obstacle_slot] = b[b_deposited + host::obstacle_slot] + obstacle;
    for (std::size_t s = 0; s < 3; ++s) {
        const double* sums = r + 2 + 4 * s;
        double total = sums[0];
        total = total + sums[1];
        total = total + sums[2];
        total = total + sums[3];
        b[b_deposited + s] = b[b_deposited + s] + total;
    }
    b[b_current] = r[14];
    b[b_current_set] = 1.0;
    const auto taken = static_cast<std::size_t>(a.report[rep_taken]);
    double* record = a.report + report_head + taken * record_size;
    const double supplied = a.reals[r_supplied];
    record[rec_sweeps] = diffuses ? static_cast<double>(a.words[w_sweeps]) : 0.0;
    record[rec_converged] = diffuses ? static_cast<double>(a.words[w_converged]) : 1.0;
    record[rec_leftover] = leftover;
    record[rec_bound] = a.reals[r_bound];
    record[rec_accumulated] = b[b_leftover];
    record[rec_supplied] = supplied;
    record[rec_sums] = diffuses ? static_cast<double>(a.words[w_sums]) : 0.0;
    a.report[rep_taken] = static_cast<double>(taken + 1);
    if (b[b_leftover] != 0.0 && std::fabs(b[b_leftover]) >= a.keys.limit * supplied) {
        a.report[rep_code] = static_cast<double>(host::status::breach);
        a.report[rep_class] = a.keys.k;
    }
}

__global__ void close_kernel(step_args a) { close_body(a); }

// ---------------------------------------------------------------------------
// The classes-together step (prompt 102): the work above for every class in
// one launch, class k's on grid row k (blockIdx.y) or by thread or block k of
// a one-block kernel, its arguments `all[k]`. A class's kernels return at once
// once it has not taken the step (w_go), its solve does not run (w_solve) or
// its solve has stopped (w_loop), so that each class's work, sweeps and bits
// are its own step's. No kernel runs while the march has stopped (`run`).

// The last block of a whole launch of `total` blocks, as detail::last_block
// finds the last of a grid row.
__device__ inline bool last_of(unsigned* counter, unsigned total) {
    __shared__ bool last;
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        const unsigned arrived = atomicAdd(counter, 1u);
        last = arrived + 1 == total;
        if (last) {
            *counter = 0;
        }
    }
    __syncthreads();
    if (last) {
        __threadfence();
    }
    return last;
}

// Whether any class's solve sweeps again.
__device__ inline unsigned any_loop(const step_args* all, std::int64_t classes) {
    for (std::int64_t k = 0; k < classes; ++k) {
        if (read_word(&all[k].words[w_loop]) != 0) {
            return 1u;
        }
    }
    return 0u;
}

// The copies and their checks. The last block of the launch stops the classes
// after the first one refused: the CPU core's march stops in that class, so a
// class after it takes no step.
__global__ void copy_check_together(const step_args* all, together_control c) {
    if (*c.run == 0) {
        return;
    }
    const step_args& a = all[blockIdx.y];
    copy_check_body<true>(a, [&](unsigned go) { a.words[w_go] = go; });
    if (!last_of(&c.counters[t_copy], gridDim.x * gridDim.y) || threadIdx.x != 0) {
        return;
    }
    bool refused = false;
    for (std::int64_t k = 0; k < c.classes; ++k) {
        if (refused) {
            all[k].words[w_go] = 0;
        } else {
            refused = __ldcg(&all[k].report[rep_code]) != 0.0;
        }
    }
}

// A batch's leaves with their terms formed as they are read, one leaf per
// thread: a leaf lies in one segment, `leaf_segment` names it, and the
// segment's class gives the arrays. `field` names the field the terms read: 0
// the start field (batch A), 1 none (batch B), 2 the output (batch C). A leaf
// of a class that does not take the step (or, in batch C, does not solve) is
// not formed; nothing reads its sum.
__global__ void leaves_together(const step_args* all, together_control c, detail::plan_view p,
                                const std::int64_t* segments, const std::int64_t* leaf_segment,
                                int field) {
    if (*c.run == 0) {
        return;
    }
    const std::int64_t leaf = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    if (leaf >= p.leaves) {
        return;
    }
    const std::int64_t* seg = segments + leaf_segment[leaf] * segment_words;
    const step_args& a = all[seg[seg_class]];
    if (a.words[field == 2 ? w_solve : w_go] == 0) {
        return;
    }
    const double* values = field == 0 ? a.start : (field == 2 ? a.out : nullptr);
    const std::int64_t first = seg[seg_first];
    const auto at = [&](std::int64_t i) {
        return term_at(a.g, a.q, seg, values, a.adv[0], a.adv[1], i - first);
    };
    p.values[leaf] = detail::pairwise_leaf(at, p.leaf_first[leaf], p.leaf_count[leaf]);
}

// A batch's terms by a kernel of their own (the unfused sums), one thread per
// term, blockIdx.y the segment, as terms_kernel writes them.
__global__ void terms_together(const step_args* all, together_control c,
                               const std::int64_t* segments, double* terms, int field) {
    if (*c.run == 0) {
        return;
    }
    const std::int64_t* seg = segments + blockIdx.y * segment_words;
    const auto t = static_cast<std::int64_t>(thread_index());
    if (t >= seg[seg_count]) {
        return;
    }
    const step_args& a = all[seg[seg_class]];
    if (a.words[field == 2 ? w_solve : w_go] == 0) {
        return;
    }
    const double* values = field == 0 ? a.start : (field == 2 ? a.out : nullptr);
    terms[seg[seg_first] + t] = term_at(a.g, a.q, seg, values, a.adv[0], a.adv[1], t);
}

// Batch A's sums (their nodes combined here when `combine`), then each class's
// initial content and recirculation in class order. One block.
__global__ void __launch_bounds__(together_threads)
    recirculate_together(const step_args* all, together_control c, detail::plan_view sums,
                         bool combine) {
    if (*c.run == 0) {
        return;
    }
    if (combine) {
        detail::pairwise_combine(sums);
    }
    for (std::int64_t k = 0; k < c.classes; ++k) {
        const step_args& a = all[k];
        if (a.words[w_go] != 0) {
            recirculate_body(a);
        }
    }
}

__global__ void flux_together(const step_args* all, together_control c) {
    if (*c.run == 0) {
        return;
    }
    const step_args& a = all[blockIdx.y];
    const std::size_t at = thread_index();
    if (a.words[w_go] != 0 && at < a.g.f.face_count[0] + a.g.f.face_count[1]) {
        flux_at(a, at);
    }
}

__global__ void update_together(const step_args* all, together_control c) {
    if (*c.run == 0) {
        return;
    }
    const step_args& a = all[blockIdx.y];
    const std::size_t i = thread_index();
    if (a.words[w_go] != 0 && i < a.g.f.cell_count) {
        update_at(a, i);
    }
}

// Batch B's sums (combined here when `combine`), then each class's booking by
// thread k. One block.
__global__ void __launch_bounds__(together_threads)
    book_together(const step_args* all, together_control c, detail::plan_view sums,
                  bool combine) {
    if (*c.run == 0) {
        return;
    }
    if (combine) {
        detail::pairwise_combine(sums);
    }
    for (std::int64_t k = threadIdx.x; k < c.classes; k += blockDim.x) {
        const step_args& a = all[k];
        a.words[w_solve] = a.words[w_go] != 0 ? book_body(a) : 0;
    }
}

// The set-up; the last block of the launch enters the solves' loop when any
// class's system diffuses.
__global__ void setup_together(const step_args* all, together_control c) {
    if (*c.run == 0) {
        return;
    }
    const step_args& a = all[blockIdx.y];
    if (a.words[w_solve] != 0) {
        setup_body(a, [&](unsigned loop) { a.words[w_loop] = loop; });
    }
    if (last_of(&c.counters[t_setup], gridDim.x * gridDim.y) && threadIdx.x == 0) {
        cudaGraphSetConditional(c.loop, any_loop(all, c.classes));
    }
}

// One Jacobi iteration of every class still sweeping; the last block of the
// launch goes round again while any does. A class whose solve has stopped
// returns at once, so its sweeps and its iterate are its own solve's.
__global__ void fused_together(const step_args* all, together_control c) {
    const step_args& a = all[blockIdx.y];
    if (a.words[w_loop] != 0) {
        fused_body<false>(a, [&](unsigned go) { a.words[w_loop] = go; });
    }
    if (last_of(&c.counters[t_sweep], gridDim.x * gridDim.y) && threadIdx.x == 0) {
        cudaGraphSetConditional(c.loop, any_loop(all, c.classes));
    }
}

// Each class's final leftover, by block k.
__global__ void final_together(const step_args* all, together_control c) {
    if (*c.run == 0) {
        return;
    }
    const step_args& a = all[blockIdx.x];
    if (a.words[w_solve] != 0) {
        final_body(a);
    }
}

__global__ void finish_together(const step_args* all, together_control c) {
    if (*c.run == 0) {
        return;
    }
    const step_args& a = all[blockIdx.y];
    const std::size_t i = thread_index();
    if (a.words[w_solve] != 0 && i < a.g.f.cell_count) {
        finish_at(a, i);
    }
}

// Batch C's sums (combined here when `combine`), then each class's closing by
// thread k. One block.
__global__ void __launch_bounds__(together_threads)
    close_together(const step_args* all, together_control c, detail::plan_view sums,
                   bool combine) {
    if (*c.run == 0) {
        return;
    }
    if (combine) {
        detail::pairwise_combine(sums);
    }
    for (std::int64_t k = threadIdx.x; k < c.classes; k += blockDim.x) {
        const step_args& a = all[k];
        if (a.words[w_solve] != 0) {
            close_body(a);
        }
    }
}

// ---------------------------------------------------------------------------
// The host's side.

// A copy of host flags or masks as device words.
std::vector<std::int64_t> as_words(std::span<const lanes::mask> masks) {
    std::vector<std::int64_t> out(masks.size());
    for (std::size_t i = 0; i < masks.size(); ++i) {
        out[i] = static_cast<std::int64_t>(masks[i]);
    }
    return out;
}
std::vector<std::int64_t> as_words(std::span<const bool> flags) {
    std::vector<std::int64_t> out(flags.size());
    for (std::size_t i = 0; i < flags.size(); ++i) {
        out[i] = flags[i] ? static_cast<std::int64_t>(lanes::all) : 0;
    }
    return out;
}

// The bytes of a list of carves.
struct bytes_of {
    std::size_t total = 0;
    void add(std::size_t count) { total += device_resources::carve_bytes(count); }
};

constexpr std::size_t counters_count = 4;
// The threads of the one-block kernels (the recirculation, the final leftover).
constexpr unsigned block_threads = 256;

}  // namespace

// ---------------------------------------------------------------------------
// The solver's state.

// A recirculating discharge as planned on the host: its intake's faces per
// direction (face field order), the cells either side of each (no_cell beyond
// the domain), its discharge's faces, and its fraction.
struct planned_air {
    std::array<std::vector<std::int64_t>, 2> intake;
    std::array<std::vector<std::int64_t>, 2> low;
    std::array<std::vector<std::int64_t>, 2> high;
    std::array<std::vector<std::int64_t>, 2> discharge;
    double passed = 0.0;
};

// What an interval fixes for one class on the device.
struct device_class {
    class_args args{};
    std::array<device_span, 2> inflow, velocity, flux, deposit, deposit_dt, conductance, drift;
    device_span deposit_cell, rate, dt_rate, scalars, passed, weights;
    device_words settles, index, air_table;
    detail::sum_batch interval_batch, a, b, c;
    device_words seg_interval, seg_a, seg_b, seg_c;
    std::size_t terms_interval = 0, terms_a = 0, terms_b = 0, terms_c = 0;
    std::int64_t max_interval = 0, max_a = 0, max_b = 0, max_c = 0;
    std::size_t airs = 0;
    bool has_source = false;
};

// A step graph's slot and what its building counted.
struct graph_record {
    std::size_t slot = 0;
    graph_nodes nodes;
    // The unrolled nodes the graph was recorded with (the unrolled form), so
    // that a change of the setting records it again.
    std::size_t unrolled = 0;
};

// The slot of a form in a class's graphs.
std::size_t form_index(jacobi_form form) {
    switch (form) {
        case jacobi_form::unfused:
            return 0;
        case jacobi_form::fused:
            return 1;
        case jacobi_form::unrolled:
            return 2;
    }
    return 1;
}

struct solver::state {
    const scalar::scheme<2>* scheme = nullptr;
    host::settings keys;
    std::vector<host::class_physics> physics;
    std::unique_ptr<host::solver<2>> cpu;
    std::unique_ptr<device_run<2>> run;
    std::size_t chunk = 1;
    grid_args grid{};
    // The grid's arrays and a step's scratch.
    device_span volume, start, c_star, a_p, b, r, next, spare, nu_cells, partials, reals, report,
        budgets;
    std::array<device_span, 2> widths, area, unit, reach_low, reach_high, nu_faces, adv;
    std::array<std::array<device_span, 6>, 2> weights;
    device_words fluid, solid, live_cells, words, counters;
    std::array<device_words, 2> live, inner, solid_low, solid_high, line_face;
    std::vector<device_span> fields;
    // The solve's plans: the maximum (unfused) and the leftover's pairwise sum.
    std::unique_ptr<reduction_plan> maximum;
    detail::sum_batch leftover;
    // What an interval holds (its arena).
    bool interval = false;
    bool stepped = false;
    bool vents = false;
    bool turbulent = false;
    std::array<device_span, 2> faces;
    std::array<device_words, 2> vent_flag, vent_live;
    device_span terms_interval, terms_a, terms_b, terms_c;
    std::vector<device_class> classes;
    std::vector<double> stable;
    // The unrolled form's nodes before its while node, at least one.
    std::size_t unroll = 8;
    // The step graphs: per class, per form.
    std::vector<std::array<graph_record, 3>> graphs;
    // The host's copy of a chunk's report and the outcomes `step` reads from it,
    // sized when the solver is created so that a step allocates nothing on the
    // host either (CLAUDE.md: no allocation inside a step). `steps` fills the
    // caller's vector, which grows only if the caller's capacity is short.
    std::vector<double> report_host;
    std::vector<step_outcome> outcomes_host;

    // The classes-together step's (prompt 102), when the solver is made for
    // it. Each class's scratch, carved at creation: the step's fields, the
    // field as the step found it, the advective fluxes, the blocks' partials
    // and the leftover's plan, which the classes' last blocks evaluate at once.
    struct class_scratch {
        device_span start, c_star, a_p, b, r, next, held, partials;
        std::array<device_span, 2> adv;
        detail::sum_batch leftover;
    };
    bool together = false;
    std::vector<class_scratch> scratch;
    // Every class's words, reals, counters, report and saved budget, one class
    // after another; the launch counters; the classes' resident and held fields'
    // addresses; and the classes' arguments, written at each interval.
    device_span together_reals, together_reports, saved;
    device_words together_words, together_counters, launch_counters, field_ptrs, held_ptrs,
        args;
    // Per interval: each batch of the step's sums (A, B, C) over every class's
    // segments, a class's after the one before, with its segment table, each
    // leaf's segment, its terms (the unfused sums') and each class's first sum.
    struct together_batch {
        detail::sum_batch sums;
        device_words segments, leaf_segment;
        device_span terms;
        std::vector<std::size_t> first_sum;
        std::size_t segment_count = 0;
        std::int64_t longest = 0;
    };
    std::array<together_batch, 3> batches;
};

std::size_t solver::arena_bytes(const scalar::scheme<2>& scheme, std::size_t classes,
                                std::size_t chunk, bool together, std::size_t extra) {
    const auto& f = scheme.mesh().fields();
    const std::size_t n = f.cell_count();
    bytes_of b;
    // volume, start, c_star, a_p, b, r, next, spare, nu_cells; fluid, solid,
    // live cells (words); the class fields.
    for (int k = 0; k < 12; ++k) {
        b.add(n);
    }
    for (std::size_t k = 0; k < classes; ++k) {
        b.add(n);
    }
    for (int d = 0; d < 2; ++d) {
        const std::size_t faces = f.face_count(d);
        // area, unit, nu_faces, adv; live, inner, solid_low, solid_high.
        for (int k = 0; k < 8; ++k) {
            b.add(faces);
        }
        b.add(f.cells(d));
        b.add(f.cells(d) > 0 ? f.cells(d) - 1 : 0);
        b.add(f.cells(d) > 0 ? f.cells(d) - 1 : 0);
        for (int k = 0; k < 6; ++k) {
            b.add(f.cells(d) > 0 ? f.cells(d) - 1 : 0);
        }
        b.add(f.lines(d).size());
    }
    b.add(detail::blocks_for(std::max({n, f.face_count(0), f.face_count(1)})));
    b.add(words_count);
    b.add(counters_count);
    b.add(reals_count);
    b.add(report_head + chunk * record_size);
    b.add(classes * budget_size);
    return b.total + reduction_plan::arena_bytes(reduction::max_norm, n) +
           detail::sum_batch::arena_bytes({{0, n, n}}) +
           (together ? internal::together_bytes(f, classes) : 0) + extra;
}

namespace {

// The words a class's report takes in the classes-together step: its head and
// one record.
constexpr std::size_t together_report = std::size_t{report_head} + record_size;

// The words of the classes' arguments.
std::size_t args_words(std::size_t classes) {
    return (classes * sizeof(step_args) + sizeof(std::int64_t) - 1) / sizeof(std::int64_t);
}

}  // namespace

std::size_t internal::together_bytes(const layout::layout<2>& f, std::size_t classes) {
    const std::size_t n = f.cell_count();
    bytes_of b;
    for (std::size_t k = 0; k < classes; ++k) {
        // start, c_star, a_p, b, r, next, held; the fluxes; the partials.
        for (int j = 0; j < 7; ++j) {
            b.add(n);
        }
        b.add(f.face_count(0));
        b.add(f.face_count(1));
        b.add(detail::blocks_for(std::max({n, f.face_count(0), f.face_count(1)})));
        b.total += detail::sum_batch::arena_bytes({{0, n, n}});
    }
    b.add(classes * reals_count);
    b.add(classes * together_report);
    b.add(classes * budget_size);
    b.add(classes * words_count);
    b.add(classes * counters_count);
    b.add(together_counters);
    b.add(classes);
    b.add(classes);
    b.add(args_words(classes));
    return b.total;
}

solver::solver(std::unique_ptr<state> s) : state_(std::move(s)) {}
solver::~solver() = default;

std::unique_ptr<solver> solver::create(const scalar::scheme<2>& scheme,
                                       const host::geometry<2>& spacing,
                                       const host::settings& keys,
                                       std::vector<host::class_physics> physics,
                                       std::size_t chunk, status& out, bool together,
                                       std::size_t extra) {
    if (chunk == 0) {
        throw std::invalid_argument("device transport: a chunk holds at least one step");
    }
    auto s = std::make_unique<state>();
    s->scheme = &scheme;
    s->keys = keys;
    s->physics = physics;
    s->chunk = chunk;
    // The CPU core's solver: the grid's arrays and the interval's checks.
    s->cpu = std::make_unique<host::solver<2>>(scheme, spacing, keys, std::move(physics));
    const auto& f = scheme.mesh().fields();
    const std::size_t n = f.cell_count();
    const std::size_t classes = s->physics.size();
    s->run = device_run<2>::create(f, arena_bytes(scheme, classes, chunk, together, extra),
                                   out);
    if (s->run == nullptr) {
        return nullptr;
    }
    // The host's buffers once the device has agreed to the chunk, so that a chunk
    // too large for the device is its refusal (out of memory), not the host's.
    // At most one outcome a step of the chunk: a refusal that is not a breach
    // stands for the step it refused, and a breach is attached to the step taken.
    s->report_host.assign(report_head + chunk * record_size, 0.0);
    s->outcomes_host.reserve(chunk);
    device_run<2>& run = *s->run;
    const host::solver<2>& cpu = *s->cpu;
    s->volume = run.cell_field();
    s->start = run.cell_field();
    s->c_star = run.cell_field();
    s->a_p = run.cell_field();
    s->b = run.cell_field();
    s->r = run.cell_field();
    s->next = run.cell_field();
    s->spare = run.cell_field();
    s->nu_cells = run.cell_field();
    s->fluid = run.carve_words(n);
    s->solid = run.carve_words(n);
    // The non-SOLID cells in the cell field's order, the content's terms.
    std::vector<std::int64_t> live_cells;
    for (std::size_t i = 0; i < n; ++i) {
        if (!scheme.mesh().solid(i)) {
            live_cells.push_back(static_cast<std::int64_t>(i));
        }
    }
    s->live_cells = run.carve_words(n);
    s->live_cells.size = live_cells.size();
    for (std::size_t k = 0; k < classes; ++k) {
        s->fields.push_back(run.cell_field());
    }
    std::vector<std::pair<device_span, std::vector<double>>> doubles;
    std::vector<std::pair<device_words, std::vector<std::int64_t>>> words;
    doubles.emplace_back(s->volume,
                         std::vector<double>(cpu.volumes().begin(), cpu.volumes().end()));
    words.emplace_back(s->fluid, as_words(cpu.fluid_cells()));
    words.emplace_back(s->solid, as_words(scheme.mesh().solid_flags()));
    words.emplace_back(s->live_cells, live_cells);
    for (int d = 0; d < 2; ++d) {
        const std::size_t faces = f.face_count(d);
        const std::size_t inner = f.cells(d) - 1;
        s->area[d] = run.face_field(d);
        s->unit[d] = run.face_field(d);
        s->nu_faces[d] = run.face_field(d);
        s->adv[d] = run.face_field(d);
        s->live[d] = run.carve_words(faces);
        s->inner[d] = run.carve_words(faces);
        s->solid_low[d] = run.carve_words(faces);
        s->solid_high[d] = run.carve_words(faces);
        s->widths[d] = run.carve(f.cells(d));
        s->reach_low[d] = run.carve(inner);
        s->reach_high[d] = run.carve(inner);
        const auto& w = scheme.weights(d);
        for (int j = 0; j < 3; ++j) {
            s->weights[d][j] = run.carve(inner);
            s->weights[d][3 + j] = run.carve(inner);
            doubles.emplace_back(s->weights[d][j],
                                 std::vector<double>(w.positive[j].begin(), w.positive[j].end()));
            doubles.emplace_back(s->weights[d][3 + j],
                                 std::vector<double>(w.negative[j].begin(), w.negative[j].end()));
        }
        const auto lines = f.lines(d);
        s->line_face[d] = run.carve_words(lines.size());
        std::vector<std::int64_t> line_faces(lines.size());
        for (std::size_t m = 0; m < lines.size(); ++m) {
            line_faces[m] = static_cast<std::int64_t>(lines[m].face);
        }
        words.emplace_back(s->line_face[d], line_faces);
        doubles.emplace_back(s->area[d],
                             std::vector<double>(cpu.areas(d).begin(), cpu.areas(d).end()));
        doubles.emplace_back(s->unit[d], std::vector<double>(cpu.unit_conductance(d).begin(),
                                                             cpu.unit_conductance(d).end()));
        doubles.emplace_back(s->widths[d], std::vector<double>(spacing.widths[d].begin(),
                                                               spacing.widths[d].end()));
        doubles.emplace_back(s->reach_low[d], std::vector<double>(cpu.reach_low(d).begin(),
                                                                  cpu.reach_low(d).end()));
        doubles.emplace_back(s->reach_high[d], std::vector<double>(cpu.reach_high(d).begin(),
                                                                   cpu.reach_high(d).end()));
        words.emplace_back(s->live[d], as_words(cpu.live_faces(d)));
        words.emplace_back(s->inner[d], as_words(cpu.inner_faces(d)));
        words.emplace_back(s->solid_low[d], as_words(cpu.solid_low_faces(d)));
        words.emplace_back(s->solid_high[d], as_words(cpu.solid_high_faces(d)));
    }
    s->partials = run.carve(detail::blocks_for(std::max({n, f.face_count(0), f.face_count(1)})));
    s->words = run.carve_words(words_count);
    s->counters = run.carve_words(counters_count);
    s->reals = run.carve(reals_count);
    s->report = run.carve(report_head + chunk * record_size);
    s->budgets = run.carve(classes * budget_size);
    words.emplace_back(s->words, std::vector<std::int64_t>(words_count, 0));
    words.emplace_back(s->counters, std::vector<std::int64_t>(counters_count, 0));
    doubles.emplace_back(s->reals, std::vector<double>(reals_count, 0.0));
    doubles.emplace_back(s->report, std::vector<double>(report_head + chunk * record_size, 0.0));
    doubles.emplace_back(s->budgets, std::vector<double>(classes * budget_size, 0.0));
    s->together = together;
    if (together) {
        const std::size_t partials = detail::blocks_for(std::max({n, f.face_count(0),
                                                                  f.face_count(1)}));
        s->scratch.resize(classes);
        std::vector<std::int64_t> fields(classes), held(classes);
        for (std::size_t k = 0; k < classes; ++k) {
            auto& c = s->scratch[k];
            c.start = run.cell_field();
            c.c_star = run.cell_field();
            c.a_p = run.cell_field();
            c.b = run.cell_field();
            c.r = run.cell_field();
            c.next = run.cell_field();
            c.held = run.cell_field();
            c.adv[0] = run.face_field(0);
            c.adv[1] = run.face_field(1);
            c.partials = run.carve(partials);
            const auto address = [](const double* p) {
                return static_cast<std::int64_t>(reinterpret_cast<std::uintptr_t>(p));
            };
            fields[k] = address(s->fields[k].data);
            held[k] = address(c.held.data);
        }
        s->together_reals = run.carve(classes * reals_count);
        s->together_reports = run.carve(classes * together_report);
        s->saved = run.carve(classes * budget_size);
        s->together_words = run.carve_words(classes * words_count);
        s->together_counters = run.carve_words(classes * counters_count);
        s->launch_counters = run.carve_words(together_counters);
        s->field_ptrs = run.carve_words(classes);
        s->held_ptrs = run.carve_words(classes);
        s->args = run.carve_words(args_words(classes));
        doubles.emplace_back(s->together_reals, std::vector<double>(classes * reals_count, 0.0));
        doubles.emplace_back(s->together_reports,
                             std::vector<double>(classes * together_report, 0.0));
        doubles.emplace_back(s->saved, std::vector<double>(classes * budget_size, 0.0));
        words.emplace_back(s->together_words, std::vector<std::int64_t>(classes * words_count, 0));
        words.emplace_back(s->together_counters,
                           std::vector<std::int64_t>(classes * counters_count, 0));
        words.emplace_back(s->launch_counters, std::vector<std::int64_t>(together_counters, 0));
        words.emplace_back(s->field_ptrs, std::move(fields));
        words.emplace_back(s->held_ptrs, std::move(held));
    }
    s->maximum = std::make_unique<reduction_plan>(run, reduction::max_norm, n, 0, out);
    if (!out.ok()) {
        return nullptr;
    }
    out = s->leftover.build(run, {{0, n, n}});
    for (std::size_t k = 0; out.ok() && k < s->scratch.size(); ++k) {
        out = s->scratch[k].leftover.build(run, {{0, n, n}});
    }
    for (auto& [to, from] : doubles) {
        if (out.ok()) {
            out = run.upload(to, from);
        }
    }
    for (auto& [to, from] : words) {
        if (out.ok()) {
            out = run.upload_words(to, from);
        }
    }
    if (!out.ok()) {
        return nullptr;
    }
    grid_args& g = s->grid;
    g.f = run.indexing();
    g.volume = s->volume.data;
    g.fluid = s->fluid.data;
    g.solid = s->solid.data;
    g.live_cells = s->live_cells.data;
    for (int d = 0; d < 2; ++d) {
        g.widths[d] = s->widths[d].data;
        g.area[d] = s->area[d].data;
        g.unit[d] = s->unit[d].data;
        g.live[d] = s->live[d].data;
        g.inner[d] = s->inner[d].data;
        g.solid_low[d] = s->solid_low[d].data;
        g.solid_high[d] = s->solid_high[d].data;
        g.reach_low[d] = s->reach_low[d].data;
        g.reach_high[d] = s->reach_high[d].data;
        g.line_face[d] = s->line_face[d].data;
        for (int j = 0; j < 6; ++j) {
            g.weights[d][j] = s->weights[d][j].data;
        }
    }
    s->graphs.resize(classes);
    for (auto& per_form : s->graphs) {
        for (auto& g_record : per_form) {
            g_record.slot = run.add_graph();
        }
    }
    s->classes.resize(classes);
    s->stable.assign(classes, 0.0);
    return std::unique_ptr<solver>(new solver(std::move(s)));
}

std::size_t solver::classes() const { return state_->physics.size(); }

device_run<2>& solver::run() { return *state_->run; }

const host::solver<2>& solver::host_solver() const { return *state_->cpu; }

device_span solver::field(std::size_t k) const {
    if (k >= state_->fields.size()) {
        throw std::invalid_argument("device transport: the class is out of range");
    }
    return state_->fields[k];
}

device_span solver::spare() const { return state_->spare; }

namespace {

// Whether a device span is one of the solver's fields.
bool owned(const solver::state& s, device_span x) {
    if (x.data == s.spare.data && x.size == s.spare.size) {
        return true;
    }
    for (const device_span& f : s.fields) {
        if (x.data == f.data && x.size == f.size) {
            return true;
        }
    }
    return false;
}

}  // namespace

status solver::upload(device_span to, std::span<const double> from) {
    if (!owned(*state_, to)) {
        throw std::invalid_argument(
            "device transport: upload into a field that is not the solver's");
    }
    return state_->run->upload(to, from);
}

status solver::download(device_span from, std::span<double> to) {
    if (!owned(*state_, from)) {
        throw std::invalid_argument(
            "device transport: download from a field that is not the solver's");
    }
    return state_->run->download(from, to);
}

namespace {

// The segment table's words of one segment.
void add_segment(std::vector<std::int64_t>& table, std::vector<detail::sum_segment>& segments,
                 term_kind kind, int d, std::int64_t which, std::size_t count, std::size_t block,
                 std::int64_t index_at = 0, std::int64_t weight_at = 0) {
    std::size_t first = 0;
    if (!segments.empty()) {
        first = segments.back().first + segments.back().count;
    }
    segments.push_back({first, count, block == 0 ? count : block});
    table.insert(table.end(), {static_cast<std::int64_t>(kind), d, which,
                               static_cast<std::int64_t>(first),
                               static_cast<std::int64_t>(count), index_at, weight_at, 0});
}

// The terms a batch reads, and its longest segment.
std::size_t terms_of(const std::vector<detail::sum_segment>& segments) {
    return segments.empty() ? 0 : segments.back().first + segments.back().count;
}
std::int64_t longest(const std::vector<detail::sum_segment>& segments) {
    std::size_t m = 0;
    for (const auto& s : segments) {
        m = std::max(m, s.count);
    }
    return static_cast<std::int64_t>(m);
}

// What the host plans for one class from its conditions.
struct class_plan {
    std::vector<std::int64_t> index;  // every index list, one after another
    std::vector<std::int64_t> air_table;
    std::vector<double> passed;
    std::size_t weights = 0;
    std::vector<std::int64_t> table_interval, table_a, table_b, table_c;
    std::vector<detail::sum_segment> seg_interval, seg_a, seg_b, seg_c;
};

class_plan plan_class(const layout::layout<2>& f, const host::settings& keys,
                      const host::conditions<2>& c, bool vents, bool has_source,
                      std::size_t live_count) {
    class_plan p;
    // The interval batch: the source's total, then each air's intake weights
    // per direction; batch A: the content, then each air's terms per direction.
    if (has_source) {
        add_segment(p.table_interval, p.seg_interval, t_source, 0, 0, f.cell_count(), 0);
    }
    add_segment(p.table_a, p.seg_a, t_content, 0, 0, live_count, 0);
    std::vector<planned_air> airs;
    if (vents) {
        for (const auto& r : c.recirculations) {
            planned_air air;
            air.passed = r.passed;
            for (int d = 0; d < 2; ++d) {
                const std::size_t s = f.cell_stride(d);
                const std::size_t n = f.cells(d);
                for (std::size_t face = 0; face < f.face_count(d); ++face) {
                    if (r.intake[d][face]) {
                        const std::size_t along = (face / s) % (n + 1);
                        const std::size_t above = face - (face / (s * (n + 1))) * s;
                        air.intake[d].push_back(static_cast<std::int64_t>(face));
                        air.high[d].push_back(along < n ? static_cast<std::int64_t>(above)
                                                        : no_cell);
                        air.low[d].push_back(along > 0 ? static_cast<std::int64_t>(above - s)
                                                       : no_cell);
                    }
                    if (r.discharge[d][face]) {
                        air.discharge[d].push_back(static_cast<std::int64_t>(face));
                    }
                }
            }
            airs.push_back(std::move(air));
        }
    }
    for (const planned_air& air : airs) {
        std::array<std::int64_t, 4> table{};
        for (int d = 0; d < 2; ++d) {
            const auto count = air.intake[d].size();
            const auto weight_at = static_cast<std::int64_t>(p.weights);
            const auto faces_at = static_cast<std::int64_t>(p.index.size());
            p.index.insert(p.index.end(), air.intake[d].begin(), air.intake[d].end());
            add_segment(p.table_interval, p.seg_interval, t_weight, d, 0, count, 0, faces_at,
                        weight_at);
            const auto cells_at = static_cast<std::int64_t>(p.index.size());
            p.index.insert(p.index.end(), air.low[d].begin(), air.low[d].end());
            p.index.insert(p.index.end(), air.high[d].begin(), air.high[d].end());
            add_segment(p.table_a, p.seg_a, t_room, d, 0, count, 0, cells_at, weight_at);
            p.weights += count;
            table[2 * d] = static_cast<std::int64_t>(p.index.size());
            table[2 * d + 1] = static_cast<std::int64_t>(air.discharge[d].size());
            p.index.insert(p.index.end(), air.discharge[d].begin(), air.discharge[d].end());
        }
        p.air_table.insert(p.air_table.end(), table.begin(), table.end());
        p.passed.push_back(air.passed);
    }
    // Batch B: the domain faces of lines(d), low in, high in, low out, high
    // out; then with vents the vent faces, entering low, entering high,
    // leaving high, leaving low.
    for (int d = 0; d < 2; ++d) {
        for (const std::int64_t which : {0, 2, 1, 3}) {
            add_segment(p.table_b, p.seg_b, t_domain, d, which, f.lines(d).size(), 0);
        }
    }
    if (vents) {
        for (int d = 0; d < 2; ++d) {
            for (const std::int64_t which : {0, 1, 2, 3}) {
                add_segment(p.table_b, p.seg_b, t_vent, d, which, f.face_count(d), 0);
            }
        }
    }
    // Batch C: the interior faces normal to direction 0 (a strided slice, in
    // whole rows through NumPy's buffer) and to direction 1 (contiguous); the
    // domain faces booked to each slot; the current content.
    const std::size_t row = f.cells(0) - 1;
    const std::size_t count0 = row * f.cells(1);
    const std::size_t fill =
        row <= 1 ? count0 : std::max<std::size_t>(1, reduce::buffer_size / row) * row;
    add_segment(p.table_c, p.seg_c, t_obstacle0, 0, 0, count0, fill);
    add_segment(p.table_c, p.seg_c, t_obstacle1, 1, 0, (f.cells(1) - 1) * f.cells(0), 0);
    for (std::size_t s = 0; s < 3; ++s) {
        for (int d = 0; d < 2; ++d) {
            const auto lines = f.lines(d);
            const std::size_t high_face = f.cells(d) * f.face_stride(d);
            const std::size_t high_cell = (f.cells(d) - 1) * f.cell_stride(d);
            for (int end = 0; end < 2; ++end) {
                std::vector<std::int64_t> faces;
                std::vector<std::int64_t> cells;
                for (const auto& line : lines) {
                    const std::size_t face = end == 0 ? line.face : line.face + high_face;
                    if (c.surface[d][face] == keys.surface_codes[s]) {
                        faces.push_back(static_cast<std::int64_t>(face));
                        cells.push_back(static_cast<std::int64_t>(
                            end == 0 ? line.cell : line.cell + high_cell));
                    }
                }
                const auto at = static_cast<std::int64_t>(p.index.size());
                p.index.insert(p.index.end(), faces.begin(), faces.end());
                p.index.insert(p.index.end(), cells.begin(), cells.end());
                add_segment(p.table_c, p.seg_c, t_surface, d, end, faces.size(), 0, at);
            }
        }
    }
    add_segment(p.table_c, p.seg_c, t_content, 0, 0, live_count, 0);
    return p;
}

// The bytes a sum batch and its table take in the interval's arena.
std::size_t batch_bytes(const std::vector<detail::sum_segment>& segments,
                        const std::vector<std::int64_t>& table) {
    return detail::sum_batch::arena_bytes(segments) + device_resources::carve_bytes(table.size());
}

// A batch of every class's sums of one kind (0 for A, 1 for B, 2 for C), planned
// on the host for the classes-together step: class k's segments after class
// k - 1's, each moved past the terms before it and its class written in its
// row, so that each sum is the class's own in its own order; each leaf's
// segment; each class's first sum.
struct together_plan {
    std::vector<detail::sum_segment> segments;
    std::vector<std::int64_t> table;
    std::vector<std::int64_t> leaf_segment;
    std::vector<std::size_t> first_sum;
    std::size_t terms = 0;
    std::int64_t longest = 0;

    std::size_t bytes() const {
        return batch_bytes(segments, table) + device_resources::carve_bytes(leaf_segment.size()) +
               device_resources::carve_bytes(terms);
    }
};

together_plan plan_together(const std::vector<class_plan>& plans, int which) {
    together_plan out;
    for (std::size_t k = 0; k < plans.size(); ++k) {
        const class_plan& p = plans[k];
        const auto& segments = which == 0 ? p.seg_a : (which == 1 ? p.seg_b : p.seg_c);
        const auto& table = which == 0 ? p.table_a : (which == 1 ? p.table_b : p.table_c);
        out.first_sum.push_back(out.segments.size());
        for (std::size_t j = 0; j < segments.size(); ++j) {
            detail::sum_segment s = segments[j];
            s.first += out.terms;
            out.segments.push_back(s);
            const auto row = table.begin() + static_cast<std::ptrdiff_t>(j * segment_words);
            const std::size_t at = out.table.size();
            out.table.insert(out.table.end(), row, row + segment_words);
            out.table[at + seg_first] = static_cast<std::int64_t>(s.first);
            out.table[at + seg_class] = static_cast<std::int64_t>(k);
        }
        out.terms += terms_of(segments);
    }
    out.longest = longest(out.segments);
    // A leaf lies in one segment: the last whose first term is at or before the
    // leaf's first (an empty segment shares its first with the next one).
    std::vector<std::size_t> firsts;
    for (const auto& s : out.segments) {
        firsts.push_back(s.first);
    }
    for (const std::int64_t first : detail::plan_of(out.segments).leaf_first) {
        const auto after = std::upper_bound(firsts.begin(), firsts.end(),
                                            static_cast<std::size_t>(first));
        out.leaf_segment.push_back(static_cast<std::int64_t>(after - firsts.begin()) - 1);
    }
    return out;
}

// The classes' arguments of the classes-together step, uploaded at each
// interval (defined after `arguments`).
status upload_together(solver::state& s);

}  // namespace

status solver::set_interval(const std::vector<host::conditions<2>>& each,
                            const host::interval_input<2>& input, host::refusal& refused) {
    state& s = *state_;
    refused = s.cpu->check(each, input);
    if (!refused.ok()) {
        return {};
    }
    device_run<2>& run = *s.run;
    const auto& f = s.scheme->mesh().fields();
    const std::size_t n = f.cell_count();
    const std::size_t classes = s.physics.size();
    s.interval = false;
    s.stepped = false;
    s.vents = !each[0].vents[0].empty();
    s.turbulent = !input.eddy_viscosity.empty();
    // The host's plans, and the arena they need, before anything is carved.
    std::vector<class_plan> plans;
    bytes_of b;
    std::size_t terms_interval = 0, terms_a = 0, terms_b = 0, terms_c = 0;
    for (std::size_t k = 0; k < classes; ++k) {
        const bool has_source = !input.sources.empty() && !input.sources[k].empty();
        plans.push_back(plan_class(f, s.keys, each[k], s.vents, has_source, s.live_cells.size));
        const class_plan& p = plans.back();
        const bool drift = !input.drift.empty() && !input.drift[k][0].empty();
        for (int d = 0; d < 2; ++d) {
            for (int j = 0; j < (drift ? 7 : 6); ++j) {
                b.add(f.face_count(d));
            }
        }
        b.add(n);
        b.add(n);
        b.add(n);
        b.add(f.face_count(1));
        b.add(scalars_fixed + p.passed.size());
        b.add(p.passed.size());
        b.add(p.weights);
        b.add(p.index.size());
        b.add(p.air_table.size());
        b.total += batch_bytes(p.seg_interval, p.table_interval) +
                   batch_bytes(p.seg_a, p.table_a) + batch_bytes(p.seg_b, p.table_b) +
                   batch_bytes(p.seg_c, p.table_c);
        terms_interval = std::max(terms_interval, terms_of(p.seg_interval));
        terms_a = std::max(terms_a, terms_of(p.seg_a));
        terms_b = std::max(terms_b, terms_of(p.seg_b));
        terms_c = std::max(terms_c, terms_of(p.seg_c));
    }
    for (int d = 0; d < 2; ++d) {
        b.add(f.face_count(d));
        b.add(f.face_count(d));
        b.add(f.face_count(d));
    }
    b.add(terms_interval);
    b.add(terms_a);
    b.add(terms_b);
    b.add(terms_c);
    std::array<together_plan, 3> together;
    if (s.together) {
        for (int which = 0; which < 3; ++which) {
            together[which] = plan_together(plans, which);
            b.total += together[which].bytes();
        }
    }
    status st = run.reset_interval_arena(b.total);
    if (!st.ok()) {
        return st;
    }
    // The interval's shared arrays: the air's faces, the vent faces (class 0's
    // are the room's) and the faces that carry a flux, a vent face among them.
    std::vector<std::pair<device_span, std::vector<double>>> doubles;
    std::vector<std::pair<device_words, std::vector<std::int64_t>>> words;
    for (int d = 0; d < 2; ++d) {
        const std::size_t faces = f.face_count(d);
        s.faces[d] = run.carve_interval(faces);
        s.vent_flag[d] = run.carve_interval_words(faces);
        s.vent_live[d] = run.carve_interval_words(faces);
        doubles.emplace_back(s.faces[d],
                             std::vector<double>(input.faces[d].begin(), input.faces[d].end()));
        std::vector<std::int64_t> flag(faces, 0);
        std::vector<std::int64_t> live = as_words(s.cpu->live_faces(d));
        for (std::size_t face = 0; face < faces; ++face) {
            if (s.vents && each[0].vents[d][face]) {
                flag[face] = static_cast<std::int64_t>(lanes::all);
                live[face] = static_cast<std::int64_t>(lanes::all);
            }
        }
        words.emplace_back(s.vent_flag[d], std::move(flag));
        words.emplace_back(s.vent_live[d], std::move(live));
    }
    s.terms_interval = run.carve_interval(terms_interval);
    s.terms_a = run.carve_interval(terms_a);
    s.terms_b = run.carve_interval(terms_b);
    s.terms_c = run.carve_interval(terms_c);
    s.classes.assign(classes, device_class{});
    for (std::size_t k = 0; k < classes; ++k) {
        device_class& q = s.classes[k];
        const class_plan& p = plans[k];
        const auto& c = each[k];
        q.has_source = !input.sources.empty() && !input.sources[k].empty();
        const bool drift = !input.drift.empty() && !input.drift[k][0].empty();
        q.airs = p.passed.size();
        for (int d = 0; d < 2; ++d) {
            q.inflow[d] = run.carve_interval(f.face_count(d));
            q.velocity[d] = run.carve_interval(f.face_count(d));
            q.flux[d] = run.carve_interval(f.face_count(d));
            q.deposit[d] = run.carve_interval(f.face_count(d));
            q.deposit_dt[d] = run.carve_interval(f.face_count(d));
            q.conductance[d] = run.carve_interval(f.face_count(d));
            doubles.emplace_back(q.inflow[d],
                                 std::vector<double>(c.inflow[d].begin(), c.inflow[d].end()));
            // The deposition velocity, made the deposition per face in place.
            doubles.emplace_back(q.deposit[d], std::vector<double>(c.deposition[d].begin(),
                                                                   c.deposition[d].end()));
            if (drift) {
                q.drift[d] = run.carve_interval(f.face_count(d));
                doubles.emplace_back(q.drift[d], std::vector<double>(input.drift[k][d].begin(),
                                                                     input.drift[k][d].end()));
            }
        }
        q.deposit_cell = run.carve_interval(n);
        q.rate = run.carve_interval(n);
        q.dt_rate = run.carve_interval(n);
        if (q.has_source) {
            doubles.emplace_back(
                q.rate, std::vector<double>(input.sources[k].begin(), input.sources[k].end()));
        }
        q.settles = run.carve_interval_words(f.face_count(1));
        words.emplace_back(q.settles, as_words(c.settling));
        q.scalars = run.carve_interval(scalars_fixed + q.airs);
        q.passed = run.carve_interval(q.airs);
        q.weights = run.carve_interval(p.weights);
        q.index = run.carve_interval_words(p.index.size());
        q.air_table = run.carve_interval_words(p.air_table.size());
        doubles.emplace_back(q.scalars, std::vector<double>(scalars_fixed + q.airs, 0.0));
        doubles.emplace_back(q.passed, p.passed);
        words.emplace_back(q.index, p.index);
        words.emplace_back(q.air_table, p.air_table);
        st = q.interval_batch.build(run, p.seg_interval, true);
        if (st.ok()) {
            st = q.a.build(run, p.seg_a, true);
        }
        if (st.ok()) {
            st = q.b.build(run, p.seg_b, true);
        }
        if (st.ok()) {
            st = q.c.build(run, p.seg_c, true);
        }
        if (!st.ok()) {
            return st;
        }
        q.seg_interval = run.carve_interval_words(p.table_interval.size());
        q.seg_a = run.carve_interval_words(p.table_a.size());
        q.seg_b = run.carve_interval_words(p.table_b.size());
        q.seg_c = run.carve_interval_words(p.table_c.size());
        words.emplace_back(q.seg_interval, p.table_interval);
        words.emplace_back(q.seg_a, p.table_a);
        words.emplace_back(q.seg_b, p.table_b);
        words.emplace_back(q.seg_c, p.table_c);
        q.max_interval = longest(p.seg_interval);
        q.max_a = longest(p.seg_a);
        q.max_b = longest(p.seg_b);
        q.max_c = longest(p.seg_c);
        class_args& a = q.args;
        for (int d = 0; d < 2; ++d) {
            a.inflow[d] = q.inflow[d].data;
            a.velocity[d] = q.velocity[d].data;
            a.flux[d] = q.flux[d].data;
            a.deposit[d] = q.deposit[d].data;
            a.deposit_dt[d] = q.deposit_dt[d].data;
            a.conductance[d] = q.conductance[d].data;
            a.drift[d] = q.drift[d].data;
            a.vent_flag[d] = s.vent_flag[d].data;
            a.vent_live[d] = s.vent_live[d].data;
        }
        a.deposit_cell = q.deposit_cell.data;
        a.rate = q.rate.data;
        a.dt_rate = q.dt_rate.data;
        a.settles = q.settles.data;
        a.scalars = q.scalars.data;
        a.budget = s.budgets.data + k * budget_size;
        a.air_table = q.air_table.data;
        a.passed = q.passed.data;
        a.airs = static_cast<std::int64_t>(q.airs);
        a.index = q.index.data;
        a.weights = q.weights.data;
        a.has_source = q.has_source;
        a.has_drift = drift;
        a.vents = s.vents;
        a.settling = s.physics[k].settling;
        a.diffusion = s.physics[k].diffusion;
    }
    if (s.turbulent) {
        doubles.emplace_back(s.nu_cells, std::vector<double>(input.eddy_viscosity.begin(),
                                                             input.eddy_viscosity.end()));
    } else {
        doubles.emplace_back(s.nu_cells, std::vector<double>(n, 0.0));
    }
    for (int which = 0; s.together && which < 3; ++which) {
        auto& batch = s.batches[which];
        const together_plan& p = together[which];
        st = batch.sums.build(run, p.segments, true);
        if (!st.ok()) {
            return st;
        }
        batch.segments = run.carve_interval_words(p.table.size());
        batch.leaf_segment = run.carve_interval_words(p.leaf_segment.size());
        batch.terms = run.carve_interval(p.terms);
        batch.first_sum = p.first_sum;
        batch.segment_count = p.segments.size();
        batch.longest = p.longest;
        words.emplace_back(batch.segments, p.table);
        words.emplace_back(batch.leaf_segment, p.leaf_segment);
    }
    for (auto& [to, from] : doubles) {
        st = run.upload(to, from);
        if (!st.ok()) {
            return st;
        }
    }
    for (auto& [to, from] : words) {
        st = run.upload_words(to, from);
        if (!st.ok()) {
            return st;
        }
    }
    // The interval's quantities on the device.
    cudaStream_t stream = run.stream();
    const grid_args& g = s.grid;
    const std::size_t all_faces = f.face_count(0) + f.face_count(1);
    keys_args keys{};
    keys.cfl = s.keys.cfl;
    keys.schmidt = s.keys.schmidt.value_or(0.0);
    keys.turbulent = s.turbulent;
    nu_cells_kernel<<<detail::blocks_for(n), detail::threads, 0, stream>>>(g, s.nu_cells.data);
    st = detail::launched("nu_cells_kernel");
    if (st.ok()) {
        nu_faces_kernel<<<detail::blocks_for(all_faces), detail::threads, 0, stream>>>(
            g, s.nu_cells.data, s.nu_faces[0].data, s.nu_faces[1].data);
        st = detail::launched("nu_faces_kernel");
    }
    for (std::size_t k = 0; st.ok() && k < classes; ++k) {
        device_class& q = s.classes[k];
        class_faces_kernel<<<detail::blocks_for(all_faces), detail::threads, 0, stream>>>(
            g, q.args, keys, s.faces[0].data, s.faces[1].data, s.nu_faces[0].data,
            s.nu_faces[1].data);
        st = detail::launched("class_faces_kernel");
        if (st.ok()) {
            class_cells_kernel<<<detail::blocks_for(n), detail::threads, 0, stream>>>(
                g, q.args, s.words.data);
            st = detail::launched("class_cells_kernel");
        }
        if (st.ok() && q.interval_batch.sums() > 0) {
            batch_args batch{q.interval_batch.view(), q.seg_interval.data,
                             static_cast<std::int64_t>(q.interval_batch.sums()),
                             s.terms_interval.data};
            const dim3 grid(detail::blocks_for(static_cast<std::size_t>(q.max_interval)),
                            static_cast<unsigned>(q.interval_batch.sums()));
            terms_kernel<<<grid, detail::threads, 0, stream>>>(g, q.args, batch, nullptr,
                                                               nullptr, nullptr);
            st = detail::launched("terms_kernel (interval)");
            if (st.ok()) {
                st = q.interval_batch.enqueue(run, s.terms_interval);
            }
        }
        if (st.ok()) {
            interval_close_kernel<<<1, 1, 0, stream>>>(
                q.args, keys, s.words.data,
                q.interval_batch.sums() > 0 ? q.interval_batch.results().data : nullptr);
            st = detail::launched("interval_close_kernel");
        }
    }
    if (st.ok()) {
        st = run.synchronize();
    }
    for (std::size_t k = 0; st.ok() && k < classes; ++k) {
        std::vector<double> scalars(1);
        st = run.download(device_span{s.classes[k].scalars.data, 1}, scalars);
        s.stable[k] = scalars[0];
    }
    if (st.ok() && s.together) {
        st = upload_together(s);
    }
    if (st.ok()) {
        s.interval = true;
    }
    return st;
}

status solver::set_step(double dt, host::refusal& refused) {
    state& s = *state_;
    if (!s.interval) {
        throw std::invalid_argument("device transport: set_step before set_interval");
    }
    refused = {};
    if (!cfdcore::transport::is_finite(dt)) {
        refused = {host::status::dt_not_finite, -1, nullptr, dt};
        return {};
    }
    if (!(dt > 0.0)) {
        refused = {host::status::dt_not_positive, -1, nullptr, dt};
        return {};
    }
    device_run<2>& run = *s.run;
    status st = run.upload(device_span{s.reals.data + r_dt, 1}, std::vector<double>{dt});
    const auto& f = s.scheme->mesh().fields();
    const std::size_t count =
        std::max(f.cell_count(), f.face_count(0) + f.face_count(1));
    for (std::size_t k = 0; st.ok() && k < s.classes.size(); ++k) {
        set_step_kernel<<<detail::blocks_for(count), detail::threads, 0, run.stream()>>>(
            s.grid, s.classes[k].args, s.reals.data);
        st = detail::launched("set_step_kernel");
    }
    if (st.ok() && s.together) {
        std::vector<double> reals(s.classes.size() * reals_count, 0.0);
        for (std::size_t k = 0; k < s.classes.size(); ++k) {
            reals[k * reals_count + r_dt] = dt;
        }
        st = run.upload(s.together_reals, reals);
    }
    if (st.ok()) {
        st = run.synchronize();
    }
    s.stepped = st.ok();
    return st;
}

double solver::stable_dt(std::size_t k) const {
    if (k >= state_->physics.size()) {
        throw std::invalid_argument("device transport: the class is out of range");
    }
    if (!state_->interval) {
        throw std::invalid_argument("device transport: stable_dt before set_interval");
    }
    return state_->stable[k];
}

namespace {

// The step's arguments for class k from `c` into `out`, the graph's handles
// filled in by the builder.
step_args arguments(solver::state& s, std::size_t k, device_span c, device_span out) {
    step_args a{};
    a.g = s.grid;
    a.q = s.classes[k].args;
    a.keys.cfl = s.keys.cfl;
    a.keys.tol = s.keys.tol;
    a.keys.limit = s.keys.limit;
    a.keys.share = s.keys.share;
    a.keys.horizon = s.keys.horizon;
    a.keys.schmidt = s.keys.schmidt.value_or(0.0);
    a.keys.cap = s.keys.max_sweeps;
    a.keys.turbulent = s.turbulent;
    a.keys.upwind = s.keys.upwind;
    a.keys.k = static_cast<int>(k);
    a.c = c.data;
    a.out = out.data;
    a.start = s.start.data;
    a.c_star = s.c_star.data;
    a.adv[0] = s.adv[0].data;
    a.adv[1] = s.adv[1].data;
    a.a_p = s.a_p.data;
    a.b = s.b.data;
    a.r = s.r.data;
    a.next = s.next.data;
    a.nu_faces[0] = s.nu_faces[0].data;
    a.nu_faces[1] = s.nu_faces[1].data;
    a.words = s.words.data;
    a.reals = s.reals.data;
    a.counters = reinterpret_cast<unsigned*>(s.counters.data);
    a.partials = s.partials.data;
    a.report = s.report.data;
    const device_class& q = s.classes[k];
    a.a = {q.a.view(), q.seg_a.data, static_cast<std::int64_t>(q.a.sums()), s.terms_a.data};
    a.bb = {q.b.view(), q.seg_b.data, static_cast<std::int64_t>(q.b.sums()), s.terms_b.data};
    a.c_batch = {q.c.view(), q.seg_c.data, static_cast<std::int64_t>(q.c.sums()),
                 s.terms_c.data};
    a.leftover = s.leftover.view();
    return a;
}

// Enqueues a batch's terms kernel and its sums.
status enqueue_batch(device_run<2>& run, const step_args& a, const batch_args& batch,
                     const detail::sum_batch& sums, std::int64_t longest, const double* field) {
    if (batch.count == 0) {
        return {};
    }
    const dim3 grid(
        detail::blocks_for(static_cast<std::size_t>(std::max<std::int64_t>(1, longest))),
                    static_cast<unsigned>(batch.count));
    terms_kernel<<<grid, detail::threads, 0, run.stream()>>>(a.g, a.q, batch, field, a.adv[0],
                                                             a.adv[1]);
    status s = detail::launched("terms_kernel");
    return s.ok() ? sums.enqueue(run, device_span{batch.terms, sums.terms_needed()}) : s;
}

}  // namespace

namespace {

// Builds and instantiates class k's step graph in `form` on (c, out) into its
// slot, counting its nodes.
status build_graph(solver::state& s, std::size_t k, jacobi_form form, device_span c,
                   device_span out, graph_record& record) {
    device_run<2>& run = *s.run;
    cudaStream_t stream = run.stream();
    const std::size_t n = s.grid.f.cell_count;
    const std::size_t all_faces = s.grid.f.face_count[0] + s.grid.f.face_count[1];
    const unsigned cells = detail::blocks_for(n);
    cudaGraph_t graph = nullptr;
    status st = detail::status_of(cudaGraphCreate(&graph, 0), "cudaGraphCreate");
    if (!st.ok()) {
        return st;
    }
    detail::graph_owner owner(graph);
    step_args a = arguments(s, k, c, out);
    const device_class& q = s.classes[k];
    // A handle no conditional node uses refuses the graph's instantiation, so
    // the leftover's handle is made for the unfused form alone.
    cudaGraphConditionalHandle* handles[] = {&a.go, &a.solve, &a.loop, &a.met};
    for (cudaGraphConditionalHandle* h : handles) {
        if (h == &a.met && form != jacobi_form::unfused) {
            continue;
        }
        if (st.ok()) {
            st = detail::status_of(cudaGraphConditionalHandleCreate(h, graph, 0, 0),
                                   "cudaGraphConditionalHandleCreate");
        }
    }
    detail::graph_builder build(stream);
    cudaGraph_t go_body = nullptr, solve_body = nullptr, loop_body = nullptr, met_body = nullptr;
    const auto launched = [](const char* name) { return detail::launched(name); };
    if (st.ok()) {
        st = build.capture(graph, [&] {
            copy_check_kernel<<<cells, detail::threads, 0, stream>>>(a);
            return launched("copy_check_kernel");
        });
    }
    if (st.ok()) {
        st = build.conditional(graph, a.go, cudaGraphCondTypeIf, go_body);
    }
    if (st.ok()) {
        st = build.capture(go_body, [&] {
            status w = enqueue_batch(run, a, a.a, q.a, q.max_a, a.start);
            if (w.ok()) {
                recirculate_kernel<<<1, block_threads, 0, stream>>>(a);
                w = launched("recirculate_kernel");
            }
            if (w.ok()) {
                flux_kernel<<<detail::blocks_for(all_faces), detail::threads, 0, stream>>>(a);
                w = launched("flux_kernel");
            }
            if (w.ok()) {
                update_kernel<<<cells, detail::threads, 0, stream>>>(a);
                w = launched("update_kernel");
            }
            if (w.ok()) {
                w = enqueue_batch(run, a, a.bb, q.b, q.max_b, nullptr);
            }
            if (w.ok()) {
                book_kernel<<<1, 1, 0, stream>>>(a);
                w = launched("book_kernel");
            }
            return w;
        });
    }
    if (st.ok()) {
        st = build.conditional(go_body, a.solve, cudaGraphCondTypeIf, solve_body);
    }
    if (st.ok()) {
        st = build.capture(solve_body, [&] {
            setup_kernel<<<cells, detail::threads, 0, stream>>>(a);
            return launched("setup_kernel");
        });
    }
    // The unrolled form's prefix: the fused iteration as plain kernel nodes in the
    // solve's body, each doing nothing once the solve has ended, before the while
    // node that takes over past them (the same sweeps, the same bits).
    for (std::size_t u = 0; st.ok() && form == jacobi_form::unrolled && u < s.unroll; ++u) {
        st = build.capture(solve_body, [&] {
            fused_kernel<true><<<cells, detail::threads, 0, stream>>>(a);
            return launched("fused_kernel");
        });
    }
    if (st.ok()) {
        st = build.conditional(solve_body, a.loop, cudaGraphCondTypeWhile, loop_body);
    }
    if (st.ok() && form != jacobi_form::unfused) {
        st = build.capture(loop_body, [&] {
            fused_kernel<false><<<cells, detail::threads, 0, stream>>>(a);
            return launched("fused_kernel");
        });
    } else if (st.ok()) {
        st = build.capture(loop_body, [&] {
            sweep_kernel<<<cells, detail::threads, 0, stream>>>(a);
            status w = launched("sweep_kernel");
            if (w.ok()) {
                w = s.maximum->enqueue(run, s.r, {}, device_span{s.reals.data + r_largest, 1});
            }
            if (w.ok()) {
                test_kernel<<<1, 1, 0, stream>>>(a);
                w = launched("test_kernel");
            }
            return w;
        });
        if (st.ok()) {
            st = build.conditional(loop_body, a.met, cudaGraphCondTypeIf, met_body);
        }
        if (st.ok()) {
            st = build.capture(met_body, [&] {
                status w = s.leftover.enqueue(run, s.r);
                if (w.ok()) {
                    leftover_kernel<<<1, 1, 0, stream>>>(a);
                    w = launched("leftover_kernel");
                }
                return w;
            });
        }
        if (st.ok()) {
            st = build.capture(loop_body, [&] {
                decide_kernel<<<1, 1, 0, stream>>>(a);
                return launched("decide_kernel");
            });
        }
    }
    if (st.ok()) {
        st = build.capture(solve_body, [&] {
            final_kernel<<<1, block_threads, 0, stream>>>(a);
            status w = launched("final_kernel");
            if (w.ok()) {
                finish_kernel<<<cells, detail::threads, 0, stream>>>(a);
                w = launched("finish_kernel");
            }
            if (w.ok()) {
                w = enqueue_batch(run, a, a.c_batch, q.c, q.max_c, a.out);
            }
            if (w.ok()) {
                close_kernel<<<1, 1, 0, stream>>>(a);
                w = launched("close_kernel");
            }
            return w;
        });
    }
    if (!st.ok()) {
        return st;
    }
    using detail::graph_builder;
    record.nodes.outside = graph_builder::count(graph) + graph_builder::count(go_body) +
                           graph_builder::count(solve_body);
    record.nodes.per_iteration = graph_builder::count(loop_body);
    record.nodes.per_iteration_tested =
        record.nodes.per_iteration + (met_body != nullptr ? graph_builder::count(met_body) : 0);
    record.unrolled = form == jacobi_form::unrolled ? s.unroll : 0;
    const device_span key[] = {c, out};
    return detail::instantiate(*run.state().graphs[record.slot], owner.release(),
                               detail::key_of(key));
}

// Records class k's graph on (c, out) in the solver's form unless it is current,
// and enqueues one replay of it.
status replay_step(solver::state& s, std::size_t k, jacobi_form form, device_span c,
                   device_span out) {
    graph_record& record = s.graphs[k][form_index(form)];
    detail::graph_slot& slot = *s.run->state().graphs[record.slot];
    const device_span key[] = {c, out};
    const std::size_t unrolled = form == jacobi_form::unrolled ? s.unroll : 0;
    if (!detail::current(slot, detail::key_of(key)) || record.unrolled != unrolled) {
        const status st = build_graph(s, k, form, c, out, record);
        if (!st.ok()) {
            return st;
        }
    }
    return s.run->replay(record.slot);
}

// The chunk's report cleared, on the stream.
status reset_report(solver::state& s) {
    reset_kernel<<<1, 1, 0, s.run->stream()>>>(s.report.data);
    return detail::launched("reset_kernel");
}

// The report of `count` steps (at most the chunk) read back, as outcomes, into
// the solver's host buffer: nothing is allocated here unless `outcomes` is a
// caller's vector with too little capacity.
status read_report(solver::state& s, std::size_t count, std::vector<step_outcome>& outcomes) {
    const std::size_t doubles = report_head + count * record_size;
    const status st = s.run->download(device_span{s.report.data, doubles},
                                      std::span<double>(s.report_host.data(), doubles));
    if (!st.ok()) {
        return st;
    }
    const std::vector<double>& report = s.report_host;
    outcomes.clear();
    const auto taken = static_cast<std::size_t>(report[rep_taken]);
    const auto code = static_cast<host::status>(static_cast<int>(report[rep_code]));
    for (std::size_t m = 0; m < taken; ++m) {
        const double* r = report.data() + report_head + m * record_size;
        step_outcome o;
        o.record.sweeps = static_cast<std::int64_t>(r[rec_sweeps]);
        o.record.converged = r[rec_converged] != 0.0;
        o.record.leftover = r[rec_leftover];
        o.record.bound = r[rec_bound];
        o.record.accumulated = r[rec_accumulated];
        o.record.supplied = r[rec_supplied];
        o.record.leftover_sums = static_cast<std::int64_t>(r[rec_sums]);
        outcomes.push_back(o);
    }
    if (code != host::status::ok) {
        host::refusal refused;
        refused.code = code;
        refused.size_class = static_cast<int>(report[rep_class]);
        refused.value = report[rep_value];
        refused.other = report[rep_other];
        if (code == host::status::breach && !outcomes.empty()) {
            outcomes.back().refused = refused;
        } else {
            outcomes.push_back(step_outcome{refused, {}});
        }
    }
    return {};
}

void check_step(const solver::state& s, std::size_t k) {
    if (k >= s.physics.size()) {
        throw std::invalid_argument("device transport: the class is out of range");
    }
    if (!s.stepped) {
        throw std::invalid_argument("device transport: step before set_step");
    }
}

}  // namespace

status solver::step(std::size_t k, device_span c, device_span out, step_outcome& outcome) {
    state& s = *state_;
    check_step(s, k);
    if (!owned(s, c) || !owned(s, out)) {
        throw std::invalid_argument(
            "device transport: a step reads and writes the solver's fields");
    }
    status st = reset_report(s);
    if (st.ok()) {
        st = replay_step(s, k, form_, c, out);
    }
    if (st.ok()) {
        st = read_report(s, 1, s.outcomes_host);
    }
    if (st.ok()) {
        outcome = s.outcomes_host.empty() ? step_outcome{} : s.outcomes_host.front();
    }
    return st;
}

status solver::steps(std::size_t k, std::size_t count, std::vector<step_outcome>& outcomes) {
    state& s = *state_;
    check_step(s, k);
    if (count > s.chunk) {
        throw std::invalid_argument("device transport: more steps than a chunk holds");
    }
    status st = reset_report(s);
    for (std::size_t m = 0; st.ok() && m < count; ++m) {
        st = replay_step(s, k, form_, s.fields[k], s.fields[k]);
    }
    if (st.ok()) {
        st = read_report(s, count, outcomes);
    }
    return st;
}

status solver::timed_steps(std::size_t k, device_span c, device_span out, std::size_t count,
                           double& seconds) {
    state& s = *state_;
    check_step(s, k);
    if (!owned(s, c) || !owned(s, out)) {
        throw std::invalid_argument(
            "device transport: a step reads and writes the solver's fields");
    }
    // Recorded before the timing, so that the time is the replays'.
    status st = replay_step(s, k, form_, c, out);
    if (st.ok()) {
        st = s.run->synchronize();
    }
    if (!st.ok()) {
        return st;
    }
    return s.run->device_seconds(
        [&] {
            status w;
            for (std::size_t m = 0; w.ok() && m < count; ++m) {
                w = reset_report(s);
                if (w.ok()) {
                    w = replay_step(s, k, form_, c, out);
                }
            }
            return w;
        },
        seconds);
}

status solver::budget_of(std::size_t k, host::budget& out) {
    state& s = *state_;
    if (k >= s.physics.size()) {
        throw std::invalid_argument("device transport: the class is out of range");
    }
    std::vector<double> b(budget_size);
    const status st =
        s.run->download(device_span{s.budgets.data + k * budget_size, budget_size}, b);
    if (!st.ok()) {
        return st;
    }
    out = host::budget{};
    if (b[b_initial_set] != 0.0) {
        out.initial = b[b_initial];
    }
    out.inflow = b[b_inflow];
    out.outflow = b[b_outflow];
    out.source = b[b_source];
    for (std::size_t slot = 0; slot < host::slots; ++slot) {
        out.deposited[slot] = b[b_deposited + slot];
    }
    if (b[b_current_set] != 0.0) {
        out.current = b[b_current];
    }
    out.leftover = b[b_leftover];
    return {};
}

status solver::set_budgets(const std::vector<host::budget>& budgets) {
    state& s = *state_;
    if (budgets.size() != s.physics.size()) {
        throw std::invalid_argument("device transport: the budgets are not one per class");
    }
    std::vector<double> all(budgets.size() * budget_size, 0.0);
    for (std::size_t k = 0; k < budgets.size(); ++k) {
        double* b = all.data() + k * budget_size;
        const host::budget& in = budgets[k];
        b[b_initial_set] = in.initial.has_value() ? 1.0 : 0.0;
        b[b_initial] = in.initial.value_or(0.0);
        b[b_inflow] = in.inflow;
        b[b_outflow] = in.outflow;
        b[b_source] = in.source;
        for (std::size_t slot = 0; slot < host::slots; ++slot) {
            b[b_deposited + slot] = in.deposited[slot];
        }
        b[b_current_set] = in.current.has_value() ? 1.0 : 0.0;
        b[b_current] = in.current.value_or(0.0);
        b[b_leftover] = in.leftover;
    }
    return s.run->upload(s.budgets, all);
}

void solver::set_unroll(std::size_t count) {
    if (count == 0) {
        throw std::invalid_argument("device transport: the unrolled form has at least one node");
    }
    state_->unroll = count;
}

std::size_t solver::unroll() const { return state_->unroll; }

graph_nodes solver::nodes(std::size_t k) const {
    if (k >= state_->physics.size()) {
        throw std::invalid_argument("device transport: the class is out of range");
    }
    return state_->graphs[k][form_index(form_)].nodes;
}

std::int64_t solver::recordings(std::size_t k) const {
    if (k >= state_->physics.size()) {
        throw std::invalid_argument("device transport: the class is out of range");
    }
    return state_->run->recordings(state_->graphs[k][form_index(form_)].slot);
}

status solver::read(quantity what, std::size_t k, int d, std::vector<double>& out) {
    state& s = *state_;
    if (k >= s.physics.size() || d < 0 || d > 1) {
        throw std::invalid_argument("device transport: the class or the direction is out of range");
    }
    if (!s.interval) {
        throw std::invalid_argument("device transport: no interval is set up");
    }
    const device_class& q = s.classes[k];
    device_span from;
    switch (what) {
        case quantity::advecting_velocity:
            from = q.velocity[d];
            break;
        case quantity::volume_flux:
            from = q.flux[d];
            break;
        case quantity::conductance:
            from = q.conductance[d];
            break;
        case quantity::deposition_step:
            from = q.deposit_dt[d];
            break;
        case quantity::inflow:
            from = q.inflow[d];
            break;
        case quantity::deposition_cell:
            from = q.deposit_cell;
            break;
        case quantity::source_step:
            from = q.has_source ? q.dt_rate : device_span{};
            break;
        case quantity::face_eddy_viscosity:
            from = s.turbulent ? s.nu_faces[d] : device_span{};
            break;
        case quantity::start_field:
            from = s.start;
            break;
        case quantity::explicit_field:
            from = s.c_star;
            break;
        case quantity::advective:
            from = s.adv[d];
            break;
        case quantity::diagonal:
            from = s.a_p;
            break;
        case quantity::rhs:
            from = s.b;
            break;
        case quantity::stop:
            from = device_span{s.reals.data + r_stop, 1};
            break;
    }
    out.assign(from.size, 0.0);
    return s.run->download(from, out);
}

status solver::source_total(std::size_t k, double& out) {
    state& s = *state_;
    if (k >= s.physics.size() || !s.interval) {
        throw std::invalid_argument("device transport: no such class, or no interval");
    }
    std::vector<double> v(1);
    const status st =
        s.run->download(device_span{s.classes[k].scalars.data + s_source_total, 1}, v);
    out = v[0];
    return st;
}

status solver::drawn(std::size_t k, std::vector<double>& out) {
    state& s = *state_;
    if (k >= s.physics.size() || !s.interval) {
        throw std::invalid_argument("device transport: no such class, or no interval");
    }
    const device_class& q = s.classes[k];
    out.assign(q.airs, 0.0);
    return s.run->download(device_span{q.scalars.data + scalars_fixed, q.airs}, out);
}

// ---------------------------------------------------------------------------
// The classes-together step's host side (prompt 102).

namespace {

status upload_together(solver::state& s) {
    const std::size_t classes = s.classes.size();
    std::vector<step_args> all(classes);
    for (std::size_t k = 0; k < classes; ++k) {
        // Prompt 101's arguments for class k in place on its resident field, with
        // the class's own scratch, words and sums in place of the shared ones.
        step_args a = arguments(s, k, s.fields[k], s.fields[k]);
        const auto& c = s.scratch[k];
        a.start = c.start.data;
        a.c_star = c.c_star.data;
        a.a_p = c.a_p.data;
        a.b = c.b.data;
        a.r = c.r.data;
        a.next = c.next.data;
        a.adv[0] = c.adv[0].data;
        a.adv[1] = c.adv[1].data;
        a.partials = c.partials.data;
        a.held = c.held.data;
        a.saved = s.saved.data + k * budget_size;
        a.words = s.together_words.data + k * words_count;
        a.reals = s.together_reals.data + k * reals_count;
        a.counters = reinterpret_cast<unsigned*>(s.together_counters.data + k * counters_count);
        a.report = s.together_reports.data + k * together_report;
        a.leftover = c.leftover.view();
        a.a.plan.results = s.batches[0].sums.results().data + s.batches[0].first_sum[k];
        a.bb.plan.results = s.batches[1].sums.results().data + s.batches[1].first_sum[k];
        a.c_batch.plan.results = s.batches[2].sums.results().data + s.batches[2].first_sum[k];
        all[k] = a;
    }
    std::vector<std::int64_t> words(args_words(classes), 0);
    std::memcpy(words.data(), all.data(), classes * sizeof(step_args));
    return s.run->upload_words(s.args, words);
}

void require_together(const solver::state& s) {
    if (!s.together) {
        throw std::invalid_argument(
            "device transport: the solver was made without the classes-together step");
    }
}

}  // namespace

internal::together_view internal::view_of(solver& owner) {
    solver::state& s = owner.own_state();
    require_together(s);
    together_view v;
    v.reports = s.together_reports.data;
    v.report_stride = together_report;
    v.words = s.together_words.data;
    v.budgets = s.budgets.data;
    v.saved = s.saved.data;
    v.fields = reinterpret_cast<double* const*>(s.field_ptrs.data);
    v.held = reinterpret_cast<const double* const*>(s.held_ptrs.data);
    v.classes = s.classes.size();
    return v;
}

status internal::build_classes_step(solver& owner, cudaGraph_t root, cudaGraph_t body,
                                    const together_control& given, const together_shape& shape,
                                    together_nodes& nodes) {
    solver::state& s = owner.own_state();
    require_together(s);
    if (!s.stepped) {
        throw std::invalid_argument("device transport: a classes-together step before set_step");
    }
    device_run<2>& run = *s.run;
    cudaStream_t stream = run.stream();
    together_control c = given;
    c.counters = reinterpret_cast<unsigned*>(s.launch_counters.data);
    c.classes = static_cast<std::int64_t>(s.classes.size());
    status st = detail::status_of(cudaGraphConditionalHandleCreate(&c.loop, root, 0, 0),
                                  "cudaGraphConditionalHandleCreate");
    if (!st.ok()) {
        return st;
    }
    const auto* all = reinterpret_cast<const step_args*>(s.args.data);
    const auto classes = static_cast<unsigned>(s.classes.size());
    const std::size_t n = s.grid.f.cell_count;
    const std::size_t faces = s.grid.f.face_count[0] + s.grid.f.face_count[1];
    const dim3 cells(detail::blocks_for(n), classes);
    const dim3 face_grid(detail::blocks_for(faces), classes);
    const auto launched = [](const char* name) { return detail::launched(name); };
    // A batch's sums in the shape's form (sums_form). Batch k reads the start
    // field (A), no field (B) or the output (C). The kernel that reads the sums
    // combines their nodes itself unless the form is `separate`.
    const bool combine = shape.sums != sums_form::separate;
    const auto sums = [&](int which) -> status {
        const auto& batch = s.batches[which];
        if (shape.sums == sums_form::in_leaves) {
            leaves_together<<<detail::blocks_for(batch.sums.leaves()), detail::threads, 0,
                              stream>>>(all, c, batch.sums.view(), batch.segments.data,
                                        batch.leaf_segment.data, which);
            return launched("leaves_together");
        }
        const dim3 grid(detail::blocks_for(static_cast<std::size_t>(
                            std::max<std::int64_t>(1, batch.longest))),
                        static_cast<unsigned>(batch.segment_count));
        terms_together<<<grid, detail::threads, 0, stream>>>(all, c, batch.segments.data,
                                                             batch.terms.data, which);
        const status w = launched("terms_together");
        if (!w.ok()) {
            return w;
        }
        return combine ? batch.sums.enqueue_leaves(run, batch.terms)
                       : batch.sums.enqueue(run, batch.terms);
    };
    const std::int64_t before = detail::graph_builder::count(body);
    detail::graph_builder build(stream);
    st = build.capture(body, [&] {
        copy_check_together<<<cells, detail::threads, 0, stream>>>(all, c);
        status w = launched("copy_check_together");
        if (w.ok()) {
            w = sums(0);
        }
        if (w.ok()) {
            recirculate_together<<<1, together_threads, 0, stream>>>(
                all, c, s.batches[0].sums.view(), combine);
            w = launched("recirculate_together");
        }
        if (w.ok()) {
            flux_together<<<face_grid, detail::threads, 0, stream>>>(all, c);
            w = launched("flux_together");
        }
        if (w.ok()) {
            update_together<<<cells, detail::threads, 0, stream>>>(all, c);
            w = launched("update_together");
        }
        if (w.ok()) {
            w = sums(1);
        }
        if (w.ok()) {
            book_together<<<1, together_threads, 0, stream>>>(all, c, s.batches[1].sums.view(),
                                                              combine);
            w = launched("book_together");
        }
        if (w.ok()) {
            setup_together<<<cells, detail::threads, 0, stream>>>(all, c);
            w = launched("setup_together");
        }
        return w;
    });
    cudaGraph_t loop_body = nullptr;
    if (st.ok()) {
        st = build.conditional(body, c.loop, cudaGraphCondTypeWhile, loop_body);
    }
    if (st.ok()) {
        st = build.capture(loop_body, [&] {
            fused_together<<<cells, detail::threads, 0, stream>>>(all, c);
            return launched("fused_together");
        });
    }
    if (st.ok()) {
        st = build.capture(body, [&] {
            final_together<<<classes, block_threads, 0, stream>>>(all, c);
            status w = launched("final_together");
            if (w.ok()) {
                finish_together<<<cells, detail::threads, 0, stream>>>(all, c);
                w = launched("finish_together");
            }
            if (w.ok()) {
                w = sums(2);
            }
            if (w.ok()) {
                close_together<<<1, together_threads, 0, stream>>>(
                    all, c, s.batches[2].sums.view(), combine);
                w = launched("close_together");
            }
            return w;
        });
    }
    if (st.ok()) {
        nodes.outside = detail::graph_builder::count(body) - before;
        nodes.per_iteration = detail::graph_builder::count(loop_body);
    }
    return st;
}

}  // namespace cfdcore::cuda::transport
