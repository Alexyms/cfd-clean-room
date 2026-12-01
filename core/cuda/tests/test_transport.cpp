// The class step on the device against the CPU core's (prompt 101, prediction
// (a)): every block's output on planted inputs, bit for bit, and the solve's
// stop at equality and on the cap's last sweep, a breach and the refusals.
//
// Each planted room is stepped by `cfdcore::transport::solver<2>` (the CPU
// core) and `cfdcore::cuda::transport::solver` (the device) from the same
// inputs; the interval's quantities, the step's intermediate arrays (the start
// field, the recirculated inflow values, the advective fluxes, the explicit
// update), the implicit system's diagonal and right-hand side, the field, the
// record and every budget term are compared by their bits.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include "cfdcore/cuda/transport.hpp"
#include "cfdcore/grid.hpp"
#include "cfdcore/scalar.hpp"
#include "cfdcore/transport.hpp"
#include "device_tests.hpp"

namespace {

namespace host = cfdcore::transport;
namespace device = cfdcore::cuda::transport;
using cuda_tests::bits;
using cuda_tests::bits_differing;

// The forms the parity tests run: the Jacobi iteration unfused and fused, and the
// unrolled form with a prefix of one node (the while node takes over from the
// second sweep), of three and of sixteen (the stop is inside the prefix).
struct variant {
    device::jacobi_form form;
    std::size_t unroll;
};
constexpr variant variants[] = {
    {device::jacobi_form::unfused, 1},   {device::jacobi_form::fused, 1},
    {device::jacobi_form::unrolled, 1},  {device::jacobi_form::unrolled, 3},
    {device::jacobi_form::unrolled, 16},
};

void use(device::solver& solver, const variant& v) {
    solver.set_form(v.form);
    solver.set_unroll(v.unroll);
}

constexpr std::int32_t fluid_type = 0;
constexpr std::int32_t solid_type = 1;
constexpr std::int32_t floor_code = 1;
constexpr std::int32_t ceiling_code = 2;
constexpr std::int32_t wall_code = 3;
constexpr std::size_t classes = 3;

// A deterministic value in [0, 1) for index i and a stream, so that a planted
// array needs no generator.
double hashed(std::size_t i, std::uint64_t stream) {
    std::uint64_t z = 0x9e3779b97f4a7c15ULL * (i + 1) + 0x632be59bd9b4e019ULL * stream;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z ^= z >> 31;
    return static_cast<double>(z >> 11) * 0x1.0p-53;
}

// A bool array that a span can view (std::vector<bool> holds bits).
struct flags {
    explicit flags(std::size_t n) : values(std::make_unique<bool[]>(n)), size(n) {}
    std::span<const bool> span() const { return {values.get(), size}; }
    bool& operator[](std::size_t i) { return values[i]; }
    bool operator[](std::size_t i) const { return values[i]; }
    std::unique_ptr<bool[]> values;
    std::size_t size;
};

// What a planted room is given.
struct options {
    std::size_t nx = 37;
    std::size_t ny = 17;
    bool vents = true;      // vent faces on the shelf, a discharge and an exhaust
    bool turbulent = true;  // an eddy viscosity
    bool sources = true;    // a source on classes 0 and 2
    bool drift = true;      // a drift on classes 0 and 2
    bool at_rest = false;   // no air velocity, no settling, no drift
    bool supply = true;     // inflow values on the faces (false: nothing is supplied)
    bool deposits = true;   // deposition on the faces
    bool diffusive = true;  // a Brownian diffusion coefficient on every class
    bool shared_discharge = false;  // recirculations 0 and 1 discharge through the same faces
    bool empty_intake = false;      // a fourth recirculation that draws from no face
    bool upwind = false;
    double stretch = 1.03;  // the cells' growth along each direction
    std::int64_t max_sweeps = 200;
    double tol = 1.0e-6;
    double limit = 1.0e-4;
    double share = 0.1;
};

// A planted room: a grid with a SOLID block on the floor and a SOLID shelf
// clear of the floor and the ceiling, so that every orientation of a face
// beside a SOLID cell exists; face velocities of both signs with zeros;
// conditions per class with inflow values, deposition on the domain and the
// SOLID faces, surface codes drawn from the four, settling on half the y
// faces; with vents, vent faces on the shelf's four sides, and three
// recirculations per class (fractions 0, 0.37 and 1) whose intakes and
// discharges are on x faces and y faces with the SOLID cell on either side.
struct room {
    explicit room(const options& o)
        : opt(o),
          nx(o.nx),
          ny(o.ny),
          x(nx + 1),
          xc(nx),
          y(ny + 1),
          yc(ny),
          types(nx * ny, fluid_type),
          dx(nx),
          dy(ny),
          dx_face(nx + 1),
          dy_face(ny + 1),
          u((nx + 1) * ny),
          v(nx * (ny + 1)),
          eddy(nx * ny),
          vent_u((nx + 1) * ny),
          vent_v(nx * (ny + 1)) {
        double at = 0.0;
        double width = 0.05;
        for (std::size_t i = 0; i <= nx; ++i) {
            x[i] = at;
            at += width;
            width *= o.stretch;
        }
        at = 0.0;
        width = 0.04;
        for (std::size_t j = 0; j <= ny; ++j) {
            y[j] = at;
            at += width;
            width *= o.stretch;
        }
        for (std::size_t i = 0; i < nx; ++i) {
            xc[i] = 0.5 * (x[i] + x[i + 1]);
            dx[i] = x[i + 1] - x[i];
        }
        for (std::size_t j = 0; j < ny; ++j) {
            yc[j] = 0.5 * (y[j] + y[j + 1]);
            dy[j] = y[j + 1] - y[j];
        }
        dx_face[0] = xc[0] - x[0];
        dx_face[nx] = x[nx] - xc[nx - 1];
        for (std::size_t i = 1; i < nx; ++i) {
            dx_face[i] = xc[i] - xc[i - 1];
        }
        dy_face[0] = yc[0] - y[0];
        dy_face[ny] = y[ny] - yc[ny - 1];
        for (std::size_t j = 1; j < ny; ++j) {
            dy_face[j] = yc[j] - yc[j - 1];
        }
        // A block on the floor, and a shelf clear of the floor and the ceiling.
        for (std::size_t j = 0; j < ny / 4; ++j) {
            for (std::size_t i = nx / 5; i < nx / 5 + 3; ++i) {
                types[j * nx + i] = solid_type;
            }
        }
        shelf_i0 = nx / 2;
        shelf_i1 = nx / 2 + 4;
        shelf_j0 = ny / 2;
        shelf_j1 = ny / 2 + 2;
        for (std::size_t j = shelf_j0; j < shelf_j1; ++j) {
            for (std::size_t i = shelf_i0; i < shelf_i1; ++i) {
                types[j * nx + i] = solid_type;
            }
        }
        g = std::make_unique<cfdcore::grid::grid<2>>(cfdcore::grid::grid_input<2>{
            .faces = {x, y}, .centres = {xc, yc}, .cell_type = types, .solid = solid_type});
        scheme = std::make_unique<cfdcore::scalar::scheme<2>>(*g);
        for (std::size_t f = 0; f < u.size(); ++f) {
            u[f] = o.at_rest ? 0.0 : planted_velocity(f, 1);
        }
        for (std::size_t f = 0; f < v.size(); ++f) {
            v[f] = o.at_rest ? 0.0 : planted_velocity(f, 2);
        }
        for (std::size_t i = 0; i < eddy.size(); ++i) {
            // A large value in a SOLID cell, which the step must not read.
            const double nu = std::pow(10.0, -6.0 + 4.0 * hashed(i, 4));
            eddy[i] = solid(i) ? 1.0e3 : (hashed(i, 3) < 0.1 ? 0.0 : nu);
        }
        if (o.vents) {
            plant_vents();
        }
        for (std::size_t k = 0; k < classes; ++k) {
            per_class.push_back(std::make_unique<class_inputs>(*this, k));
        }
    }

    bool solid(std::size_t cell) const { return types[cell] == solid_type; }
    bool solid(std::size_t i, std::size_t j) const { return solid(j * nx + i); }

    // Both signs over four decades, zero on a tenth of the faces.
    double planted_velocity(std::size_t f, std::uint64_t stream) const {
        const double h = hashed(f, stream);
        if (h < 0.1) {
            return 0.0;
        }
        const double sign = hashed(f, stream + 100) < 0.5 ? -1.0 : 1.0;
        return sign * 0.2 * std::pow(10.0, -3.0 * hashed(f, stream + 200));
    }

    // The shelf's faces: its left and right x faces and its bottom and top y
    // faces, each the SOLID cell on one side.
    std::size_t u_face(std::size_t i, std::size_t j) const { return j * (nx + 1) + i; }
    std::size_t v_face(std::size_t i, std::size_t j) const { return j * nx + i; }

    void plant_vents() {
        for (std::size_t j = shelf_j0; j < shelf_j1; ++j) {
            vent_u[u_face(shelf_i0, j)] = true;  // SOLID on the high side
            vent_u[u_face(shelf_i1, j)] = true;  // SOLID on the low side
        }
        for (std::size_t i = shelf_i0; i < shelf_i1; ++i) {
            vent_v[v_face(i, shelf_j0)] = true;  // SOLID above
            vent_v[v_face(i, shelf_j1)] = true;  // SOLID below
        }
        // The vent faces carry the air both ways, so that a vent face both
        // enters and leaves the room.
        for (std::size_t j = shelf_j0; j < shelf_j1; ++j) {
            u[u_face(shelf_i0, j)] = (j % 2 == 0 ? 1.0 : -1.0) * 0.05;
            u[u_face(shelf_i1, j)] = (j % 2 == 0 ? -1.0 : 1.0) * 0.04;
        }
        for (std::size_t i = shelf_i0; i < shelf_i1; ++i) {
            v[v_face(i, shelf_j0)] = (i % 2 == 0 ? 1.0 : -1.0) * 0.03;
            v[v_face(i, shelf_j1)] = (i % 2 == 0 ? -1.0 : 1.0) * 0.02;
        }
    }

    // One class's conditions and its arrays.
    struct class_inputs {
        class_inputs(const room& r, std::size_t k)
            : inflow_u(r.u.size()),
              inflow_v(r.v.size()),
              deposition_u(r.u.size()),
              deposition_v(r.v.size()),
              surface_u(r.u.size()),
              surface_v(r.v.size()),
              settling(r.v.size()),
              drift_u(r.u.size()),
              drift_v(r.v.size()),
              source(r.nx * r.ny, 0.0) {
            const std::uint64_t s = 1000 * (k + 1);
            const auto plant = [&](std::vector<double>& inflow, std::vector<double>& deposition,
                                   std::vector<std::int32_t>& surface, std::uint64_t t,
                                   const auto& edge, const auto& beside) {
                for (std::size_t f = 0; f < inflow.size(); ++f) {
                    inflow[f] = r.opt.supply && hashed(f, s + t) < 0.3
                                    ? std::pow(10.0, -2.0 + 9.0 * hashed(f, s + t + 1))
                                    : 0.0;
                    if (!r.opt.deposits) {
                        // No deposition anywhere: the surface codes still stand.
                    } else if (edge(f) || beside(f)) {
                        deposition[f] = 1.0e-4 * (0.5 + hashed(f, s + t + 2));
                    } else if (hashed(f, s + t + 3) < 0.1) {
                        deposition[f] = std::pow(10.0, -5.0 + 3.0 * hashed(f, s + t + 4));
                    }
                    if (edge(f)) {
                        const std::int32_t codes[4] = {0, floor_code, ceiling_code, wall_code};
                        surface[f] = codes[static_cast<std::size_t>(4.0 * hashed(f, s + t + 5))];
                    }
                }
            };
            plant(
                inflow_u, deposition_u, surface_u, 10,
                [&](std::size_t f) { return f % (r.nx + 1) == 0 || f % (r.nx + 1) == r.nx; },
                [&](std::size_t f) {
                    const std::size_t i = f % (r.nx + 1);
                    const std::size_t j = f / (r.nx + 1);
                    return i > 0 && i < r.nx && r.solid(i - 1, j) != r.solid(i, j);
                });
            plant(
                inflow_v, deposition_v, surface_v, 20,
                [&](std::size_t f) { return f < r.nx || f >= r.nx * r.ny; },
                [&](std::size_t f) {
                    const std::size_t i = f % r.nx;
                    const std::size_t j = f / r.nx;
                    return j > 0 && j < r.ny && r.solid(i, j - 1) != r.solid(i, j);
                });
            for (std::size_t f = 0; f < settling.size; ++f) {
                settling[f] = !r.opt.at_rest && hashed(f, s + 30) < 0.5;
            }
            for (std::size_t f = 0; f < drift_u.size(); ++f) {
                drift_u[f] = 0.01 * (hashed(f, s + 40) - 0.5);
            }
            for (std::size_t f = 0; f < drift_v.size(); ++f) {
                drift_v[f] = 0.01 * (hashed(f, s + 41) - 0.5);
            }
            for (std::size_t i = 0; i < source.size(); ++i) {
                if (!r.solid(i) && hashed(i, s + 50) < 0.05) {
                    source[i] = std::pow(10.0, 1.0 + 5.0 * hashed(i, s + 51));
                }
            }
            if (r.opt.vents) {
                plant_recirculation(r, k);
            }
        }

        // Three recirculations, fractions 0, 0.37 and 1: the first draws from
        // the shelf's left x faces and its bottom y faces and discharges
        // through its right x faces; the second draws from the right x faces
        // and the top y faces and discharges through the bottom y faces and
        // the left x faces; the third draws from the top y faces and
        // discharges through the top y faces too (a face both intake and
        // discharge). Class 1's fractions are rotated.
        //
        // With `shared_discharge`, the first also discharges through the
        // bottom y faces that the second does, so that the later one's value
        // is the face's. With `empty_intake`, a fourth draws from no face (its
        // drawn flux is an empty sum) and discharges through the top y faces.
        void plant_recirculation(const room& r, std::size_t k) {
            const double fractions[3] = {0.0, 0.37, 1.0};
            for (std::size_t p = 0; p < (r.opt.empty_intake ? 4u : 3u); ++p) {
                intake_u.emplace_back(std::make_unique<flags>(r.u.size()));
                intake_v.emplace_back(std::make_unique<flags>(r.v.size()));
                discharge_u.emplace_back(std::make_unique<flags>(r.u.size()));
                discharge_v.emplace_back(std::make_unique<flags>(r.v.size()));
                passed.push_back(fractions[(p + k) % 3]);
            }
            for (std::size_t j = r.shelf_j0; j < r.shelf_j1; ++j) {
                (*intake_u[0])[r.u_face(r.shelf_i0, j)] = true;
                (*discharge_u[0])[r.u_face(r.shelf_i1, j)] = true;
                (*intake_u[1])[r.u_face(r.shelf_i1, j)] = true;
                (*discharge_u[1])[r.u_face(r.shelf_i0, j)] = true;
            }
            for (std::size_t i = r.shelf_i0; i < r.shelf_i1; ++i) {
                (*intake_v[0])[r.v_face(i, r.shelf_j0)] = true;
                (*intake_v[1])[r.v_face(i, r.shelf_j1)] = true;
                (*discharge_v[1])[r.v_face(i, r.shelf_j0)] = true;
                (*intake_v[2])[r.v_face(i, r.shelf_j1)] = true;
                (*discharge_v[2])[r.v_face(i, r.shelf_j1)] = true;
                if (r.opt.shared_discharge) {
                    (*discharge_v[0])[r.v_face(i, r.shelf_j0)] = true;
                }
                if (r.opt.empty_intake) {
                    (*discharge_v[3])[r.v_face(i, r.shelf_j1)] = true;
                }
            }
        }

        std::vector<double> inflow_u, inflow_v, deposition_u, deposition_v;
        std::vector<std::int32_t> surface_u, surface_v;
        flags settling;
        std::vector<double> drift_u, drift_v, source;
        std::vector<std::unique_ptr<flags>> intake_u, intake_v, discharge_u, discharge_v;
        std::vector<double> passed;
    };

    host::geometry<2> spacing() const {
        return {.widths = {std::span<const double>(dx), std::span<const double>(dy)},
                .face_distances = {std::span<const double>(dx_face),
                                   std::span<const double>(dy_face)}};
    }

    host::settings keys() const {
        host::settings s;
        s.cfl = 0.4;
        s.upwind = opt.upwind;
        s.max_sweeps = opt.max_sweeps;
        s.tol = opt.tol;
        s.limit = opt.limit;
        s.share = opt.share;
        s.horizon = 120.0;
        s.schmidt = 0.7;
        s.surface_codes = {floor_code, ceiling_code, wall_code};
        return s;
    }

    std::vector<host::class_physics> physics() const {
        // (settling, diffusion): a Brownian coefficient is positive in the
        // product, and zero here only to reach a system that does not diffuse.
        if (!opt.diffusive) {
            return {{0.0, 0.0}, {3.0e-4, 0.0}, {2.5e-3, 0.0}};
        }
        return {{0.0, 2.0e-5}, {3.0e-4, 6.0e-6}, {2.5e-3, 1.1e-7}};
    }

    std::vector<host::conditions<2>> conditions() const {
        std::vector<host::conditions<2>> out;
        for (std::size_t k = 0; k < classes; ++k) {
            const class_inputs& c = *per_class[k];
            host::conditions<2> h;
            h.inflow = {std::span<const double>(c.inflow_u), std::span<const double>(c.inflow_v)};
            h.deposition = {std::span<const double>(c.deposition_u),
                            std::span<const double>(c.deposition_v)};
            h.surface = {std::span<const std::int32_t>(c.surface_u),
                         std::span<const std::int32_t>(c.surface_v)};
            h.settling = c.settling.span();
            if (opt.vents) {
                h.vents = {vent_u.span(), vent_v.span()};
                for (std::size_t p = 0; p < c.passed.size(); ++p) {
                    host::recirculation<2> rec;
                    rec.intake = {c.intake_u[p]->span(), c.intake_v[p]->span()};
                    rec.discharge = {c.discharge_u[p]->span(), c.discharge_v[p]->span()};
                    rec.passed = c.passed[p];
                    h.recirculations.push_back(rec);
                }
            }
            out.push_back(h);
        }
        return out;
    }

    host::interval_input<2> input() const {
        host::interval_input<2> in;
        in.faces = {std::span<const double>(u), std::span<const double>(v)};
        if (opt.drift && !opt.at_rest) {
            for (std::size_t k = 0; k < classes; ++k) {
                const class_inputs& c = *per_class[k];
                if (k == 1) {
                    in.drift.push_back({});
                } else {
                    in.drift.push_back(
                        {std::span<const double>(c.drift_u), std::span<const double>(c.drift_v)});
                }
            }
        }
        if (opt.turbulent) {
            in.eddy_viscosity = eddy;
        }
        if (opt.sources) {
            for (std::size_t k = 0; k < classes; ++k) {
                if (k == 1) {
                    in.sources.push_back({});
                } else {
                    in.sources.push_back(per_class[k]->source);
                }
            }
        }
        return in;
    }

    // A planted class field: positive over nine decades, with zeros and
    // subnormals on some cells, and a large value in the SOLID cells, which the
    // step zeroes.
    std::vector<double> field(std::uint64_t stream, const char* kind = "mixed") const {
        std::vector<double> c(nx * ny);
        const std::string_view k(kind);
        for (std::size_t i = 0; i < c.size(); ++i) {
            const double h = hashed(i, stream);
            if (k == "zero") {
                c[i] = 0.0;
            } else if (k == "subnormal") {
                c[i] = h < 0.5 ? 0x1.0p-1060 * (1.0 + 7.0 * hashed(i, stream + 1)) : 0.0;
            } else if (k == "negative") {
                c[i] = -std::pow(10.0, -3.0 + 9.0 * h);
            } else {
                c[i] = h < 0.05   ? 0.0
                       : h < 0.1  ? 0x1.0p-1050 * (1.0 + hashed(i, stream + 1))
                                  : std::pow(10.0, -3.0 + 9.0 * hashed(i, stream + 2));
            }
            if (solid(i)) {
                c[i] = 7.0e9;
            }
        }
        return c;
    }

    options opt;
    std::size_t nx, ny;
    std::size_t shelf_i0 = 0, shelf_i1 = 0, shelf_j0 = 0, shelf_j1 = 0;
    std::vector<double> x, xc, y, yc;
    std::vector<std::int32_t> types;
    std::vector<double> dx, dy, dx_face, dy_face, u, v, eddy;
    flags vent_u, vent_v;
    std::unique_ptr<cfdcore::grid::grid<2>> g;
    std::unique_ptr<cfdcore::scalar::scheme<2>> scheme;
    std::vector<std::unique_ptr<class_inputs>> per_class;
};

// The CPU core's solver and the device's on one room, each interval and step
// set up alike.
struct pair {
    explicit pair(const room& r_) : r(r_) {
        cpu = std::make_unique<host::solver<2>>(*r.scheme, r.spacing(), r.keys(), r.physics());
        cfdcore::cuda::status st;
        dev = device::solver::create(*r.scheme, r.spacing(), r.keys(), r.physics(), 8, st);
        EXPECT_TRUE(st.ok()) << st.call << ": " << st.message;
    }

    // Sets the interval on both and the step at `share` of the smallest
    // stable step; returns the CPU core's refusal (the device's is compared).
    host::refusal interval(double share = 0.9) {
        const auto each = r.conditions();
        const auto in = r.input();
        const host::refusal a = cpu->set_interval(each, in);
        host::refusal b;
        const cfdcore::cuda::status st = dev->set_interval(each, in, b);
        EXPECT_TRUE(st.ok()) << st.call << ": " << st.message;
        EXPECT_EQ(a.code, b.code);
        EXPECT_EQ(a.size_class, b.size_class);
        if (!a.ok()) {
            return a;
        }
        double stable = std::numeric_limits<double>::infinity();
        for (std::size_t k = 0; k < classes; ++k) {
            EXPECT_EQ(bits(cpu->stable_dt(k)), bits(dev->stable_dt(k))) << "stable_dt " << k;
            stable = std::min(stable, cpu->stable_dt(k));
        }
        dt = std::isfinite(stable) ? share * stable : 0.05;
        const host::refusal c = cpu->set_step(dt);
        host::refusal d;
        EXPECT_TRUE(dev->set_step(dt, d).ok());
        EXPECT_EQ(c.code, d.code);
        return c;
    }

    std::vector<double> read(device::solver::quantity q, std::size_t k, int d) {
        std::vector<double> out;
        EXPECT_TRUE(dev->read(q, k, d, out).ok());
        return out;
    }

    const room& r;
    std::unique_ptr<host::solver<2>> cpu;
    std::unique_ptr<device::solver> dev;
    double dt = 0.0;
};

std::vector<double> to_vector(std::span<const double> s) { return {s.begin(), s.end()}; }

// The CPU core's solver alone, its interval set and its step the same share of
// the smallest stable step as `pair::interval` takes.
std::unique_ptr<host::solver<2>> cpu_with_interval(const room& r, double share = 0.9) {
    auto cpu = std::make_unique<host::solver<2>>(*r.scheme, r.spacing(), r.keys(), r.physics());
    EXPECT_TRUE(cpu->set_interval(r.conditions(), r.input()).ok());
    double stable = std::numeric_limits<double>::infinity();
    for (std::size_t k = 0; k < classes; ++k) {
        stable = std::min(stable, cpu->stable_dt(k));
    }
    EXPECT_TRUE(cpu->set_step(std::isfinite(stable) ? share * stable : 0.05).ok());
    return cpu;
}

// The budget's ten terms as bits, a missing optional as a marker.
std::vector<std::uint64_t> budget_bits(const host::budget& b) {
    const std::uint64_t none = 0xdeadbeefULL;
    std::vector<std::uint64_t> out = {b.initial ? bits(*b.initial) : none, bits(b.inflow),
                                      bits(b.outflow), bits(b.source)};
    for (const double x : b.deposited) {
        out.push_back(bits(x));
    }
    out.push_back(b.current ? bits(*b.current) : none);
    out.push_back(bits(b.leftover));
    return out;
}

// One step of class k from `c` on both, every output compared. Returns the
// CPU core's output field and refusal.
struct stepped {
    std::vector<double> field;
    host::refusal refused;
    host::step_record record;
};

stepped step_both(pair& p, std::size_t k, const std::vector<double>& c, bool blocks = true) {
    const std::size_t n = c.size();
    stepped out;
    out.field.assign(n, std::nan(""));
    out.refused = p.cpu->step(k, c, out.field, out.record);
    EXPECT_TRUE(p.dev->upload(p.dev->field(k), c).ok());
    device::step_outcome got;
    const cfdcore::cuda::status st = p.dev->step(k, p.dev->field(k), p.dev->spare(), got);
    EXPECT_TRUE(st.ok()) << st.call << ": " << st.message;
    EXPECT_EQ(static_cast<int>(out.refused.code), static_cast<int>(got.refused.code));
    EXPECT_EQ(out.refused.size_class, got.refused.size_class);
    EXPECT_EQ(bits(out.refused.value), bits(got.refused.value));
    EXPECT_EQ(bits(out.refused.other), bits(got.refused.other));
    const bool wrote = out.refused.ok() || out.refused.code == host::status::breach;
    if (wrote) {
        EXPECT_EQ(out.record.sweeps, got.record.sweeps);
        EXPECT_EQ(out.record.converged, got.record.converged);
        EXPECT_EQ(bits(out.record.leftover), bits(got.record.leftover));
        EXPECT_EQ(bits(out.record.bound), bits(got.record.bound));
        EXPECT_EQ(bits(out.record.accumulated), bits(got.record.accumulated));
        EXPECT_EQ(bits(out.record.supplied), bits(got.record.supplied));
        EXPECT_EQ(out.record.leftover_sums, got.record.leftover_sums);
        std::vector<double> field(n);
        EXPECT_TRUE(p.dev->download(p.dev->spare(), field).ok());
        EXPECT_EQ(bits_differing(out.field, field), 0u) << "the field";
    }
    for (std::size_t j = 0; j < classes; ++j) {
        host::budget b;
        EXPECT_TRUE(p.dev->budget_of(j, b).ok());
        EXPECT_EQ(budget_bits(p.cpu->budget_of(j)), budget_bits(b)) << "the budget of class " << j;
    }
    if (blocks && wrote) {
        using q = device::solver::quantity;
        EXPECT_EQ(bits_differing(to_vector(p.cpu->start_field()), p.read(q::start_field, 0, 0)), 0u)
            << "the start field";
        EXPECT_EQ(
            bits_differing(to_vector(p.cpu->explicit_field()), p.read(q::explicit_field, 0, 0)),
            0u)
            << "the explicit update";
        for (int d = 0; d < 2; ++d) {
            EXPECT_EQ(bits_differing(to_vector(p.cpu->advective(d)), p.read(q::advective, 0, d)),
                      0u)
                << "the advective fluxes " << d;
            EXPECT_EQ(bits_differing(to_vector(p.cpu->inflow(k, d)), p.read(q::inflow, k, d)), 0u)
                << "the recirculated inflow values " << d;
        }
    }
    return out;
}

void expect_interval_equal(pair& p) {
    using q = device::solver::quantity;
    for (std::size_t k = 0; k < classes; ++k) {
        for (int d = 0; d < 2; ++d) {
            EXPECT_EQ(bits_differing(to_vector(p.cpu->advecting_velocity(k, d)),
                                     p.read(q::advecting_velocity, k, d)),
                      0u)
                << "advecting velocity " << k << " " << d;
            EXPECT_EQ(bits_differing(to_vector(p.cpu->volume_flux(k, d)),
                                     p.read(q::volume_flux, k, d)),
                      0u)
                << "volume flux " << k << " " << d;
            EXPECT_EQ(bits_differing(to_vector(p.cpu->conductance(k, d)),
                                     p.read(q::conductance, k, d)),
                      0u)
                << "conductance " << k << " " << d;
            EXPECT_EQ(bits_differing(to_vector(p.cpu->deposition_step(k, d)),
                                     p.read(q::deposition_step, k, d)),
                      0u)
                << "deposition step " << k << " " << d;
            EXPECT_EQ(bits_differing(to_vector(p.cpu->face_eddy_viscosity(d)),
                                     p.read(q::face_eddy_viscosity, k, d)),
                      0u)
                << "face eddy viscosity " << d;
        }
        EXPECT_EQ(bits_differing(to_vector(p.cpu->deposition_cell(k)),
                                 p.read(q::deposition_cell, k, 0)),
                  0u)
            << "deposition cell " << k;
        EXPECT_EQ(
            bits_differing(to_vector(p.cpu->source_step(k)), p.read(q::source_step, k, 0)), 0u)
            << "source step " << k;
        double total = 0.0;
        EXPECT_TRUE(p.dev->source_total(k, total).ok());
        EXPECT_EQ(bits(p.cpu->source_total(k)), bits(total)) << "source total " << k;
        std::vector<double> drawn;
        EXPECT_TRUE(p.dev->drawn(k, drawn).ok());
        EXPECT_EQ(bits_differing(to_vector(p.cpu->drawn(k)), drawn), 0u) << "drawn " << k;
    }
}

// Three steps of every class carried from one field, in both forms.
void three_steps(const options& o) {
    const room r(o);
    for (const variant v : variants) {
        pair p(r);
        use(*p.dev, v);
        ASSERT_TRUE(p.interval().ok());
        expect_interval_equal(p);
        std::array<std::vector<double>, classes> fields;
        for (std::size_t k = 0; k < classes; ++k) {
            fields[k] = r.field(10 + k);
        }
        for (int n = 0; n < 3; ++n) {
            for (std::size_t k = 0; k < classes; ++k) {
                const stepped s = step_both(p, k, fields[k]);
                ASSERT_TRUE(s.refused.ok()) << static_cast<int>(s.refused.code);
                fields[k] = s.field;
            }
        }
    }
}

TEST(DeviceTransport, EveryBlockEqualsTheCpuCoresWithVentsAndRecirculation) {
    REQUIRE_DEVICE();
    three_steps(options{});
}

TEST(DeviceTransport, EveryBlockEqualsTheCpuCoresUpwindLaminarWithoutVents) {
    REQUIRE_DEVICE();
    options o;
    o.vents = false;
    o.turbulent = false;
    o.upwind = true;
    o.sources = false;
    three_steps(o);
}

TEST(DeviceTransport, EveryBlockEqualsTheCpuCoresOnAFieldAtRest) {
    REQUIRE_DEVICE();
    options o;
    o.at_rest = true;
    o.vents = false;
    three_steps(o);
}

TEST(DeviceTransport, EveryBlockEqualsTheCpuCoresOnTheProductGrid) {
    REQUIRE_DEVICE();
    // 320 by 120: direction 0's interior faces fill NumPy's buffer five times,
    // and every plan has many leaves.
    options o;
    o.nx = 320;
    o.ny = 120;
    o.stretch = 1.0;
    three_steps(o);
}

TEST(DeviceTransport, ZeroAndSubnormalFieldsEqualTheCpuCores) {
    REQUIRE_DEVICE();
    const room r(options{});
    for (const char* kind : {"zero", "subnormal"}) {
        pair p(r);
        ASSERT_TRUE(p.interval().ok());
        for (std::size_t k = 0; k < classes; ++k) {
            std::vector<double> c = r.field(20 + k, kind);
            for (int n = 0; n < 2; ++n) {
                const stepped s = step_both(p, k, c);
                ASSERT_TRUE(s.refused.ok()) << kind;
                c = s.field;
            }
        }
    }
}

TEST(DeviceTransport, TheSolveSetUpEqualsTheCpuCores) {
    REQUIRE_DEVICE();
    // The diagonal, the right-hand side and the stop of the implicit system,
    // read from the device after a step, against scalar::implicit_system on the
    // CPU core's explicit update with the CPU core's interval arrays.
    const room r(options{});
    pair p(r);
    ASSERT_TRUE(p.interval().ok());
    const std::size_t k = 2;
    const stepped s = step_both(p, k, r.field(31), false);
    ASSERT_TRUE(s.refused.ok());
    cfdcore::scalar::implicit_scratch<2> scratch(r.g->fields());
    cfdcore::scalar::implicit_input<2> in{};
    const auto c_star = to_vector(p.cpu->explicit_field());
    in.c_star = c_star;
    in.volume = p.cpu->volumes();
    in.dt = p.dt;
    in.conductance = {p.cpu->conductance(k, 0), p.cpu->conductance(k, 1)};
    in.sink = p.cpu->deposition_cell(k);
    flags solid(r.types.size());
    for (std::size_t i = 0; i < r.types.size(); ++i) {
        solid[i] = r.solid(i);
    }
    in.solid = solid.span();
    in.tol = r.keys().tol;
    const auto setup = cfdcore::scalar::implicit_system(in, scratch);
    ASSERT_TRUE(setup.diffuses);
    using q = device::solver::quantity;
    EXPECT_EQ(bits_differing(scratch.a_p, p.read(q::diagonal, k, 0)), 0u) << "the diagonal";
    EXPECT_EQ(bits_differing(scratch.b, p.read(q::rhs, k, 0)), 0u) << "the right-hand side";
    EXPECT_EQ(bits(setup.stop), bits(p.read(q::stop, k, 0).at(0))) << "the stop";
}

// The tolerance whose product with the largest |b| is `stop` exactly, from the
// doubles within a few hundred units in the last place of stop / largest_b,
// or none.
std::optional<double> tolerance_for(double stop, double largest_b) {
    const double guess = stop / largest_b;
    double up = guess;
    double down = guess;
    for (int step = 0; step < 400; ++step) {
        if (up * largest_b == stop) {
            return up;
        }
        if (down * largest_b == stop) {
            return down;
        }
        up = std::nextafter(up, 1.0);
        down = std::nextafter(down, 0.0);
    }
    return std::nullopt;
}

TEST(DeviceTransport, TheSolveStopsAtEqualityAndOnTheCapsLastSweep) {
    REQUIRE_DEVICE();
    // The residual's largest magnitude after k sweeps, from a CPU solve held to
    // k sweeps with the stop out of reach; the stop then set to it: the solve
    // stops at sweep k, converged, on both sides, also with the cap at k (the
    // cap's last sweep converged and not capped) and capped one sweep short.
    options base;
    base.share = 1.0e6;  // the leftover's bound never decides
    const room probe_room(base);
    pair probe(probe_room);
    ASSERT_TRUE(probe.interval().ok());
    const std::size_t k = 0;
    const std::vector<double> c = probe_room.field(41);
    ASSERT_TRUE(step_both(probe, k, c, false).refused.ok());
    cfdcore::scalar::implicit_scratch<2> scratch(probe_room.g->fields());
    cfdcore::scalar::implicit_input<2> in{};
    const auto c_star = to_vector(probe.cpu->explicit_field());
    in.c_star = c_star;
    in.volume = probe.cpu->volumes();
    in.dt = probe.dt;
    in.conductance = {probe.cpu->conductance(k, 0), probe.cpu->conductance(k, 1)};
    in.sink = probe.cpu->deposition_cell(k);
    flags solid(probe_room.types.size());
    for (std::size_t i = 0; i < probe_room.types.size(); ++i) {
        solid[i] = probe_room.solid(i);
    }
    in.solid = solid.span();
    in.method = cfdcore::scalar::implicit_method::jacobi;
    // The first count of sweeps from four whose largest residual some
    // tolerance meets exactly.
    std::int64_t sweeps = 0;
    std::optional<double> tol;
    for (std::int64_t k_sweeps = 4; k_sweeps < 12 && !tol; ++k_sweeps) {
        in.tol = 0.0;
        in.max_iter = k_sweeps;
        std::vector<double> out(c.size());
        cfdcore::scalar::implicit_result result;
        ASSERT_EQ(cfdcore::scalar::implicit_step(in, scratch, out, result),
                  cfdcore::scalar::implicit_status::ok);
        ASSERT_EQ(result.iterations, k_sweeps);
        double largest_r = 0.0;
        double largest_b = 0.0;
        for (std::size_t i = 0; i < c.size(); ++i) {
            largest_r = std::max(largest_r, std::fabs(scratch.residual[i]));
            largest_b = std::max(largest_b, std::fabs(scratch.b[i]));
        }
        tol = tolerance_for(largest_r, largest_b);
        sweeps = k_sweeps;
    }
    ASSERT_TRUE(tol.has_value()) << "no tolerance gives the stop exactly";
    struct expectation {
        std::int64_t cap;
        std::int64_t sweeps;
        bool converged;
    };
    for (const expectation e : {expectation{200, sweeps, true}, expectation{sweeps, sweeps, true},
                                expectation{sweeps - 1, sweeps - 1, false}}) {
        for (const variant v : variants) {
            options o = base;
            o.tol = *tol;
            o.max_sweeps = e.cap;
            const room r(o);
            pair p(r);
            use(*p.dev, v);
            ASSERT_TRUE(p.interval().ok());
            const stepped s = step_both(p, k, c, false);
            ASSERT_TRUE(s.refused.ok());
            EXPECT_EQ(s.record.sweeps, e.sweeps) << "cap " << e.cap;
            EXPECT_EQ(s.record.converged, e.converged) << "cap " << e.cap;
        }
    }
}

TEST(DeviceTransport, ABreachIsRefusedAsTheCpuCoreRefusesIt) {
    REQUIRE_DEVICE();
    // A cap of two sweeps whose share is never met, and a limit no leftover is
    // below: the first step breaches, the budget holding it and out the field.
    options o;
    o.limit = 1.0e-300;
    o.share = 1.0e-300;
    o.max_sweeps = 2;
    const room r(o);
    for (const variant v : variants) {
        pair p(r);
        use(*p.dev, v);
        ASSERT_TRUE(p.interval().ok());
        const stepped s = step_both(p, 1, r.field(51));
        EXPECT_EQ(s.refused.code, host::status::breach);
    }
}

TEST(DeviceTransport, TheBreachIsTestedAgainstTheTotalSuppliedAtItsLimit) {
    REQUIRE_DEVICE();
    // A share so large that the bound never decides the solve, so the leftover
    // does not depend on the limit. One step gives the accumulated leftover L
    // and the particles supplied S (the initial content with the step's
    // inflow and source); a limit whose product with S equals |L| breaches (the
    // test is >=), and the next limit above it does not. Against a smaller
    // supply than S, as the step's own, the second would breach.
    options base;
    base.share = 1.0e300;
    const room probe_room(base);
    pair probe(probe_room);
    ASSERT_TRUE(probe.interval().ok());
    const std::size_t k = 0;
    const std::vector<double> c = probe_room.field(57);
    const stepped first = step_both(probe, k, c, false);
    ASSERT_TRUE(first.refused.ok());
    const double leftover = std::fabs(first.record.accumulated);
    const double supplied = first.record.supplied;
    ASSERT_GT(leftover, 0.0);
    const std::optional<double> at = tolerance_for(leftover, supplied);
    ASSERT_TRUE(at.has_value()) << "no limit gives the product exactly";
    for (const auto& [limit, breaches] :
         {std::pair{*at, true}, std::pair{std::nextafter(*at, 1.0), false}}) {
        options o = base;
        o.limit = limit;
        const room r(o);
        pair p(r);
        ASSERT_TRUE(p.interval().ok());
        const stepped s = step_both(p, k, c, false);
        EXPECT_EQ(bits(s.record.accumulated), bits(first.record.accumulated));
        EXPECT_EQ(s.refused.code == host::status::breach, breaches) << "limit " << limit;
    }
}

TEST(DeviceTransport, AStepEqualToTheStableStepIsTaken) {
    REQUIRE_DEVICE();
    // dt equal to the smallest class's stable step: not above it, so taken.
    const room r(options{});
    pair p(r);
    ASSERT_TRUE(p.interval(1.0).ok());
    for (std::size_t k = 0; k < classes; ++k) {
        const stepped s = step_both(p, k, r.field(58 + k), false);
        EXPECT_TRUE(s.refused.ok()) << k;
    }
}

TEST(DeviceTransport, TheRefusalsAreTheCpuCoresWithTheirNumbers) {
    REQUIRE_DEVICE();
    const room r(options{});
    // A field that is not finite, in a SOLID cell too.
    {
        pair p(r);
        ASSERT_TRUE(p.interval().ok());
        std::vector<double> c = r.field(61);
        c[5] = std::numeric_limits<double>::infinity();
        EXPECT_EQ(step_both(p, 0, c).refused.code, host::status::field_not_finite);
        c = r.field(61);
        std::size_t solid_cell = 0;
        while (!r.solid(solid_cell)) {
            ++solid_cell;
        }
        c[solid_cell] = std::nan("");
        EXPECT_EQ(step_both(p, 2, c).refused.code, host::status::field_not_finite);
        // After a refusal the next step is taken.
        EXPECT_TRUE(step_both(p, 2, r.field(62)).refused.ok());
    }
    // A step above the class's stable step.
    {
        pair p(r);
        ASSERT_TRUE(p.interval(1.5).ok());
        bool refused = false;
        for (std::size_t k = 0; k < classes; ++k) {
            const stepped s = step_both(p, k, r.field(63));
            refused = refused || s.refused.code == host::status::dt_above_stable;
        }
        EXPECT_TRUE(refused);
    }
    // A negative supply makes a negative bound, refused after the booking.
    {
        pair p(r);
        ASSERT_TRUE(p.interval().ok());
        EXPECT_EQ(step_both(p, 1, r.field(64, "negative")).refused.code,
                  host::status::bound_negative_or_nan);
    }
    // A step that is not finite or not positive.
    {
        pair p(r);
        ASSERT_TRUE(p.interval().ok());
        for (const double dt : {std::nan(""), -1.0, 0.0, std::numeric_limits<double>::infinity()}) {
            const host::refusal a = p.cpu->set_step(dt);
            host::refusal b;
            ASSERT_TRUE(p.dev->set_step(dt, b).ok());
            EXPECT_EQ(a.code, b.code);
            EXPECT_EQ(bits(a.value), bits(b.value));
        }
    }
    // An interval's input refused, the CPU core's checks in their order.
    {
        room bad(options{});
        bad.per_class[1]->inflow_v[3] = -1.0;
        pair p(bad);
        EXPECT_EQ(p.interval().code, host::status::condition_not_finite_or_negative);
    }
}

TEST(DeviceTransport, AChunkOfStepsEqualsTheCpuCoresStepByStep) {
    REQUIRE_DEVICE();
    const room r(options{});
    pair p(r);
    ASSERT_TRUE(p.interval().ok());
    const std::size_t k = 2;
    std::vector<double> c = r.field(71);
    ASSERT_TRUE(p.dev->upload(p.dev->field(k), c).ok());
    std::vector<device::step_outcome> outcomes;
    ASSERT_TRUE(p.dev->steps(k, 6, outcomes).ok());
    ASSERT_EQ(outcomes.size(), 6u);
    for (const device::step_outcome& o : outcomes) {
        std::vector<double> out(c.size());
        host::step_record record;
        ASSERT_TRUE(p.cpu->step(k, c, out, record).ok());
        EXPECT_EQ(record.sweeps, o.record.sweeps);
        EXPECT_EQ(bits(record.leftover), bits(o.record.leftover));
        c = out;
    }
    std::vector<double> field(c.size());
    ASSERT_TRUE(p.dev->download(p.dev->field(k), field).ok());
    EXPECT_EQ(bits_differing(c, field), 0u);
    host::budget b;
    ASSERT_TRUE(p.dev->budget_of(k, b).ok());
    EXPECT_EQ(budget_bits(p.cpu->budget_of(k)), budget_bits(b));
}

TEST(DeviceTransport, AStepAfterARefusalInItsChunkDoesNothing) {
    REQUIRE_DEVICE();
    const room r(options{});
    pair p(r);
    ASSERT_TRUE(p.interval().ok());
    std::vector<double> c = r.field(72);
    c[3] = std::nan("");
    ASSERT_TRUE(p.dev->upload(p.dev->field(0), c).ok());
    host::budget before;
    ASSERT_TRUE(p.dev->budget_of(0, before).ok());
    std::vector<device::step_outcome> outcomes;
    ASSERT_TRUE(p.dev->steps(0, 3, outcomes).ok());
    ASSERT_EQ(outcomes.size(), 1u);
    EXPECT_EQ(outcomes[0].refused.code, host::status::field_not_finite);
    host::budget after;
    ASSERT_TRUE(p.dev->budget_of(0, after).ok());
    EXPECT_EQ(budget_bits(before), budget_bits(after));
}

TEST(DeviceTransport, AGraphIsRecordedAgainWhenItsFieldsMoveOrItsIntervalChanges) {
    REQUIRE_DEVICE();
    const room r(options{});
    pair p(r);
    ASSERT_TRUE(p.interval().ok());
    device::step_outcome o;
    ASSERT_TRUE(p.dev->upload(p.dev->field(0), r.field(81)).ok());
    ASSERT_TRUE(p.dev->step(0, p.dev->field(0), p.dev->spare(), o).ok());
    ASSERT_TRUE(p.dev->step(0, p.dev->field(0), p.dev->spare(), o).ok());
    EXPECT_EQ(p.dev->recordings(0), 1);
    ASSERT_TRUE(p.dev->step(0, p.dev->field(0), p.dev->field(0), o).ok());
    EXPECT_EQ(p.dev->recordings(0), 2);
    ASSERT_TRUE(p.interval().ok());
    ASSERT_TRUE(p.dev->step(0, p.dev->field(0), p.dev->field(0), o).ok());
    EXPECT_EQ(p.dev->recordings(0), 3);
}

TEST(DeviceTransport, TheFusedFormTakesOneNodeAnIteration) {
    REQUIRE_DEVICE();
    const room r(options{});
    pair p(r);
    ASSERT_TRUE(p.interval().ok());
    device::step_outcome o;
    ASSERT_TRUE(p.dev->upload(p.dev->field(0), r.field(91)).ok());
    p.dev->set_form(device::jacobi_form::unfused);
    ASSERT_TRUE(p.dev->step(0, p.dev->field(0), p.dev->spare(), o).ok());
    const device::graph_nodes unfused = p.dev->nodes(0);
    p.dev->set_form(device::jacobi_form::fused);
    ASSERT_TRUE(p.dev->step(0, p.dev->field(0), p.dev->spare(), o).ok());
    const device::graph_nodes fused = p.dev->nodes(0);
    EXPECT_EQ(fused.per_iteration, 1);
    EXPECT_EQ(fused.per_iteration_tested, 1);
    EXPECT_EQ(unfused.per_iteration, 6);
    EXPECT_EQ(unfused.per_iteration_tested, 9);
    EXPECT_EQ(unfused.outside, fused.outside);
}

TEST(DeviceTransport, TheUnrolledFormTakesItsNodesBeforeItsWhileNode) {
    REQUIRE_DEVICE();
    const room r(options{});
    pair p(r);
    ASSERT_TRUE(p.interval().ok());
    device::step_outcome o;
    ASSERT_TRUE(p.dev->upload(p.dev->field(0), r.field(92)).ok());
    p.dev->set_form(device::jacobi_form::fused);
    ASSERT_TRUE(p.dev->step(0, p.dev->field(0), p.dev->spare(), o).ok());
    const device::graph_nodes fused = p.dev->nodes(0);
    p.dev->set_form(device::jacobi_form::unrolled);
    p.dev->set_unroll(5);
    EXPECT_EQ(p.dev->unroll(), 5u);
    ASSERT_TRUE(p.dev->step(0, p.dev->field(0), p.dev->spare(), o).ok());
    const device::graph_nodes five = p.dev->nodes(0);
    EXPECT_EQ(five.outside, fused.outside + 5);
    EXPECT_EQ(five.per_iteration, 1);
    EXPECT_EQ(five.per_iteration_tested, 1);
    EXPECT_EQ(p.dev->recordings(0), 1);
    // The same fields and a new count: the graph is recorded again.
    ASSERT_TRUE(p.dev->step(0, p.dev->field(0), p.dev->spare(), o).ok());
    EXPECT_EQ(p.dev->recordings(0), 1);
    p.dev->set_unroll(2);
    ASSERT_TRUE(p.dev->step(0, p.dev->field(0), p.dev->spare(), o).ok());
    EXPECT_EQ(p.dev->recordings(0), 2);
    EXPECT_EQ(p.dev->nodes(0).outside, fused.outside + 2);
    EXPECT_THROW(p.dev->set_unroll(0), std::invalid_argument);
}

TEST(DeviceTransport, TheDevicesMemoryIsReturnedWhenTheSolverEnds) {
    REQUIRE_DEVICE();
    const room r(options{});
    {
        pair warm(r);
        ASSERT_TRUE(warm.interval().ok());
    }
    std::size_t before = 0, after = 0, total = 0;
    ASSERT_TRUE(cfdcore::cuda::device_memory(before, total).ok());
    {
        pair p(r);
        ASSERT_TRUE(p.interval().ok());
        ASSERT_TRUE(p.interval().ok());
        step_both(p, 0, r.field(95), false);
    }
    ASSERT_TRUE(cfdcore::cuda::device_memory(after, total).ok());
    EXPECT_EQ(before, after);
}

TEST(DeviceTransport, AChunkTooLargeForTheDeviceIsOutOfMemoryAndLeavesTheDeviceUsable) {
    REQUIRE_DEVICE();
    // The records of 2^36 steps are far beyond the device's memory: the creation
    // is refused as out of memory, as a status and not an exception.
    const room r(options{});
    cfdcore::cuda::status st;
    const auto none = device::solver::create(*r.scheme, r.spacing(), r.keys(), r.physics(),
                                             std::size_t{1} << 36, st);
    EXPECT_EQ(none, nullptr);
    EXPECT_EQ(st.code, cfdcore::cuda::status_code::out_of_memory);
    EXPECT_EQ(st.error, 2);  // cudaErrorMemoryAllocation
    // The failed allocation's error is reported once: a solver made after it
    // takes its steps, and its first launch does not read the old error as its own.
    pair p(r);
    ASSERT_TRUE(p.interval().ok());
    EXPECT_TRUE(step_both(p, 0, r.field(5), false).refused.ok());
}

TEST(DeviceTransport, ProgrammingErrorsAreRefused) {
    REQUIRE_DEVICE();
    const room r(options{});
    pair p(r);
    device::step_outcome o;
    EXPECT_THROW(p.dev->step(0, p.dev->field(0), p.dev->spare(), o), std::invalid_argument);
    ASSERT_TRUE(p.interval().ok());
    EXPECT_THROW(p.dev->step(classes, p.dev->field(0), p.dev->spare(), o), std::invalid_argument);
    const cfdcore::cuda::device_span foreign{p.dev->spare().data + 1, p.dev->spare().size};
    EXPECT_THROW(p.dev->step(0, foreign, p.dev->spare(), o), std::invalid_argument);
    std::vector<device::step_outcome> outcomes;
    EXPECT_THROW(p.dev->steps(0, 9, outcomes), std::invalid_argument);
    EXPECT_THROW(p.dev->stable_dt(classes), std::invalid_argument);
}

// Round 1 of prompt 101 (test 101's B1 and S1, review 101's S3): the rules the
// device's kernels write themselves, which no test of the CPU core covers.

TEST(DeviceTransport, ARoomWithNothingSuppliedIsAcceptedAtEqualityAndDoesNotBreach) {
    REQUIRE_DEVICE();
    // The state the product meets before every release: no inflow, no source,
    // a zero field, so that the largest residual, the leftover and the bound
    // are all zero. The max-norm stop holds at equality (0 <= 0) on the first
    // residual and the leftover is accepted at equality (0 <= 0), so the solve
    // makes no sweep and converges; and the breach test, 0 >= limit * 0, is
    // kept from breaching by its `leftover != 0`.
    for (const bool vents : {false, true}) {
        options o;
        o.supply = false;
        o.sources = false;
        o.vents = vents;
        const room r(o);
        for (const variant v : variants) {
            pair p(r);
            use(*p.dev, v);
            ASSERT_TRUE(p.interval().ok());
            for (int n = 0; n < 3; ++n) {
                for (std::size_t k = 0; k < classes; ++k) {
                    const stepped s = step_both(p, k, r.field(10 + k, "zero"));
                    ASSERT_TRUE(s.refused.ok()) << "vents " << vents << " step " << n;
                    EXPECT_EQ(s.record.sweeps, 0);
                    EXPECT_TRUE(s.record.converged);
                    EXPECT_EQ(s.record.leftover, 0.0);
                    EXPECT_EQ(s.record.supplied, 0.0);
                    EXPECT_EQ(s.record.bound, 0.0);
                    EXPECT_EQ(s.record.leftover_sums, 1);
                }
            }
        }
    }
}

TEST(DeviceTransport, ACappedSolveAfterAConvergedOneFormsItsLeftover) {
    REQUIRE_DEVICE();
    // One solver, class 0: a solve that converges at sweep n, then a solve of
    // another field that the same stop leaves unconverged at the cap n. Both
    // count n + 1 residuals, so a leftover formed by the first and not reset
    // would read as formed from the second's last residual, and the capped
    // solve would book none. The tolerance and the cap are found on the CPU
    // core: a tolerance for which field A converges at n >= 1 sweeps and field
    // B needs more.
    options base;
    base.share = 1.0e6;  // the leftover's bound never decides
    base.limit = 1.0;    // and no leftover breaches
    const std::size_t k = 0;
    const std::vector<double> a = room(base).field(41);
    std::optional<double> tol;
    std::int64_t cap = 0;
    std::vector<double> b;
    for (std::uint64_t stream = 42; stream < 46 && !tol; ++stream) {
        b = room(base).field(stream);
        for (int decade = 2; decade < 26 && !tol; ++decade) {
            options o = base;
            o.tol = std::pow(10.0, -0.5 * decade);
            const room r(o);
            std::int64_t sweeps[2] = {0, 0};
            bool converged[2] = {false, false};
            for (int which = 0; which < 2; ++which) {
                const auto cpu = cpu_with_interval(r);
                std::vector<double> out(a.size());
                host::step_record record;
                ASSERT_TRUE(cpu->step(k, which == 0 ? a : b, out, record).ok());
                sweeps[which] = record.sweeps;
                converged[which] = record.converged;
            }
            if (converged[0] && converged[1] && sweeps[0] >= 1 && sweeps[0] < sweeps[1]) {
                tol = o.tol;
                cap = sweeps[0];
            }
        }
    }
    ASSERT_TRUE(tol.has_value()) << "no tolerance separates the two fields";
    for (const variant v : variants) {
        options o = base;
        o.tol = *tol;
        o.max_sweeps = cap;
        const room r(o);
        pair p(r);
        use(*p.dev, v);
        ASSERT_TRUE(p.interval().ok());
        const stepped first = step_both(p, k, a, false);
        ASSERT_TRUE(first.refused.ok());
        EXPECT_EQ(first.record.sweeps, cap);
        EXPECT_TRUE(first.record.converged);
        const stepped second = step_both(p, k, b, false);
        ASSERT_TRUE(second.refused.ok());
        EXPECT_EQ(second.record.sweeps, cap);
        EXPECT_FALSE(second.record.converged);
        EXPECT_NE(second.record.leftover, 0.0);
        EXPECT_EQ(second.record.leftover_sums, 1);
    }
}

TEST(DeviceTransport, ABreachAtALaterStepOfAChunkEndsTheChunkWithItsOwnRecord) {
    REQUIRE_DEVICE();
    // A cap of two sweeps with the bound out of reach: every step books the
    // leftover of its last residual. The CPU core's steps give each step's
    // accumulated leftover L and the particles supplied S; a limit between the
    // largest earlier |L| / S and the |L| / S of step n breaches at step n and
    // at no step before. The chunk is longer than n + 1: the steps after the
    // breach must not be taken, and the breach is attached to step n's record.
    options base;
    base.share = 1.0e300;
    base.max_sweeps = 2;
    base.tol = 0.0;
    const std::size_t k = 0;
    const std::size_t chunk = 8;
    const std::vector<double> start = room(base).field(57);
    std::vector<double> ratios;
    {
        options probe = base;
        probe.limit = 1.0e-300;  // every step breaches; the records are read
        const room r(probe);
        pair p(r);
        ASSERT_TRUE(p.interval().ok());
        std::vector<double> c = start;
        for (std::size_t n = 0; n < chunk; ++n) {
            std::vector<double> out(c.size());
            host::step_record record;
            const host::refusal refused = p.cpu->step(k, c, out, record);
            ASSERT_TRUE(refused.ok() || refused.code == host::status::breach);
            ratios.push_back(std::fabs(record.accumulated) / record.supplied);
            c = out;
        }
    }
    std::size_t at = chunk;
    double limit = 0.0;
    double earlier = 0.0;
    for (std::size_t n = 0; n < chunk - 3 && at == chunk; ++n) {
        if (n >= 2 && ratios[n] > earlier * (1.0 + 1.0e-3)) {
            at = n;
            limit = 0.5 * (earlier + ratios[n]);
        }
        earlier = std::max(earlier, ratios[n]);
    }
    ASSERT_LT(at, chunk) << "no step is the first to reach a limit that no earlier step reached";
    for (const variant v : variants) {
        options o = base;
        o.limit = limit;
        const room r(o);
        pair p(r);
        use(*p.dev, v);
        ASSERT_TRUE(p.interval().ok());
        ASSERT_TRUE(p.dev->upload(p.dev->field(k), start).ok());
        std::vector<device::step_outcome> outcomes;
        ASSERT_TRUE(p.dev->steps(k, chunk, outcomes).ok());
        ASSERT_EQ(outcomes.size(), at + 1);
        std::vector<double> c = start;
        for (std::size_t n = 0; n <= at; ++n) {
            std::vector<double> out(c.size());
            host::step_record record;
            const host::refusal refused = p.cpu->step(k, c, out, record);
            c = out;
            const device::step_outcome& got = outcomes[n];
            EXPECT_EQ(refused.code == host::status::breach, n == at) << "step " << n;
            EXPECT_EQ(static_cast<int>(got.refused.code), static_cast<int>(refused.code))
                << "step " << n;
            EXPECT_EQ(got.refused.size_class, refused.size_class) << "step " << n;
            EXPECT_EQ(got.record.sweeps, record.sweeps) << "step " << n;
            EXPECT_EQ(got.record.converged, record.converged) << "step " << n;
            EXPECT_EQ(bits(got.record.leftover), bits(record.leftover)) << "step " << n;
            EXPECT_EQ(bits(got.record.bound), bits(record.bound)) << "step " << n;
            EXPECT_EQ(bits(got.record.accumulated), bits(record.accumulated)) << "step " << n;
            EXPECT_EQ(bits(got.record.supplied), bits(record.supplied)) << "step " << n;
            EXPECT_EQ(got.record.leftover_sums, record.leftover_sums) << "step " << n;
        }
        // The field and the budget are the CPU core's after step `at`: the steps
        // the chunk had left were not taken.
        std::vector<double> field(c.size());
        ASSERT_TRUE(p.dev->download(p.dev->field(k), field).ok());
        EXPECT_EQ(bits_differing(c, field), 0u);
        host::budget budget;
        ASSERT_TRUE(p.dev->budget_of(k, budget).ok());
        EXPECT_EQ(budget_bits(p.cpu->budget_of(k)), budget_bits(budget));
    }
}

TEST(DeviceTransport, ASystemThatDoesNotDiffuseIsNotSolved) {
    REQUIRE_DEVICE();
    // No diffusion coefficient, no eddy viscosity and no deposition: no cell's
    // diagonal has an extra term, so the implicit system is the identity. The
    // CPU core copies C* and records no sweep, converged, with no leftover and
    // no leftover formed; the device skips its loop and its leftover alike.
    options o;
    o.diffusive = false;
    o.turbulent = false;
    o.deposits = false;
    const room r(o);
    for (const variant v : variants) {
        pair p(r);
        use(*p.dev, v);
        ASSERT_TRUE(p.interval().ok());
        std::array<std::vector<double>, classes> fields;
        for (std::size_t k = 0; k < classes; ++k) {
            fields[k] = r.field(10 + k);
        }
        for (int n = 0; n < 3; ++n) {
            for (std::size_t k = 0; k < classes; ++k) {
                const stepped s = step_both(p, k, fields[k]);
                ASSERT_TRUE(s.refused.ok());
                EXPECT_EQ(s.record.sweeps, 0);
                EXPECT_TRUE(s.record.converged);
                EXPECT_EQ(s.record.leftover, 0.0);
                EXPECT_EQ(s.record.leftover_sums, 0);
                fields[k] = s.field;
            }
        }
    }
}

TEST(DeviceTransport, ANonFiniteFieldIsRefusedBeforeAStepAboveTheStableStep) {
    REQUIRE_DEVICE();
    // Both refusals apply: the CPU core checks the field first.
    const room r(options{});
    pair p(r);
    ASSERT_TRUE(p.interval(1.5).ok());
    std::size_t k = 0;
    for (std::size_t j = 1; j < classes; ++j) {
        if (p.cpu->stable_dt(j) < p.cpu->stable_dt(k)) {
            k = j;
        }
    }
    ASSERT_GT(p.dt, p.cpu->stable_dt(k));
    std::vector<double> c = r.field(61);
    c[5] = std::numeric_limits<double>::infinity();
    const stepped s = step_both(p, k, c);
    EXPECT_EQ(s.refused.code, host::status::field_not_finite);
    // The same step on a finite field is the other refusal.
    EXPECT_EQ(step_both(p, k, r.field(61)).refused.code, host::status::dt_above_stable);
}

TEST(DeviceTransport, ABoundThatIsNaNIsRefusedAfterTheBooking) {
    REQUIRE_DEVICE();
    // A budget whose initial content is NaN makes the particles supplied and
    // the bound NaN; the refusal is made after the step's source, inflow and
    // outflow are booked, and the solve is not entered.
    const room r(options{});
    for (const variant v : variants) {
        pair p(r);
        use(*p.dev, v);
        ASSERT_TRUE(p.interval().ok());
        std::vector<host::budget> planted(classes);
        planted[1].initial = std::nan("");
        p.cpu->set_budgets(planted);
        ASSERT_TRUE(p.dev->set_budgets(planted).ok());
        const stepped s = step_both(p, 1, r.field(66));
        EXPECT_EQ(s.refused.code, host::status::bound_negative_or_nan);
        EXPECT_TRUE(std::isnan(s.refused.value));
    }
}

TEST(DeviceTransport, ASolidCellsRateIsNotInTheStableStep) {
    REQUIRE_DEVICE();
    // Air at rest but for a large velocity through a vent face of the shelf, a
    // face between a SOLID cell and a fluid cell: both cells see the velocity,
    // and the SOLID cell, the narrower of the two, has the larger rate. The
    // stable step is the fluid cell's; the SOLID cell's counted would make it
    // smaller.
    options o;
    o.at_rest = true;
    room r(o);
    const std::size_t face = r.u_face(r.shelf_i1, r.shelf_j0);
    ASSERT_TRUE(r.solid(r.shelf_i1 - 1, r.shelf_j0) && !r.solid(r.shelf_i1, r.shelf_j0));
    ASSERT_GT(r.dx[r.shelf_i1], r.dx[r.shelf_i1 - 1]);
    r.u[face] = 3.0;
    pair p(r);
    ASSERT_TRUE(p.interval().ok());
    for (std::size_t k = 0; k < classes; ++k) {
        // The fluid cell's rate is |u| / dx; the CPU core's step is cfl over it.
        EXPECT_EQ(bits(p.cpu->stable_dt(k)), bits(r.keys().cfl / (3.0 / r.dx[r.shelf_i1])))
            << k;
        EXPECT_EQ(bits(p.dev->stable_dt(k)), bits(p.cpu->stable_dt(k))) << k;
    }
}

TEST(DeviceTransport, ADischargeNamedTwiceTakesTheLaterOnesValueAndAnEmptyIntakeDrawsNothing) {
    REQUIRE_DEVICE();
    // Recirculations 0 and 1 discharge through the same y faces, so that the
    // face carries the value of the one the CPU core writes last (the later
    // one); a fourth draws from no face, so that its drawn flux is an empty
    // sum, which is +0.0. Every block, the drawn fluxes and the inflow values
    // are compared by bits in `three_steps`.
    options o;
    o.shared_discharge = true;
    o.empty_intake = true;
    three_steps(o);
}

TEST(DeviceTransport, AStepAfterANewIntervalWaitsForItsStepToBeSet) {
    REQUIRE_DEVICE();
    const room r(options{});
    pair p(r);
    ASSERT_TRUE(p.interval().ok());
    std::vector<double> out(r.nx * r.ny);
    host::step_record record;
    device::step_outcome o;
    ASSERT_TRUE(p.cpu->step(0, r.field(1), out, record).ok());
    ASSERT_TRUE(p.dev->upload(p.dev->field(0), r.field(1)).ok());
    ASSERT_TRUE(p.dev->step(0, p.dev->field(0), p.dev->spare(), o).ok());
    // A new interval, its step not yet set: the step set for the last interval
    // is not kept.
    host::refusal refused;
    ASSERT_TRUE(p.cpu->set_interval(r.conditions(), r.input()).ok());
    ASSERT_TRUE(p.dev->set_interval(r.conditions(), r.input(), refused).ok());
    EXPECT_THROW(p.cpu->step(0, r.field(1), out, record), std::invalid_argument);
    EXPECT_THROW(p.dev->step(0, p.dev->field(0), p.dev->spare(), o), std::invalid_argument);
    std::vector<device::step_outcome> outcomes;
    EXPECT_THROW(p.dev->steps(0, 2, outcomes), std::invalid_argument);
    ASSERT_TRUE(p.cpu->set_step(p.dt).ok());
    ASSERT_TRUE(p.dev->set_step(p.dt, refused).ok());
    EXPECT_TRUE(p.dev->step(0, p.dev->field(0), p.dev->spare(), o).ok());
    EXPECT_TRUE(o.refused.ok());
}

}  // namespace
