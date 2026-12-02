// The planted room the `cuda` tests step (prompts 101 and 102): a grid with a
// SOLID block and a SOLID shelf, face velocities of both signs, conditions per
// class with inflow values, deposition, surface codes and settling, vents and
// recirculations on the shelf, sources, drift and an eddy viscosity, each by
// an option. Moved from test_transport.cpp so that the march's tests step the
// same rooms.

#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

#include "cfdcore/grid.hpp"
#include "cfdcore/scalar.hpp"
#include "cfdcore/transport.hpp"

namespace cuda_tests::rooms {

namespace host = cfdcore::transport;

constexpr std::int32_t fluid_type = 0;
constexpr std::int32_t solid_type = 1;
constexpr std::int32_t floor_code = 1;
constexpr std::int32_t ceiling_code = 2;
constexpr std::int32_t wall_code = 3;
constexpr std::size_t classes = 3;

// A deterministic value in [0, 1) for index i and a stream, so that a planted
// array needs no generator.
inline double hashed(std::size_t i, std::uint64_t stream) {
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

}  // namespace cuda_tests::rooms
