// What dividing the room into cubes costs (prompt 125, section 4f): the pass of
// advection and viscosity and one red-black pressure sweep, in single precision,
// on one grid and on cubes that each hold a small grid with a border copied from
// its neighbours. Every cube has the same cell size; nothing is refined.
//
//   blocks125 cubes --side 16|40 --border 1|2 [--room FILE] [--out FILE]
//
// The one-grid form is the program's own (flow::predict and
// pressure_solver::half_sweep); the cubes call the same arithmetic
// (step_face, relax) through a view of their own. The grid is 320 x 240 x 160
// cells of 2.5 cm with the room's boxes in it, the start random.
//
// Each cube's array holds its cells and its border, so a cell's low faces are at
// the cell's own index in all three velocity fields; the high faces of its last
// cells are in the border. Before the momentum pass the border's faces and edges
// are copied in the five fields the pass reads (u, v, w, the eddy viscosity, the
// pressure); before each half sweep, the border's faces in the one field a half
// sweep changes. Neither stencil reads a corner. A border of one cell is what both
// stencils need; two is what the carried quantity's scheme would.

#include "options125.hpp"
#include "room125.cuh"

#include <random>

using namespace probe;

namespace {

using T = float;

struct border_cell {
    int to, from;  // indices in a cube's array
    int step[3];   // the neighbour that holds it, -1, 0 or 1 each way
};

template <int F>
struct field_list {
    T* field[F];
};

struct cubes {
    int side, border, width;      // width: side + 2 border
    int per_cube, count;          // values in a cube's array; cubes
    int n[3];                     // cubes each way
    array<T> u[3], next[3], history[3], nu_t, p, x, b;
    array<std::uint16_t> faces;
    array<std::uint8_t> open, fluid;
    array<border_cell> flat, flat_and_edges;  // the border's faces; with its edges

    void build(const geometry& g, int cube_side, int cube_border) {
        side = cube_side;
        border = cube_border;
        width = side + 2 * border;
        per_cube = width * width * width;
        count = 1;
        for (int d = 0; d < 3; ++d) {
            n[d] = g.n[d] / side;
            count *= n[d];
        }
        const int values = count * per_cube;
        for (int d = 0; d < 3; ++d) {
            for (array<T>* field : {&u[d], &next[d], &history[d]}) field->allocate(values);
        }
        for (array<T>* field : {&nu_t, &p, &x, &b}) field->allocate(values);
        faces.allocate(values);
        open.allocate(values);
        fluid.allocate(values);
        std::vector<border_cell> one, two;
        for (int k = 0; k < width; ++k) {
            for (int j = 0; j < width; ++j) {
                for (int i = 0; i < width; ++i) {
                    const int at[3] = {i, j, k};
                    border_cell e{i + width * (j + width * k), 0, {0, 0, 0}};
                    int from[3], outside = 0;
                    for (int d = 0; d < 3; ++d) {
                        e.step[d] = at[d] < border ? -1 : at[d] >= border + side ? 1 : 0;
                        from[d] = at[d] - e.step[d] * side;
                        outside += e.step[d] != 0;
                    }
                    e.from = from[0] + width * (from[1] + width * from[2]);
                    if (outside == 1) one.push_back(e);
                    if (outside == 1 || outside == 2) two.push_back(e);
                }
            }
        }
        flat.allocate(int(one.size()));
        flat.upload(one);
        flat_and_edges.allocate(int(two.size()));
        flat_and_edges.upload(two);
    }

    // A one-grid field as the cubes hold it, borders included; `reach` is how far
    // the field's index runs past the cells each way (1 for its own faces).
    template <class V, class Index>
    std::vector<V> divide(const geometry& g, const std::vector<V>& whole, const int reach[3],
                          Index index) const {
        std::vector<V> parts(std::size_t(count) * per_cube, V(0));
        for (int q = 0; q < count * per_cube; ++q) {
            int at[3];
            place(q, at);
            bool inside = true;
            for (int d = 0; d < 3; ++d) {
                inside = inside && at[d] >= 0 && at[d] < g.n[d] + reach[d];
            }
            if (inside) parts[q] = whole[index(at[0], at[1], at[2])];
        }
        return parts;
    }

    // The room's cell at an index of the cubes' arrays; outside it in a border at
    // the room's own edge.
    void place(int q, int at[3]) const {
        const int cube = q / per_cube, local = q % per_cube;
        const int c[3] = {cube % n[0], cube / n[0] % n[1], cube / n[0] / n[1]};
        const int l[3] = {local % width, local / width % width, local / width / width};
        for (int d = 0; d < 3; ++d) at[d] = c[d] * side + l[d] - border;
    }

    // Copies the listed border cells of `fields` from the neighbouring cubes.
    template <int F>
    void copy_borders(const array<border_cell>& list, const std::array<T*, F>& fields) const {
        const int cells = list.size, values = per_cube;
        const int n0 = n[0], n1 = n[1], n2 = n[2];
        const border_cell* entries = list.data;
        field_list<F> held;
        for (int f = 0; f < F; ++f) held.field[f] = fields[f];
        for_each(count * cells, [=] __device__(int index) {
            const int cube = index / cells;
            const border_cell e = entries[index % cells];
            const int i = cube % n0 + e.step[0];
            const int j = cube / n0 % n1 + e.step[1];
            const int k = cube / n0 / n1 + e.step[2];
            if (i < 0 || j < 0 || k < 0 || i >= n0 || j >= n1 || k >= n2) return;
            const int to = cube * values + e.to;
            const int from = (i + n0 * (j + n1 * k)) * values + e.from;
            for (int f = 0; f < F; ++f) held.field[f][to] = held.field[f][from];
        });
    }

    void copy_momentum_borders() const {
        copy_borders<5>(flat_and_edges, {u[0].data, u[1].data, u[2].data, nu_t.data, p.data});
    }
    void copy_pressure_borders() const { copy_borders<1>(flat, {x.data}); }

    // The index, in the cubes' arrays, of cell `local` of the cells of `cube`
    // alone, both row-major.
    struct locator {
        int side, border, width, per_cube;
        PROBE_SHARED int operator()(int cube, int i, int j, int k) const {
            return cube * per_cube + (i + border) + width * ((j + border) + width * (k + border));
        }
    };
    locator locate() const { return {side, border, width, per_cube}; }

    void predict(const stage<T>& s, T nu, T per_h) {
        velocity_view<T> v;
        for (int e = 0; e < 3; ++e) {
            v.u[e] = u[e].data;
            v.cs[e] = e == 0 ? 1 : e == 1 ? width : width * width;
            for (int d = 0; d < 3; ++d) v.fs[e][d] = d == 0 ? 1 : d == 1 ? width : width * width;
        }
        v.nu_t = nu_t.data;
        const auto where = locate();
        const auto* words = faces.data;
        const T* pressure = p.data;
        T *n0 = next[0].data, *n1 = next[1].data, *n2 = next[2].data;
        T *h0 = history[0].data, *h1 = history[1].data, *h2 = history[2].data;
        const int m = side, cells = side * side * side;
        for_each(count * cells, [=] __device__(int index) {
            const int local = index % cells;
            const int c = where(index / cells, local % m, local / m % m, local / m / m);
            const unsigned word = words[c];
            if (word == 0) return;
            const int b3[3] = {c, c, c};
            step_face<0>(v, word, c, b3, nu, T(-1), per_h, s, pressure, T(0), n0, h0);
            step_face<1>(v, word, c, b3, nu, T(-1), per_h, s, pressure, T(0), n1, h1);
            step_face<2>(v, word, c, b3, nu, T(-1), per_h, s, pressure, T(0), n2, h2);
        });
        for (int d = 0; d < 3; ++d) u[d].swap(next[d]);
    }

    // A cube's side is even, so a cell's colour in its cube is its colour in the room.
    void half_sweep(int colour, T per_h2) {
        level_view<T> l{};
        l.stride[0] = 1;
        l.stride[1] = width;
        l.stride[2] = width * width;
        l.per_h2 = per_h2;
        l.open = open.data;
        l.fluid = fluid.data;
        const auto where = locate();
        const int m = side, half = side / 2, cells = half * side * side;
        T* field = x.data;
        const T* right = b.data;
        for_each(count * cells, [=] __device__(int index) {
            const int local = index % cells;
            const int j = local / half % m, k = local / half / m;
            const int i = 2 * (local % half) + ((j + k + colour) & 1);
            pressure_solver<T>::relax(l, field, right, where(index / cells, i, j, k), T(1), 0);
        });
    }
};

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// The largest difference between a one-grid field and the cubes' over the cells,
// and the largest value.
template <class Index>
std::array<double, 2> compare(const cubes& k, const geometry& g, const std::vector<T>& whole,
                              const std::vector<T>& parts, Index index) {
    double difference = 0.0, largest = 0.0;
    for (int q = 0; q < k.count * k.per_cube; ++q) {
        const int local = q % k.per_cube;
        const int l[3] = {local % k.width, local / k.width % k.width,
                          local / k.width / k.width};
        bool own = true;
        for (int d = 0; d < 3; ++d) own = own && l[d] >= k.border && l[d] < k.border + k.side;
        if (!own) continue;
        int at[3];
        k.place(q, at);
        const double value = double(whole[index(at[0], at[1], at[2])]);
        const double e = std::fabs(value - double(parts[q]));
        difference = e > difference || e != e ? e : difference;
        largest = std::max(largest, std::fabs(value));
    }
    (void)g;
    return {difference, largest};
}

}  // namespace

int main(int argc, char** argv) {
    const options o(argc, argv);
    const int side = o.integer("side", 40), border = o.integer("border", 1);
    const room room_ = read_room(o.text("room", "room125.txt"), 320, 160);
    const geometry& g = room_.g;
    const T nu = T(1.81e-5 / 1.2), per_h = T(1.0 / g.h), per_h2 = T(1.0 / (g.h * g.h));

    flow<T> f;
    f.build(g, 1.81e-5 / 1.2, 0.1, -1.0);
    cubes k;
    k.build(g, side, border);

    // The same random start in both forms.
    std::mt19937_64 random(125);
    std::uniform_real_distribution<double> unit(-1.0, 1.0);
    const auto words = g.face_words();
    const auto open = g.open_bytes();
    std::vector<std::uint8_t> is_fluid(g.cells());
    g.each([&](int i, int j, int m, int c) { is_fluid[c] = g.fluid(i, j, m); });
    const int cell_reach[3] = {0, 0, 0};
    const auto cell_index = [&](int i, int j, int m) { return g.cell(i, j, m); };
    std::array<std::vector<double>, 3> start = g.boundary;
    for (int d = 0; d < 3; ++d) {
        std::vector<T> before(g.face_count(d), T(0));
        g.each([&](int i, int j, int m, int c) {
            if (!is_solved(words[c], d)) return;
            start[d][g.face(d, i, j, m)] = 0.5 * unit(random);
            before[g.face(d, i, j, m)] = T(unit(random));
        });
        const int reach[3] = {d == 0, d == 1, d == 2};
        const auto index = [&](int i, int j, int m) { return g.face(d, i, j, m); };
        const std::vector<T> single(start[d].begin(), start[d].end());
        f.history[d].upload(before);
        k.history[d].upload(k.divide(g, before, reach, index));
        const auto parts = k.divide(g, single, reach, index);
        k.u[d].upload(parts);
        k.next[d].upload(parts);
    }
    f.set_velocity(start);
    const auto random_cells = [&](double size) {
        std::vector<T> field(g.cells());
        for (int c = 0; c < g.cells(); ++c) field[c] = is_fluid[c] ? T(size * unit(random)) : T(0);
        return field;
    };
    std::vector<T> eddy = random_cells(1e-3);
    for (T& v : eddy) v = std::fabs(v);
    const auto pressure = random_cells(0.1), guess = random_cells(1.0), right = random_cells(100.0);
    f.nu_t.upload(eddy);
    f.p.upload(pressure);
    f.phi.upload(guess);
    f.solver.r.upload(right);
    k.nu_t.upload(k.divide(g, eddy, cell_reach, cell_index));
    k.p.upload(k.divide(g, pressure, cell_reach, cell_index));
    k.x.upload(k.divide(g, guess, cell_reach, cell_index));
    k.b.upload(k.divide(g, right, cell_reach, cell_index));
    k.faces.upload(k.divide(g, words, cell_reach, cell_index));
    k.open.upload(k.divide(g, open, cell_reach, cell_index));
    k.fluid.upload(k.divide(g, is_fluid, cell_reach, cell_index));

    const auto grid_momentum = [&](const stage<T>& s) { f.predict(s, no_force{}); };
    const auto grid_sweep = [&] {
        for (int colour : {0, 1}) {
            pressure_solver<T>::half_sweep(f.solver.levels[0]->view, f.phi.data, f.solver.r.data,
                                           colour, T(1), 0);
        }
    };
    const auto cube_momentum = [&](const stage<T>& s) {
        k.copy_momentum_borders();
        k.predict(s, nu, per_h);
    };
    const auto cube_sweep = [&] {
        for (int colour : {0, 1}) {
            k.copy_pressure_borders();
            k.half_sweep(colour, per_h2);
        }
    };

    record r(o, "blocks125");
    // Both forms do the same work: three passes and three sweeps, then every value
    // compared. The later passes read borders the earlier ones changed.
    const double dt = 1e-3;
    const stage<T> moving{T(1.5 * dt), T(-0.5 * dt), T(dt)};
    for (int m = 0; m < 3; ++m) {
        grid_momentum(moving);
        cube_momentum(moving);
        grid_sweep();
        cube_sweep();
    }
    std::vector<double> differences, sizes;
    for (int d = 0; d < 3; ++d) {
        const auto [e, size] =
            compare(k, g, f.u[d].download(), k.u[d].download(),
                    [&](int i, int j, int m) { return g.face(d, i, j, m); });
        differences.push_back(e);
        sizes.push_back(size);
    }
    const auto [e, size] = compare(k, g, f.phi.download(), k.x.download(), cell_index);
    differences.push_back(e);
    sizes.push_back(size);
    r.add_list("largest_difference_u_v_w_x", differences);
    r.add_list("largest_value_u_v_w_x", sizes);

    // The timed passes take a time step of zero, so that the fields stay as they are.
    const stage<T> still{T(0), T(0), T(0)};
    const auto time_of = [&](double enough, auto body) {
        wait_for_device();
        const double begun = date_seconds(), begun_monotonic = monotonic_seconds();
        int passes = 0;
        while (monotonic_seconds() - begun_monotonic < enough) {
            for (int m = 0; m < 10; ++m) body();
            passes += 10;
            wait_for_device();
        }
        return (date_seconds() - begun) / passes;
    };
    time_of(1.5, [&] { grid_momentum(still); });
    std::map<std::string, std::vector<double>> times;
    for (int m = 0; m < 5; ++m) {
        const auto keep = [&](const char* name, auto body) {
            times[name].push_back(time_of(0.5, body));
        };
        keep("grid_momentum_seconds", [&] { grid_momentum(still); });
        keep("cube_momentum_seconds", [&] { cube_momentum(still); });
        keep("cube_momentum_copy_seconds", [&] { k.copy_momentum_borders(); });
        keep("grid_sweep_seconds", grid_sweep);
        keep("cube_sweep_seconds", cube_sweep);
        keep("cube_sweep_copy_seconds", [&] {
            k.copy_pressure_borders();
            k.copy_pressure_borders();
        });
    }
    for (const auto& [name, values] : times) r.add_list(name, values);
    r.add("cubes", k.count);
    r.add("values_per_cell", double(k.per_cube) / (side * side * side));
    r.add("momentum_ratio",
          median(times["cube_momentum_seconds"]) / median(times["grid_momentum_seconds"]));
    r.add("sweep_ratio", median(times["cube_sweep_seconds"]) / median(times["grid_sweep_seconds"]));
    r.write(o);
    return 0;
}
